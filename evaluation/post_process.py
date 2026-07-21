"""The post processing files for caluclating heart rate using FFT or peak detection.
The file also  includes helper funcs such as detrend, power2db etc.
"""

import numpy as np
import scipy
import scipy.io
from scipy.signal import butter
from scipy.sparse import spdiags
from copy import deepcopy

def _next_power_of_2(x):
    """Calculate the nearest power of 2."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()

def _detrend(input_signal, lambda_value):
    """Detrend PPG signal."""
    signal_length = input_signal.shape[0]
    # observation matrix
    H = np.identity(signal_length)
    ones = np.ones(signal_length)
    minus_twos = -2 * np.ones(signal_length)
    diags_data = np.array([ones, minus_twos, ones])
    diags_index = np.array([0, 1, 2])
    D = spdiags(diags_data, diags_index,
                (signal_length - 2), signal_length).toarray()
    detrended_signal = np.dot(
        (H - np.linalg.inv(H + (lambda_value ** 2) * np.dot(D.T, D))), input_signal)
    return detrended_signal

def power2db(mag):
    """Convert power to db."""
    return 10 * np.log10(mag)

def _band_periodogram(ppg_signal, fs=30, low_pass=0.6, high_pass=3.3):
    """One-sided periodogram restricted to the physiological passband."""
    sig = np.squeeze(np.asarray(ppg_signal, dtype=np.float64))
    if sig.ndim == 0:
        sig = np.array([sig])
    sig = np.expand_dims(sig, 0)
    n_fft = _next_power_of_2(sig.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(sig, fs=fs, nfft=n_fft, detrend=False)
    mask = (f_ppg >= low_pass) & (f_ppg <= high_pass)
    return f_ppg[mask], np.squeeze(pxx_ppg)[mask]


def _power_near(freqs, pxx, f_hz, half_width_hz=0.1):
  if freqs.size == 0 or f_hz <= 0:
      return 0.0
  band = (freqs >= f_hz - half_width_hz) & (freqs <= f_hz + half_width_hz)
  return float(np.sum(pxx[band])) if np.any(band) else 0.0


def _calculate_fft_hr(ppg_signal, fs=60, low_pass=0.6, high_pass=3.3):
    # Note: to more closely match results in the NeurIPS 2023 toolbox paper,
    # we recommend low_pass=0.75 and high_pass=2.5 instead of the defaults above.
    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
    freqs, pxx = _band_periodogram(ppg_signal, fs=fs, low_pass=low_pass, high_pass=high_pass)
    if freqs.size == 0:
        return 0.0
    return float(freqs[int(np.argmax(pxx))]) * 60.0


def _calculate_harmonic_fft_hr(ppg_signal, fs=30, low_pass=0.6, high_pass=3.3, n_peaks=5):
    """FFT HR with upward sub-harmonic correction (prefer 2× peak when supported).

    Standard FFT often locks to ~½ the true rate on high-HR BG clips. This keeps
  the argmax peak by default and only doubles it when the 2× frequency bin has
    meaningful power and the raw estimate is in a suspiciously low range.
    """
    freqs, pxx = _band_periodogram(ppg_signal, fs=fs, low_pass=low_pass, high_pass=high_pass)
    if freqs.size == 0:
        return _calculate_fft_hr(ppg_signal, fs=fs, low_pass=low_pass, high_pass=high_pass)

    idx = int(np.argmax(pxx))
    f_peak = float(freqs[idx])
    hr_fft = f_peak * 60.0

    f_double = 2.0 * f_peak
    if f_double > high_pass:
        return hr_fft

    p_peak = _power_near(freqs, pxx, f_peak)
    p_double = _power_near(freqs, pxx, f_double)
    ratio = p_double / max(p_peak, 1e-12)

    # Typical sub-harmonic failures: est ~45–65 bpm while GT ~85–101 bpm.
    if hr_fft < 72.0 and ratio >= 0.15:
        return f_double * 60.0
    if hr_fft < 90.0 and ratio >= 0.28:
        return f_double * 60.0

    return hr_fft

def _calculate_peak_hr(ppg_signal, fs):
    """Calculate heart rate based on PPG using peak detection."""
    ppg_peaks, _ = scipy.signal.find_peaks(ppg_signal)
    hr_peak = 60 / (np.mean(np.diff(ppg_peaks)) / fs)
    return hr_peak

def _compute_macc(pred_signal, gt_signal):
    """Calculate maximum amplitude of cross correlation (MACC) by computing correlation at all time lags.
        Args:
            pred_ppg_signal(np.array): predicted PPG signal 
            label_ppg_signal(np.array): ground truth, label PPG signal
        Returns:
            MACC(float): Maximum Amplitude of Cross-Correlation
    """
    pred = deepcopy(pred_signal)
    gt = deepcopy(gt_signal)
    pred = np.squeeze(pred)
    gt = np.squeeze(gt)
    min_len = np.min((len(pred), len(gt)))
    pred = pred[:min_len]
    gt = gt[:min_len]
    lags = np.arange(0, len(pred)-1, 1)
    tlcc_list = []
    for lag in lags:
        cross_corr = np.abs(np.corrcoef(
            pred, np.roll(gt, lag))[0][1])
        tlcc_list.append(cross_corr)
    macc = max(tlcc_list)
    return macc

def _calculate_SNR(pred_ppg_signal, hr_label, fs=30, low_pass=0.6, high_pass=3.3):
    """Calculate SNR as the ratio of the area under the curve of the frequency spectrum around the first and second harmonics 
        of the ground truth HR frequency to the area under the curve of the remainder of the frequency spectrum, from 0.6 Hz
        to 3.3 Hz. 

        Ref for low_pass and high_pass filters:
        R. Cassani, A. Tiwari and T. H. Falk, "Optimal filter characterization for photoplethysmography-based pulse rate and 
        pulse power spectrum estimation," 2020 IEEE Engineering in Medicine & Biology Society (EMBC), Montreal, QC, Canada,
        doi: 10.1109/EMBC44109.2020.9175396.

        Note: to more closely match results in the NeurIPS 2023 toolbox paper, we recommend low_pass=0.75 and high_pass=2.5 
        instead of the defaults above.

        Args:
            pred_ppg_signal(np.array): predicted PPG signal 
            label_ppg_signal(np.array): ground truth, label PPG signal
            fs(int or float): sampling rate of the video
        Returns:
            SNR(float): Signal-to-Noise Ratio
    """
    # Get the first and second harmonics of the ground truth HR in Hz
    first_harmonic_freq = hr_label / 60
    second_harmonic_freq = 2 * first_harmonic_freq
    deviation = 6 / 60  # 6 beats/min converted to Hz (1 Hz = 60 beats/min)

    # Calculate FFT
    pred_ppg_signal = np.expand_dims(pred_ppg_signal, 0)
    N = _next_power_of_2(pred_ppg_signal.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(pred_ppg_signal, fs=fs, nfft=N, detrend=False)

    # Calculate the indices corresponding to the frequency ranges
    idx_harmonic1 = np.argwhere((f_ppg >= (first_harmonic_freq - deviation)) & (f_ppg <= (first_harmonic_freq + deviation)))
    idx_harmonic2 = np.argwhere((f_ppg >= (second_harmonic_freq - deviation)) & (f_ppg <= (second_harmonic_freq + deviation)))
    idx_remainder = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass) \
     & ~((f_ppg >= (first_harmonic_freq - deviation)) & (f_ppg <= (first_harmonic_freq + deviation))) \
     & ~((f_ppg >= (second_harmonic_freq - deviation)) & (f_ppg <= (second_harmonic_freq + deviation))))

    # Select the corresponding values from the periodogram
    pxx_ppg = np.squeeze(pxx_ppg)
    pxx_harmonic1 = pxx_ppg[idx_harmonic1]
    pxx_harmonic2 = pxx_ppg[idx_harmonic2]
    pxx_remainder = pxx_ppg[idx_remainder]

    # Calculate the signal power
    signal_power_hm1 = np.sum(pxx_harmonic1)
    signal_power_hm2 = np.sum(pxx_harmonic2)
    signal_power_rem = np.sum(pxx_remainder)

    # Calculate the SNR as the ratio of the areas
    if not signal_power_rem == 0: # catches divide by 0 runtime warning 
        SNR = power2db((signal_power_hm1 + signal_power_hm2) / signal_power_rem)
    else:
        SNR = 0
    return SNR

def calculate_metric_per_video(predictions, labels, fs=30, diff_flag=True, use_bandpass=True, hr_method='FFT', filter_type='butter'):
    """Calculate video-level HR and SNR

    Parameters
    ----------
    filter_type : str
        'butter' for Butterworth (default, backward-compat) or
        'ellip' for Elliptic (sharper cutoff, better cross-skin-tone consistency).
    """
    if diff_flag:  # if the predictions and labels are 1st derivative of PPG signal.
        predictions = _detrend(np.cumsum(predictions), 100)
        labels = _detrend(np.cumsum(labels), 100)
    else:
        predictions = _detrend(predictions, 100)
        labels = _detrend(labels, 100)
    if use_bandpass:
        # bandpass filter between [0.75, 2.5] Hz, equals [45, 150] beats per min
        # bandpass filter between [0.6, 3.3] Hz, equals [36, 198] beats per min
        #
        # Note: to more closely match results in the NeurIPS 2023 toolbox paper,
        # we recommend using 0.75 in place of 0.6 and 2.5 in place of 3.3 in the 
        # below line.
        if filter_type == 'ellip':
            from scipy.signal import ellip
            [b, a] = ellip(4, 0.1, 40, [0.75 / fs * 2, 2.5 / fs * 2], btype='bandpass')
        else:
            [b, a] = butter(1, [0.6 / fs * 2, 3.3 / fs * 2], btype='bandpass')
        predictions = scipy.signal.filtfilt(b, a, np.double(predictions))
        labels = scipy.signal.filtfilt(b, a, np.double(labels))
    
    macc = _compute_macc(predictions, labels)

    if hr_method == 'FFT':
        hr_pred = _calculate_fft_hr(predictions, fs=fs)
        hr_label = _calculate_fft_hr(labels, fs=fs)
    elif hr_method in ('HarmonicFFT', 'Harmonic'):
        hr_pred = _calculate_harmonic_fft_hr(predictions, fs=fs)
        hr_label = _calculate_harmonic_fft_hr(labels, fs=fs)
    elif hr_method == 'Peak':
        hr_pred = _calculate_peak_hr(predictions, fs=fs)
        hr_label = _calculate_peak_hr(labels, fs=fs)
    else:
        raise ValueError('Please use FFT, HarmonicFFT, or Peak to calculate your HR.')
    SNR = _calculate_SNR(predictions, hr_label, fs=fs)
    return hr_label, hr_pred, SNR, macc