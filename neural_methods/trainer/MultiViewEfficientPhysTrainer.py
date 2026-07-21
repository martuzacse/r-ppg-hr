"""Trainer for Multi-View EfficientPhys (AAAI method A+B).

Subclasses EfficientPhysTrainer and overrides only __init__ (build the multi-view
model, partial warm-start, add the consistency criterion) and train (combined
supervised + multi-view-consistency loss). test / valid / save_model are inherited
unchanged because MultiViewEfficientPhys returns the fused waveform by default.
"""

import os

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from neural_methods.loss.NegPearsonLoss import Neg_Pearson
from neural_methods.loss.FrequencyLoss import FrequencyDomainLoss
from neural_methods.loss.MultiViewLoss import MultiViewConsistencyLoss
from neural_methods.model.MultiViewEfficientPhys import MultiViewEfficientPhys
from neural_methods.trainer.EfficientPhysTrainer import EfficientPhysTrainer
from neural_methods.trainer.pretrain_utils import load_pretrained_weights


def warm_start_multiview(mv_model, baseline_ckpt, device, n_roi=3, roi_ch=3):
    """Warm-start the shared encoder from a single-branch baseline checkpoint.

    Downstream layers (identical shape) are copied directly. The baseline's first
    conv (motion_conv1, [out,9,k,k]) and input BN (batch_norm, [9]) are 9-channel
    because the baseline stacks the 3 ROIs (ROI-major: forehead-RGB, lcheek-RGB,
    rcheek-RGB). The shared single-ROI encoder is 3-channel, so we initialize its
    first conv / BN by AVERAGING the baseline's 3 ROI channel-groups — a much
    better start than random for the shared encoder (which applies the same conv
    to every ROI).
    """
    state = torch.load(baseline_ckpt, map_location=device, weights_only=False)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    enc = mv_model.encoder
    enc_sd = enc.state_dict()
    loaded, avg_init, skipped = [], [], []
    for k, v in state.items():
        if k not in enc_sd:
            skipped.append(k)
            continue
        tgt = enc_sd[k]
        if tgt.shape == v.shape:                      # identical-shape downstream layer
            enc_sd[k] = v
            loaded.append(k)
        elif k == "motion_conv1.weight" and v.shape[1] == n_roi * roi_ch:
            # [out, 9, kh, kw] -> [out, n_roi, roi_ch, kh, kw] -> mean over ROIs
            vr = v.view(v.shape[0], n_roi, roi_ch, *v.shape[2:]).mean(dim=1)
            if vr.shape == tgt.shape:
                enc_sd[k] = vr
                avg_init.append(k)
            else:
                skipped.append(k)
        elif k.startswith("batch_norm.") and v.dim() == 1 and v.shape[0] == n_roi * roi_ch:
            # [9] -> [n_roi, roi_ch] -> mean over ROIs -> [roi_ch]
            vr = v.view(n_roi, roi_ch).mean(dim=0)
            if vr.shape == tgt.shape:
                enc_sd[k] = vr
                avg_init.append(k)
            else:
                skipped.append(k)
        else:
            skipped.append(k)
    enc.load_state_dict(enc_sd)
    print(f"[warm-start] Multi-View encoder: loaded {len(loaded)} direct, "
          f"avg-init {len(avg_init)} (ROI-averaged): {avg_init}, reinit {len(skipped)}: {skipped}")
    return mv_model


class MultiViewEfficientPhysTrainer(EfficientPhysTrainer):

    def __init__(self, config, data_loader):
        # ---- minimal reimplementation of the parent __init__ for the MV model ----
        from neural_methods.trainer.BaseTrainer import BaseTrainer
        BaseTrainer.__init__(self)
        self.device = torch.device(config.DEVICE)
        self.frame_depth = config.MODEL.EFFICIENTPHYS.FRAME_DEPTH
        self.max_epoch_num = config.TRAIN.EPOCHS
        self.model_dir = config.MODEL.MODEL_DIR
        self.model_file_name = config.TRAIN.MODEL_FILE_NAME
        self.batch_size = config.TRAIN.BATCH_SIZE
        self.num_of_gpu = config.NUM_OF_GPU_TRAIN
        self.base_len = self.num_of_gpu * self.frame_depth
        self.chunk_len = config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH
        self.config = config
        self.min_valid_loss = None
        self.best_epoch = 0
        self.valid_metric = (getattr(config.TRAIN, "VALID_METRIC", "mse") or "mse").lower()
        self.hr_map = {}
        self.diff_flag = config.TRAIN.DATA.PREPROCESS.LABEL_TYPE == "DiffNormalized"
        self.fs = int(config.TRAIN.DATA.FS)
        self.vital_label = getattr(config.TRAIN.DATA.PREPROCESS, "VITAL_LABEL", "bio") or "bio"
        self.scalar_vital = self.vital_label in ("bp_systolic", "bp_diastolic")

        # loss configuration (supervised hybrid, same knobs as the baseline)
        self.loss_type = (getattr(config.TRAIN, "LOSS_TYPE", "mse") or "mse").lower()
        self.loss_alpha = float(getattr(config.TRAIN, "LOSS_ALPHA", 1.0))
        self.loss_beta = float(getattr(config.TRAIN, "LOSS_BETA", 0.5))
        self.loss_gamma = float(getattr(config.TRAIN, "LOSS_GAMMA", 0.1))
        self.loss_delta = float(getattr(config.TRAIN, "HR_LOSS_WEIGHT", 0.0))

        ep = config.MODEL.EFFICIENTPHYS
        self.mv_weight = float(getattr(ep, "MV_LOSS_WEIGHT", 0.3))

        is_tscan = config.MODEL.NAME in ("TSCAN", "DeepPhys")
        _use_tsm = config.MODEL.NAME == "TSCAN"
        if config.TOOLBOX_MODE == "train_and_test":
            if is_tscan:
                from neural_methods.model.MultiViewTSCAN import MultiViewTSCAN
                model = MultiViewTSCAN(
                    frame_depth=self.frame_depth, use_tsm=_use_tsm,
                    img_size=config.TRAIN.DATA.PREPROCESS.RESIZE.H).to(self.device)
                print(f"Multi-View {config.MODEL.NAME}: ENABLED")
            else:
                model = MultiViewEfficientPhys(
                    frame_depth=self.frame_depth,
                    img_size=config.TRAIN.DATA.PREPROCESS.RESIZE.H).to(self.device)
                print("Multi-View EfficientPhys (method A+B): ENABLED")
            pretrain_path = getattr(config.TRAIN, "PRETRAIN_MODEL_PATH", "") or ""
            if pretrain_path and not is_tscan:   # warm-start is EfficientPhys-specific
                warm_start_multiview(model, pretrain_path, self.device)
                print(f"Warm-started shared encoder from: {pretrain_path}")
            self.model = torch.nn.DataParallel(model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))

            self.num_train_batches = len(data_loader["train"])
            self.criterion_mse = torch.nn.MSELoss()
            if self.loss_type == "hybrid":
                self.criterion_pearson = Neg_Pearson()
                self.criterion_freq = FrequencyDomainLoss(fs=self.fs)
                self.criterion_hr = None
                print(f"Using HYBRID loss: alpha={self.loss_alpha} beta={self.loss_beta} "
                      f"gamma={self.loss_gamma}")
            self.criterion_mv = MultiViewConsistencyLoss(
                fs=self.fs,
                w_freq=float(getattr(ep, "MV_W_FREQ", 1.0)),
                w_phase=float(getattr(ep, "MV_W_PHASE", 0.5)),
                w_harm=float(getattr(ep, "MV_W_HARM", 0.5)),
            )
            print(f"Multi-view consistency weight (lambda) = {self.mv_weight}")
            self.optimizer = optim.AdamW(self.model.parameters(), lr=config.TRAIN.LR, weight_decay=0)
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS,
                steps_per_epoch=self.num_train_batches)
        elif config.TOOLBOX_MODE == "only_test":
            if is_tscan:
                from neural_methods.model.MultiViewTSCAN import MultiViewTSCAN
                model = MultiViewTSCAN(frame_depth=self.frame_depth, use_tsm=_use_tsm,
                                       img_size=config.TEST.DATA.PREPROCESS.RESIZE.H).to(self.device)
            else:
                model = MultiViewEfficientPhys(frame_depth=self.frame_depth,
                                               img_size=config.TEST.DATA.PREPROCESS.RESIZE.H).to(self.device)
            self.model = torch.nn.DataParallel(model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
        else:
            raise ValueError("MultiViewEfficientPhysTrainer: bad toolbox mode!")

    def _mv_loss(self, views, trim_n):
        """views: list of 3 tensors (L,) -> reshape to (trim_n, chunk) -> consistency."""
        reshaped = [v[: trim_n * self.chunk_len].view(trim_n, self.chunk_len) for v in views]
        total, comps = self.criterion_mv(reshaped)
        return total, comps

    def train(self, data_loader):
        if data_loader["train"] is None:
            raise ValueError("No data for train")
        mean_training_losses, mean_valid_losses, lrs = [], [], []
        for epoch in range(self.max_epoch_num):
            print(f"\n====Training Epoch: {epoch}====")
            self.model.train()
            train_loss, running = [], 0.0
            run_sup = run_mv = 0.0
            tbar = tqdm(data_loader["train"], ncols=80)
            for idx, batch in enumerate(tbar):
                tbar.set_description("Train epoch %s" % epoch)
                data, labels = batch[0].to(self.device), batch[1].to(self.device)
                N, D, C, H, W = data.shape
                data = data.view(N * D, C, H, W)
                labels = labels.view(-1, 1)
                data = data[:(N * D) // self.base_len * self.base_len]
                last_frame = torch.unsqueeze(data[-1], 0).repeat(self.num_of_gpu, 1, 1, 1)
                data = torch.cat((data, last_frame), 0)
                labels = labels[:(N * D) // self.base_len * self.base_len]

                self.optimizer.zero_grad()
                fused, views = self.model(data, return_views=True)
                fused = fused.view(-1, 1)
                trim_n = fused.shape[0] // self.chunk_len
                sup = self._compute_loss(
                    fused[: trim_n * self.chunk_len],
                    labels[: trim_n * self.chunk_len],
                    trim_n, self.chunk_len)
                mv, comps = self._mv_loss(views, trim_n)
                loss = sup + self.mv_weight * mv
                loss.backward()
                lrs.append(self.scheduler.get_last_lr())
                self.optimizer.step()
                self.scheduler.step()

                running += loss.item(); run_sup += sup.item(); run_mv += mv.item()
                if idx % 100 == 99:
                    print(f"[{epoch}, {idx+1:5d}] loss={running/100:.3f} "
                          f"sup={run_sup/100:.3f} mv={run_mv/100:.3f}")
                    running = run_sup = run_mv = 0.0
                train_loss.append(loss.item())
                tbar.set_postfix(loss=loss.item())

            mean_training_losses.append(np.mean(train_loss))
            self.save_model(epoch)
            if not self.config.TEST.USE_LAST_EPOCH:
                valid_loss = self.valid(data_loader)
                mean_valid_losses.append(valid_loss)
                print('validation loss: ', valid_loss)
                min_ep = int(getattr(self.config.TRAIN, "MIN_BEST_EPOCH", 0))
                if epoch < min_ep:
                    print(f"Skip best-model update (epoch {epoch} < MIN_BEST_EPOCH {min_ep})")
                elif self.min_valid_loss is None or valid_loss < self.min_valid_loss:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print(f"Update best model! Best epoch: {self.best_epoch}")
        if not self.config.TEST.USE_LAST_EPOCH:
            print(f"best trained epoch: {self.best_epoch}, min_val_loss: {self.min_valid_loss}")
        if self.config.TRAIN.PLOT_LOSSES_AND_LR:
            self.plot_losses_and_lrs(mean_training_losses, mean_valid_losses, lrs, self.config)
