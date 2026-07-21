"""Trainer for EfficientPhys."""

import logging
import os
from collections import OrderedDict

import numpy as np
import torch
import torch.optim as optim
from evaluation.bg_excel_hr import excel_hr_mae_from_predictions, load_hr_manifest
from evaluation.metrics import calculate_metrics
from neural_methods.loss.NegPearsonLoss import Neg_Pearson
from neural_methods.loss.FrequencyLoss import FrequencyDomainLoss
from neural_methods.loss.SpectralHRLoss import SpectralHRLoss
from neural_methods.model.EfficientPhys import EfficientPhys
from neural_methods.model.TS_CAN import TSCAN
from neural_methods.trainer.BaseTrainer import BaseTrainer


def _make_backbone(model_name, in_channels, frame_depth, img_size, use_man):
    """Backbone factory (same I/O convention): EfficientPhys (default), TS-CAN,
    or DeepPhys (TS-CAN without temporal shift)."""
    if model_name in ("TSCAN", "DeepPhys"):
        return TSCAN(in_channels=in_channels, frame_depth=frame_depth,
                     img_size=img_size, use_tsm=(model_name == "TSCAN"))
    return EfficientPhys(in_channels=in_channels, frame_depth=frame_depth,
                         img_size=img_size, use_man=use_man)
from neural_methods.trainer.pretrain_utils import load_pretrained_weights
from tqdm import tqdm


class EfficientPhysTrainer(BaseTrainer):

    def __init__(self, config, data_loader):
        """Inits parameters from args and the writer for TensorboardX."""
        super().__init__()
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
        self.valid_metric = (
            getattr(config.TRAIN, "VALID_METRIC", "mse") or "mse"
        ).lower()
        self.hr_map = {}
        hr_manifest = getattr(config.VALID.DATA, "MANIFEST_PATH", "") or ""
        if self.valid_metric == "excel_hr_mae" and hr_manifest:
            self.hr_map = load_hr_manifest(hr_manifest)
            print(
                f"Validation metric: Excel HR MAE ({len(self.hr_map)} clips in manifest)"
            )
        self.diff_flag = (
            config.TRAIN.DATA.PREPROCESS.LABEL_TYPE == "DiffNormalized"
        )
        self.fs = int(config.TRAIN.DATA.FS)
        self.vital_label = (
            getattr(config.TRAIN.DATA.PREPROCESS, "VITAL_LABEL", "bio") or "bio"
        )
        self.scalar_vital = self.vital_label in ("bp_systolic", "bp_diastolic")

        # Loss configuration
        self.loss_type = (
            getattr(config.TRAIN, "LOSS_TYPE", "mse") or "mse"
        ).lower()
        self.loss_alpha = float(getattr(config.TRAIN, "LOSS_ALPHA", 1.0))
        self.loss_beta = float(getattr(config.TRAIN, "LOSS_BETA", 0.5))
        self.loss_gamma = float(getattr(config.TRAIN, "LOSS_GAMMA", 0.1))
        self.loss_delta = float(getattr(config.TRAIN, "HR_LOSS_WEIGHT", 0.0))

        in_channels = config.MODEL.EFFICIENTPHYS.IN_CHANNELS
        self.use_man = bool(getattr(config.MODEL.EFFICIENTPHYS, "USE_MAN", False))
        if config.TOOLBOX_MODE == "train_and_test":
            self.model = _make_backbone(
                config.MODEL.NAME, in_channels, self.frame_depth,
                config.TRAIN.DATA.PREPROCESS.RESIZE.H, self.use_man).to(self.device)
            if config.MODEL.NAME in ("TSCAN", "DeepPhys"):
                print(f"{config.MODEL.NAME} backbone: ENABLED")
            if self.use_man:
                print("Melanin-Adaptive Normalization (MAN): ENABLED")
            self.model = torch.nn.DataParallel(self.model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))

            self.num_train_batches = len(data_loader["train"])
            self.criterion_mse = torch.nn.MSELoss()
            if self.loss_type == "hybrid":
                self.criterion_pearson = Neg_Pearson()
                self.criterion_freq = FrequencyDomainLoss(fs=self.fs)
                self.criterion_hr = (
                    SpectralHRLoss(fs=self.fs) if self.loss_delta > 0 else None
                )
                print(
                    f"Using HYBRID loss: "
                    f"alpha(MSE)={self.loss_alpha} "
                    f"beta(Pearson)={self.loss_beta} "
                    f"gamma(Freq)={self.loss_gamma} "
                    f"delta(HR-peak)={self.loss_delta}"
                )
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=config.TRAIN.LR, weight_decay=0)
            # See more details on the OneCycleLR scheduler here: https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS, steps_per_epoch=self.num_train_batches)
            pretrain_path = getattr(config.TRAIN, "PRETRAIN_MODEL_PATH", "") or ""
            if pretrain_path:
                # MAN adds new params absent from a non-MAN checkpoint; load
                # non-strictly so the MAN heads keep their identity init.
                load_pretrained_weights(
                    self.model, pretrain_path, self.device, strict=not self.use_man)
                print(f"Loaded pretrained checkpoint: {pretrain_path}")
        elif config.TOOLBOX_MODE == "only_test":
            self.model = _make_backbone(
                config.MODEL.NAME, in_channels, self.frame_depth,
                config.TEST.DATA.PREPROCESS.RESIZE.H, self.use_man).to(self.device)
            self.model = torch.nn.DataParallel(self.model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
        else:
            raise ValueError("EfficientPhys trainer initialized in incorrect toolbox mode!")

    def _compute_loss(self, pred_ppg, labels, batch_n, batch_d):
        if self.scalar_vital:
            pred_scalar = pred_ppg.view(batch_n, batch_d, -1).mean(dim=(1, 2))
            label_scalar = labels.view(batch_n, batch_d, -1).mean(dim=(1, 2))
            return self.criterion_mse(pred_scalar, label_scalar)

        if self.loss_type == "hybrid":
            loss_mse = self.criterion_mse(pred_ppg, labels)
            loss_pearson = self.criterion_pearson(pred_ppg, labels)
            loss_freq = self.criterion_freq(pred_ppg, labels)
            total = (
                self.loss_alpha * loss_mse
                + self.loss_beta * loss_pearson
                + self.loss_gamma * loss_freq
            )
            if self.criterion_hr is not None:
                total = total + self.loss_delta * self.criterion_hr(
                    pred_ppg, labels, batch_n, batch_d
                )
            return total
        # Default: MSE only
        return self.criterion_mse(pred_ppg, labels)

    def train(self, data_loader):
        """Training routine for model"""
        if data_loader["train"] is None:
            raise ValueError("No data for train")

        mean_training_losses = []
        mean_valid_losses = []
        lrs = []
        for epoch in range(self.max_epoch_num):
            print('')
            print(f"====Training Epoch: {epoch}====")
            running_loss = 0.0
            train_loss = []
            self.model.train()
            # Model Training
            tbar = tqdm(data_loader["train"], ncols=80)
            for idx, batch in enumerate(tbar):
                tbar.set_description("Train epoch %s" % epoch)
                data, labels = batch[0].to(
                    self.device), batch[1].to(self.device)
                N, D, C, H, W = data.shape
                data = data.view(N * D, C, H, W)
                labels = labels.view(-1, 1)
                data = data[:(N * D) // self.base_len * self.base_len]
                # Add one more frame for EfficientPhys since it does torch.diff for the input
                last_frame = torch.unsqueeze(data[-1, :, :, :], 0).repeat(self.num_of_gpu, 1, 1, 1)
                data = torch.cat((data, last_frame), 0)
                labels = labels[:(N * D) // self.base_len * self.base_len]
                self.optimizer.zero_grad()
                pred_ppg = self.model(data)
                trim_n = pred_ppg.shape[0] // self.chunk_len
                loss = self._compute_loss(
                    pred_ppg[: trim_n * self.chunk_len],
                    labels[: trim_n * self.chunk_len],
                    trim_n,
                    self.chunk_len,
                )
                loss.backward()

                # Append the current learning rate to the list
                lrs.append(self.scheduler.get_last_lr())

                self.optimizer.step()
                self.scheduler.step()
                running_loss += loss.item()
                if idx % 100 == 99:  # print every 100 mini-batches
                    print(
                        f'[{epoch}, {idx + 1:5d}] loss: {running_loss / 100:.3f}')
                    running_loss = 0.0
                train_loss.append(loss.item())
                tbar.set_postfix(loss=loss.item())

            # Append the mean training loss for the epoch
            mean_training_losses.append(np.mean(train_loss))

            self.save_model(epoch)
            if not self.config.TEST.USE_LAST_EPOCH: 
                valid_loss = self.valid(data_loader)
                mean_valid_losses.append(valid_loss)
                print('validation loss: ', valid_loss)
                min_ep = int(getattr(self.config.TRAIN, "MIN_BEST_EPOCH", 0))
                if epoch < min_ep:
                    print(
                        f"Skip best-model update (epoch {epoch} < MIN_BEST_EPOCH {min_ep})"
                    )
                elif self.min_valid_loss is None:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))
                elif valid_loss < self.min_valid_loss:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))
        if not self.config.TEST.USE_LAST_EPOCH:
            metric_name = (
                "min_val_Excel_HR_MAE (bpm)"
                if self.valid_metric == "excel_hr_mae"
                else "min_val_loss"
            )
            print(
                "best trained epoch: {}, {}: {}".format(
                    self.best_epoch, metric_name, self.min_valid_loss
                )
            )
        if self.config.TRAIN.PLOT_LOSSES_AND_LR:
            self.plot_losses_and_lrs(mean_training_losses, mean_valid_losses, lrs, self.config)

    def valid(self, data_loader):
        """Model evaluation on the validation dataset (MSE or Excel HR MAE)."""
        if data_loader["valid"] is None:
            raise ValueError("No data for valid")

        if self.valid_metric == "excel_hr_mae":
            return self._valid_excel_hr_mae(data_loader)
        return self._valid_mse(data_loader)

    def _valid_mse(self, data_loader):
        print("")
        print("===Validating (pseudo-PPG MSE)===")
        valid_loss = []
        self.model.eval()
        with torch.no_grad():
            vbar = tqdm(data_loader["valid"], ncols=80)
            for valid_batch in vbar:
                vbar.set_description("Validation")
                data_valid, labels_valid = valid_batch[0].to(
                    self.device
                ), valid_batch[1].to(self.device)
                N, D, C, H, W = data_valid.shape
                data_valid = data_valid.view(N * D, C, H, W)
                labels_valid = labels_valid.view(-1, 1)
                data_valid = data_valid[:(N * D) // self.base_len * self.base_len]
                last_frame = torch.unsqueeze(data_valid[-1, :, :, :], 0).repeat(
                    self.num_of_gpu, 1, 1, 1
                )
                data_valid = torch.cat((data_valid, last_frame), 0)
                labels_valid = labels_valid[:(N * D) // self.base_len * self.base_len]
                pred_ppg_valid = self.model(data_valid)
                trim_n = pred_ppg_valid.shape[0] // self.chunk_len
                loss = self._compute_loss(
                    pred_ppg_valid[: trim_n * self.chunk_len],
                    labels_valid[: trim_n * self.chunk_len],
                    trim_n,
                    self.chunk_len,
                )
                valid_loss.append(loss.item())
                vbar.set_postfix(loss=loss.item())
        return float(np.mean(valid_loss))

    def _valid_excel_hr_mae(self, data_loader):
        if not self.hr_map:
            raise ValueError(
                "VALID_METRIC=excel_hr_mae requires VALID.DATA.MANIFEST_PATH with hr_bpm"
            )

        print("")
        print("===Validating (Excel HR MAE)===")
        predictions = {}
        self.model.eval()
        with torch.no_grad():
            vbar = tqdm(data_loader["valid"], ncols=80)
            for valid_batch in vbar:
                vbar.set_description("Val HR")
                data_valid = valid_batch[0].to(self.device)
                N, D, C, H, W = data_valid.shape
                batch_size = N
                data_valid = data_valid.view(N * D, C, H, W)
                data_valid = data_valid[:(N * D) // self.base_len * self.base_len]
                last_frame = torch.unsqueeze(data_valid[-1, :, :, :], 0).repeat(
                    self.num_of_gpu, 1, 1, 1
                )
                data_valid = torch.cat((data_valid, last_frame), 0)
                pred_ppg_valid = self.model(data_valid).cpu()

                for idx in range(batch_size):
                    clip_id = valid_batch[2][idx]
                    sort_index = int(valid_batch[3][idx])
                    if clip_id not in predictions:
                        predictions[clip_id] = {}
                    chunk_pred = pred_ppg_valid[
                        idx * self.chunk_len : (idx + 1) * self.chunk_len
                    ]
                    predictions[clip_id][sort_index] = chunk_pred

        mae = excel_hr_mae_from_predictions(
            predictions,
            self.hr_map,
            fs=self.fs,
            diff_flag=self.diff_flag,
        )
        print(f"validation Excel HR MAE: {mae:.4f} bpm")
        return mae

    def test(self, data_loader):
        """ Model evaluation on the testing dataset."""
        if data_loader["test"] is None:
            raise ValueError("No data for test")

        print('')
        print("===Testing===")

        # Change chunk length to be test chunk length
        self.chunk_len = self.config.TEST.DATA.PREPROCESS.CHUNK_LENGTH

        predictions = dict()
        labels = dict()

        if self.config.TOOLBOX_MODE == "only_test":
            if not os.path.exists(self.config.INFERENCE.MODEL_PATH):
                raise ValueError("Inference model path error! Please check INFERENCE.MODEL_PATH in your yaml.")
            self.model.load_state_dict(torch.load(self.config.INFERENCE.MODEL_PATH))
            print("Testing uses pretrained model!")
        else:
            if self.config.TEST.USE_LAST_EPOCH:
                last_epoch_model_path = os.path.join(
                self.model_dir, self.model_file_name + '_Epoch' + str(self.max_epoch_num - 1) + '.pth')
                print("Testing uses last epoch as non-pretrained model!")
                print(last_epoch_model_path)
                self.model.load_state_dict(torch.load(last_epoch_model_path))
            else:
                best_model_path = os.path.join(
                    self.model_dir, self.model_file_name + '_Epoch' + str(self.best_epoch) + '.pth')
                print("Testing uses best epoch selected using model selection as non-pretrained model!")
                print(best_model_path)
                self.model.load_state_dict(torch.load(best_model_path))

        self.model = self.model.to(self.config.DEVICE)
        self.model.eval()
        print("Running model evaluation on the testing dataset!")
        with torch.no_grad():
            for _, test_batch in enumerate(tqdm(data_loader["test"], ncols=80)):
                batch_size = test_batch[0].shape[0]
                data_test, labels_test = test_batch[0].to(
                    self.config.DEVICE), test_batch[1].to(self.config.DEVICE)
                N, D, C, H, W = data_test.shape
                data_test = data_test.view(N * D, C, H, W)
                labels_test = labels_test.view(-1, 1)
                data_test = data_test[:(N * D) // self.base_len * self.base_len]
                # Add one more frame for EfficientPhys since it does torch.diff for the input
                last_frame = torch.unsqueeze(data_test[-1, :, :, :], 0).repeat(self.num_of_gpu, 1, 1, 1)
                data_test = torch.cat((data_test, last_frame), 0)
                labels_test = labels_test[:(N * D) // self.base_len * self.base_len]
                pred_ppg_test = self.model(data_test)

                if self.config.TEST.OUTPUT_SAVE_DIR:
                    labels_test = labels_test.cpu()
                    pred_ppg_test = pred_ppg_test.cpu()

                for idx in range(batch_size):
                    subj_index = test_batch[2][idx]
                    sort_index = int(test_batch[3][idx])
                    if subj_index not in predictions.keys():
                        predictions[subj_index] = dict()
                        labels[subj_index] = dict()
                    predictions[subj_index][sort_index] = pred_ppg_test[idx * self.chunk_len:(idx + 1) * self.chunk_len]
                    labels[subj_index][sort_index] = labels_test[idx * self.chunk_len:(idx + 1) * self.chunk_len]

        print('')
        calculate_metrics(predictions, labels, self.config)
        if self.config.TEST.OUTPUT_SAVE_DIR: # saving test outputs
            self.save_test_outputs(predictions, labels, self.config)

    def save_model(self, index):
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        model_path = os.path.join(
            self.model_dir, self.model_file_name + '_Epoch' + str(index) + '.pth')
        torch.save(self.model.state_dict(), model_path)
        print('Saved Model Path: ', model_path)
