"""Trainer for PhysNet (3D-CNN backbone), baseline and Multi-View variants.

Reuses EfficientPhysTrainer's loss machinery (_compute_loss, hybrid criteria) but
replaces the EfficientPhys-specific batching (frame-append + torch.diff + base_len)
with PhysNet's convention: input (N, C, T, H, W), output full waveform (N, T).

Set MODEL.EFFICIENTPHYS.USE_MULTIVIEW to train the multi-view variant (shared
PhysNet over the 3 ROIs + periodicity-consistency loss) — this is the backbone-
agnostic demonstration of the multi-view framework.
"""

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from evaluation.metrics import calculate_metrics
from neural_methods.loss.NegPearsonLoss import Neg_Pearson
from neural_methods.loss.FrequencyLoss import FrequencyDomainLoss
from neural_methods.loss.MultiViewLoss import MultiViewConsistencyLoss
from neural_methods.model.PhysNet import PhysNet
from neural_methods.model.MultiViewPhysNet import MultiViewPhysNet
from neural_methods.trainer.BaseTrainer import BaseTrainer
from neural_methods.trainer.EfficientPhysTrainer import EfficientPhysTrainer


class PhysNetTrainer(EfficientPhysTrainer):

    def __init__(self, config, data_loader):
        BaseTrainer.__init__(self)
        self.device = torch.device(config.DEVICE)
        self.max_epoch_num = config.TRAIN.EPOCHS
        self.model_dir = config.MODEL.MODEL_DIR
        self.model_file_name = config.TRAIN.MODEL_FILE_NAME
        self.batch_size = config.TRAIN.BATCH_SIZE
        self.num_of_gpu = config.NUM_OF_GPU_TRAIN
        self.chunk_len = config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH
        self.config = config
        self.min_valid_loss = None
        self.best_epoch = 0
        self.valid_metric = "mse"
        self.hr_map = {}
        self.diff_flag = config.TRAIN.DATA.PREPROCESS.LABEL_TYPE == "DiffNormalized"
        self.fs = int(config.TRAIN.DATA.FS)
        self.vital_label = "bio"
        self.scalar_vital = False

        self.loss_type = (getattr(config.TRAIN, "LOSS_TYPE", "mse") or "mse").lower()
        self.loss_alpha = float(getattr(config.TRAIN, "LOSS_ALPHA", 1.0))
        self.loss_beta = float(getattr(config.TRAIN, "LOSS_BETA", 0.5))
        self.loss_gamma = float(getattr(config.TRAIN, "LOSS_GAMMA", 0.1))
        self.loss_delta = 0.0
        self.criterion_hr = None

        ep = config.MODEL.EFFICIENTPHYS
        self.use_multiview = bool(getattr(ep, "USE_MULTIVIEW", False))
        self.mv_weight = float(getattr(ep, "MV_LOSS_WEIGHT", 0.3))

        def build_model(img):
            if self.use_multiview:
                m = MultiViewPhysNet(frames=self.chunk_len)
                print("Multi-View PhysNet (backbone-agnostic framework): ENABLED")
            else:
                m = PhysNet(frames=self.chunk_len, in_channels=9)
                print("PhysNet baseline (9-channel 3-ROI stack): ENABLED")
            return m.to(self.device)

        if config.TOOLBOX_MODE == "train_and_test":
            model = build_model(config.TRAIN.DATA.PREPROCESS.RESIZE.H)
            self.model = torch.nn.DataParallel(model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
            self.num_train_batches = len(data_loader["train"])
            self.criterion_mse = torch.nn.MSELoss()
            if self.loss_type == "hybrid":
                self.criterion_pearson = Neg_Pearson()
                self.criterion_freq = FrequencyDomainLoss(fs=self.fs)
                print(f"Using HYBRID loss: alpha={self.loss_alpha} beta={self.loss_beta} "
                      f"gamma={self.loss_gamma}")
            if self.use_multiview:
                self.criterion_mv = MultiViewConsistencyLoss(
                    fs=self.fs, w_freq=float(getattr(ep, "MV_W_FREQ", 1.0)),
                    w_phase=float(getattr(ep, "MV_W_PHASE", 0.5)),
                    w_harm=float(getattr(ep, "MV_W_HARM", 0.5)))
                print(f"Multi-view consistency weight (lambda) = {self.mv_weight}")
            self.optimizer = optim.AdamW(self.model.parameters(), lr=config.TRAIN.LR, weight_decay=0)
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS,
                steps_per_epoch=self.num_train_batches)
        elif config.TOOLBOX_MODE == "only_test":
            model = build_model(config.TEST.DATA.PREPROCESS.RESIZE.H)
            self.model = torch.nn.DataParallel(model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
        else:
            raise ValueError("PhysNetTrainer: bad toolbox mode!")

    def _run(self, data, return_views=False):
        """data: (N, D, C, H, W) -> PhysNet input (N, C, D, H, W)."""
        x = data.permute(0, 2, 1, 3, 4).contiguous()
        return self.model(x, return_views=True) if (return_views and self.use_multiview) \
            else self.model(x)

    def train(self, data_loader):
        if data_loader["train"] is None:
            raise ValueError("No data for train")
        mean_tr, mean_va, lrs = [], [], []
        for epoch in range(self.max_epoch_num):
            print(f"\n====Training Epoch: {epoch}====")
            self.model.train()
            tl, running, run_sup, run_mv = [], 0.0, 0.0, 0.0
            tbar = tqdm(data_loader["train"], ncols=80)
            for idx, batch in enumerate(tbar):
                data, labels = batch[0].to(self.device), batch[1].to(self.device)
                N, D = data.shape[0], data.shape[1]
                self.optimizer.zero_grad()
                if self.use_multiview:
                    fused, views = self._run(data, return_views=True)
                else:
                    fused, views = self._run(data), None
                pred = fused.reshape(-1, 1)
                lab = labels.reshape(-1, 1)
                sup = self._compute_loss(pred, lab, N, D)
                if self.use_multiview:
                    mv, _ = self.criterion_mv(views)      # views: list of (N,D)
                    loss = sup + self.mv_weight * mv
                    run_mv += mv.item()
                else:
                    loss = sup
                loss.backward()
                lrs.append(self.scheduler.get_last_lr())
                self.optimizer.step()
                self.scheduler.step()
                running += loss.item(); run_sup += sup.item()
                if idx % 100 == 99:
                    msg = f"[{epoch}, {idx+1:5d}] loss={running/100:.4f} sup={run_sup/100:.4f}"
                    if self.use_multiview:
                        msg += f" mv={run_mv/100:.4f}"
                    print(msg); running = run_sup = run_mv = 0.0
                tl.append(loss.item()); tbar.set_postfix(loss=loss.item())
            mean_tr.append(np.mean(tl))
            self.save_model(epoch)
            if not self.config.TEST.USE_LAST_EPOCH:
                vl = self._valid_mse(data_loader)
                mean_va.append(vl); print('validation loss: ', vl)
                min_ep = int(getattr(self.config.TRAIN, "MIN_BEST_EPOCH", 0))
                if epoch < min_ep:
                    print(f"Skip best (epoch {epoch} < {min_ep})")
                elif self.min_valid_loss is None or vl < self.min_valid_loss:
                    self.min_valid_loss = vl; self.best_epoch = epoch
                    print(f"Update best model! Best epoch: {self.best_epoch}")
        if not self.config.TEST.USE_LAST_EPOCH:
            print(f"best trained epoch: {self.best_epoch}, min_val_loss: {self.min_valid_loss}")
        if self.config.TRAIN.PLOT_LOSSES_AND_LR:
            self.plot_losses_and_lrs(mean_tr, mean_va, lrs, self.config)

    def _valid_mse(self, data_loader):
        print("\n===Validating (pseudo-PPG MSE)===")
        vloss = []
        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(data_loader["valid"], ncols=80):
                data, labels = batch[0].to(self.device), batch[1].to(self.device)
                N, D = data.shape[0], data.shape[1]
                fused = self._run(data)
                loss = self._compute_loss(fused.reshape(-1, 1), labels.reshape(-1, 1), N, D)
                vloss.append(loss.item())
        return float(np.mean(vloss))

    def test(self, data_loader):
        import os
        if data_loader["test"] is None:
            raise ValueError("No data for test")
        print("\n===Testing===")
        self.chunk_len = self.config.TEST.DATA.PREPROCESS.CHUNK_LENGTH
        predictions, labels_d = {}, {}
        if self.config.TOOLBOX_MODE == "only_test":
            if not os.path.exists(self.config.INFERENCE.MODEL_PATH):
                raise ValueError("INFERENCE.MODEL_PATH error!")
            self.model.load_state_dict(torch.load(self.config.INFERENCE.MODEL_PATH))
            print("Testing uses pretrained model!")
        else:
            ep = self.max_epoch_num - 1 if self.config.TEST.USE_LAST_EPOCH else self.best_epoch
            path = os.path.join(self.model_dir, self.model_file_name + '_Epoch' + str(ep) + '.pth')
            print("Testing uses:", path)
            self.model.load_state_dict(torch.load(path))
        self.model = self.model.to(self.config.DEVICE)
        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(data_loader["test"], ncols=80):
                data, labels = batch[0].to(self.config.DEVICE), batch[1].to(self.config.DEVICE)
                N, D = data.shape[0], data.shape[1]
                fused = self._run(data).cpu()
                labels = labels.cpu()
                for i in range(N):
                    subj = batch[2][i]; sort_i = int(batch[3][i])
                    predictions.setdefault(subj, {}); labels_d.setdefault(subj, {})
                    predictions[subj][sort_i] = fused[i].reshape(-1, 1)
                    labels_d[subj][sort_i] = labels[i].reshape(-1, 1)
        print('')
        calculate_metrics(predictions, labels_d, self.config)
