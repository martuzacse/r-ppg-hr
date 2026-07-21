#!/usr/bin/env python3
"""Train Stage-2 PPG refiner on mixed African + UBFC paired signals."""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neural_methods.model.PPGRefiner import PPGDiscriminator1D, PPGRefiner1D
from scripts.ppg_refiner_utils import (
    AFRICAN_PICKLE,
    UBFC_CROSS_PICKLE,
    build_window_dataset,
    load_all_subjects,
    split_subjects_balanced,
)


class WindowDataset(Dataset):
    def __init__(self, windows):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        pred = torch.tensor(w["pred"], dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(w["label"], dtype=torch.float32).unsqueeze(0)
        return pred, label


def neg_pearson_batch(recon, label):
    """recon, label: [B, 1, L] -> mean negative Pearson."""
    r = recon.squeeze(1)
    l = label.squeeze(1)
    r = r - r.mean(dim=1, keepdim=True)
    l = l - l.mean(dim=1, keepdim=True)
    cos = torch.nn.functional.cosine_similarity(r, l, dim=1, eps=1e-6)
    return (1.0 - cos).mean()


def train_epoch(gen, disc, loader, opt_g, opt_d, l1_loss, bce, adversarial, device):
    gen.train()
    if disc is not None:
        disc.train()
    total_g, total_d = 0.0, 0.0
    n = 0
    for pred, label in loader:
        pred, label = pred.to(device), label.to(device)
        recon = gen(pred)
        loss_p = neg_pearson_batch(recon, label)
        loss_l1 = l1_loss(recon, label)
        loss_g = loss_p + loss_l1

        if adversarial and disc is not None:
            fake_pair = disc(pred, recon)
            valid = torch.ones_like(fake_pair, device=device)
            loss_adv = bce(fake_pair, valid)
            loss_g = loss_g + 0.01 * loss_adv

        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        total_g += loss_g.item()

        if adversarial and disc is not None:
            real_pair = disc(pred, label)
            fake_pair = disc(pred, recon.detach())
            real_labels = torch.ones_like(real_pair, device=device)
            fake_labels = torch.zeros_like(fake_pair, device=device)
            loss_d = 0.5 * (bce(real_pair, real_labels) + bce(fake_pair, fake_labels))
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
            total_d += loss_d.item()

        n += 1
    return total_g / max(n, 1), total_d / max(n, 1) if adversarial else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--african_pickle", default=AFRICAN_PICKLE)
    parser.add_argument("--ubfc_pickle", default=UBFC_CROSS_PICKLE)
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "runs/exp_ppg_refiner"))
    parser.add_argument("--pilot_per_domain", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window_len", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--adversarial", action="store_true", default=True)
    parser.add_argument("--no_adversarial", action="store_true", help="Disable GAN term")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    adversarial = args.adversarial and not args.no_adversarial

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    subjects = load_all_subjects(args.african_pickle, args.ubfc_pickle)
    train_ids, pilot_ids = split_subjects_balanced(
        subjects, pilot_per_domain=args.pilot_per_domain, seed=args.seed
    )
    train_windows = build_window_dataset(subjects, train_ids, args.window_len)
    print(f"Subjects: train={len(train_ids)} pilot={len(pilot_ids)}")
    print(f"Windows: train={len(train_windows)}")
    afr_train = sum(1 for s in train_ids if subjects[s]["domain"] == "african")
    ubfc_train = len(train_ids) - afr_train
    print(f"  train African={afr_train} UBFC={ubfc_train}")
    print(f"  pilot: {pilot_ids}")

    loader = DataLoader(
        WindowDataset(train_windows),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_windows) >= args.batch_size,
    )

    device = torch.device(args.device)
    gen = PPGRefiner1D(base_channels=args.base_channels).to(device)
    disc = PPGDiscriminator1D(base_channels=args.base_channels).to(device) if adversarial else None
    l1_loss = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr) if disc else None

    g_losses, d_losses = [], []
    for epoch in range(1, args.epochs + 1):
        lg, ld = train_epoch(
            gen, disc, loader, opt_g, opt_d, l1_loss, bce, adversarial, device
        )
        g_losses.append(lg)
        d_losses.append(ld)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{args.epochs}  G_loss={lg:.4f}  D_loss={ld:.4f}")

    ckpt_path = os.path.join(args.out_dir, "ppg_refiner.pth")
    torch.save(
        {
            "generator": gen.state_dict(),
            "discriminator": disc.state_dict() if disc else None,
            "args": vars(args),
            "train_subjects": train_ids,
            "pilot_subjects": pilot_ids,
            "adversarial": adversarial,
            "window_len": args.window_len,
            "base_channels": args.base_channels,
        },
        ckpt_path,
    )
    print(f"Saved {ckpt_path}")

    split_path = os.path.join(args.out_dir, "split.json")
    with open(split_path, "w") as f:
        json.dump({"train": train_ids, "pilot": pilot_ids}, f, indent=2)
    print(f"Saved {split_path}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g_losses, label="G loss")
    if adversarial:
        ax.plot(d_losses, label="D loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.set_title("PPG Refiner training")
    fig.tight_layout()
    loss_plot = os.path.join(args.out_dir, "training_loss.png")
    fig.savefig(loss_plot, dpi=150)
    plt.close(fig)
    print(f"Saved {loss_plot}")


if __name__ == "__main__":
    main()
