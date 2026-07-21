"""Load EfficientPhys checkpoints (with or without DataParallel prefix)."""

import os

import torch


def load_pretrained_weights(model, checkpoint_path, device=None, strict=True):
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Pretrain checkpoint not found: {checkpoint_path}")

    map_location = device if device is not None else "cpu"
    state = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    parallel = isinstance(model, torch.nn.DataParallel)

    if parallel:
        if not any(k.startswith("module.") for k in state):
            state = {"module." + k: v for k, v in state.items()}
    else:
        if any(k.startswith("module.") for k in state):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=strict)
    if not strict:
        # The only params allowed to be missing are the newly-added MAN heads.
        non_man_missing = [k for k in missing if not (k.startswith("man.") or ".man." in k)]
        if non_man_missing:
            raise RuntimeError(
                f"Non-MAN params missing from checkpoint (unexpected): {non_man_missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected params in checkpoint: {unexpected}")
        print(f"[warm-start] MAN heads kept identity-init ({len(missing)} new params).")
