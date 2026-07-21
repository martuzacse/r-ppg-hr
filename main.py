"""EfficientPhys train/test — UBFC-rPPG and African MOV (vendored from rPPG-Toolbox)."""

import argparse
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

# Run from project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from dataset.data_loader.BaseLoader import BaseLoader
from dataset.data_loader.AfricanMOVLoader import AfricanMOVLoader
from dataset.data_loader.MixedPreprocessedLoader import MixedPreprocessedLoader
from dataset.data_loader.BGiPhoneLoader import BGiPhoneLoader
from dataset.data_loader.UBFCrPPGLoader import UBFCrPPGLoader
from neural_methods.trainer.BaseTrainer import BaseTrainer
from neural_methods.trainer.EfficientPhysTrainer import EfficientPhysTrainer
from neural_methods.trainer.MultiViewEfficientPhysTrainer import MultiViewEfficientPhysTrainer
from neural_methods.trainer.PhysNetTrainer import PhysNetTrainer


def _select_trainer(config, data_loader_dict):
    if config.MODEL.NAME == 'PhysNet':
        return PhysNetTrainer(config, data_loader_dict)
    if getattr(config.MODEL.EFFICIENTPHYS, "USE_MULTIVIEW", False):
        return MultiViewEfficientPhysTrainer(config, data_loader_dict)
    return EfficientPhysTrainer(config, data_loader_dict)

RANDOM_SEED = 100
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

general_generator = torch.Generator()
general_generator.manual_seed(RANDOM_SEED)
train_generator = torch.Generator()
train_generator.manual_seed(RANDOM_SEED)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def add_args(parser):
    parser.add_argument(
        '--config_file',
        default='configs/UBFC_UBFC_UBFC-rPPG_EFFICIENTPHYS.yaml',
        type=str,
        help='Path to experiment yaml (relative to project root or absolute).',
    )
    parser = BaseTrainer.add_trainer_args(parser)
    parser = BaseLoader.add_data_loader_args(parser)
    return parser


def _loader_class(dataset_name):
    if dataset_name == 'UBFC-rPPG':
        return UBFCrPPGLoader
    if dataset_name in ('African-MOV', 'AFRICAN-MOV'):
        return AfricanMOVLoader
    if dataset_name in ('Mixed-UBFC-African', 'MIXED-UBFC-AFRICAN'):
        return MixedPreprocessedLoader
    if dataset_name in ('BG-iPhone', 'BG-IPHONE'):
        return BGiPhoneLoader
    if dataset_name in ('MMPD', 'mmpd'):
        from dataset.data_loader.MMPDLoader import MMPDLoader
        return MMPDLoader
    raise ValueError(f'Unsupported DATASET: {dataset_name}')


def build_data_loader(config, split):
    """split: 'train' | 'valid' | 'test'"""
    if split == 'train':
        cfg = config.TRAIN.DATA
        batch_size = config.TRAIN.BATCH_SIZE
        shuffle = True
        generator = train_generator
    elif split == 'valid':
        cfg = config.VALID.DATA
        batch_size = config.TRAIN.BATCH_SIZE
        shuffle = False
        generator = general_generator
    else:
        cfg = config.TEST.DATA
        batch_size = config.INFERENCE.BATCH_SIZE
        shuffle = False
        generator = general_generator

    loader_cls = _loader_class(cfg.DATASET)
    dataset = loader_cls(
        name=split,
        data_path=cfg.DATA_PATH,
        config_data=cfg,
        device=config.DEVICE,
    )
    num_workers = int(getattr(config, "NUM_WORKERS", 0))  # parallel NFS clip loading
    sampler = None
    if (
        split == 'train'
        and getattr(config.TRAIN, 'BALANCED_DATASET_SAMPLING', False)
        and hasattr(dataset, 'balanced_sampler_weights')
    ):
        sampling_mode = getattr(config.TRAIN, 'BALANCED_SAMPLING_MODE', 'source')
        hr_bins = int(getattr(config.TRAIN, 'BALANCED_HR_BINS', 4))
        power = float(getattr(config.TRAIN, 'BALANCED_SAMPLING_POWER', 1.0))
        try:
            weights = dataset.balanced_sampler_weights(
                mode=sampling_mode, hr_bins=hr_bins, power=power)
        except TypeError:
            # Older loaders expose a no-argument signature.
            weights = dataset.balanced_sampler_weights()
        if weights is not None:
            sampler = WeightedRandomSampler(
                weights=torch.from_numpy(weights).double(),
                num_samples=len(weights),
                replacement=True,
            )
            shuffle = False
            msg = f'Using balanced dataset sampling ({cfg.DATASET}, mode={sampling_mode})'
            if hasattr(dataset, 'balanced_sampler_group_counts'):
                counts = dataset.balanced_sampler_group_counts()
                msg += (
                    f': ubfc={counts.get("ubfc", 0)}'
                    f' african_mov={counts.get("african_mov", 0)}'
                    f' african_mp4={counts.get("african_mp4", 0)}'
                    f' other={counts.get("other", 0)} clips'
                )
            else:
                msg += ': equal weight per source group'
            print(msg + '.')
    return DataLoader(
        dataset=dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
    )


def main():
    parser = argparse.ArgumentParser()
    parser = add_args(parser)
    args = parser.parse_args()

    if not os.path.isabs(args.config_file):
        args.config_file = os.path.join(PROJECT_ROOT, args.config_file)

    os.chdir(PROJECT_ROOT)
    config = get_config(args)
    print('Configuration:')
    print(config, end='\n\n')

    if config.MODEL.NAME not in ('EfficientPhys', 'PhysNet', 'TSCAN', 'DeepPhys'):
        raise ValueError('This project supports MODEL.NAME: EfficientPhys, PhysNet, TSCAN, or DeepPhys')

    data_loader_dict = {}
    if config.TOOLBOX_MODE == 'train_and_test':
        data_loader_dict['train'] = build_data_loader(config, 'train')
        if config.TEST.USE_LAST_EPOCH:
            data_loader_dict['valid'] = None
        else:
            data_loader_dict['valid'] = build_data_loader(config, 'valid')
        data_loader_dict['test'] = build_data_loader(config, 'test')
        trainer = _select_trainer(config, data_loader_dict)
        trainer.train(data_loader_dict)
        trainer.test(data_loader_dict)
    elif config.TOOLBOX_MODE == 'only_test':
        data_loader_dict['train'] = None
        data_loader_dict['valid'] = None
        data_loader_dict['test'] = build_data_loader(config, 'test')
        trainer = _select_trainer(config, data_loader_dict)
        trainer.test(data_loader_dict)
    else:
        raise ValueError('TOOLBOX_MODE must be train_and_test or only_test')


if __name__ == '__main__':
    main()
