import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from src import config
from src.spec_augment import TimeMask, FreqMask


def get_train_transform():
    return T.Compose([
        TimeMask(T=15, num_masks=4),  # T: largeur maximale du masque
        FreqMask(F=15, num_masks=3)
    ])


class SpecDataset(Dataset):

    def __init__(self, df, augmentations=None):
        self.df = df
        self.augmentations = augmentations

        self.label_mapper = {
            'Squiggle': 0,
            'Narrowband': 1,
            'Narrowbanddrd': 2,
            'Noises': 3
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]
        image_pixels = np.array(row[0:8192], dtype=np.float64)
        image = np.resize(image_pixels, (64, 128, 1))  # 1 est le nombre de canaux

        label = np.array(self.label_mapper[row.labels], dtype=np.int64)

        image = torch.Tensor(image).permute(2, 0, 1)

        if self.augmentations is not None:
            image = self.augmentations(image)

        return image.float(), label


def get_datasets():
    df_train = pd.read_csv(config.TRAIN_CSV)
    df_valid = pd.read_csv(config.VALID_CSV)

    # supprime les lignes sans label ou avec des pixels manquants
    df_train = df_train.dropna().reset_index(drop=True)
    df_valid = df_valid.dropna().reset_index(drop=True)

    trainset = SpecDataset(df_train, get_train_transform())
    validset = SpecDataset(df_valid)
    return trainset, validset


def get_dataloaders():
    trainset, validset = get_datasets()

    trainloader = DataLoader(trainset, batch_size=config.BATCH_SIZE, shuffle=True)
    validloader = DataLoader(validset, batch_size=config.BATCH_SIZE, shuffle=False)
    return trainloader, validloader
