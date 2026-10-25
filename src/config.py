from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent

TRAIN_CSV = ROOT / "data" / "train.csv"
VALID_CSV = ROOT / "data" / "valid.csv"
MODEL_DIR = ROOT / "models"

BATCH_SIZE = 120
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "efficientnet_b0"

LR = 0.001
EPOCHS = 15
