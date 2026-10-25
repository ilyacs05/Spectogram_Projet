from src import config
import timm

import torch
from torch import nn

class SpecModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = timm.create_model(config.MODEL_NAME, in_chans = 1, num_classes = 4, pretrained = True) # timm crée tout le réseau, avec des dizaines de couches, en une ligne

    def forward(self, images, labels = None) :

        logits = self.net(images)

        if labels is not None:
            loss = nn.CrossEntropyLoss()
            return logits, loss(logits, labels)

        return logits




