import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class SiameseNetwork(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        resnet = models.resnet18(weights=weights)

        # Strip the final FC -> keep the 512-dim pooled features
        self.backbone = nn.Sequential(*list(resnet.children())[:-1]) 
        # Project to your embedding space
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

    def forward_once(self, x):
        x = self.backbone(x)
        x = self.embedding(x)
        return F.normalize(x, p=2, dim=1) 

    def forward(self, x1, x2):
        return self.forward_once(x1), self.forward_once(x2)