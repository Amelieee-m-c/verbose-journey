import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class GAPNet(nn.Module):
    """
    乾淨好改的 baseline：
    - Backbone: torchvision resnet18/resnet50
    - Global Avg Pool + MLP -> 多標籤輸出
    """
    def __init__(self, num_classes, backbone="resnet18", pretrained=True, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_p = dropout

        if backbone == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            feat_dim = net.fc.in_features
            self.backbone = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool,
                net.layer1, net.layer2, net.layer3, net.layer4
            )
        elif backbone == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            feat_dim = net.fc.in_features
            self.backbone = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool,
                net.layer1, net.layer2, net.layer3, net.layer4
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.feat_dim = feat_dim
        hidden = 512 if feat_dim >= 512 else max(128, feat_dim // 2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        feat = self.backbone(x)  # (B,C,h,w)
        logits = self.head(feat) # (B,num_classes)
        return logits
