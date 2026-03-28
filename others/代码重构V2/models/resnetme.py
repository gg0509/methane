import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResNet, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64 + in_channels, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64 + in_channels, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.conv4 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(out_channels)

    def forward(self, x):

        x1 = F.relu(self.bn1(self.conv1(x)))
        x1 = torch.cat([x1, x], dim=1)
        x2 = F.relu(self.bn2(self.conv2(x1)))
        x2 = torch.cat([x2, x], dim=1)
        x3 = F.relu(self.bn3(self.conv3(x2)))
        out = F.relu(self.bn4(self.conv4(x3)))

        return out



# from torchsummary import summary

# x = torch.rand(16, 13, 80, 80).cuda()  # !
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# modle = ResNet(13, 1).to(device)
# # print(modle(x))
# # print(modle)s
# summary(modle, (13, 80, 80))
