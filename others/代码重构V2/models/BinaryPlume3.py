import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMaskBinaryClassificationModel(nn.Module):
    def __init__(self, g=32):
        super(FlowMaskBinaryClassificationModel, self).__init__()
        self.g = g

        # 定义卷积层
        self.conv1 = nn.Conv2d(in_channels=15, out_channels=self.g, kernel_size=3, padding=1)  # 输入通道为 15
        self.conv2 = nn.Conv2d(in_channels=self.g, out_channels=self.g * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=self.g * 2, out_channels=self.g * 4, kernel_size=3, padding=1)

        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 批归一化
        self.batch_norm1 = nn.BatchNorm2d(self.g)
        self.batch_norm2 = nn.BatchNorm2d(self.g * 2)
        self.batch_norm3 = nn.BatchNorm2d(self.g * 4)

        # 全连接层 (这里的 640 是根据卷积和池化后的输出特征图大小计算的)
        self.fc = nn.Linear(10 * 10 * self.g * 4, 1)

    def forward(self, inputs):
        yes_no = inputs

        # 第一个卷积块
        yes_no = self.conv1(yes_no)
        yes_no = self.batch_norm1(yes_no)
        yes_no = F.relu(yes_no)
        yes_no = self.pool(yes_no)

        # 第二个卷积块
        yes_no = self.conv2(yes_no)
        yes_no = self.batch_norm2(yes_no)
        yes_no = F.relu(yes_no)
        yes_no = self.pool(yes_no)

        # 第三个卷积块
        yes_no = self.conv3(yes_no)
        yes_no = self.batch_norm3(yes_no)
        yes_no = F.relu(yes_no)
        yes_no = self.pool(yes_no)

        # 展平为一维向量
        yes_no_flat = yes_no.view(yes_no.size(0), -1)

        fc = self.fc(yes_no_flat)

        out3 = torch.sigmoid(fc)  # 使用 Sigmoid 激活函数, 输出范围为 [0, 1]

        return out3
