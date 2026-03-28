import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmissionRateModel(nn.Module):
    def __init__(self):
        super(EmissionRateModel, self).__init__()

        # 输入通道：15 + 1 + 1 + 1 = 18（输入图片的通道加上其他预测）
        INPUT_CHANNELS = 16

        # 定义 1x1 卷积层
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels=INPUT_CHANNELS, out_channels=64, kernel_size=1),
            nn.BatchNorm2d(64),
            # nn.ReLU()
        )

        # 定义重复的 3x3 卷积层、批量归一化和激活
        conv_layers = []
        channels = [8, 16, 32]

        # 更新输入通道
        current_in_channels = 64  # 第一层卷积的输出是64
        for i in channels:
            conv_layers.extend([
                nn.Conv2d(in_channels=current_in_channels, out_channels=i, kernel_size=3, padding=1),
                nn.BatchNorm2d(i),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ])
            current_in_channels = i  # 更新输入通道

        self.conv_blocks = nn.Sequential(*conv_layers)

        # 假设经过卷积和池化后，特征图大小变为5x5
        in_size = 16*3200
        self.fc1 = nn.Sequential(
            nn.Linear(3200, 3200),  # 最后的输出特征图的大小
            # nn.ReLU()
        )

        self.fc2 = nn.Sequential(
            nn.Linear(3200, 1024),  # 最后的输出特征图的大小
            # nn.ReLU()
        )

        self.fc3 = nn.Sequential(
            nn.Linear(1024, 512),  # 最后的输出特征图的大小
            # nn.ReLU()
        )

        self.fc4 = nn.Sequential(
            nn.Linear(512, 256),  # 最后的输出特征图的大小
            # nn.ReLU()
        )

        self.fc5 = nn.Sequential(
            nn.Linear(1024, 1),  # 最后的输出特征图的大小
            nn.ReLU()
        )

    def forward(self, inputs):
        # print(img.shape)
        # print(mask.shape)
        # print(concentration.shape)
        # print(binary.shape)
        # 拼接输入数据
        # binary = binary.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 80, 80)
        # x = torch.cat([img, mask, concentration, binary], dim=1)
        # torch.set_printoptions(threshold=float("inf"), edgeitems=10, linewidth=200)

        x = inputs

        # 通过网络
        x = self.conv1x1(x)

        # save_tensor_as_txt(x, "emission/4.emi第一个卷积池化块后的结果")

        x = self.conv_blocks(x)

        # save_tensor_as_txt(x, "emission/5.emi第二个连续卷积池化块后的结果")



        # 展平并通过全连接层预测
        x = x.view(x.size(0), -1)

        # save_tensor_as_txt(x, "emission/6.emi展平后的结果")

        # print(x.shape)

        # output = self.fc1(x)
        output = self.fc2(x)
        # output = self.fc3(output)
        # output = self.fc4(output)
        output = self.fc5(output)

        # save_tensor_as_txt(output, "emission/7.emi全连接后的结果")



        return output

# 使用示例
# model = EmissionRateModel()
# inputs = torch.randn(16, 15, 80, 80)
# mask = torch.randn(16, 1, 80, 80)
# concentration = torch.randn(16, 1, 80, 80)
# binary = torch.tensor([1] * 16)  # 示例中，批次大小为16
# output = model(inputs, mask, concentration, binary)


def save_tensor_as_txt(tensor, filename):
    tensor_dir = './tensor_dir'


    os.makedirs(tensor_dir, exist_ok=True)
    numpy_array = tensor.detach().numpy()
    filename = filename + str(tensor.shape)
    filename = os.path.join(tensor_dir, filename)
    filename = filename+'.npy'
    # print(filename)
    np.save(filename, numpy_array)


