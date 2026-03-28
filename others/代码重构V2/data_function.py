import os
import sys

import numpy as np

sys.path.append("./")

import torch
import torch.nn.functional as F
from osgeo import gdal
from torch.utils.data import Dataset


class XCh4Dataset(Dataset):
    def __init__(self, image_folder, label_folder,bin_label_folder,emission_label_folder):
        self.image_folder = image_folder #源图像数据
        self.label_folder = label_folder #羽流掩码标签
        self.bin_label_folder = bin_label_folder #二值化标签
        self.emission_label_folder = emission_label_folder #甲烷排放率标签
        self.image_files = os.listdir(image_folder)
        self.label_files = os.listdir(label_folder)
        self.bin_label_files = os.listdir(bin_label_folder)
        self.emission_label_files = os.listdir(emission_label_folder)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 构建数据地址
        image_file = self.image_files[idx]
        image_path = os.path.join(self.image_folder, image_file)
        label_file = self.label_files[idx]
        label_path = os.path.join(self.label_folder, label_file)
        bin_label_file = self.bin_label_files[idx]
        bin_label_path = os.path.join(self.bin_label_folder, bin_label_file)
        emission_label_file = self.emission_label_files[idx]
        emission_label_path = os.path.join(self.emission_label_folder, emission_label_file)


        # 将数据读入并转换为tensor
        image = gdal.Open(image_path).ReadAsArray()
        label = gdal.Open(label_path).ReadAsArray()
        bin_label = np.load(bin_label_path)
        emission_label = np.load(emission_label_path)
        # print(emission_label.dtype)

        #扩充维度，由75*75扩充为80*80
        padding = (2, 3, 2, 3)
        image = F.pad(torch.tensor(image, dtype=torch.float32), padding)
        label = F.pad(torch.tensor(label, dtype=torch.float32), padding)

        #构建
        cont_label = label.clone()


        # 处理标签，阈值为8e-08
        # 处理甲烷掩码标签
        label[abs(label[:, :]) >= 8e-08] = 1
        label[abs(label[:, :]) < 8e-08] = 0
        label = label.to(dtype=torch.long)

        # 处理浓度标签
        cont_label[abs(cont_label[:, :]) < 8e-08] = 0
        # 归一化
        if cont_label.max() - cont_label.min() != 0:
            cont_label = (cont_label - cont_label.min()) / (cont_label.max() - cont_label.min())
        else:
            cont_label = cont_label * 0

        # print(type(image))
        # print(type(label))
        # print(type(cont_label))
        # print(type(bin_label))
        # print(type(emission_label))


        return image, label, cont_label, bin_label, emission_label



    def __repr__(self):
        s = "Dataset class with {} files".format(self.__len__())
        return s

