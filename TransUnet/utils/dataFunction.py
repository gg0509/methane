import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from osgeo import gdal

class MethaneDataset(Dataset):
    def __init__(self, path, transform=None):
        super(MethaneDataset, self).__init__()

        self.img_folder = os.path.join(path, 'img')
        self.label_folder = os.path.join(path, 'label')

        self.img_list = os.listdir(self.img_folder)
        self.label_list = os.listdir(self.label_folder)
        self.transform = transform

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_folder, self.img_list[idx])
        label_path = os.path.join(self.label_folder, self.label_list[idx])

        # 使用gdal库读取tiff文件,将数据转换为torch.tensor
        image = gdal.Open(img_path).ReadAsArray()
        label = gdal.Open(label_path).ReadAsArray()
        # image = torch.from_numpy(image).float()
        # label = torch.from_numpy(label).float()
        image = torch.tensor(image, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        # 构建浓度标签
        # con_label = label.clone()


        # 处理掩码标签，阈值为8e-08
        label[abs(label[:,:])>=8e-08] = 1
        label[abs(label[:,:])<8e-08] = 0
        # label = label.to(dtype=torch.long)

        # 处理浓度标签
        # con_label[abs(con_label[:,:])<8e-08] = 0

        # if con_label.max() - con_label.min() != 0:
        #     con_label = (con_label - con_label.min()) / (con_label.max() - con_label.min())
        # else:
        #     con_label = con_label * 0


        return {'img':image,'mask':label,'img_path':img_path,'label_path':label_path}
