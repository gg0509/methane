#读取原始nc文件，转化为tiff文件
import os
from osgeo import gdal
import netCDF4 as nc
import cv2
import numpy as np

def make_dataset(directory):
    img_out_path = "Dataset_All/"+"_img/"
    gt_out_path = "Dataset_All/"+"_gt/"
    os.makedirs(img_out_path, exist_ok=True)
    os.makedirs(gt_out_path, exist_ok=True)
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_name = os.path.join(root, file)
            nc_dataset = nc.Dataset(file_name, "r")
            s2toa_data = nc_dataset.variables[image_name][:, :, :].astype(np.float64)
            xch4_data = nc_dataset.variables[label_name][:, :].astype(np.float64)
            img_out_name = (
                img_out_path + directory[4] + "_" + file.split("_")[-2][-1] + file.split("_")[-1] + ".tiff"
            )
            gt_out_name = (
                gt_out_path + directory[4] + "_" + file.split("_")[-2][-1] + file.split("_")[-1] + ".tiff"
            )
            img_driver = gdal.GetDriverByName("GTiff")
            out_img = img_driver.Create(
                img_out_name, s2toa_data.shape[0], s2toa_data.shape[1], s2toa_data.shape[2], gdal.GDT_Float64
            )
            print(f"S2TOA变量的通道数{s2toa_data.shape[2]}")
            for i in range(s2toa_data.shape[2]):
                out_img.GetRasterBand(i + 1).WriteArray(s2toa_data[:, :, i])
            out_img = None
            gt_driver = gdal.GetDriverByName("GTiff")
            print(f"xch4变量的shape{xch4_data.shape}")
            out_gt = gt_driver.Create(
                gt_out_name, xch4_data.shape[0], xch4_data.shape[1], 1, gdal.GDT_Float64
            )
            out_gt.GetRasterBand(1).WriteArray(xch4_data)


directory = r"./Algeria2lutles"
directory1 = r"./Kopejelutles2"
directory2 = r"./Permianlutles"
image_name = "S2TOA"
label_name = "xch4"
make_dataset(directory)
make_dataset(directory1)
make_dataset(directory2)
