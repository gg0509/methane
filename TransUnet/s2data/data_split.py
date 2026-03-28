import os
import shutil
import random

# 数据集路径
dataset_path = './Dataset_All'

# 图像文件夹名称
images_folder = 'img_resized'

# 标签文件夹名称
labels_folder = 'gt_resized'

# 训练集和测试集的百分比
train_percent = 0.8
test_percent = 0.2

# 创建训练集和测试集文件夹
train_img_folder = os.path.join('train', 'img')
train_lbl_folder = os.path.join('train', 'label')
os.makedirs(train_img_folder, exist_ok=True)
os.makedirs(train_lbl_folder, exist_ok=True)
test_img_folder = os.path.join('test', 'img')
test_lbl_folder = os.path.join('test', 'label')
os.makedirs(test_img_folder, exist_ok=True)
os.makedirs(test_lbl_folder, exist_ok=True)

# 获取图像文件夹和标签文件夹的路径
images_folder_path = os.path.join(dataset_path, images_folder)
labels_folder_path = os.path.join(dataset_path, labels_folder)

# 获取图像文件夹和标签文件夹中的所有文件
images_files = os.listdir(images_folder_path)
labels_files = os.listdir(labels_folder_path)

# 确保图像文件和标签文件的顺序相同
assert images_files == labels_files, "Image and label files must have the same names"

# 遍历文件并划分训练集和验证集
for file_name in images_files:
    # 生成随机数
    rand_num = random.random()

    # 如果是训练集，则将其复制到训练集文件夹
    if rand_num <= train_percent:
        src_img_path = os.path.join(images_folder_path, file_name)
        src_lbl_path = os.path.join(labels_folder_path, file_name)
        dst_img_path = os.path.join(train_img_folder, file_name)
        dst_lbl_path = os.path.join(train_lbl_folder, file_name)
        shutil.copy(src_img_path, dst_img_path)
        shutil.copy(src_lbl_path, dst_lbl_path)

    # 如果是验证集，则将其复制到验证集文件夹
    else:
        src_img_path = os.path.join(images_folder_path, file_name)
        src_lbl_path = os.path.join(labels_folder_path, file_name)
        dst_img_path = os.path.join(test_img_folder, file_name)
        dst_lbl_path = os.path.join(test_lbl_folder, file_name)
        shutil.copy(src_img_path, dst_img_path)
        shutil.copy(src_lbl_path, dst_lbl_path)