import os
import shutil
import random

# 数据集路径
dataset_path = 'dataset'

# 图像文件夹名称
images_folder = 'images'

# 标签文件夹名称
labels_folder = 'labels'

# 标签文件夹名称
bin_labels_folder = 'bin_label'

emission_labels_folder = 'emission_label'

# 训练集和测试集的百分比
train_percent = 0.8
test_percent = 0.2

# 创建训练集和测试集文件夹
train_img_folder = os.path.join('train', images_folder)
train_lbl_folder = os.path.join('train', labels_folder)
train_bin_label_folder = os.path.join('train', bin_labels_folder)
train_emission_label_folder = os.path.join('train', emission_labels_folder)
os.makedirs(train_img_folder, exist_ok=True)
os.makedirs(train_lbl_folder, exist_ok=True)
os.makedirs(train_bin_label_folder, exist_ok=True)
os.makedirs(train_emission_label_folder, exist_ok=True)
test_img_folder = os.path.join('test', images_folder)
test_lbl_folder = os.path.join('test', labels_folder)
test_bin_label_folder = os.path.join('test', bin_labels_folder)
test_emission_label_folder = os.path.join('test', emission_labels_folder)
os.makedirs(test_img_folder, exist_ok=True)
os.makedirs(test_lbl_folder, exist_ok=True)
os.makedirs(test_bin_label_folder, exist_ok=True)
os.makedirs(test_emission_label_folder, exist_ok=True)



# 获取图像文件夹和标签文件夹的路径
images_folder_path = os.path.join(dataset_path, images_folder)
labels_folder_path = os.path.join(dataset_path, labels_folder)
bin_labels_folder_path = os.path.join(dataset_path, bin_labels_folder)
emission_labels_folder_path = os.path.join(dataset_path, emission_labels_folder)

# 获取图像文件夹和标签文件夹中的所有文件
images_files = os.listdir(images_folder_path)
labels_files = os.listdir(labels_folder_path)
bin_labels_files = os.listdir(bin_labels_folder_path)
emission_labels_files = os.listdir(emission_labels_folder_path)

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
        src_label_path = os.path.join(bin_labels_folder_path, file_name.split('.')[0] + '.npy')
        src_emission_label_path = os.path.join(emission_labels_folder_path, file_name.split('.')[0] + '.npy')
        dst_img_path = os.path.join(train_img_folder, file_name)
        dst_lbl_path = os.path.join(train_lbl_folder, file_name)
        dst_label_path = os.path.join(train_bin_label_folder, file_name.split('.')[0] + '.npy')
        dst_emission_label_path = os.path.join(train_emission_label_folder, file_name.split('.')[0] + '.npy')
        shutil.copy(src_img_path, dst_img_path)
        shutil.copy(src_lbl_path, dst_lbl_path)
        shutil.copy(src_label_path, dst_label_path)
        shutil.copy(src_emission_label_path, dst_emission_label_path)



    # 如果是验证集，则将其复制到验证集文件夹
    else:
        src_img_path = os.path.join(images_folder_path, file_name)
        src_lbl_path = os.path.join(labels_folder_path, file_name)
        src_label_path = os.path.join(bin_labels_folder_path, file_name.split('.')[0] + '.npy')
        src_emission_label_path = os.path.join(emission_labels_folder_path, file_name.split('.')[0] + '.npy')
        dst_img_path = os.path.join(test_img_folder, file_name)
        dst_lbl_path = os.path.join(test_lbl_folder, file_name)
        dst_label_path = os.path.join(test_bin_label_folder, file_name.split('.')[0] + '.npy')
        dst_emission_label_path = os.path.join(test_emission_label_folder, file_name.split('.')[0] + '.npy')
        shutil.copy(src_img_path, dst_img_path)
        shutil.copy(src_lbl_path, dst_lbl_path)
        shutil.copy(src_label_path, dst_label_path)
        shutil.copy(src_emission_label_path, dst_emission_label_path)

