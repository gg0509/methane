import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from osgeo import gdal
import datetime
from timm.models.layers import sigmoid
from train_transunet import TransUnet
from config import cfg
from utils.utils import metrics_01
from PIL import Image
import matplotlib.pyplot as plt
class Inference:
    def __init__(self,model_path,device):
        self.device = device
        self.transunet = TransUnet(device=device)
        self.transunet.load_model(model_path)

        if not os.path.exists('./results'):
            os.makedirs('./results')

    def read_and_preprocess(self,img_path,label_path): # 读取并处理图片

        # 读取图片----------------
        image = gdal.Open(img_path).ReadAsArray()
        image_torch = torch.tensor(image, dtype=torch.float32)
        image_torch = image_torch.unsqueeze(0).to(self.device)
        # 读取标签-----------------
        label = gdal.Open(label_path).ReadAsArray()
        label_torch = torch.tensor(label, dtype=torch.float32)
        # label_torch = label_torch.unsqueeze(0).to(self.device)
        label_torch = label_torch.to(self.device)
        return image,image_torch,label,label_torch


    def save_prediction(self,preds): # 保存预测结果
        # 生成一个当前时间戳的文件夹路径，并将其用于保存预测结果
        folder_path = './results/' + str(datetime.datetime.utcnow()).replace(' ', '_')[:10]
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        # items = zip(preds.tolist(),labels.tolist())

        # 保存预测结果
        for name, grays in preds.items():
            flag = name.split('\\')[0]
            if flag == 'img':
                name = name.split('\\')[-1].split('.')[0]
                # grays.save(os.path.join(folder_path,f'{name}_pred.png'))
                plt.imsave(os.path.join(folder_path, f'{name}_pred.png'), grays)
            elif flag == 'label':
                name = name.split('\\')[-1].split('.')[0]
                # grays.save(os.path.join(folder_path, f'{name}_mask.png'))
                plt.imsave(os.path.join(folder_path, f'{name}_mask.png'), grays)

    def infer(self,img_path,label_path,merged = True,save = True):
        # path = [path] if isinstance(path,str) else path
        if os.path.isdir(img_path):
            img_path = [os.path.join(img_path,x) for x in os.listdir(img_path) if x.endswith('.tiff')]

        if os.path.isdir(label_path):
            label_path = [os.path.join(label_path,x) for x in os.listdir(label_path) if x.endswith('.tiff')]

        items = zip(img_path,label_path)

        preds = {}

        # 计算指标--------------------------
        output_f1 = []
        output_dice = []
        output_acc = []
        output_precision = []
        output_recall = []
        output_jaccard = []



        for p in items:
            img_file_name = p[0].split('/')[-1]
            label_file_name = p[1].split('/')[-1]
            img,img_torch,label,label_torch = self.read_and_preprocess(p[0],p[1])
            with torch.no_grad():
                # 处理图片---------------------------
                pred_mask = self.transunet.model(img_torch)

                # pred_mask[pred_mask > 0.5] = 1
                # pred_mask[pred_mask <= 0.5] = 0

                # unet_outputs = torch.squeeze(pred_mask).detach()
                unet_outputs = pred_mask.detach()

                # sigmoid = torch.nn.Sigmoid()
                # unet_outputs = sigmoid(unet_outputs)

                unet_outputs = (unet_outputs > 0.5).float()

                pred_mask = pred_mask.cpu()


                output = torch.squeeze(pred_mask) * 255
                output[output < 0] = 0
                output[output >= 255] = 255
                gray_img = Image.fromarray(output.numpy().astype(np.uint8))
                plt.imshow(gray_img)
                plt.show()


                preds[img_file_name] = gray_img

                # 处理掩码----------------------------
                label_torch[abs(label_torch[:,:]) >= 8e-08] = 1
                label_torch[abs(label_torch[:,:]) < 8e-08] = 0

                mask = label_torch.unsqueeze(0)
                mask = mask.unsqueeze(0).detach()


                label_torch = label_torch.cpu()
                label_torch = label_torch * 255
                label_torch[label_torch < 0] = 0
                label_torch[label_torch >= 255] = 255
                gray_label = Image.fromarray(label_torch.numpy().astype(np.uint8))
                plt.imshow(gray_label)
                plt.show()
                preds[label_file_name] = gray_label

                # 计算准确率------------------------
                # mask = pred_mask.unsqueeze(1).detach()
                # unet_outputs = pred_mask.unsqueeze(1).detach()
                # unet_outputs = (unet_outputs > 0.5).float()
                dice, unet_acc, unet_precision, recall, unet_jaccard, unet_f1 = metrics_01(mask.cpu(),
                                                                                           unet_outputs.cpu())
                print(f"Dice score: {dice}, Accuracy score: {unet_acc}, Precision score: {unet_precision}, Recall score: {recall}, Jaccard score: {unet_jaccard}, F1 score: {unet_f1}")

                output_f1.append(unet_f1)
                output_dice.append(dice)
                output_acc.append(unet_acc)
                output_precision.append(unet_precision)
                output_recall.append(recall)
                output_jaccard.append(unet_jaccard)

        if save:
            self.save_prediction(preds)

            output_f1_mean = np.mean(output_f1)
            output_dice_mean = np.mean(output_dice)
            output_acc_mean = np.mean(output_acc)
            output_precision_mean = np.mean(output_precision)
            output_recall_mean = np.mean(output_recall)
            output_jaccard_mean = np.mean(output_jaccard)

            print(f"Mean F1 score: {output_f1_mean}")
            print(f"Mean Accuracy score: {output_acc_mean}")
            print(f"Mean Precision score: {output_precision_mean}")
            print(f"Mean Jaccard score: {output_jaccard_mean}")

        return preds


if __name__ == "__main__":
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        print("Using CUDA")
    else:
        print("Using CPU")

    # 默认使用与 main.py 一样的路径
    model_path = "./model/model7.pth"
    image_path = "./dataset_splited/test/img"
    label_path = "./dataset_splited/test/label"

    inf = Inference(model_path=model_path, device=device)
    _ = inf.infer(image_path, label_path)