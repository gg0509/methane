import torch
from torch.optim import SGD #随机梯度下降

from model_without_position import MethaneNet
from config import cfg
#导入torch的损失函数dice_loss
from torch.nn import BCEWithLogitsLoss
from utils.utils import metrics_01

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt



class TransUnet:
    def __init__(self, device):
        self.device = device

        self.model = MethaneNet(in_channels = cfg.transunet.in_channels,
                                out_channels = cfg.transunet.out_channels,
                                num_heads = cfg.transunet.num_heads,
                                ff_dim = cfg.transunet.ff_dim,
                                patch_size = cfg.transunet.patch_size,
                                num_patches = cfg.transunet.num_patches,
                                embed_dim = cfg.transunet.embed_dim,
                                dropout = cfg.transunet.dropout).to(device)

        self.criterion = BCEWithLogitsLoss()
        self.optimizer = SGD(self.model.parameters(), lr=cfg.learning_rate,
                             momentum=cfg.momentum, weight_decay=cfg.weight_decay)

    def load_model(self,path):
        # 在当前设备上加载模型参数（支持无 GPU 的 CPU 环境）
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        print('load model from {} successfully'.format(path))

        self.model.eval()

    def train_step(self,**params):

        # path_items = zip(params["img_path"],params["label_path"])
        #
        # for i in path_items:
        #
        #     print(f'img_path: {i[0]},label_path: {i[1]}')

        self.model.train()

        self.optimizer.zero_grad()
        pred_mask = self.model(params['img']) # 将原始图像传入模型，得到预测的mask
        # 输出的pred_mask形状为 (16, 1, 128, 128)，但是mask的形状为 (16, 128, 128)，需要对其进行resize

        # 增加一个通道维度给mask，使其形状变为 (16, 1, 128, 128)
        mask = params['mask'].unsqueeze(1)

        loss = self.criterion(pred_mask, mask)
        loss.backward()

        mask_show = pred_mask.clone().detach().cpu()
        mask_show = (mask_show > 0.5).float()

        label_show = mask.clone().detach().cpu()

        # show_pic(mask_show, label_show)




        sigmoid = torch.nn.Sigmoid()
        unet_outputs = sigmoid(pred_mask)

        # unet_outputs = pred_mask.detach()
        unet_outputs = (unet_outputs > 0.5).float()

        dice, unet_acc, unet_precision, recall, unet_jaccard, unet_f1 = metrics_01(mask.cpu(), unet_outputs.cpu())

        print(' ')
        print('unet_precision:', unet_precision, 'unet_recall:', recall, 'unet_f1:', unet_f1)

        print(f'train_loss: {loss.item()}')

        self.optimizer.step()

        return loss.item(), pred_mask

    def test_step(self,**params):

        # print(f'img_path: {params["img_path"]},label_path: {params["label_path"]}')

        # self.model.eval()

        with torch.no_grad():
            pred_mask = self.model(params['img'])

            mask_show = pred_mask.clone().detach().cpu()
            mask_show = (mask_show > 0.5).float()





            # 增加一个通道维度给mask，使其形状变为 (16, 1, 128, 128)
            mask = params['mask'].unsqueeze(1)

            label_show = mask.clone().detach().cpu()

            # show_pic(mask_show, label_show)


            loss = self.criterion(pred_mask, mask)


        print(f'test_loss: {loss.item()}')

        return loss.item(), pred_mask


def show_pic(imgs,labels):

    # items = zip(imgs,labels)
    len = labels.shape[0]

    for idx in range(len):

        img = imgs[idx]
        img = torch.squeeze(img) *255
        img[img < 0] = 0
        img[img > 255] = 255
        gray_img = Image.fromarray(img.numpy().astype(np.uint8))
        plt.imshow(gray_img)
        plt.show()



        label = labels[idx]
        label = torch.squeeze(label) *255
        label[label < 0] = 0
        label[label > 255] = 255
        gray_label = Image.fromarray(label.numpy().astype(np.uint8))
        plt.imshow(gray_label)
        plt.show()








