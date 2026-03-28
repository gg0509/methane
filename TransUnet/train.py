from tqdm import tqdm
import torch
from torchvision import transforms
from torch.utils.data import DataLoader

from utils.dataFunction import MethaneDataset
from utils.utils import EpochCallback

from config import cfg

from train_transunet import TransUnet

class TrainTestPipe:
    def __init__(self,train_path,test_path,model_path,device,model_pretrained_path=None):
        self.device = device
        self.model_path = model_path
        self.train_loader = self.__load_dataset(train_path,train=True)
        self.test_loader = self.__load_dataset(test_path)
        self.transunet = TransUnet(self.device)

        if model_pretrained_path:
            self.transunet.load_model(model_pretrained_path)




    def __load_dataset(self,path,train=False):
        shuffle = True

        transform = None

        set = MethaneDataset(path=path,transform=transform)
        loader = DataLoader(dataset=set,batch_size=cfg.batch_size,shuffle=shuffle)

        return loader

    def __loop(self,loader,step_func,t):
        total_loss = 0
        for step,data in enumerate(loader):

            img,mask,img_path,label_path = data['img'],data['mask'],data['img_path'],data['label_path']
            img = img.to(self.device)
            mask = mask.to(self.device)

            loss, cls_pred = step_func(img=img,mask=mask,img_path=img_path,label_path=label_path)


            total_loss += loss

            t.update()

        return total_loss

    def train(self):
        callback = EpochCallback(self.model_path,cfg.epoch,
                                 self.transunet.model,self.transunet.optimizer,
                                 'test_loss',cfg.patience)

        for epoch in range(cfg.epoch):
            with tqdm(total=len(self.train_loader)+ len(self.test_loader)) as t:
                train_loss = self.__loop(self.train_loader,self.transunet.train_step,t)
                test_loss = self.__loop(self.test_loader,self.transunet.test_step,t)

            callback.epoch_end(epoch+1,
                               {'loss': train_loss / len(self.train_loader),
                                'test_loss': test_loss / len(self.test_loader)})

            if callback.end_training:
                break



