import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import torch
import argparse

from train import TrainTestPipe

from inference import Inference

def main_pipeline(parser):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        print("Using CUDA")
    else:
        print("Using CPU")

    if parser.mode == 'train':
        ttp = TrainTestPipe(train_path=parser.train_path,
                            test_path=parser.test_path,
                            model_path=parser.model_path,
                            device=device,
                            model_pretrained_path=parser.model_pretrained_path)

        ttp.train()

    elif parser.mode == 'inference':
        inf = Inference(model_path=parser.model_path, device=device)

        _ = inf.infer(parser.image_path,parser.label_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # 命令行启动
    # parser.add_argument('--mode', type=str, required=True, choices=['train', 'inference'],default='train')
    # parser.add_argument('--model_path', type=str, required=True,default='./model/model.pth')
    #
    # parser.add_argument('--train_path',required='train' in sys.argv, type=str, default='./dataset_splited/train')
    # parser.add_argument('--test_path',required='train' in sys.argv, type=str, default='./dataset_splited/test')
    #
    # parser.add_argument('--image_path',required='infer' in sys.argv, type=str, default=None)

    #---训练模式-----------------------------------------------------------------------------------------------

    # parser.add_argument('--mode', type=str, required=False, choices=['train', 'inference'],default='train')
    # parser.add_argument('--model_path', type=str, required=False,default='./model/model7.pth')
    # parser.add_argument('--model_pretrained_path', type=str, required=False, default='./model/model6.pth')
    #
    # parser.add_argument('--train_path',required=False in sys.argv, type=str, default='./dataset_splited/train')
    # parser.add_argument('--test_path',required=False in sys.argv, type=str, default='./dataset_splited/test')
    #
    # parser.add_argument('--image_path',required=False in sys.argv, type=str, default=None)


    #---推理模式-----------------------------------------------------------------------------------------------




    parser.add_argument('--mode', type=str, required=False, choices=['train', 'inference'],default='inference')
    parser.add_argument('--model_path', type=str, required=False,default='./model/model7.pth')

    parser.add_argument('--train_path',required=False in sys.argv, type=str, default=None)
    parser.add_argument('--test_path',required=False in sys.argv, type=str, default=None)

    parser.add_argument('--image_path',required=False in sys.argv, type=str, default='./dataset_splited/test/img')
    parser.add_argument('--label_path',required=False in sys.argv, type=str, default='./dataset_splited/test/label')



    parser = parser.parse_args()

    main_pipeline(parser=parser)


