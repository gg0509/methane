import os
import argparse
import time
import numpy as np

import torch
# from torch import nn
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
# from torch.utils.tensorboard import SummaryWriter

from hparam import hparams as hp
from metric import acc_metric,metric,mape_train,metrics_01
from data_function import XCh4Dataset
# import models
from models import unetme, resnetme, BinaryPlume3, EmissionRate2_4

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
devicess = [0]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#训练数据集路径
source_train_dir = hp.source_train_dir #源图像路径
label_train_dir = hp.label_train_dir #unet标签路径
bin_label_train_dir = hp.bin_label_train_dir #二值化标签路径
emission_label_train_dir = hp.emission_label_train_dir #排放率标签路径
#测试数据集路径
source_test_dir = hp.source_test_dir
label_test_dir = hp.label_test_dir
bin_label_test_dir = hp.bin_label_test_dir
emission_label_test_dir = hp.emission_label_test_dir
#输出路径
output_dir_test = hp.output_dir_test


def train():

    #设置cuda环境
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = torch.cuda.is_available()
    torch.backends.cudnn.benchmark = torch.cuda.is_available() and False #没有GPU

    os.makedirs(hp.output_dir, exist_ok=True) #创建输出目录
    start = time.time() #记录开始时间

    #实例化4个模型
    model = unetme.UNET(in_channels=hp.in_class, out_channels=hp.out_class)
    cont_model = resnetme.ResNet(in_channels=hp.in_class + 1, out_channels=hp.out_class)
    BinaryModel = BinaryPlume3.FlowMaskBinaryClassificationModel()
    EmissionRateModel = EmissionRate2_4.EmissionRateModel()

    #设置多GPU并行训练
    model = torch.nn.DataParallel(model, device_ids=devicess)
    cont_model = torch.nn.DataParallel(cont_model, device_ids=devicess)
    BinaryModel = torch.nn.DataParallel(BinaryModel, device_ids=devicess)
    EmissionRateModel = torch.nn.DataParallel(EmissionRateModel, device_ids=devicess)

    #设置优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.init_lr)
    cont_optimizer = torch.optim.Adam(cont_model.parameters(), lr=hp.init_lr)
    Binary_optimizer = torch.optim.Adam(BinaryModel.parameters(), lr=0.001)
    EmissionRate_optimizer = torch.optim.Adam(EmissionRateModel.parameters(), lr=0.001)

    #设置学习率衰减
    scheduler = StepLR(optimizer, step_size=hp.scheduler_step_size, gamma=hp.scheduler_gamma)
    cont_scheduler = StepLR(cont_optimizer, step_size=hp.scheduler_step_size, gamma=hp.scheduler_gamma)
    Binary_scheduler = StepLR(Binary_optimizer, step_size=hp.scheduler_step_size, gamma=hp.scheduler_gamma)
    EmissionRate_scheduler = StepLR(EmissionRate_optimizer, step_size=hp.scheduler_step_size, gamma=hp.scheduler_gamma)


    if hp.ckpt is not None:
        print("load model:", hp.ckpt)
        print(os.path.join(hp.output_dir, hp.latest_checkpoint_file))

        #unet 模型加载模型参数和优化器参数
        ckpt = torch.load(
            os.path.join(hp.output_dir,"unet_"+hp.latest_checkpoint_file),
            map_location=lambda storage, loc: storage,
        )
        model.load_state_dict(ckpt["model"])# 加载unet模型参数
        optimizer.load_state_dict(ckpt["optim"]) # 加载unet优化器参数
        for state in optimizer.state.values():#state有三个参数：'step','exp_avg','exp_avg_sq',都是张量
            for k, v in state.items():#循环这三个参数的key-value
                if torch.is_tensor(v):#检查value是否是张量
                    state[k] = v      #将value保持原样，即不转换为cuda类型，不改变cpu或者gpu运算位置

        #resnet 模型加载模型参数和优化器参数
        cont_ckpt = torch.load(
            os.path.join(hp.output_dir, "cont_" + hp.latest_checkpoint_file),
            map_location=lambda storage, loc: storage,
        )
        cont_model.load_state_dict(cont_ckpt["cont_model"])# 加载resnet模型参数
        cont_optimizer.load_state_dict(cont_ckpt["cont_optim"])# 加载resnet优化器参数
        for cont_state in cont_optimizer.state.values():
            for k, v in cont_state.items():
                if torch.is_tensor(v):
                    cont_state[k] = v

        #二值化模型加载模型参数和优化器参数
        Binary_ckpt = torch.load(
            os.path.join(hp.output_dir, "Binary_" + hp.latest_checkpoint_file),
            map_location=lambda storage, loc: storage,
        )
        BinaryModel.load_state_dict(Binary_ckpt["BinaryModel"])# 加载二值化模型参数
        Binary_optimizer.load_state_dict(Binary_ckpt["Binary_optim"])# 加载二值化优化器参数
        for Binary_state in Binary_optimizer.state.values():
            for k, v in Binary_state.items():
                if torch.is_tensor(v):
                    Binary_state[k] = v

        #排放率模型加载模型参数和优化器参数
        EmissionRate_ckpt = torch.load(
            os.path.join(hp.output_dir, "EmissionRate_" + hp.latest_checkpoint_file),
            map_location=lambda storage, loc: storage,
        )
        EmissionRateModel.load_state_dict(EmissionRate_ckpt["EmissionRateModel"]) # 加载排放率模型参数
        EmissionRate_optimizer.load_state_dict(EmissionRate_ckpt["EmissionRate_optim"]) # 加载排放率优化器参数

        for EmissionRate_state in EmissionRate_optimizer.state.values():
            for k, v in EmissionRate_state.items():
                if torch.is_tensor(v):
                    EmissionRate_state[k] = v

        # scheduler.load_state_dict(ckpt["scheduler"])
        elapsed_epochs = ckpt["epoch"]#加载已经训练的epoch数
    else:
        elapsed_epochs = 0


    #设置损失函数
    criterion_bce = nn.BCEWithLogitsLoss() #unet损失函数
    criterion_mse = nn.MSELoss() #resnet损失函数
    Binary_loss = nn.BCELoss() #二值化损失函数
    emission_loss_func = nn.L1Loss()#排放率损失函数，采用绝对误差损失函数

    # 创建tensorboard记录器
    # writer = SummaryWriter(hp.output_dir)

    dataset = XCh4Dataset(source_train_dir, label_train_dir, bin_label_train_dir, emission_label_train_dir)#实例化训练数据集
    #切分训练集和验证集，75%训练集，25%验证集
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, (
        int(len(dataset) * 0.75), len(dataset) - int(len(dataset) * 0.75)))
    #实例化训练集和验证集的DataLoader，设置批次数据量
    train_loader = DataLoader(
        train_dataset, batch_size=hp.batch_size, shuffle=True, pin_memory=True, drop_last=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=hp.batch_size, shuffle=True, pin_memory=True, drop_last=True
    )


    #设置剩余训练epoch数，用总epoch数减去已经训练的epoch数
    epochs = hp.total_epochs - elapsed_epochs
    #设置训练迭代次数，len(train_loader)表示每个epoch中有几个批次，epochs表示总训练轮数，相乘得出所有的批次数
    iteration = elapsed_epochs * len(train_loader)

    #记录训练过程中的loss和acc
    Unet_train_loss, cont_train_loss, bin_train_loss, emission_train_loss,emission_train_mape,Unet_train_acc, bin_train_acc = [], [], [], [], [], [], []
    Unet_valid_loss, cont_valid_loss, bin_valid_loss, emission_valid_loss,emission_valid_mape,Unet_valid_acc, bin_valid_acc = [], [], [], [], [], [], []

    epochs = hp.total_epochs - elapsed_epochs

    #训练过程
    for epoch in range(1, epochs + 1):
        print("Epoch {}/{}".format(epoch, epochs))
        print("-" * 20)

        for phase in ["train", "valid"]:
            if phase == "train":
                # 将模型设置为训练模式
                model.train(True)  # Set trainind mode = true
                cont_model.train(True)  # Set trainind mode = true
                BinaryModel.train(True)  # Set trainind mode = true
                EmissionRateModel.train(True)  # Set trainind mode = true
                dataloader = train_loader #训练集
            else:
                model.train(False)  # Set model to evaluate mode
                cont_model.train(False)  # Set model to evaluate mode
                BinaryModel.train(False)  # Set model to evaluate mode
                EmissionRateModel.train(False)  # Set model to evaluate mode
                dataloader = valid_loader #验证集

            epoch += elapsed_epochs #已经训练的轮数


            #初始化每个epoch的loss和acc
            running_loss = 0.0 #unet误差
            cont_running_loss = 0.0 #resnet误差
            bin_running_loss = 0.0 #二值化误差
            emission_running_loss = 0.0 #排放率平均绝对误差
            emission_mape = 0.0 #排放率平均百分比误差
            #分类问题初始化准确率
            unet_running_acc = 0.0 #unet平均准确率
            bin_running_acc = 0.0 #二值化平均准确率



            for image, label1, label2, label3, label4 in dataloader:
                image = image.type(torch.FloatTensor)  # 输入图像torch.Size([16, 13, 80, 80])
                label1 = label1.type(torch.FloatTensor)  # unet标签torch.Size([16, 80, 80])
                label2 = label2.type(torch.FloatTensor)  # resnet标签torch.Size([16, 80, 80])
                label3 = label3.type(torch.FloatTensor)  # 二值化标签torch.Size([16,])
                label4 = label4.type(torch.FloatTensor)  # 排放率标签torch.Size([16,])
                #处理标签扩充维度
                label1 = torch.unsqueeze(label1, 1)  # torch.Size([16, 1, 80, 80]),为标签增加通道维度
                label2 = torch.unsqueeze(label2, 1)  # torch.Size([16, 1, 80, 80]),为标签增加通道维度
                label3 = label3.unsqueeze(1) # 二值化标签增加通道维度，由(16, )变为(16, 1)
                label4 = label4.unsqueeze(1)  # 排放率标签增加通道维度，由(16, )变为(16, 1)

                # 将模型参数的梯度清零。在每次进行反向传播计算梯度之前，需要将之前的梯度清零。如果不这样做，梯度会累积，导致训练不稳定或结果不正确。
                optimizer.zero_grad()
                cont_optimizer.zero_grad()
                Binary_optimizer.zero_grad()
                EmissionRate_optimizer.zero_grad()



                # 模块1：unet
                unet_outputs = model(image) #第一个模型羽流掩码预测输出


                # 输出的结果是sigmoid函数，范围是0-1，需要将大于0.5的置为1，小于等于0.5的置为0
                unet_loss = criterion_bce(unet_outputs, label1)
                unet_loss.backward()

                sigmoid = nn.Sigmoid()
                unet_outputs = sigmoid(unet_outputs)

                # 在计算梯度时，变量不能进行原地（in-place）操作，并且要保留原来的梯度，所以不能先进行二值化操作，再进行反向传播。
                unet_outputs = (unet_outputs > 0.5).float()

                print(unet_outputs)



                dice, unet_acc, unet_precision, recall, unet_jaccard, unet_f1 = metrics_01(label1.cpu(),unet_outputs.cpu())

                print('unet_precision:', unet_precision, 'unet_recall:', recall, 'unet_f1:', unet_f1)


                # 模块2：resnet
                image_for_resnet = image.detach()
                cont_outputs = cont_model(torch.cat([image_for_resnet, unet_outputs.detach()], dim=1)) #第二个模型甲烷浓度预测输出
                cont_loss = criterion_mse(cont_outputs, label2)
                # cont_loss.requires_grad_(True)
                cont_loss.backward()



                # 模块3：二值化模型
                image_for_bin = image.detach()
                unet_outputs_for_bin = unet_outputs.detach()
                cont_outputs_for_bin = cont_outputs.detach()
                bin_inputs = torch.cat([image_for_bin, unet_outputs_for_bin, cont_outputs_for_bin], dim=1) #拼接二分类模型输入的张量

                BinaryOut = BinaryModel(bin_inputs) #二分类模型输出
                BinaryOut = BinaryOut.clone()
                BinaryOut[BinaryOut > 0] = 1
                BinaryOut[BinaryOut <= 0] = 0

                bin_loss = Binary_loss(BinaryOut, label3)
                bin_loss.backward()



                #模块4：甲烷排放率模型
                #处理输入张量并拼接
                image_for_emission = image.detach()
                unet_outputs_for_emission = unet_outputs.detach()
                cont_outputs_for_emission = cont_outputs.detach()
                bin_outputs_for_emission = BinaryOut.detach()
                bin_outputs_for_emission = bin_outputs_for_emission.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 80, 80)#扩展维度
                emission_inputs = torch.cat([image_for_emission, unet_outputs_for_emission, cont_outputs_for_emission, bin_outputs_for_emission], dim=1)

                EmissionRateOut = EmissionRateModel(emission_inputs)
                # print(EmissionRateOut)
                # print(label4)
                emission_loss = emission_loss_func(EmissionRateOut, label4)#计算平均绝对误差
                # print(emission_loss)
                em_mape = mape_train(label4, EmissionRateOut)#计算平均百分比误差
                # print("排放率平均百分比误差 (MAPE):", em_mape.item())
                # print("emission_loss:", emission_loss.item())
                emission_loss.backward()


                # 更新参数
                optimizer.step()
                cont_optimizer.step()
                Binary_optimizer.step()
                EmissionRate_optimizer.step()

                '''计算评价指标,这里的评价指标都是算的当前批次的一个值（比如评价结果的均值）
                ，乘以batch_size就将结果扩展到整个批次上（一个批次的16个值都有相同的指标，
                再相加，就等于给一个epoch的每个样本都计算一次指标，最后再除以一个epoch的
                样本总数（batch_size*len(train_loader)））'''

                unat_acc = acc_metric(unet_outputs, label1) #计算unet平均准确率
                unet_running_acc += unat_acc * train_loader.batch_size #unet累计准确率
                bin_running_acc += (BinaryOut == label3).sum().item() #计算二值化模型准确值（16个0或1相加），，这里已经将所有正确的值加起来了，所以不需要再乘以batch_size

                running_loss += unet_loss.detach() * train_loader.batch_size #unet累计误差
                cont_running_loss += cont_loss.detach() * train_loader.batch_size #resnet累计误差
                bin_running_loss += bin_loss.detach() * train_loader.batch_size #二值化模型累计误差
                emission_running_loss += emission_loss.detach() * train_loader.batch_size #排放率模型累计误差
                emission_mape += em_mape.detach() * train_loader.batch_size #排放率模型累计平均百分比误差

                unet_false_positive_rate, unet_false_negtive_rate, unet_dice = metric(label1.cpu(), unet_outputs.cpu())

                iteration += 1 #总迭代次数+1（总批次数）

                # 将训练过程中的loss和acc记录到tensorboard中
                # if phase == "train":
                    # writer.add_scalar("Training/Unet_Loss", unet_loss.item(), iteration)
                    # writer.add_scalar("Training/cont_Loss", cont_loss.item(), iteration)
                    # writer.add_scalar("Training/Binary_Loss", bin_loss.item(), iteration)
                    # writer.add_scalar("Training/Emission_Loss", emission_loss.item(), iteration)
                    # writer.add_scalar("Training/Emission_mape", em_mape.item(), iteration)
                    #
                    #
                    # # writer.add_scalar("Training/Unet_fp_rate", unet_false_positive_rate, iteration)
                    # # writer.add_scalar("Training/Unet_fn_rate", unet_false_negtive_rate, iteration)
                    # # writer.add_scalar("Training/Unet_dice", unet_dice, iteration)
                # else:
                    # writer.add_scalar("Validing/Unet_Loss", unet_loss.item(), iteration)
                    # writer.add_scalar("Validing/cont_Loss", cont_loss.item(), iteration)
                    # writer.add_scalar("Validing/Binary_Loss", bin_loss.item(), iteration)
                    # writer.add_scalar("Validing/Emission_Loss", emission_loss.item(), iteration)
                    # writer.add_scalar("Validing/Emission_mape", em_mape.item(), iteration)
                    #
                    #
                    # # writer.add_scalar("Validing/Unet_fp_rate", unet_false_positive_rate, iteration)
                    # # writer.add_scalar("Validing/Unet_fn_rate", unet_false_negtive_rate, iteration)
                    # # writer.add_scalar("Validing/Unet_dice", unet_dice, iteration)



            if phase == "train":
                dataset_len = len(train_loader.dataset)
            else:
                dataset_len = len(valid_loader.dataset)

            # running_loss是累计准确率的，所以要除以dataset_len
            unet_epoch_loss = running_loss / dataset_len
            cont_epoch_loss = cont_running_loss / dataset_len
            bin_epoch_loss = bin_running_loss / dataset_len
            emission_epoch_loss = emission_running_loss / dataset_len
            emission_epoch_mape = emission_mape / dataset_len

            unet_epoch_acc = unet_running_acc / dataset_len
            bin_epoch_acc = bin_running_acc / dataset_len


            print("-" * 10)
            print("{} Unet_Loss: {:.6f} Unet_acc: {}".format(phase, unet_epoch_loss, unet_epoch_acc))
            print("{} cont_Loss: {:.6f}".format(phase, cont_epoch_loss))
            print("{} binary_loss: {:.6f} binary_acc: {}".format(phase, bin_epoch_loss, bin_epoch_acc))
            print("{} emission_loss: {:.6f} emission_mape: {:.6f}".format(phase, emission_epoch_loss, emission_epoch_mape))
            print("-" * 10)


            if phase == "train":
                Unet_train_loss.append(unet_epoch_loss)
                cont_train_loss.append(cont_epoch_loss)
                bin_train_loss.append(bin_epoch_loss)
                emission_train_loss.append(emission_epoch_loss)
                emission_train_mape.append(emission_epoch_mape)
                Unet_train_acc.append(unet_epoch_acc)
                bin_train_acc.append(bin_epoch_acc)
            else:
                Unet_valid_loss.append(unet_epoch_loss)
                cont_valid_loss.append(cont_epoch_loss)
                bin_valid_loss.append(bin_epoch_loss)
                emission_valid_loss.append(emission_epoch_loss)
                emission_valid_mape.append(emission_epoch_mape)
                Unet_valid_acc.append(unet_epoch_acc)
                bin_valid_acc.append(bin_epoch_acc)

        # writer.add_scalar("Unet_Train loss", Unet_train_loss[-1], epoch - 1)
        # writer.add_scalar("Unet_Train acc", Unet_train_acc[-1], epoch - 1)
        # writer.add_scalar("cont_Train loss", cont_train_loss[-1], epoch - 1)
        # writer.add_scalar("Binary_Train loss", bin_train_loss[-1], epoch - 1)
        # writer.add_scalar("Binary_Train acc", bin_train_acc[-1], epoch - 1)
        # writer.add_scalar("Emission_Train loss", emission_train_loss[-1], epoch - 1)
        # writer.add_scalar("Emission_Train mape", emission_train_mape[-1], epoch - 1)
        # writer.add_scalar("Unet_Valid loss", Unet_valid_loss[-1], epoch - 1)
        # writer.add_scalar("Unet_Valid acc", Unet_valid_acc[-1], epoch - 1)
        # writer.add_scalar("cont_Valid loss", cont_valid_loss[-1], epoch - 1)
        # writer.add_scalar("Binary_Valid loss", bin_valid_loss[-1], epoch - 1)
        # writer.add_scalar("Binary_Valid acc", bin_valid_acc[-1], epoch - 1)
        # writer.add_scalar("Emission_Valid loss", emission_valid_loss[-1], epoch - 1)
        # writer.add_scalar("Emission_Valid mape", emission_valid_mape[-1], epoch - 1)


        scheduler.step()
        cont_scheduler.step()
        Binary_scheduler.step()
        EmissionRate_scheduler.step()

        # Store latest checkpoint in each epoch
        torch.save(
            {
                "model": model.state_dict(),
                "optim": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
            },
            os.path.join(hp.output_dir,"unet_" + hp.latest_checkpoint_file),
        )
        torch.save(
            {
                "cont_model": cont_model.state_dict(),
                "cont_optim": cont_optimizer.state_dict(),
                "cont_scheduler": cont_optimizer.state_dict(),
                "epoch": epoch,
            },
            os.path.join(hp.output_dir, "cont_" + hp.latest_checkpoint_file),
        )
        torch.save(
            {
                "BinaryModel": BinaryModel.state_dict(),
                "Binary_optim": Binary_optimizer.state_dict(),
                "Binary_scheduler": Binary_scheduler.state_dict(),
                "epoch": epoch,
            },
            os.path.join(hp.output_dir, "Binary_" + hp.latest_checkpoint_file),
        )
        torch.save(
            {
                "EmissionRateModel": EmissionRateModel.state_dict(),
                "EmissionRate_optim": EmissionRate_optimizer.state_dict(),
                "EmissionRate_scheduler": EmissionRate_scheduler.state_dict(),
                "epoch": epoch,
            },
            os.path.join(hp.output_dir, "EmissionRate_" + hp.latest_checkpoint_file),
        )


        # Save checkpoint
        if epoch % hp.epochs_per_checkpoint == 0:#每隔一定epoch保存一次模型
            torch.save(
                {
                    "model": model.state_dict(),
                    "optim": optimizer.state_dict(),
                    "epoch": epoch,
                },
                os.path.join(hp.output_dir, f"unet_checkpoint_{epoch:04d}.pt"),
            )
            torch.save(
                {
                    "cont_model": cont_model.state_dict(),
                    "cont_optim": cont_optimizer.state_dict(),
                    "epoch": epoch,
                },
                os.path.join(hp.output_dir, f"cont_checkpoint_{epoch:04d}.pt"),
            )
            torch.save(
                {
                    "BinaryModel": BinaryModel.state_dict(),
                    "Binary_optim": Binary_optimizer.state_dict(),
                    "epoch": epoch,
                },
                os.path.join(hp.output_dir, f"Binary_checkpoint_{epoch:04d}.pt"),
            )
            torch.save(
                {
                    "EmissionRateModel": EmissionRateModel.state_dict(),
                    "EmissionRate_optim": EmissionRate_optimizer.state_dict(),
                    "epoch": epoch,
                },
                os.path.join(hp.output_dir, f"EmissionRate_checkpoint_{epoch:04d}.pt"),
            )


    time_elapsed = time.time() - start
    print("Training complete in {:.0f}m {:.0f}s".format(time_elapsed // 60, time_elapsed % 60))
    # writer.close()




if __name__ == "__main__":
    if hp.train_or_test == "train":
        train()

