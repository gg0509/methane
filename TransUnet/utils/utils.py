import torch
import numpy as np
import copy

class EpochCallback:
    end_training = False #标记是否结束训练
    not_improved_epoch = 0 #记录连续多少个epoch没有提升
    monitor_value_train = np.inf #记录监控指标的最佳值
    monitor_value_test = np.inf

    def __init__(self,model_name,total_epoch_num,model,optimizer,monitor=None,patience=None):
        if isinstance(model_name,str):
            model_name = [model_name]
            model = [model]
            optimizer = [optimizer]

        self.model_name = model_name
        self.total_epoch_num = total_epoch_num
        self.monitor = monitor
        self.patience = patience
        self.model = model
        self.optimizer = optimizer

    def __save_model(self):
        for m_name,m,opt in zip(self.model_name,self.model,self.optimizer):
            torch.save({'model_state_dict':m.state_dict(),
                        'optimizer_state_dict':opt.state_dict()},
                       m_name)

            print()
            print(f'Model saved to {m_name}')

    def epoch_end(self, epoch_num,hash):
        # hash是一个字典，包含了监控指标的值（损失值）
        epoch_end_str = f'Epoch {epoch_num}/{self.total_epoch_num} - '
        for name, value in hash.items():
            epoch_end_str += f'{name}:{round(value,4)}'

        print(epoch_end_str)

        if self.monitor is None:
            self.__save_model()
        # elif hash[self.monitor] < self.monitor_value:
        #     print(f'{self.monitor} decreased from {round(self.monitor_value, 4)} to {round(hash[self.monitor], 4)}')
        #
        #     self.not_improved_epoch = 0
        #     self.monitor_value = hash[self.monitor]
        #     self.__save_model()
        #
        # else:
        #     print(f'{self.monitor} did not decrease from {round(self.monitor_value,4)}, model did not save!')
        #
        #     self.not_improved_epoch += 1
        #     if self.patience is not None and self.not_improved_epoch >= self.patience:
        #         print("Training was stopped by callback!")
        #         self.end_training =True

        else:
            train_loss = 'loss'
            test_loss = 'test_loss'

            print(f'last {train_loss} : {round(self.monitor_value_train, 4)}')
            print(f'current {train_loss} : {round(hash[train_loss], 4)}')
            self.monitor_value_train = hash[train_loss]

            print(f'last {test_loss} : {round(self.monitor_value_test, 4)}')
            print(f'current {self.monitor} : {round(hash[test_loss], 4)}')
            self.monitor_value_test = hash[test_loss]

            self.__save_model()




def metrics_01(gt, pred):
    # print(f'---------------------------pred{pred}')
    preds = pred.detach().numpy()  # unet模型输出的预测结果
    gts = gt.detach().numpy()  # unet模型的真实标签

    pred = preds.astype(int)  # float data does not support bit_and and bit_or
    gdth = gts.astype(int)  # float data does not support bit_and and bit_or
    fp_array = copy.deepcopy(pred)  # false positive array
    fn_array = copy.deepcopy(gdth)
    gdth_sum = np.sum(gdth)
    pred_sum = np.sum(pred)
    intersection = gdth & pred  # 求交集
    union = gdth | pred  # 求并集
    intersection_sum = np.count_nonzero(intersection)  # 交集的非零元素个数
    union_sum = np.count_nonzero(union)  # 并集的非零元素个数

    tp_array = intersection

    tmp = pred - gdth
    fp_array[tmp < 1] = 0

    tmp2 = gdth - pred
    fn_array[tmp2 < 1] = 0

    tn_array = np.ones(gdth.shape) - union  # 真阴性

    tp, fp, fn, tn = np.sum(tp_array), np.sum(fp_array), np.sum(fn_array), np.sum(tn_array)

    smooth = 0.001
    precision = tp / (pred_sum + smooth)  # 在所有被预测为正样本的样本中，实际为正样本的比例。高精确率表示模型误标记的正样本（即假阳性FP）较少
    recall = tp / (gdth_sum + smooth)  # 召回率，表示在所有真实正样本中，模型能够正确识别出的比例

    acc = (tp + tn) / (tp + fp + fn + tn)  # 准确率，表示模型预测正确的正负样本的比例

    jaccard = intersection_sum / (
                union_sum + smooth)  # jaccard系数，表示真实正样本与预测正样本的交集与并集的比例，值越接近1表示模型的召回率与准确率都较高，值越接近0表示模型的召回率与准确率都较低
    dice = 2 * intersection_sum / (
                gdth_sum + pred_sum + smooth)  # dice系数，表示真实正样本与预测正样本的交集与并集的比例，值越接近1表示模型的分割精度较高，值越接近0表示模型的分割精度较低
    f1 = tp / (tp + 0.5 * (fp + fn) + smooth)  # f1系数，表示模型的精度和召回率的调和平均值，值越接近1表示模型的分割精度与召回率都较高，值越接近0表示模型的分割精度与召回率都较低

    return dice, acc, precision, recall, jaccard, f1


