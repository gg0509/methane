import copy
from pathlib import Path

import numpy as np
import torch

#求unet羽流预测模型的指标函数
def metric(gt,pred):
    preds = pred.detach().numpy() #unet模型输出的预测结果
    gts = gt.detach().numpy()  #unet模型的真实标签

    pred = preds.astype(int)  # 浮点数不支持与或运算，因此先转为整数
    gdth = gts.astype(int)  # 浮点数不支持与或运算，因此先转为整数
    fp_array = copy.deepcopy(pred)  # 将预测结果复制一份，作为假阳性数组
    fn_array = copy.deepcopy(gdth)  # 将真实标签复制一份，作为假阴性数组
    gdth_sum = np.sum(gdth)  # 真实标签的和
    pred_sum = np.sum(pred)  # 预测结果的和
    intersection = gdth & pred  # 真实标签与预测结果的交集
    union = gdth | pred  # 真实标签与预测结果的并集
    intersection_sum = np.count_nonzero(intersection)  # 交集的非零元素个数
    union_sum = np.count_nonzero(union)  # 并集的非零元素个数

    tp_array = intersection # 将交集赋值给真阳性数组

    tmp = pred - gdth  # 计算假阳性，即预测结果中有而真实标签中没有的元素，用预测结果减真实标签得到
    fp_array[tmp < 1] = 0 #当预测值为1，真实值为0，用预测值减去真实值后等于1，因此此时fp_array中值为1的位置，表示预测结果中有而真实标签中没有的元素，这种情况就是假阳性，其余位置为0

    tmp2 = gdth - pred  # 计算假阴性，即真实标签中有而预测结果中没有的元素，用真实标签减预测结果得到
    fn_array[tmp2 < 1] = 0 #当真实值为1，预测值为0，用真实值减去预测值后等于1，因此此时fn_array中值为1的位置，表示真实标签中有而预测结果中没有的元素，这种情况就是假阴性，其余位置为0

    tn_array = np.ones(gdth.shape) - union #计算的是真阴性（真阴性对应的位置计算后为1，其余位置为0），即预测结果与真实标签完全不一致的元素，用真实标签与预测结果的并集减去交集得到

    tp, fp, fn, tn = np.sum(tp_array), np.sum(fp_array), np.sum(fn_array), np.sum(tn_array)

    smooth = 0.001 #定义平滑系数

    false_positive_rate = fp / (fp + tn + smooth) #定义假阳性率
    false_negtive_rate = fn / (fn + tp + smooth) #定义假阴性率

    #定义dice系数，dice的作用是衡量两个集合的相似度，在图像分割领域，dice系数常用于评估模型的分割精度
    dice = 2 * intersection_sum / (gdth_sum + pred_sum + smooth) #定义dice系数，值越接近1意味着预测结果与真实标签越一致，而值越接近0则表示之间的相似性较低

    return false_positive_rate,false_negtive_rate,dice


#模型unet的准确率计算函数
def acc_metric(predb, yb):
    # predb.argmax(dim=1)查找通道维度上最大值索引，返回预测的类别（不同通道的最大值索引表示不同类别）
    #通过比较预测的类别和真实标签 yb，生成一个布尔张量，表示每个样本的预测是否正确。
    return (predb.argmax(dim=1) == yb).float().mean()


#排放率模型计算觉对百分比误差的函数
def mape_train(y_true, y_pred):

    # 将真实值和预测值转换为 float 类型，避免整数相除
    y_true = y_true.float()
    y_pred = y_pred.float()

    # 创建掩码：仅选择真实值不为0的样本
    valid_mask = y_true != 0
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]

    # 计算绝对百分比误差
    abs_percentage_error = torch.abs((y_true_valid - y_pred_valid) / y_true_valid)
    mape_value = torch.mean(abs_percentage_error)



    return mape_value


def mape_test(y_true, y_pred):



    # 将真实值和预测值转换为 float 类型，避免整数相除
    y_true = y_true.float()
    y_pred = y_pred.float()

    # 创建掩码：仅选择真实值不为0的样本
    valid_mask = y_true != 0
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]

    # 计算绝对百分比误差
    abs_percentage_error = torch.abs((y_true_valid - y_pred_valid) / y_true_valid)
    mape_value = torch.mean(abs_percentage_error)

    if mape_value.isnan():
        return 0



    return mape_value


def metrics_01(gt,pred):
    # print(f'---------------------------pred{pred}')
    preds = pred.detach().numpy() #unet模型输出的预测结果
    gts = gt.detach().numpy()  #unet模型的真实标签


    pred = preds.astype(int)  # float data does not support bit_and and bit_or
    gdth = gts.astype(int)  # float data does not support bit_and and bit_or
    fp_array = copy.deepcopy(pred)  #false positive array
    fn_array = copy.deepcopy(gdth)
    gdth_sum = np.sum(gdth)
    pred_sum = np.sum(pred)
    intersection = gdth & pred #求交集
    union = gdth | pred  #求并集
    intersection_sum = np.count_nonzero(intersection)  # 交集的非零元素个数
    union_sum = np.count_nonzero(union)  # 并集的非零元素个数

    tp_array = intersection


    tmp = pred - gdth
    fp_array[tmp < 1] = 0

    tmp2 = gdth - pred
    fn_array[tmp2 < 1] = 0


    tn_array = np.ones(gdth.shape) - union #真阴性

    tp, fp, fn, tn = np.sum(tp_array), np.sum(fp_array), np.sum(fn_array), np.sum(tn_array)

    smooth = 0.001
    precision = tp / (pred_sum + smooth) #在所有被预测为正样本的样本中，实际为正样本的比例。高精确率表示模型误标记的正样本（即假阳性FP）较少
    recall = tp / (gdth_sum + smooth)  # 召回率，表示在所有真实正样本中，模型能够正确识别出的比例

    acc = (tp + tn) / (tp + fp + fn + tn) #准确率，表示模型预测正确的正负样本的比例

    jaccard = intersection_sum / (union_sum + smooth) #jaccard系数，表示真实正样本与预测正样本的交集与并集的比例，值越接近1表示模型的召回率与准确率都较高，值越接近0表示模型的召回率与准确率都较低
    dice = 2 * intersection_sum / (gdth_sum + pred_sum + smooth) #dice系数，表示真实正样本与预测正样本的交集与并集的比例，值越接近1表示模型的分割精度较高，值越接近0表示模型的分割精度较低
    f1 = tp/ (tp + 0.5 * (fp + fn) + smooth) #f1系数，表示模型的精度和召回率的调和平均值，值越接近1表示模型的分割精度与召回率都较高，值越接近0表示模型的分割精度与召回率都较低

    return dice, acc, precision, recall, jaccard, f1



def metrics_cont(gt,pred):
    #计算的是预测值与真实值之间的绝对误差的平均值
    preds = pred.detach().numpy()
    gts = gt.detach().numpy()

    abs_diff = np.abs(preds - gts)
    num_elements = preds.size
    l1_loss = abs_diff.sum() / num_elements

    return 1-l1_loss
