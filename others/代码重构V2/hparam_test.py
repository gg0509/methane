import os


class hparams:
    # train_or_test = "train"
    train_or_test = "test"
    debug = False
    mode = "2d"  # '2d or '3d'
    in_class = 13
    out_class = 1
    aug = None
    #用于指定程序输出文件的存储目录,测试文件从训练结果的输出文件中导入模型参数
    output_dir = "logs/unetme_cont_split_v2"

    latest_checkpoint_file = "checkpoint_latest.pt"
    # ckpt = None
    ckpt = "checkpoint_latest.pt"


    total_epochs = 1000
    epochs_per_checkpoint = 20
    batch_size = 16
    init_lr = 0.001
    scheduer_step_size = 20
    scheduer_gamma = 0.8



    fold_arch = "*.tiff"

    save_arch = ".png"

    source_train_dir = "dataset/train/images" #训练集图像路径
    label_train_dir = "dataset/train/labels" #训练集unet标签路径
    bin_label_train_dir = "dataset/train/bin_label" #训练集二值标签路径
    emission_label_train_dir = "dataset/train/emission_label" #训练集排放率标签路径
    source_test_dir = "dataset/input/input_img" #测试集图像路径
    label_test_dir = "dataset/input/input_label" #测试集unet标签路径
    bin_label_test_dir = "dataset/input/input_bin_label" #测试集二值标签路径
    emission_label_test_dir = "dataset/input/input_emission_label" #测试集排放率标签路径

    output_dir_test = "results/result6"
    # output_dir_test = "test/predicts"

