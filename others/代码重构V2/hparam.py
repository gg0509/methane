class hparams:
    train_or_test = "train"
    # train_or_test = "test"
    debug = False
    mode = "2d"  # '2d or '3d'
    in_class = 13 #第一个模型输出的通道数
    out_class = 1 #输出的通道数
    # aug = None

    output_dir = "logs/unetme_cont_split_v2" #训练过程中的指标写入的指定输出目录
    latest_checkpoint_file = "checkpoint_latest.pt"   # train
    # latest_checkpoint_file = "checkpoint_0400.pt"     # test
    # ckpt = None #检查存储的训练模型节点文件
    ckpt = "checkpoint_latest.pt"


    # 超参数
    total_epochs = 1000
    # total_epochs = 200 #总训练轮数
    epochs_per_checkpoint = 20 #每隔多少轮保存一次模型节点文件
    batch_size = 16
    init_lr = 0.001 #初始学习率
    scheduler_step_size = 20 #学习率衰减步长
    scheduler_gamma = 0.8 #学习率衰减率



    fold_arch = "*.tiff"

    save_arch = ".png" #保存的图像格式

    source_train_dir = "dataset/train/images" #训练集图像路径
    label_train_dir = "dataset/train/labels" #训练集unet标签路径
    bin_label_train_dir = "dataset/train/bin_label" #训练集二值标签路径
    emission_label_train_dir = "dataset/train/emission_label" #训练集排放率标签路径
    source_test_dir = "dataset/test/images" #测试集图像路径
    label_test_dir = "dataset/test/labels" #测试集unet标签路径
    bin_label_test_dir = "dataset/test/bin_label" #测试集二值标签路径
    emission_label_test_dir = "dataset/test/emission_label" #测试集排放率标签路径



    output_dir_test = "results/unetme_cont_split" #结果图像路径
