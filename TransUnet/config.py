from easydict import EasyDict

cfg = EasyDict()
cfg.learning_rate = 1e-2
cfg.momentum = 0.9
cfg.weight_decay = 1e-4
cfg.batch_size = 16
cfg.epoch = 500
cfg.patience = 500


cfg.transunet = EasyDict()

cfg.transunet.batch_size = 16
cfg.transunet.in_channels = 13
cfg.transunet.out_channels = 512
cfg.transunet.patch_size = 8
cfg.transunet.embed_dim = 512
cfg.transunet.num_patches = (128 // cfg.transunet.patch_size) * (128 // cfg.transunet.patch_size)  # 假设输入图片大小是128*128
cfg.transunet.dropout = 0.1
cfg.transunet.num_heads = 8
cfg.transunet.ff_dim = 2048