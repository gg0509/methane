import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbedding(nn.Module):
    #输入通道数是13，patch_size是8，输出通道数embed_dim是512，num_patches是切分成patch的数量是256，dropout是dropout的概率
    def __init__(self,in_channels,patch_size,embed_dim,num_patches,dropout):
        super(PatchEmbedding,self).__init__()
        self.patcher = nn.Sequential(
            nn.Conv2d(in_channels=in_channels,out_channels=embed_dim,kernel_size=patch_size,stride=patch_size),
            nn.Flatten(2)
        )

        self.position_embedding = nn.Parameter(torch.randn(size=(1,num_patches,embed_dim)),requires_grad=True)#位置编码，+1是因为加入了一个头部的分类标记
        self.dropout = nn.Dropout(p=dropout)

    def forward(self,x):
        x = self.patcher(x).permute(0,2,1)
        #原始尺寸：(batch_size,embed_dim,height,width)
        #经过patcher之后：(batch_size,height*width,embed_dim)
        #经过permute之后：(batch_size,embed_dim,height*width)
        #调换维度的作用：cls_token 和 x 会在 dim=1 上进行拼接，拼接后再加上位置编码 position_embedding。因此，x 的维度需要调整为与 cls_token 和 position_embedding 一致，即 (batch_size, num_patches+1, embed_dim)。
        x = x + self.position_embedding
        x = self.dropout(x)
        return x
    #输出：(batch_size, num_patches+1, embed_dim)->（batch_size,14,512）

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, ff_dim):#embedding_dim：输入的维度，num_heads：多头注意力的头数，ff_dim：前馈网络的维度
        super(TransformerBlock, self).__init__()

        # 多头自注意力层
        # 输入：(batch_size, seq_len, embedding_dim)
        # 输出：(batch_size, seq_len, embedding_dim)
        self.multi_head_attention = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads)

        # 前馈网络（Dense Layers）
        self.fc1 = nn.Linear(embedding_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embedding_dim)

        # 归一化层
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

        # Dropout层（通常用于避免过拟合）
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x: (batch_size, seq_len, embedding_dim)

        # 多头自注意力
        attn_output, _ = self.multi_head_attention(x, x, x)
        # normalization
        x = self.layer_norm1(x + self.dropout(attn_output))  # 残差连接 + LayerNorm

        # 前馈网络
        # 全连接层
        ff_output = F.relu(self.fc1(x))
        ff_output = self.fc2(ff_output)
        # normalization
        x = self.layer_norm2(x + self.dropout(ff_output))  # 残差连接 + LayerNorm

        # # 确保数据是连续存储的
        # x = x.contiguous()

        return x


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv1 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv1(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, ff_dim,patch_size,num_patches,embed_dim,dropout):
        super(Encoder, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(13, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.patch_embedding = PatchEmbedding(in_channels, patch_size, embed_dim, num_patches, dropout)
        self.transformer_blocks = TransformerBlock(embed_dim, num_heads, ff_dim)


        self.conv_pre = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, stride=2, padding=1)

        self.encoderBlock1 = nn.Sequential(
            EncoderBlock(512, 128),
            EncoderBlock(128, 128),
            EncoderBlock(128, 128)
        )
        self.encoderBlock2 = nn.Sequential(
            EncoderBlock(512, 256),
            EncoderBlock(256, 256),
        )
        self.encoderBlock3 = nn.Sequential(
            EncoderBlock(512, 512)
        )

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        x0 = self.conv1(x)
        x0 = self.conv2(x0)


        x = self.patch_embedding(x)
        x1 = self.transformer_blocks(x)
        x1a = x1.view(x1.shape[0], 16, 16, x1.shape[-1]).permute(0, 3, 1, 2)
        x1a = self.conv_pre(x1a)
        x1a = self.encoderBlock1(x1a)

        x2 = self.transformer_blocks(x1)
        x2a = x2.view(x2.shape[0], 16, 16, x2.shape[-1]).permute(0, 3, 1, 2)
        x2a = self.conv_pre(x2a)
        x2a = self.encoderBlock2(x2a)

        x3 = self.transformer_blocks(x2)
        x3a = x3.view(x3.shape[0], 16, 16, x3.shape[-1]).permute(0, 3, 1, 2)
        x3a = self.conv_pre(x3a)
        x3a = self.encoderBlock3(x3a)

        x4 = self.transformer_blocks(x3)
        x4 = x4.view(x4.shape[0], 16, 16, x4.shape[-1]).permute(0, 3, 1, 2)
        x4 = self.conv_pre(x4)
        x4 = self.upsample(x4)

        return x0, x1a, x2a, x3a, x4

class DecoderBlock(nn.Module):
    def __init__(self, in_channels,idx):
        super(DecoderBlock, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels//2),
            nn.ReLU(inplace=True)
        )

        if idx != 4:
            in_channels = in_channels//2
            self.conv2 = nn.Sequential(
                nn.Conv2d(in_channels, in_channels//2, kernel_size=3, padding=1),
                nn.BatchNorm2d(in_channels//2),
                nn.ReLU(inplace=True)
            )
        else:
            self.conv2 = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )

    def forward(self, x,x_cat):
        #将x和x_cat拼接起来
        x = torch.cat((x,x_cat),dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, ff_dim,patch_size,num_patches,embed_dim,dropout):
        super(Decoder, self).__init__()

        self.decoderBlock1 = DecoderBlock(1024, 1)
        self.decoderBlock2 = DecoderBlock(512, 2)
        self.decoderBlock3 = DecoderBlock(256, 3)
        self.decoderBlock4 = DecoderBlock(128, 4)
        self.upsample1 = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.upsample3 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.conv1 = nn.Sequential(
            nn.Conv2d(64, 1, kernel_size=1),
            # nn.Sigmoid()
        )


    def forward(self, x0, x1a, x2a, x3a, x4):
        x = self.decoderBlock1(x4,x3a)
        x = self.upsample1(x)
        x = self.decoderBlock2(x,x2a)
        x = self.upsample2(x)
        x = self.decoderBlock3(x,x1a)
        x = self.upsample3(x)
        x = self.decoderBlock4(x,x0)
        x = self.conv1(x)
        return x


class MethaneNet(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, ff_dim,patch_size,num_patches,embed_dim,dropout):
        super(MethaneNet, self).__init__()

        self.encoder = Encoder(in_channels, out_channels, num_heads, ff_dim, patch_size, num_patches, embed_dim, dropout)
        self.decoder = Decoder(out_channels, out_channels, num_heads, ff_dim, patch_size, num_patches, embed_dim, dropout)

    def forward(self, x):
        x0, x1, x2, x3, x4 = self.encoder(x)
        # print(x0.shape, x1.shape, x2.shape, x3.shape, x4.shape)
        x = self.decoder(x0, x1, x2, x3, x4)
        return x




if __name__ == '__main__':
    # 超参数
    batch_size = 4
    in_channels = 13
    out_channels = 512
    patch_size = 8
    embed_dim = 512
    num_patches = (128 // patch_size) * (128 // patch_size)  # 假设输入图片大小是128*128
    dropout = 0.1
    num_heads = 8
    ff_dim = 2048

    # 创建模型实例
    methaneNet = MethaneNet(in_channels, out_channels, num_heads, ff_dim, patch_size, num_patches, embed_dim, dropout)

    # 模拟输入数据
    x = torch.randn(batch_size, in_channels, 128, 128)
    print(f"输入形状: {x.shape}")  # 假设输入图片大小是128*128，则输入形状为 (batch_size, in_channels, 128, 128)

    # 前向传播
    y = methaneNet(x)
    print(f"输出形状: {y.shape}")  # 输出形状为 (batch_size, 1, 128, 128)

