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

        self.cls_token = nn.Parameter(torch.randn(1,1,embed_dim),requires_grad=True)#头部补充一个分类标记，随机初始化，学习参数，最后要总结为一个类别的判断
        self.position_embedding = nn.Parameter(torch.randn(size=(1,num_patches+1,embed_dim)),requires_grad=True)#位置编码，+1是因为加入了一个头部的分类标记
        self.dropout = nn.Dropout(p=dropout)

    def forward(self,x):
        cls_token = self.cls_token.expand(x.shape[0],-1,-1)#加入了头部的分类标记，标记的第一个维度变成了batch_size，第二、第三个维度不变
        x = self.patcher(x).permute(0,2,1)
        #原始尺寸：(batch_size,embed_dim,height,width)
        #经过patcher之后：(batch_size,height*width,embed_dim)
        #经过permute之后：(batch_size,embed_dim,height*width)
        #调换维度的作用：cls_token 和 x 会在 dim=1 上进行拼接，拼接后再加上位置编码 position_embedding。因此，x 的维度需要调整为与 cls_token 和 position_embedding 一致，即 (batch_size, num_patches+1, embed_dim)。
        x = torch.cat((cls_token,x),dim=1)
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

        return x



if __name__ == '__main__':
    # 超参数
    batch_size = 4
    in_channels = 13
    patch_size = 8
    embed_dim = 512
    num_patches = (128 // patch_size) * (128 // patch_size)  # 假设输入图片大小是32x32
    dropout = 0.1
    num_heads = 8
    ff_dim = 2048

    # 创建模型实例
    patch_embedding = PatchEmbedding(in_channels, patch_size, embed_dim, num_patches, dropout)
    transformer_block = TransformerBlock(embed_dim, num_heads, ff_dim)

    # 模拟输入数据
    x = torch.randn(batch_size, in_channels, 128, 128)
    print(f"输入形状: {x.shape}")  # 假设输入图片大小是128*128，则输入形状为 (batch_size, in_channels, 128, 128)

    # 通过 Patch Embedding
    x_embedded = patch_embedding(x)
    print(f"Patch Embedding 输出形状: {x_embedded.shape}")  # 应输出: (batch_size, num_patches + 1, embed_dim)

    # 通过 Transformer Block
    x_transformed = transformer_block(x_embedded)
    print(f"Transformer Block 输出形状: {x_transformed.shape}")  # 应输出: (batch_size, num_patches + 1, embed_dim)



# class EncoderBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, num_heads, ff_dim):
#         super(EncoderBlock, self).__init__()
#         self.upsample = nn.Sequential(
#             nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True)
#         )
#
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True)
#         )
#
#     def forward(self, x):
#         x = self.upsample(x)
#         x = self.conv1(x)
#         return x
#
#
# class Encoder(nn.Module):
#     def __init__(self, in_channels, out_channels, num_heads, ff_dim):
#         super(Encoder, self).__init__()
#         self.conv_blocks1 = nn.Sequential(
#             EncoderBlock(in_channels, out_channels, num_heads, ff_dim),
#             EncoderBlock(out_channels, out_channels, num_heads, ff_dim),
#             EncoderBlock(out_channels, out_channels, num_heads, ff_dim)
#         )
