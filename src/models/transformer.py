"""
Transformer模型
Transformer Models

用于捕获长程电子-光子相互作用
For capturing long-range electron-photon interactions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
import math


class PositionalEncoding(nn.Module):
    """
    位置编码
    Positional Encoding

    将原子的3D位置信息编码为特征
    Encodes 3D atomic positions into features
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                            (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
        -----------
        x : torch.Tensor
            输入特征 [batch_size, seq_len, d_model]

        Returns:
        --------
        output : torch.Tensor
            加入位置编码后的特征
        """
        x = x + self.pe[:, :x.size(1), :]
        return x


class Spatial3DEncoding(nn.Module):
    """
    3D空间位置编码
    3D Spatial Position Encoding

    专门用于编码原子的3D空间位置
    Specifically for encoding 3D spatial positions of atoms
    """

    def __init__(self, d_model: int, num_fourier_features: int = 32):
        super().__init__()
        self.d_model = d_model
        self.num_fourier_features = num_fourier_features

        # 傅里叶特征的随机频率
        self.B = nn.Parameter(
            torch.randn(3, num_fourier_features) * 10.0,
            requires_grad=False
        )

        # 将傅里叶特征映射到d_model维度
        self.pos_mlp = nn.Sequential(
            nn.Linear(num_fourier_features * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
        -----------
        positions : torch.Tensor
            3D位置 [batch_size, num_atoms, 3]

        Returns:
        --------
        encoding : torch.Tensor
            位置编码 [batch_size, num_atoms, d_model]
        """
        # 傅里叶特征
        # positions: [B, N, 3], B: [3, F]
        pos_proj = torch.matmul(positions, self.B)  # [B, N, F]

        # 使用sin和cos
        fourier_features = torch.cat([
            torch.sin(2 * np.pi * pos_proj),
            torch.cos(2 * np.pi * pos_proj)
        ], dim=-1)  # [B, N, 2F]

        # MLP映射
        encoding = self.pos_mlp(fourier_features)

        return encoding


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    Multi-Head Attention Mechanism
    """

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self,
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Parameters:
        -----------
        query : torch.Tensor
            查询 [batch_size, seq_len, d_model]
        key : torch.Tensor
            键 [batch_size, seq_len, d_model]
        value : torch.Tensor
            值 [batch_size, seq_len, d_model]
        mask : torch.Tensor, optional
            注意力掩码

        Returns:
        --------
        output : torch.Tensor
            注意力输出 [batch_size, seq_len, d_model]
        """
        batch_size = query.size(0)

        # 线性变换并分割为多头
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # 应用注意力
        context = torch.matmul(attention, V)

        # 合并多头
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        output = self.W_o(context)

        return output


class TransformerEncoderLayer(nn.Module):
    """
    Transformer编码器层
    Transformer Encoder Layer
    """

    def __init__(self,
                 d_model: int,
                 num_heads: int = 8,
                 d_ff: int = 2048,
                 dropout: float = 0.1):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Parameters:
        -----------
        x : torch.Tensor
            输入 [batch_size, seq_len, d_model]
        mask : torch.Tensor, optional
            注意力掩码

        Returns:
        --------
        output : torch.Tensor
            输出 [batch_size, seq_len, d_model]
        """
        # 多头注意力 + 残差连接 + 层归一化
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


class ElectronPhotonTransformer(nn.Module):
    """
    电子-光子相互作用的Transformer模型
    Transformer Model for Electron-Photon Interactions

    捕获长程相互作用和多体效应
    Captures long-range interactions and many-body effects
    """

    def __init__(self,
                 d_model: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 d_ff: int = 1024,
                 num_atom_types: int = 100,
                 output_dim: int = 1,
                 dropout: float = 0.1,
                 max_atoms: int = 500):
        """
        Parameters:
        -----------
        d_model : int
            模型维度
        num_heads : int
            注意力头数
        num_layers : int
            编码器层数
        d_ff : int
            前馈网络维度
        num_atom_types : int
            原子类型数量
        output_dim : int
            输出维度
        dropout : float
            Dropout率
        max_atoms : int
            最大原子数
        """
        super().__init__()

        self.d_model = d_model

        # 原子类型嵌入
        self.atom_embedding = nn.Embedding(num_atom_types, d_model)

        # 3D空间位置编码
        self.spatial_encoding = Spatial3DEncoding(d_model)

        # Transformer编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 输出层
        self.output_mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim),
        )

        # 池化层（用于全局特征）
        self.global_pool = nn.Linear(d_model, d_model)

    def forward(self,
                atom_types: torch.Tensor,
                positions: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Parameters:
        -----------
        atom_types : torch.Tensor
            原子类型 [batch_size, num_atoms]
        positions : torch.Tensor
            原子位置 [batch_size, num_atoms, 3]
        mask : torch.Tensor, optional
            填充掩码 [batch_size, num_atoms]

        Returns:
        --------
        output : torch.Tensor
            预测的光学性质 [batch_size, output_dim]
        """
        # 原子嵌入
        x = self.atom_embedding(atom_types)  # [B, N, D]

        # 添加空间位置编码
        pos_encoding = self.spatial_encoding(positions)
        x = x + pos_encoding

        # Transformer编码器
        for layer in self.encoder_layers:
            x = layer(x, mask)

        # 全局池化（平均所有原子的特征）
        if mask is not None:
            # 考虑掩码的平均池化
            mask_expanded = mask.unsqueeze(-1).expand_as(x)
            x_masked = x * mask_expanded
            x_pooled = x_masked.sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            x_pooled = x.mean(dim=1)  # [B, D]

        # 输出预测
        output = self.output_mlp(x_pooled)

        return output

    def predict_with_attention(self,
                              atom_types: torch.Tensor,
                              positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预测并返回注意力权重
        Predict and return attention weights

        用于可视化哪些原子对相互作用贡献最大
        For visualizing which atoms contribute most to interactions
        """
        self.eval()

        with torch.no_grad():
            # 获取中间层的注意力权重
            x = self.atom_embedding(atom_types)
            pos_encoding = self.spatial_encoding(positions)
            x = x + pos_encoding

            attention_weights = []
            for layer in self.encoder_layers:
                # 需要修改layer以返回注意力权重
                x = layer(x)

            output = self.output_mlp(x.mean(dim=1))

        return output, attention_weights


class SpectrumPredictorTransformer(nn.Module):
    """
    光谱预测的Transformer模型
    Transformer Model for Spectrum Prediction

    直接预测完整的吸收光谱
    Directly predicts full absorption spectrum
    """

    def __init__(self,
                 d_model: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 num_atom_types: int = 100,
                 num_energy_points: int = 100,
                 energy_range: Tuple[float, float] = (0, 5)):
        """
        Parameters:
        -----------
        num_energy_points : int
            光谱能量点数
        energy_range : tuple
            能量范围 (eV)
        """
        super().__init__()

        self.num_energy_points = num_energy_points
        self.energy_range = energy_range

        # 原子编码器（使用Transformer）
        self.atom_encoder = ElectronPhotonTransformer(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            num_atom_types=num_atom_types,
            output_dim=d_model,
        )

        # 光谱解码器
        self.spectrum_decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_energy_points),
            nn.Softplus(),  # 确保输出为正
        )

    def forward(self,
                atom_types: torch.Tensor,
                positions: torch.Tensor) -> torch.Tensor:
        """
        预测完整光谱

        Returns:
        --------
        spectrum : torch.Tensor
            预测的光谱 [batch_size, num_energy_points]
        """
        # 编码原子结构
        structure_embedding = self.atom_encoder(atom_types, positions)

        # 解码为光谱
        spectrum = self.spectrum_decoder(structure_embedding)

        return spectrum

    def get_energy_axis(self) -> np.ndarray:
        """
        获取能量轴
        Get energy axis
        """
        return np.linspace(self.energy_range[0],
                          self.energy_range[1],
                          self.num_energy_points)


if __name__ == "__main__":
    # 测试代码
    print("Testing Electron-Photon Transformer...")

    batch_size = 2
    num_atoms = 6
    d_model = 256

    # 创建测试数据
    atom_types = torch.randint(0, 100, (batch_size, num_atoms))
    positions = torch.randn(batch_size, num_atoms, 3)

    # 测试标准Transformer
    model = ElectronPhotonTransformer(
        d_model=d_model,
        num_heads=8,
        num_layers=4,
        output_dim=1,
    )

    output = model(atom_types, positions)
    print(f"Standard Transformer output shape: {output.shape}")

    # 测试光谱预测器
    spectrum_model = SpectrumPredictorTransformer(
        d_model=d_model,
        num_energy_points=100,
    )

    spectrum = spectrum_model(atom_types, positions)
    print(f"Spectrum predictor output shape: {spectrum.shape}")

    print("\n✓ Transformer model test passed!")
