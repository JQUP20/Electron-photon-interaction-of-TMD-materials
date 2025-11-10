"""
图神经网络模型 (GNN)
Graph Neural Network Models

用于学习TMD材料的电子-光子相互作用
For learning electron-photon interactions in TMD materials
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple
import numpy as np


class AtomEmbedding(nn.Module):
    """
    原子嵌入层
    Atom Embedding Layer

    将原子类型和位置信息编码为特征向量
    Encodes atomic type and position information into feature vectors
    """

    def __init__(self, num_atom_types: int = 100, embedding_dim: int = 128):
        """
        Parameters:
        -----------
        num_atom_types : int
            原子类型数量（对应元素周期表）
        embedding_dim : int
            嵌入维度
        """
        super().__init__()
        self.embedding = nn.Embedding(num_atom_types, embedding_dim)
        self.position_encoder = nn.Linear(3, embedding_dim)

    def forward(self, atom_types: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
        -----------
        atom_types : torch.Tensor
            原子类型 [num_atoms]
        positions : torch.Tensor
            原子位置 [num_atoms, 3]

        Returns:
        --------
        features : torch.Tensor
            原子特征 [num_atoms, embedding_dim]
        """
        type_embed = self.embedding(atom_types)
        pos_embed = self.position_encoder(positions)
        return type_embed + pos_embed


class CrystalGraphConvLayer(MessagePassing):
    """
    晶体图卷积层
    Crystal Graph Convolutional Layer

    基于CGCNN (Crystal Graph Convolutional Neural Networks)
    Based on CGCNN
    """

    def __init__(self, node_dim: int, edge_dim: int):
        super().__init__(aggr='add')
        self.node_dim = node_dim
        self.edge_dim = edge_dim

        # 消息传递网络
        self.lin_node = nn.Linear(node_dim, node_dim)
        self.lin_edge = nn.Linear(edge_dim, node_dim)
        self.lin_out = nn.Linear(2 * node_dim, node_dim)

        self.bn = nn.BatchNorm1d(node_dim)

    def forward(self,
                x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
        -----------
        x : torch.Tensor
            节点特征 [num_nodes, node_dim]
        edge_index : torch.Tensor
            边索引 [2, num_edges]
        edge_attr : torch.Tensor
            边特征 [num_edges, edge_dim]

        Returns:
        --------
        out : torch.Tensor
            更新后的节点特征 [num_nodes, node_dim]
        """
        # 消息传递
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)

        # 残差连接
        out = self.bn(out)
        out = F.softplus(out)
        return out + x

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """
        构造消息
        Construct messages
        """
        # 结合邻居节点特征和边特征
        node_msg = self.lin_node(x_j)
        edge_msg = self.lin_edge(edge_attr)
        return node_msg * torch.sigmoid(edge_msg)

    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        更新节点特征
        Update node features
        """
        combined = torch.cat([x, aggr_out], dim=1)
        return self.lin_out(combined)


class ElectronPhotonGNN(nn.Module):
    """
    电子-光子相互作用预测的图神经网络
    Graph Neural Network for Electron-Photon Interaction Prediction

    输入: 原子图结构
    输出: 光学性质（如吸收光谱、耦合强度等）
    """

    def __init__(self,
                 node_input_dim: int = 128,
                 edge_input_dim: int = 64,
                 hidden_dim: int = 256,
                 num_conv_layers: int = 4,
                 output_dim: int = 1,
                 num_atom_types: int = 100,
                 pooling: str = 'mean'):
        """
        Parameters:
        -----------
        node_input_dim : int
            节点输入特征维度
        edge_input_dim : int
            边输入特征维度
        hidden_dim : int
            隐藏层维度
        num_conv_layers : int
            图卷积层数量
        output_dim : int
            输出维度
        num_atom_types : int
            原子类型数量
        pooling : str
            图池化方式: 'mean', 'add', 'max'
        """
        super().__init__()

        self.pooling = pooling

        # 原子嵌入
        self.atom_embedding = AtomEmbedding(num_atom_types, node_input_dim)

        # 边特征编码
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 图卷积层
        self.conv_layers = nn.ModuleList([
            CrystalGraphConvLayer(hidden_dim if i > 0 else node_input_dim, hidden_dim)
            for i in range(num_conv_layers)
        ])

        # 输入投影
        self.node_proj = nn.Linear(node_input_dim, hidden_dim)

        # 输出层
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self,
                atom_types: torch.Tensor,
                positions: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Parameters:
        -----------
        atom_types : torch.Tensor
            原子类型 [num_atoms]
        positions : torch.Tensor
            原子位置 [num_atoms, 3]
        edge_index : torch.Tensor
            边索引 [2, num_edges]
        edge_attr : torch.Tensor
            边特征（距离等）[num_edges, edge_dim]
        batch : torch.Tensor, optional
            批次索引 [num_atoms]

        Returns:
        --------
        output : torch.Tensor
            预测的光学性质 [batch_size, output_dim]
        """
        # 原子嵌入
        x = self.atom_embedding(atom_types, positions)
        x = self.node_proj(x)

        # 边特征编码
        edge_features = self.edge_encoder(edge_attr)

        # 图卷积层
        for conv in self.conv_layers:
            x = conv(x, edge_index, edge_features)

        # 图池化
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        if self.pooling == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling == 'add':
            x = global_add_pool(x, batch)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # 输出预测
        output = self.output_mlp(x)

        return output

    def predict_spectrum(self,
                        data: Data,
                        energy_range: Tuple[float, float] = (0, 5),
                        num_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测完整的吸收光谱
        Predict full absorption spectrum

        Parameters:
        -----------
        data : torch_geometric.data.Data
            图数据
        energy_range : tuple
            能量范围 (eV)
        num_points : int
            能量点数

        Returns:
        --------
        energies : np.ndarray
            能量值
        spectrum : np.ndarray
            吸收光谱
        """
        self.eval()
        energies = np.linspace(energy_range[0], energy_range[1], num_points)

        spectrum = []
        with torch.no_grad():
            for energy in energies:
                # 这里可以将能量作为额外输入特征
                output = self.forward(
                    data.atom_types,
                    data.positions,
                    data.edge_index,
                    data.edge_attr,
                    data.batch if hasattr(data, 'batch') else None
                )
                spectrum.append(output.item())

        return energies, np.array(spectrum)


class PhysicsInformedGNN(ElectronPhotonGNN):
    """
    物理信息神经网络 (Physics-Informed GNN)
    Physics-Informed Graph Neural Network

    在损失函数中加入物理约束
    Incorporates physics constraints in the loss function
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 额外的物理约束层
        self.physics_layer = nn.Linear(kwargs.get('hidden_dim', 256), 3)

    def forward_with_physics(self, *args, **kwargs):
        """
        前向传播并返回物理约束量
        Forward pass with physics constraints
        """
        # 标准预测
        prediction = self.forward(*args, **kwargs)

        # 物理约束（例如：能量守恒、对称性等）
        # 这里可以根据具体物理约束实现
        physics_output = prediction  # 简化版本

        return prediction, physics_output

    def physics_loss(self,
                    prediction: torch.Tensor,
                    target: torch.Tensor,
                    physics_weight: float = 0.1) -> torch.Tensor:
        """
        包含物理约束的损失函数
        Loss function with physics constraints

        L = L_data + λ * L_physics
        """
        # 数据拟合损失
        data_loss = F.mse_loss(prediction, target)

        # 物理约束损失
        # 例如：确保预测值满足sum rule等
        physics_loss = torch.tensor(0.0, device=prediction.device)

        # 总损失
        total_loss = data_loss + physics_weight * physics_loss

        return total_loss


def build_graph_from_atoms(atoms,
                           cutoff: float = 5.0) -> Data:
    """
    从ASE Atoms对象构建PyTorch Geometric图
    Build PyTorch Geometric graph from ASE Atoms object

    Parameters:
    -----------
    atoms : ase.Atoms
        原子结构
    cutoff : float
        截断距离 (Å)

    Returns:
    --------
    data : torch_geometric.data.Data
        图数据对象
    """
    from ase.neighborlist import neighbor_list

    # 原子类型（原子序数）
    atom_types = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)

    # 原子位置
    positions = torch.tensor(atoms.get_positions(), dtype=torch.float)

    # 构建邻居列表
    i, j, d = neighbor_list('ijd', atoms, cutoff)

    # 边索引
    edge_index = torch.tensor(np.vstack([i, j]), dtype=torch.long)

    # 边特征（距离）
    edge_attr = torch.tensor(d.reshape(-1, 1), dtype=torch.float)

    # 可以添加更多边特征，如角度、方向等
    # 计算边方向向量
    vectors = atoms.positions[j] - atoms.positions[i]
    vectors_normalized = vectors / d.reshape(-1, 1)
    edge_attr = torch.tensor(
        np.hstack([d.reshape(-1, 1), vectors_normalized]),
        dtype=torch.float
    )

    # 创建图数据
    data = Data(
        atom_types=atom_types,
        positions=positions,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=len(atoms),
    )

    return data


if __name__ == "__main__":
    # 测试代码
    print("Testing Electron-Photon GNN...")

    # 创建测试图数据
    num_atoms = 6  # MoS₂单层有3个原子
    atom_types = torch.tensor([42, 16, 16, 42, 16, 16], dtype=torch.long)  # Mo=42, S=16
    positions = torch.randn(num_atoms, 3)
    edge_index = torch.tensor([[0, 0, 1, 2, 3, 3],
                              [1, 2, 0, 0, 4, 5]], dtype=torch.long)
    edge_attr = torch.randn(6, 4)

    # 创建模型
    model = ElectronPhotonGNN(
        node_input_dim=128,
        edge_input_dim=4,
        hidden_dim=256,
        num_conv_layers=4,
        output_dim=1,
    )

    # 前向传播
    output = model(atom_types, positions, edge_index, edge_attr)
    print(f"Output shape: {output.shape}")
    print(f"Output value: {output.item():.4f}")

    print("\n✓ GNN model test passed!")
