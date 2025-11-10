"""
数据加载模块
Data Loading Module

加载和管理TMD材料的DFT计算数据和实验数据
Load and manage DFT calculation data and experimental data for TMD materials
"""

import numpy as np
import pandas as pd
import h5py
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from ase import Atoms
from ase.io import read, write
import torch
from torch.utils.data import Dataset
import pickle


class TMDDataLoader:
    """
    TMD材料数据加载器
    TMD Materials Data Loader
    """

    def __init__(self, data_dir: str = './data'):
        """
        Parameters:
        -----------
        data_dir : str
            数据目录路径
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.processed_dir = self.data_dir / 'processed'

        # 创建目录
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_dft_results(self, file_pattern: str = '*.json') -> List[Dict]:
        """
        加载DFT计算结果
        Load DFT calculation results

        Parameters:
        -----------
        file_pattern : str
            文件匹配模式

        Returns:
        --------
        data : list of dict
            DFT结果列表
        """
        data = []

        for file_path in self.raw_dir.glob(file_pattern):
            with open(file_path, 'r') as f:
                result = json.load(f)
                data.append(result)

        print(f"Loaded {len(data)} DFT results from {self.raw_dir}")
        return data

    def load_structures(self, file_pattern: str = '*.traj') -> List[Atoms]:
        """
        加载原子结构
        Load atomic structures

        Parameters:
        -----------
        file_pattern : str
            文件匹配模式

        Returns:
        --------
        structures : list of ase.Atoms
            原子结构列表
        """
        structures = []

        for file_path in self.raw_dir.glob(file_pattern):
            try:
                atoms = read(file_path)
                structures.append(atoms)
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {e}")

        print(f"Loaded {len(structures)} structures from {self.raw_dir}")
        return structures

    def load_optical_spectra(self, file_path: str) -> Dict[str, np.ndarray]:
        """
        加载光学光谱数据
        Load optical spectra data

        Parameters:
        -----------
        file_path : str
            数据文件路径

        Returns:
        --------
        spectra_data : dict
            光谱数据，包含能量和吸收值
        """
        file_path = Path(file_path)

        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
            spectra_data = {
                'energies': df['energy'].values,
                'absorption': df['absorption'].values,
            }
        elif file_path.suffix == '.npy':
            data = np.load(file_path, allow_pickle=True).item()
            spectra_data = data
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        return spectra_data

    def save_processed_data(self,
                           data: Dict,
                           filename: str = 'processed_data.pkl'):
        """
        保存处理后的数据
        Save processed data

        Parameters:
        -----------
        data : dict
            要保存的数据
        filename : str
            文件名
        """
        save_path = self.processed_dir / filename

        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

        print(f"Processed data saved to {save_path}")

    def load_processed_data(self, filename: str = 'processed_data.pkl') -> Dict:
        """
        加载处理后的数据
        Load processed data

        Parameters:
        -----------
        filename : str
            文件名

        Returns:
        --------
        data : dict
            加载的数据
        """
        load_path = self.processed_dir / filename

        if not load_path.exists():
            raise FileNotFoundError(f"File not found: {load_path}")

        with open(load_path, 'rb') as f:
            data = pickle.load(f)

        print(f"Processed data loaded from {load_path}")
        return data

    def create_training_dataset(self,
                               structures: List[Atoms],
                               targets: np.ndarray,
                               split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1)
                               ) -> Tuple[Dict, Dict, Dict]:
        """
        创建训练、验证和测试数据集
        Create training, validation, and test datasets

        Parameters:
        -----------
        structures : list of ase.Atoms
            原子结构列表
        targets : np.ndarray
            目标值
        split_ratio : tuple
            训练/验证/测试比例

        Returns:
        --------
        train_data, val_data, test_data : tuple of dict
            训练、验证和测试数据
        """
        n_samples = len(structures)
        indices = np.random.permutation(n_samples)

        n_train = int(n_samples * split_ratio[0])
        n_val = int(n_samples * split_ratio[1])

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        train_data = {
            'structures': [structures[i] for i in train_idx],
            'targets': targets[train_idx],
        }

        val_data = {
            'structures': [structures[i] for i in val_idx],
            'targets': targets[val_idx],
        }

        test_data = {
            'structures': [structures[i] for i in test_idx],
            'targets': targets[test_idx],
        }

        print(f"Dataset split:")
        print(f"  Train: {len(train_idx)} samples")
        print(f"  Val:   {len(val_idx)} samples")
        print(f"  Test:  {len(test_idx)} samples")

        return train_data, val_data, test_data


class TMDGraphDataset(Dataset):
    """
    TMD图数据集（用于GNN）
    TMD Graph Dataset (for GNN)
    """

    def __init__(self,
                 structures: List[Atoms],
                 targets: np.ndarray,
                 cutoff: float = 5.0,
                 transform=None):
        """
        Parameters:
        -----------
        structures : list of ase.Atoms
            原子结构列表
        targets : np.ndarray
            目标值
        cutoff : float
            邻居截断距离
        transform : callable, optional
            数据转换函数
        """
        self.structures = structures
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.cutoff = cutoff
        self.transform = transform

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, idx: int):
        from ..models.gnn import build_graph_from_atoms

        structure = self.structures[idx]
        target = self.targets[idx]

        # 构建图
        graph = build_graph_from_atoms(structure, cutoff=self.cutoff)

        # 添加目标值
        graph.y = target.reshape(1, -1)

        if self.transform:
            graph = self.transform(graph)

        return graph


class TMDSequenceDataset(Dataset):
    """
    TMD序列数据集（用于Transformer）
    TMD Sequence Dataset (for Transformer)
    """

    def __init__(self,
                 structures: List[Atoms],
                 targets: np.ndarray,
                 max_atoms: int = 500):
        """
        Parameters:
        -----------
        structures : list of ase.Atoms
            原子结构列表
        targets : np.ndarray
            目标值
        max_atoms : int
            最大原子数（用于填充）
        """
        self.structures = structures
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.max_atoms = max_atoms

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, idx: int):
        structure = self.structures[idx]
        target = self.targets[idx]

        # 获取原子类型和位置
        atom_types = structure.get_atomic_numbers()
        positions = structure.get_positions()

        n_atoms = len(atom_types)

        # 填充到固定长度
        if n_atoms < self.max_atoms:
            # 填充
            atom_types_padded = np.zeros(self.max_atoms, dtype=np.int64)
            atom_types_padded[:n_atoms] = atom_types

            positions_padded = np.zeros((self.max_atoms, 3), dtype=np.float32)
            positions_padded[:n_atoms] = positions

            mask = np.zeros(self.max_atoms, dtype=np.float32)
            mask[:n_atoms] = 1.0
        else:
            # 截断
            atom_types_padded = atom_types[:self.max_atoms]
            positions_padded = positions[:self.max_atoms]
            mask = np.ones(self.max_atoms, dtype=np.float32)

        return {
            'atom_types': torch.tensor(atom_types_padded, dtype=torch.long),
            'positions': torch.tensor(positions_padded, dtype=torch.float32),
            'mask': torch.tensor(mask, dtype=torch.float32),
        }, target


class DataAugmentation:
    """
    数据增强
    Data Augmentation

    对TMD结构进行旋转、平移等变换以增加数据多样性
    Apply rotations, translations, etc. to TMD structures for data diversity
    """

    @staticmethod
    def random_rotation(atoms: Atoms, axis: str = 'z') -> Atoms:
        """
        随机旋转
        Random rotation
        """
        from ase.build import rotate
        import copy

        atoms_copy = copy.deepcopy(atoms)
        angle = np.random.uniform(0, 360)

        if axis == 'z':
            atoms_copy.rotate(angle, 'z', center='COM')
        elif axis == 'random':
            # 随机旋转轴
            v = np.random.randn(3)
            v = v / np.linalg.norm(v)
            atoms_copy.rotate(angle, v, center='COM')

        return atoms_copy

    @staticmethod
    def add_noise(atoms: Atoms, sigma: float = 0.05) -> Atoms:
        """
        添加位置噪声
        Add position noise
        """
        import copy

        atoms_copy = copy.deepcopy(atoms)
        noise = np.random.normal(0, sigma, atoms_copy.positions.shape)
        atoms_copy.positions += noise

        return atoms_copy

    @staticmethod
    def random_strain(atoms: Atoms, strain_range: float = 0.02) -> Atoms:
        """
        施加随机应变
        Apply random strain
        """
        import copy

        atoms_copy = copy.deepcopy(atoms)

        # 生成随机应变张量
        strain = np.random.uniform(-strain_range, strain_range, (3, 3))
        strain = (strain + strain.T) / 2  # 对称化

        # 应用应变
        cell = atoms_copy.get_cell()
        new_cell = cell @ (np.eye(3) + strain)
        atoms_copy.set_cell(new_cell, scale_atoms=True)

        return atoms_copy


if __name__ == "__main__":
    print("Testing Data Loader...")

    # 创建数据加载器
    loader = TMDDataLoader('./data')

    print("✓ Data loader test passed!")
