"""
数据预处理模块
Data Preprocessing Module

对原始数据进行清洗、标准化和特征工程
Clean, normalize, and perform feature engineering on raw data
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from ase import Atoms
from ase.neighborlist import NeighborList
import warnings


class FeatureExtractor:
    """
    特征提取器
    Feature Extractor

    从原子结构中提取特征用于机器学习
    Extract features from atomic structures for machine learning
    """

    def __init__(self):
        self.feature_names = []

    def extract_composition_features(self, atoms: Atoms) -> np.ndarray:
        """
        提取成分特征
        Extract composition features

        包括元素类型、原子比例等
        Includes element types, atomic ratios, etc.
        """
        symbols = atoms.get_chemical_symbols()
        atomic_numbers = atoms.get_atomic_numbers()

        features = []

        # 原子数
        features.append(len(atoms))

        # 平均原子序数
        features.append(np.mean(atomic_numbers))

        # 原子序数标准差
        features.append(np.std(atomic_numbers))

        # 元素种类数
        features.append(len(set(symbols)))

        return np.array(features)

    def extract_structural_features(self, atoms: Atoms, cutoff: float = 5.0) -> np.ndarray:
        """
        提取结构特征
        Extract structural features

        包括键长、配位数、键角等
        Includes bond lengths, coordination numbers, bond angles, etc.
        """
        features = []

        # 密度
        volume = atoms.get_volume()
        density = len(atoms) / volume if volume > 0 else 0
        features.append(density)

        # 平均原子间距
        from ase.geometry import get_distances
        distances = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distances, np.inf)
        features.append(np.min(distances))  # 最短距离
        features.append(np.mean(distances[distances < cutoff]))  # 平均距离

        # 配位数
        from ase.neighborlist import neighbor_list
        i, j = neighbor_list('ij', atoms, cutoff)
        coordination = np.bincount(i, minlength=len(atoms))
        features.append(np.mean(coordination))
        features.append(np.std(coordination))

        return np.array(features)

    def extract_symmetry_features(self, atoms: Atoms) -> np.ndarray:
        """
        提取对称性特征
        Extract symmetry features
        """
        features = []

        # 晶格常数
        cell = atoms.get_cell()
        features.extend(cell.lengths())  # a, b, c
        features.extend(cell.angles())   # α, β, γ

        return np.array(features)

    def extract_electronic_features(self, atoms: Atoms) -> np.ndarray:
        """
        提取电子结构相关特征
        Extract electronic structure features

        基于简单的物理模型估计
        Based on simple physical models
        """
        features = []

        # 总价电子数（简化估计）
        valence_electrons = {
            'Mo': 6, 'W': 6,
            'S': 6, 'Se': 6, 'Te': 6,
        }

        symbols = atoms.get_chemical_symbols()
        total_valence = sum(valence_electrons.get(s, 0) for s in symbols)
        features.append(total_valence)

        # 平均电负性
        electronegativity = {
            'Mo': 2.16, 'W': 2.36,
            'S': 2.58, 'Se': 2.55, 'Te': 2.1,
        }
        avg_electronegativity = np.mean([
            electronegativity.get(s, 2.0) for s in symbols
        ])
        features.append(avg_electronegativity)

        return np.array(features)

    def extract_all_features(self, atoms: Atoms) -> np.ndarray:
        """
        提取所有特征
        Extract all features

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构

        Returns:
        --------
        features : np.ndarray
            特征向量
        """
        comp_features = self.extract_composition_features(atoms)
        struct_features = self.extract_structural_features(atoms)
        sym_features = self.extract_symmetry_features(atoms)
        elec_features = self.extract_electronic_features(atoms)

        features = np.concatenate([
            comp_features,
            struct_features,
            sym_features,
            elec_features,
        ])

        return features


class DataNormalizer:
    """
    数据标准化器
    Data Normalizer
    """

    def __init__(self, method: str = 'standard'):
        """
        Parameters:
        -----------
        method : str
            标准化方法: 'standard', 'minmax', 'robust'
        """
        self.method = method
        self.mean = None
        self.std = None
        self.min = None
        self.max = None
        self.median = None
        self.iqr = None

    def fit(self, data: np.ndarray):
        """
        计算标准化参数
        Compute normalization parameters

        Parameters:
        -----------
        data : np.ndarray
            训练数据 [n_samples, n_features]
        """
        if self.method == 'standard':
            self.mean = np.mean(data, axis=0)
            self.std = np.std(data, axis=0)
            self.std[self.std == 0] = 1.0  # 避免除零

        elif self.method == 'minmax':
            self.min = np.min(data, axis=0)
            self.max = np.max(data, axis=0)
            range_val = self.max - self.min
            range_val[range_val == 0] = 1.0
            self.max = self.min + range_val

        elif self.method == 'robust':
            self.median = np.median(data, axis=0)
            q1 = np.percentile(data, 25, axis=0)
            q3 = np.percentile(data, 75, axis=0)
            self.iqr = q3 - q1
            self.iqr[self.iqr == 0] = 1.0

    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        应用标准化
        Apply normalization

        Parameters:
        -----------
        data : np.ndarray
            要标准化的数据

        Returns:
        --------
        normalized_data : np.ndarray
            标准化后的数据
        """
        if self.method == 'standard':
            return (data - self.mean) / self.std

        elif self.method == 'minmax':
            return (data - self.min) / (self.max - self.min)

        elif self.method == 'robust':
            return (data - self.median) / self.iqr

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def inverse_transform(self, normalized_data: np.ndarray) -> np.ndarray:
        """
        逆标准化
        Inverse normalization

        Parameters:
        -----------
        normalized_data : np.ndarray
            标准化后的数据

        Returns:
        --------
        data : np.ndarray
            原始尺度的数据
        """
        if self.method == 'standard':
            return normalized_data * self.std + self.mean

        elif self.method == 'minmax':
            return normalized_data * (self.max - self.min) + self.min

        elif self.method == 'robust':
            return normalized_data * self.iqr + self.median

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """
        拟合并转换
        Fit and transform
        """
        self.fit(data)
        return self.transform(data)


class SpectrumPreprocessor:
    """
    光谱数据预处理器
    Spectrum Data Preprocessor
    """

    @staticmethod
    def smooth_spectrum(energies: np.ndarray,
                       spectrum: np.ndarray,
                       window_size: int = 5) -> np.ndarray:
        """
        平滑光谱
        Smooth spectrum

        使用移动平均
        Using moving average
        """
        from scipy.ndimage import uniform_filter1d

        smoothed = uniform_filter1d(spectrum, size=window_size)
        return smoothed

    @staticmethod
    def interpolate_spectrum(energies: np.ndarray,
                            spectrum: np.ndarray,
                            new_energies: np.ndarray) -> np.ndarray:
        """
        插值光谱到新的能量网格
        Interpolate spectrum to new energy grid
        """
        from scipy.interpolate import interp1d

        f = interp1d(energies, spectrum, kind='cubic',
                    bounds_error=False, fill_value=0.0)
        new_spectrum = f(new_energies)

        return new_spectrum

    @staticmethod
    def normalize_spectrum(spectrum: np.ndarray,
                          method: str = 'max') -> np.ndarray:
        """
        归一化光谱
        Normalize spectrum

        Parameters:
        -----------
        spectrum : np.ndarray
            原始光谱
        method : str
            归一化方法: 'max', 'area', 'std'
        """
        if method == 'max':
            max_val = np.max(spectrum)
            return spectrum / max_val if max_val > 0 else spectrum

        elif method == 'area':
            area = np.trapz(spectrum)
            return spectrum / area if area > 0 else spectrum

        elif method == 'std':
            return (spectrum - np.mean(spectrum)) / (np.std(spectrum) + 1e-8)

        else:
            raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def remove_baseline(energies: np.ndarray,
                       spectrum: np.ndarray,
                       method: str = 'polynomial',
                       degree: int = 2) -> np.ndarray:
        """
        去除基线
        Remove baseline

        Parameters:
        -----------
        method : str
            方法: 'polynomial', 'linear'
        degree : int
            多项式阶数
        """
        if method == 'polynomial':
            # 使用多项式拟合基线
            baseline = np.polyval(np.polyfit(energies, spectrum, degree), energies)
            return spectrum - baseline

        elif method == 'linear':
            # 线性基线
            baseline = np.linspace(spectrum[0], spectrum[-1], len(spectrum))
            return spectrum - baseline

        else:
            raise ValueError(f"Unknown method: {method}")


class OutlierDetector:
    """
    异常值检测器
    Outlier Detector
    """

    @staticmethod
    def detect_by_zscore(data: np.ndarray,
                        threshold: float = 3.0) -> np.ndarray:
        """
        使用Z分数检测异常值
        Detect outliers using Z-score

        Parameters:
        -----------
        data : np.ndarray
            数据
        threshold : float
            Z分数阈值

        Returns:
        --------
        mask : np.ndarray
            布尔掩码，True表示正常值
        """
        z_scores = np.abs((data - np.mean(data)) / np.std(data))
        return z_scores < threshold

    @staticmethod
    def detect_by_iqr(data: np.ndarray,
                     factor: float = 1.5) -> np.ndarray:
        """
        使用IQR方法检测异常值
        Detect outliers using IQR method

        Parameters:
        -----------
        data : np.ndarray
            数据
        factor : float
            IQR倍数因子

        Returns:
        --------
        mask : np.ndarray
            布尔掩码，True表示正常值
        """
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1

        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        return (data >= lower) & (data <= upper)


def preprocess_tmd_dataset(structures: List[Atoms],
                          targets: np.ndarray,
                          normalize: bool = True,
                          remove_outliers: bool = True) -> Tuple[List[Atoms], np.ndarray]:
    """
    预处理TMD数据集
    Preprocess TMD dataset

    Parameters:
    -----------
    structures : list of ase.Atoms
        原子结构列表
    targets : np.ndarray
        目标值
    normalize : bool
        是否标准化目标值
    remove_outliers : bool
        是否移除异常值

    Returns:
    --------
    structures_clean : list of ase.Atoms
        清洗后的结构
    targets_clean : np.ndarray
        清洗后的目标值
    """
    # 移除异常值
    if remove_outliers:
        outlier_detector = OutlierDetector()
        mask = outlier_detector.detect_by_iqr(targets)

        structures = [s for s, m in zip(structures, mask) if m]
        targets = targets[mask]

        print(f"Removed {np.sum(~mask)} outliers")

    # 标准化
    if normalize:
        normalizer = DataNormalizer(method='standard')
        targets = normalizer.fit_transform(targets.reshape(-1, 1)).flatten()

    return structures, targets


if __name__ == "__main__":
    print("Testing Preprocessing...")

    # 测试特征提取
    from ase.build import mx2
    mos2 = mx2('MoS2')

    extractor = FeatureExtractor()
    features = extractor.extract_all_features(mos2)
    print(f"Extracted {len(features)} features")

    # 测试标准化
    data = np.random.randn(100, 10)
    normalizer = DataNormalizer()
    normalized = normalizer.fit_transform(data)
    print(f"Normalized data shape: {normalized.shape}")

    print("\n✓ Preprocessing test passed!")
