"""
深度学习模型模块
Deep Learning Models Module

包含用于预测TMD材料电子-光子相互作用的各种深度学习模型
Contains various deep learning models for predicting electron-photon interactions in TMD materials
"""

from .gnn import (
    ElectronPhotonGNN,
    PhysicsInformedGNN,
    build_graph_from_atoms,
)

from .transformer import (
    ElectronPhotonTransformer,
    SpectrumPredictorTransformer,
)

from .trainer import (
    Trainer,
    TMDDataset,
    create_trainer,
)

__all__ = [
    'ElectronPhotonGNN',
    'PhysicsInformedGNN',
    'build_graph_from_atoms',
    'ElectronPhotonTransformer',
    'SpectrumPredictorTransformer',
    'Trainer',
    'TMDDataset',
    'create_trainer',
]
