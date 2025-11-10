"""
DFT计算模块
DFT Calculation Module

包含TMD材料的结构生成、DFT计算和光学性质计算
Contains structure generation, DFT calculations, and optical properties for TMD materials
"""

from .structure import (
    TMDStructure,
    create_tmd_structure,
)

from .calculator import (
    DFTCalculator,
    create_calculator,
)

from .properties import (
    OpticalProperties,
    ElectronPhotonCoupling,
    calculate_optical_properties,
)

__all__ = [
    'TMDStructure',
    'create_tmd_structure',
    'DFTCalculator',
    'create_calculator',
    'OpticalProperties',
    'ElectronPhotonCoupling',
    'calculate_optical_properties',
]
