"""
TMD材料结构生成模块
TMD Materials Structure Generation Module

支持的材料 | Supported materials:
- MoS₂, MoSe₂, MoTe₂
- WS₂, WSe₂, WTe₂
- 以及其他TMD材料 | And other TMD materials
"""

import numpy as np
from ase import Atoms
from ase.build import mx2
from typing import Tuple, Optional, Dict


class TMDStructure:
    """
    TMD材料结构生成器
    TMD Material Structure Generator
    """

    # TMD材料的典型晶格常数 (Å)
    # Typical lattice constants for TMD materials (Å)
    LATTICE_CONSTANTS = {
        'MoS2': 3.160,
        'MoSe2': 3.288,
        'MoTe2': 3.518,
        'WS2': 3.153,
        'WSe2': 3.260,
        'WTe2': 3.477,
    }

    # 层间距离 (Å)
    # Interlayer distances (Å)
    INTERLAYER_DISTANCES = {
        'MoS2': 6.15,
        'MoSe2': 6.46,
        'MoTe2': 6.99,
        'WS2': 6.18,
        'WSe2': 6.49,
        'WTe2': 7.04,
    }

    def __init__(self, material: str = 'MoS2'):
        """
        初始化TMD结构生成器

        Parameters:
        -----------
        material : str
            TMD材料名称，如 'MoS2', 'WS2' 等
            TMD material name, e.g., 'MoS2', 'WS2'
        """
        self.material = material
        if material not in self.LATTICE_CONSTANTS:
            raise ValueError(f"Unsupported material: {material}")

        self.a = self.LATTICE_CONSTANTS[material]
        self.interlayer_d = self.INTERLAYER_DISTANCES[material]

    def create_monolayer(self,
                        size: Tuple[int, int] = (1, 1),
                        vacuum: float = 15.0) -> Atoms:
        """
        创建TMD单层结构
        Create TMD monolayer structure

        Parameters:
        -----------
        size : tuple
            超胞大小 (nx, ny) | Supercell size (nx, ny)
        vacuum : float
            真空层厚度 (Å) | Vacuum layer thickness (Å)

        Returns:
        --------
        atoms : ase.Atoms
            ASE原子对象 | ASE Atoms object
        """
        # 使用ASE的mx2函数创建基本结构
        # Use ASE's mx2 function to create basic structure
        atoms = mx2(formula=self.material, kind='2H', a=self.a,
                    thickness=3.17, size=size, vacuum=vacuum)

        return atoms

    def create_bilayer(self,
                      size: Tuple[int, int] = (1, 1),
                      stacking: str = 'AA',
                      vacuum: float = 15.0) -> Atoms:
        """
        创建TMD双层结构
        Create TMD bilayer structure

        Parameters:
        -----------
        size : tuple
            超胞大小 | Supercell size
        stacking : str
            堆叠方式: 'AA', 'AB' | Stacking type: 'AA', 'AB'
        vacuum : float
            真空层厚度 | Vacuum layer thickness

        Returns:
        --------
        atoms : ase.Atoms
            双层结构 | Bilayer structure
        """
        # 创建第一层
        layer1 = self.create_monolayer(size=size, vacuum=0)

        # 创建第二层
        layer2 = layer1.copy()

        # 设置层间距
        if stacking == 'AA':
            # AA堆叠：直接上下对齐
            layer2.positions[:, 2] += self.interlayer_d
        elif stacking == 'AB':
            # AB堆叠：第二层相对第一层平移
            layer2.positions[:, 0] += self.a / 3.0
            layer2.positions[:, 1] += self.a / (3.0 * np.sqrt(3))
            layer2.positions[:, 2] += self.interlayer_d
        else:
            raise ValueError(f"Unsupported stacking: {stacking}")

        # 合并两层
        bilayer = layer1 + layer2

        # 设置晶胞
        cell = layer1.cell.copy()
        cell[2, 2] = self.interlayer_d + vacuum * 2
        bilayer.set_cell(cell)
        bilayer.center(vacuum=vacuum, axis=2)

        return bilayer

    def create_twisted_bilayer(self,
                              size: Tuple[int, int] = (1, 1),
                              twist_angle: float = 0.0,
                              vacuum: float = 15.0) -> Atoms:
        """
        创建扭转双层TMD结构
        Create twisted bilayer TMD structure

        Parameters:
        -----------
        size : tuple
            超胞大小 | Supercell size
        twist_angle : float
            扭转角度（度）| Twist angle (degrees)
        vacuum : float
            真空层厚度 | Vacuum layer thickness

        Returns:
        --------
        atoms : ase.Atoms
            扭转双层结构 | Twisted bilayer structure
        """
        # 创建第一层
        layer1 = self.create_monolayer(size=size, vacuum=0)

        # 创建第二层并旋转
        layer2 = layer1.copy()

        # 计算旋转中心
        center = np.mean(layer2.positions, axis=0)

        # 旋转第二层
        theta = np.radians(twist_angle)
        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])

        layer2.positions = (layer2.positions - center) @ rotation_matrix.T + center
        layer2.positions[:, 2] += self.interlayer_d

        # 合并
        twisted_bilayer = layer1 + layer2

        # 设置晶胞
        cell = layer1.cell.copy()
        cell[2, 2] = self.interlayer_d + vacuum * 2
        twisted_bilayer.set_cell(cell)
        twisted_bilayer.center(vacuum=vacuum, axis=2)

        return twisted_bilayer

    def add_defect(self,
                   atoms: Atoms,
                   defect_type: str = 'vacancy',
                   index: Optional[int] = None) -> Atoms:
        """
        添加缺陷
        Add defects

        Parameters:
        -----------
        atoms : ase.Atoms
            原始结构 | Original structure
        defect_type : str
            缺陷类型: 'vacancy', 'substitution' | Defect type
        index : int, optional
            缺陷位置索引 | Defect position index

        Returns:
        --------
        atoms : ase.Atoms
            含缺陷的结构 | Structure with defects
        """
        atoms_with_defect = atoms.copy()

        if defect_type == 'vacancy':
            # 空位缺陷
            if index is None:
                # 随机选择一个原子
                index = np.random.randint(0, len(atoms))
            del atoms_with_defect[index]

        elif defect_type == 'substitution':
            # 替换缺陷（例如用S替换Se）
            if index is None:
                index = np.random.randint(0, len(atoms))
            # 这里需要根据具体情况实现
            pass

        return atoms_with_defect

    def get_structure_info(self, atoms: Atoms) -> Dict:
        """
        获取结构信息
        Get structure information

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构 | Atomic structure

        Returns:
        --------
        info : dict
            结构信息字典 | Structure information dictionary
        """
        info = {
            'formula': atoms.get_chemical_formula(),
            'n_atoms': len(atoms),
            'cell': atoms.cell.array.tolist(),
            'volume': atoms.get_volume(),
            'symbols': atoms.get_chemical_symbols(),
            'positions': atoms.positions.tolist(),
        }
        return info


def create_tmd_structure(material: str = 'MoS2',
                        structure_type: str = 'monolayer',
                        size: Tuple[int, int] = (1, 1),
                        **kwargs) -> Atoms:
    """
    便捷函数：创建TMD结构
    Convenience function: Create TMD structure

    Parameters:
    -----------
    material : str
        材料名称 | Material name
    structure_type : str
        结构类型: 'monolayer', 'bilayer', 'twisted_bilayer'
    size : tuple
        超胞大小 | Supercell size
    **kwargs : dict
        其他参数 | Other parameters

    Returns:
    --------
    atoms : ase.Atoms
        TMD结构 | TMD structure

    Examples:
    ---------
    >>> # 创建MoS₂单层
    >>> mos2 = create_tmd_structure('MoS2', 'monolayer', size=(3, 3))

    >>> # 创建WS₂双层
    >>> ws2_bilayer = create_tmd_structure('WS2', 'bilayer', stacking='AB')

    >>> # 创建扭转双层
    >>> twisted = create_tmd_structure('MoS2', 'twisted_bilayer', twist_angle=3.0)
    """
    tmd = TMDStructure(material)

    if structure_type == 'monolayer':
        return tmd.create_monolayer(size=size, **kwargs)
    elif structure_type == 'bilayer':
        return tmd.create_bilayer(size=size, **kwargs)
    elif structure_type == 'twisted_bilayer':
        return tmd.create_twisted_bilayer(size=size, **kwargs)
    else:
        raise ValueError(f"Unknown structure type: {structure_type}")


if __name__ == "__main__":
    # 测试代码 | Test code
    print("Creating MoS₂ monolayer...")
    mos2 = create_tmd_structure('MoS2', 'monolayer', size=(2, 2))
    print(f"Created structure with {len(mos2)} atoms")
    print(f"Formula: {mos2.get_chemical_formula()}")

    print("\nCreating WS₂ bilayer...")
    ws2_bilayer = create_tmd_structure('WS2', 'bilayer', stacking='AB')
    print(f"Created bilayer with {len(ws2_bilayer)} atoms")
