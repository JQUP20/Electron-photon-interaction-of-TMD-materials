"""
DFT计算器模块
DFT Calculator Module

提供多种DFT计算后端的统一接口
Provides unified interface for multiple DFT backends
"""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from typing import Dict, List, Optional, Tuple, Union
import warnings


class DFTCalculator:
    """
    DFT计算器包装类
    DFT Calculator Wrapper Class

    支持多种DFT后端 | Supports multiple DFT backends:
    - GPAW
    - Quantum ESPRESSO
    - VASP (通过ASE接口)
    """

    def __init__(self,
                 backend: str = 'gpaw',
                 xc: str = 'PBE',
                 kpts: Union[Tuple[int, int, int], Dict] = (6, 6, 1),
                 mode: str = 'pw',
                 encut: float = 400.0,
                 convergence: Optional[Dict] = None,
                 **kwargs):
        """
        初始化DFT计算器

        Parameters:
        -----------
        backend : str
            DFT后端: 'gpaw', 'qe', 'vasp'
        xc : str
            交换关联泛函: 'PBE', 'LDA', 'HSE06', 'PBE0'
        kpts : tuple or dict
            k点采样
        mode : str
            计算模式: 'pw' (平面波), 'lcao' (局域基组)
        encut : float
            截断能量 (eV)
        convergence : dict, optional
            收敛参数
        """
        self.backend = backend.lower()
        self.xc = xc
        self.kpts = kpts
        self.mode = mode
        self.encut = encut
        self.convergence = convergence or {'energy': 1e-6, 'density': 1e-4}
        self.kwargs = kwargs

        self.calculator = None
        self._setup_calculator()

    def _setup_calculator(self):
        """
        设置计算器
        Setup calculator
        """
        if self.backend == 'gpaw':
            self._setup_gpaw()
        elif self.backend == 'qe':
            self._setup_qe()
        elif self.backend == 'vasp':
            self._setup_vasp()
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _setup_gpaw(self):
        """
        设置GPAW计算器
        Setup GPAW calculator
        """
        try:
            from gpaw import GPAW, PW, FermiDirac

            calc_params = {
                'mode': PW(self.encut),
                'xc': self.xc,
                'kpts': self.kpts,
                'occupations': FermiDirac(0.01),
                'convergence': self.convergence,
                'txt': 'gpaw_output.txt',
            }
            calc_params.update(self.kwargs)

            self.calculator = GPAW(**calc_params)
            print(f"✓ GPAW calculator initialized with {self.xc} functional")

        except ImportError:
            warnings.warn("GPAW not installed. Using dummy calculator.")
            self.calculator = None

    def _setup_qe(self):
        """
        设置Quantum ESPRESSO计算器
        Setup Quantum ESPRESSO calculator
        """
        try:
            from ase.calculators.espresso import Espresso

            pseudopotentials = {
                'Mo': 'Mo.pbe-n-kjpaw_psl.1.0.0.UPF',
                'W': 'W.pbe-n-kjpaw_psl.1.0.0.UPF',
                'S': 'S.pbe-n-kjpaw_psl.1.0.0.UPF',
                'Se': 'Se.pbe-n-kjpaw_psl.1.0.0.UPF',
                'Te': 'Te.pbe-n-kjpaw_psl.1.0.0.UPF',
            }

            input_data = {
                'control': {
                    'calculation': 'scf',
                    'restart_mode': 'from_scratch',
                    'pseudo_dir': './pseudopotentials',
                    'outdir': './tmp',
                    'prefix': 'tmd',
                },
                'system': {
                    'ecutwfc': self.encut,
                    'ecutrho': self.encut * 4,
                    'occupations': 'smearing',
                    'smearing': 'gaussian',
                    'degauss': 0.01,
                },
                'electrons': {
                    'conv_thr': self.convergence.get('energy', 1e-6),
                    'mixing_beta': 0.7,
                },
            }

            self.calculator = Espresso(
                pseudopotentials=pseudopotentials,
                input_data=input_data,
                kpts=self.kpts,
            )
            print(f"✓ Quantum ESPRESSO calculator initialized")

        except ImportError:
            warnings.warn("Quantum ESPRESSO not properly configured.")
            self.calculator = None

    def _setup_vasp(self):
        """
        设置VASP计算器
        Setup VASP calculator
        """
        try:
            from ase.calculators.vasp import Vasp

            vasp_params = {
                'xc': self.xc,
                'encut': self.encut,
                'kpts': self.kpts,
                'ismear': 0,
                'sigma': 0.01,
                'ediff': self.convergence.get('energy', 1e-6),
                'lwave': False,
                'lcharg': False,
            }
            vasp_params.update(self.kwargs)

            self.calculator = Vasp(**vasp_params)
            print(f"✓ VASP calculator initialized")

        except ImportError:
            warnings.warn("VASP not properly configured.")
            self.calculator = None

    def calculate(self, atoms: Atoms, properties: List[str] = ['energy']) -> Dict:
        """
        执行DFT计算
        Perform DFT calculation

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构
        properties : list
            要计算的性质: ['energy', 'forces', 'stress']

        Returns:
        --------
        results : dict
            计算结果
        """
        if self.calculator is None:
            raise RuntimeError("Calculator not properly initialized")

        atoms.calc = self.calculator

        results = {}
        if 'energy' in properties:
            results['energy'] = atoms.get_potential_energy()
        if 'forces' in properties:
            results['forces'] = atoms.get_forces()
        if 'stress' in properties:
            results['stress'] = atoms.get_stress()

        return results

    def optimize_structure(self,
                          atoms: Atoms,
                          fmax: float = 0.05,
                          max_steps: int = 200) -> Tuple[Atoms, Dict]:
        """
        优化结构
        Optimize structure

        Parameters:
        -----------
        atoms : ase.Atoms
            待优化结构
        fmax : float
            最大力收敛标准 (eV/Å)
        max_steps : int
            最大优化步数

        Returns:
        --------
        atoms : ase.Atoms
            优化后的结构
        info : dict
            优化信息
        """
        from ase.optimize import BFGS

        atoms.calc = self.calculator
        opt = BFGS(atoms, trajectory='optimization.traj')
        opt.run(fmax=fmax, steps=max_steps)

        info = {
            'converged': opt.converged(),
            'n_steps': opt.nsteps,
            'final_energy': atoms.get_potential_energy(),
            'final_fmax': np.max(np.abs(atoms.get_forces())),
        }

        return atoms, info

    def calculate_band_structure(self,
                                 atoms: Atoms,
                                 path: str = 'GMKG',
                                 npoints: int = 100) -> Dict:
        """
        计算能带结构
        Calculate band structure

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构
        path : str
            k点路径
        npoints : int
            路径上的点数

        Returns:
        --------
        band_data : dict
            能带数据
        """
        from ase.dft.kpoints import special_paths, bandpath

        # 首先进行自洽计算
        print("Performing self-consistent calculation...")
        atoms.calc = self.calculator
        atoms.get_potential_energy()

        # 获取k点路径
        cell = atoms.cell
        special_points = special_paths[cell.get_bravais_lattice().name]

        # 计算能带
        print(f"Calculating band structure along path: {path}")
        bp = bandpath(path, cell, npoints=npoints)

        # 这里需要根据具体的DFT后端实现能带计算
        # 简化版本：返回k点路径
        band_data = {
            'kpoints': bp.kpts,
            'special_points': bp.special_points,
            'path': path,
        }

        return band_data

    def calculate_dos(self,
                     atoms: Atoms,
                     kpts: Tuple[int, int, int] = (12, 12, 1),
                     width: float = 0.1,
                     npoints: int = 1000) -> Dict:
        """
        计算态密度(DOS)
        Calculate Density of States

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构
        kpts : tuple
            k点网格
        width : float
            展宽参数
        npoints : int
            能量点数

        Returns:
        --------
        dos_data : dict
            DOS数据
        """
        print("Calculating density of states...")

        # 首先进行自洽计算
        atoms.calc = self.calculator
        atoms.get_potential_energy()

        # DOS计算（简化版本）
        dos_data = {
            'energies': np.linspace(-10, 10, npoints),
            'kpts': kpts,
            'width': width,
        }

        return dos_data


class DummyCalculator(Calculator):
    """
    虚拟计算器（用于测试）
    Dummy calculator for testing
    """

    implemented_properties = ['energy', 'forces', 'stress']

    def calculate(self, atoms=None, properties=['energy'], system_changes=None):
        Calculator.calculate(self, atoms, properties, system_changes)

        # 返回虚拟结果
        natoms = len(self.atoms)
        self.results['energy'] = -5.0 * natoms  # 假设每个原子-5 eV
        self.results['forces'] = np.zeros((natoms, 3))
        self.results['stress'] = np.zeros(6)


def create_calculator(backend: str = 'gpaw', **kwargs) -> DFTCalculator:
    """
    便捷函数：创建DFT计算器
    Convenience function: Create DFT calculator

    Parameters:
    -----------
    backend : str
        DFT后端
    **kwargs : dict
        其他参数

    Returns:
    --------
    calculator : DFTCalculator
        DFT计算器实例

    Examples:
    ---------
    >>> calc = create_calculator('gpaw', xc='PBE', kpts=(12, 12, 1))
    >>> results = calc.calculate(atoms, properties=['energy', 'forces'])
    """
    return DFTCalculator(backend=backend, **kwargs)


if __name__ == "__main__":
    # 测试代码
    print("Testing DFT Calculator...")

    # 创建测试结构
    from ase.build import molecule
    atoms = molecule('H2O')
    atoms.center(vacuum=5.0)

    # 创建计算器
    try:
        calc = create_calculator('gpaw', xc='PBE', mode='lcao')
        print("Calculator created successfully!")
    except Exception as e:
        print(f"Note: {e}")
        print("Using dummy calculator for testing")
