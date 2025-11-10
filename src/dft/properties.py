"""
光学性质与电子-光子相互作用计算模块
Optical Properties and Electron-Photon Interaction Calculation Module
"""

import numpy as np
from ase import Atoms
from typing import Dict, Tuple, Optional, List
import warnings


class OpticalProperties:
    """
    光学性质计算类
    Optical Properties Calculator
    """

    def __init__(self, atoms: Atoms, calculator=None):
        """
        初始化光学性质计算器

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构
        calculator : DFT calculator
            DFT计算器
        """
        self.atoms = atoms
        self.calculator = calculator
        self.epsilon_data = None  # 介电函数数据

    def calculate_dielectric_function(self,
                                     energy_range: Tuple[float, float] = (0, 10),
                                     nenergy: int = 1000,
                                     eta: float = 0.1) -> Dict:
        """
        计算介电函数 ε(ω)
        Calculate dielectric function ε(ω)

        Parameters:
        -----------
        energy_range : tuple
            能量范围 (eV)
        nenergy : int
            能量点数
        eta : float
            展宽参数 (eV)

        Returns:
        --------
        dielectric_data : dict
            介电函数数据，包含 ε₁(ω) 和 ε₂(ω)
        """
        print("Calculating dielectric function...")

        energies = np.linspace(energy_range[0], energy_range[1], nenergy)

        # 这里应该调用DFT代码计算介电函数
        # 简化版本：使用洛伦兹模型近似
        epsilon_real, epsilon_imag = self._lorentz_model(
            energies, eta
        )

        self.epsilon_data = {
            'energies': energies,
            'epsilon_real': epsilon_real,
            'epsilon_imag': epsilon_imag,
        }

        return self.epsilon_data

    def _lorentz_model(self,
                      energies: np.ndarray,
                      eta: float,
                      oscillator_strength: float = 1.0,
                      resonance_energy: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        洛伦兹振子模型
        Lorentz oscillator model

        用于近似TMD材料的激子吸收
        For approximating exciton absorption in TMD materials
        """
        # 对于TMD材料，通常有多个激子峰（A, B激子等）
        # For TMD materials, there are typically multiple exciton peaks (A, B excitons, etc.)

        # MoS₂的A激子约在1.85 eV, B激子约在2.0 eV
        exciton_peaks = [
            {'energy': 1.85, 'strength': 1.0, 'width': 0.05},  # A exciton
            {'energy': 2.05, 'strength': 0.6, 'width': 0.05},  # B exciton
        ]

        epsilon_imag = np.zeros_like(energies)
        epsilon_real = np.ones_like(energies) * 5.0  # 背景介电常数

        for peak in exciton_peaks:
            E0 = peak['energy']
            f = peak['strength']
            gamma = peak['width']

            # 洛伦兹线型
            epsilon_imag += (f * gamma * energies) / (
                (energies**2 - E0**2)**2 + (gamma * energies)**2
            )

            # Kramers-Kronig关系计算实部
            epsilon_real += f * (energies**2 - E0**2) / (
                (energies**2 - E0**2)**2 + (gamma * energies)**2
            )

        return epsilon_real, epsilon_imag

    def calculate_absorption_spectrum(self,
                                     energy_range: Tuple[float, float] = (0, 5),
                                     nenergy: int = 1000) -> Dict:
        """
        计算光吸收谱
        Calculate optical absorption spectrum

        α(ω) = (4πω/c) * Im[ε(ω)]

        Parameters:
        -----------
        energy_range : tuple
            能量范围 (eV)
        nenergy : int
            能量点数

        Returns:
        --------
        absorption_data : dict
            吸收谱数据
        """
        print("Calculating absorption spectrum...")

        if self.epsilon_data is None:
            self.calculate_dielectric_function(energy_range, nenergy)

        energies = self.epsilon_data['energies']
        epsilon_imag = self.epsilon_data['epsilon_imag']

        # 吸收系数 α(ω)
        # α(ω) = 2ω*Im[ε(ω)]^(1/2)/c (简化形式)
        c = 137.036  # 光速 (原子单位)
        absorption = 2 * energies * np.sqrt(np.abs(epsilon_imag)) / c

        absorption_data = {
            'energies': energies,
            'absorption': absorption,
            'units': 'a.u.',
        }

        return absorption_data

    def calculate_reflectivity(self) -> Dict:
        """
        计算反射率
        Calculate reflectivity

        R(ω) = |(√ε - 1)/(√ε + 1)|²

        Returns:
        --------
        reflectivity_data : dict
            反射率数据
        """
        if self.epsilon_data is None:
            self.calculate_dielectric_function()

        epsilon = (self.epsilon_data['epsilon_real'] +
                  1j * self.epsilon_data['epsilon_imag'])

        sqrt_epsilon = np.sqrt(epsilon)
        reflectivity = np.abs((sqrt_epsilon - 1) / (sqrt_epsilon + 1))**2

        reflectivity_data = {
            'energies': self.epsilon_data['energies'],
            'reflectivity': reflectivity,
        }

        return reflectivity_data

    def calculate_refractive_index(self) -> Dict:
        """
        计算折射率
        Calculate refractive index

        n(ω) + iκ(ω) = √ε(ω)

        Returns:
        --------
        refractive_data : dict
            折射率数据 (实部n和虚部κ)
        """
        if self.epsilon_data is None:
            self.calculate_dielectric_function()

        epsilon = (self.epsilon_data['epsilon_real'] +
                  1j * self.epsilon_data['epsilon_imag'])

        n_complex = np.sqrt(epsilon)

        refractive_data = {
            'energies': self.epsilon_data['energies'],
            'n_real': n_complex.real,
            'n_imag': n_complex.imag,
        }

        return refractive_data


class ElectronPhotonCoupling:
    """
    电子-光子耦合计算类
    Electron-Photon Coupling Calculator

    计算电子-光子相互作用强度
    Calculate electron-photon interaction strength
    """

    def __init__(self, atoms: Atoms, calculator=None):
        """
        初始化

        Parameters:
        -----------
        atoms : ase.Atoms
            原子结构
        calculator : DFT calculator
            DFT计算器
        """
        self.atoms = atoms
        self.calculator = calculator

    def calculate_dipole_matrix_elements(self,
                                        band_indices: Tuple[int, int] = (0, 1),
                                        kpoint: np.ndarray = None) -> np.ndarray:
        """
        计算偶极跃迁矩阵元
        Calculate dipole transition matrix elements

        ⟨ψ_i|r|ψ_j⟩

        Parameters:
        -----------
        band_indices : tuple
            能带索引 (valence, conduction)
        kpoint : np.ndarray
            k点坐标

        Returns:
        --------
        dipole_matrix : np.ndarray
            偶极矩阵元 (3D vector)
        """
        print("Calculating dipole matrix elements...")

        # 这里应该从DFT波函数计算
        # 简化版本：返回典型值
        dipole_matrix = np.array([1.0, 0.5, 0.1])  # a.u.

        return dipole_matrix

    def calculate_coupling_strength(self,
                                   photon_energy: float,
                                   polarization: str = 'linear') -> Dict:
        """
        计算电子-光子耦合强度
        Calculate electron-photon coupling strength

        g = √(ω/(2ε₀V)) * ⟨ψ_v|e·r|ψ_c⟩

        Parameters:
        -----------
        photon_energy : float
            光子能量 (eV)
        polarization : str
            偏振方向: 'linear', 'circular'

        Returns:
        --------
        coupling_data : dict
            耦合强度数据
        """
        print(f"Calculating coupling strength for {photon_energy:.2f} eV photons...")

        # 计算偶极矩阵元
        dipole = self.calculate_dipole_matrix_elements()

        # 耦合强度 (简化计算)
        volume = self.atoms.get_volume()
        omega = photon_energy / 27.211  # 转换为原子单位

        # g ∝ √(ω/V) * |⟨r⟩|
        g = np.sqrt(omega / volume) * np.linalg.norm(dipole)

        coupling_data = {
            'photon_energy': photon_energy,
            'coupling_strength': g,
            'dipole_moment': dipole,
            'units': 'a.u.',
        }

        return coupling_data

    def calculate_rabi_frequency(self,
                                 field_strength: float,
                                 photon_energy: float) -> float:
        """
        计算Rabi频率
        Calculate Rabi frequency

        Ω_R = (e/ℏ) * E₀ * ⟨ψ_v|r|ψ_c⟩

        Parameters:
        -----------
        field_strength : float
            电场强度 (V/m)
        photon_energy : float
            光子能量 (eV)

        Returns:
        --------
        rabi_frequency : float
            Rabi频率 (THz)
        """
        # 计算偶极矩阵元
        dipole = self.calculate_dipole_matrix_elements()

        # Rabi频率 (简化)
        # Ω_R = μ * E / ℏ
        # 转换单位
        mu = np.linalg.norm(dipole) * 8.478e-30  # C·m
        E = field_strength  # V/m
        hbar = 1.055e-34  # J·s

        rabi_freq = mu * E / hbar  # rad/s
        rabi_freq_THz = rabi_freq / (2 * np.pi * 1e12)  # THz

        return rabi_freq_THz

    def calculate_exciton_binding_energy(self) -> float:
        """
        计算激子结合能
        Calculate exciton binding energy

        E_b = E_gap - E_exciton

        Returns:
        --------
        binding_energy : float
            激子结合能 (eV)
        """
        print("Calculating exciton binding energy...")

        # 对于TMD材料，激子结合能通常在0.3-0.5 eV
        # 这里应该通过GW+BSE计算得到
        # 简化版本：返回典型值

        binding_energy = 0.4  # eV (典型值对于MoS₂)

        return binding_energy


def calculate_optical_properties(atoms: Atoms,
                                 calculator=None,
                                 properties: List[str] = ['all']) -> Dict:
    """
    便捷函数：计算光学性质
    Convenience function: Calculate optical properties

    Parameters:
    -----------
    atoms : ase.Atoms
        原子结构
    calculator : DFT calculator
        DFT计算器
    properties : list
        要计算的性质列表

    Returns:
    --------
    results : dict
        所有光学性质结果

    Examples:
    ---------
    >>> from src.dft.structure import create_tmd_structure
    >>> from src.dft.calculator import create_calculator
    >>> mos2 = create_tmd_structure('MoS2')
    >>> calc = create_calculator('gpaw')
    >>> results = calculate_optical_properties(mos2, calc)
    """
    opt_calc = OpticalProperties(atoms, calculator)
    coupling_calc = ElectronPhotonCoupling(atoms, calculator)

    results = {}

    if 'all' in properties or 'dielectric' in properties:
        results['dielectric'] = opt_calc.calculate_dielectric_function()

    if 'all' in properties or 'absorption' in properties:
        results['absorption'] = opt_calc.calculate_absorption_spectrum()

    if 'all' in properties or 'reflectivity' in properties:
        results['reflectivity'] = opt_calc.calculate_reflectivity()

    if 'all' in properties or 'refractive_index' in properties:
        results['refractive_index'] = opt_calc.calculate_refractive_index()

    if 'all' in properties or 'coupling' in properties:
        results['coupling'] = coupling_calc.calculate_coupling_strength(
            photon_energy=2.0  # eV
        )

    if 'all' in properties or 'exciton' in properties:
        results['exciton_binding_energy'] = coupling_calc.calculate_exciton_binding_energy()

    return results


if __name__ == "__main__":
    # 测试代码
    print("Testing optical properties calculation...")

    from ase.build import mx2

    # 创建MoS₂结构
    mos2 = mx2(formula='MoS2', kind='2H', a=3.16, size=(1, 1, 1))

    # 计算光学性质
    results = calculate_optical_properties(mos2, properties=['absorption', 'coupling'])

    print("\nResults:")
    for key, value in results.items():
        print(f"  {key}: calculated")
