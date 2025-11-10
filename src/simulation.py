"""
主模拟框架
Main Simulation Framework

整合DFT计算和深度学习预测的主要接口
Main interface integrating DFT calculations and deep learning predictions
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from ase import Atoms
import torch

from .dft import create_tmd_structure, create_calculator, calculate_optical_properties
from .models import ElectronPhotonGNN, ElectronPhotonTransformer, build_graph_from_atoms
from .utils import TMDDataLoader, FeatureExtractor, DataNormalizer


class TMDSimulation:
    """
    TMD材料电子-光子相互作用模拟器
    TMD Material Electron-Photon Interaction Simulator

    整合DFT计算和机器学习预测
    Integrates DFT calculations and machine learning predictions
    """

    def __init__(self,
                 material: str = 'MoS2',
                 dft_backend: str = 'gpaw',
                 ml_model_type: str = 'gnn',
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        初始化模拟器

        Parameters:
        -----------
        material : str
            材料名称 (MoS2, WS2, etc.)
        dft_backend : str
            DFT后端 (gpaw, qe, vasp)
        ml_model_type : str
            机器学习模型类型 (gnn, transformer)
        device : str
            计算设备
        """
        self.material = material
        self.dft_backend = dft_backend
        self.ml_model_type = ml_model_type
        self.device = device

        # 初始化组件
        self.structure = None
        self.dft_calculator = None
        self.ml_model = None

        print(f"Initialized TMD Simulation for {material}")
        print(f"DFT Backend: {dft_backend}")
        print(f"ML Model: {ml_model_type}")
        print(f"Device: {device}")

    def create_structure(self,
                        structure_type: str = 'monolayer',
                        size: Tuple[int, int] = (3, 3),
                        **kwargs) -> Atoms:
        """
        创建TMD结构
        Create TMD structure

        Parameters:
        -----------
        structure_type : str
            结构类型: monolayer, bilayer, twisted_bilayer
        size : tuple
            超胞大小
        **kwargs : dict
            其他参数

        Returns:
        --------
        structure : ase.Atoms
            TMD结构
        """
        print(f"\nCreating {structure_type} structure...")
        self.structure = create_tmd_structure(
            material=self.material,
            structure_type=structure_type,
            size=size,
            **kwargs
        )

        print(f"✓ Created structure with {len(self.structure)} atoms")
        print(f"  Formula: {self.structure.get_chemical_formula()}")

        return self.structure

    def setup_dft_calculator(self, **kwargs):
        """
        设置DFT计算器
        Setup DFT calculator
        """
        print(f"\nSetting up DFT calculator ({self.dft_backend})...")

        try:
            self.dft_calculator = create_calculator(
                backend=self.dft_backend,
                **kwargs
            )
            print("✓ DFT calculator initialized")
        except Exception as e:
            print(f"Warning: Could not initialize DFT calculator: {e}")
            print("Using dummy calculator for testing")
            self.dft_calculator = None

    def run_dft_calculation(self,
                           properties: List[str] = ['all']) -> Dict:
        """
        运行DFT计算
        Run DFT calculation

        Parameters:
        -----------
        properties : list
            要计算的性质

        Returns:
        --------
        results : dict
            DFT计算结果
        """
        if self.structure is None:
            raise ValueError("Structure not created. Call create_structure() first.")

        print("\nRunning DFT calculation...")
        print(f"Properties to calculate: {properties}")

        results = calculate_optical_properties(
            self.structure,
            self.dft_calculator,
            properties=properties
        )

        print("✓ DFT calculation completed")

        return results

    def load_ml_model(self, model_path: Optional[str] = None, **kwargs):
        """
        加载机器学习模型
        Load machine learning model

        Parameters:
        -----------
        model_path : str, optional
            预训练模型路径
        **kwargs : dict
            模型参数
        """
        print(f"\nLoading ML model ({self.ml_model_type})...")

        if self.ml_model_type == 'gnn':
            self.ml_model = ElectronPhotonGNN(**kwargs)
        elif self.ml_model_type == 'transformer':
            self.ml_model = ElectronPhotonTransformer(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {self.ml_model_type}")

        self.ml_model = self.ml_model.to(self.device)

        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.ml_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded pretrained model from {model_path}")
        else:
            print("✓ Initialized new model (not pretrained)")

        self.ml_model.eval()

    def predict_with_ml(self, structure: Optional[Atoms] = None) -> np.ndarray:
        """
        使用机器学习模型预测
        Predict using machine learning model

        Parameters:
        -----------
        structure : ase.Atoms, optional
            原子结构（如果不提供，使用self.structure）

        Returns:
        --------
        prediction : np.ndarray
            预测结果
        """
        if self.ml_model is None:
            raise ValueError("ML model not loaded. Call load_ml_model() first.")

        structure = structure or self.structure
        if structure is None:
            raise ValueError("No structure provided.")

        print("\nMaking ML prediction...")

        self.ml_model.eval()
        with torch.no_grad():
            if self.ml_model_type == 'gnn':
                # 构建图数据
                graph = build_graph_from_atoms(structure)
                graph = graph.to(self.device)

                prediction = self.ml_model(
                    graph.atom_types,
                    graph.positions,
                    graph.edge_index,
                    graph.edge_attr
                )

            elif self.ml_model_type == 'transformer':
                # 准备序列数据
                atom_types = torch.tensor(
                    structure.get_atomic_numbers(),
                    dtype=torch.long,
                    device=self.device
                ).unsqueeze(0)

                positions = torch.tensor(
                    structure.get_positions(),
                    dtype=torch.float32,
                    device=self.device
                ).unsqueeze(0)

                prediction = self.ml_model(atom_types, positions)

        prediction = prediction.cpu().numpy()
        print(f"✓ Prediction: {prediction}")

        return prediction

    def compare_dft_ml(self,
                      dft_results: Dict,
                      ml_prediction: np.ndarray,
                      target_property: str = 'coupling') -> Dict:
        """
        比较DFT和ML结果
        Compare DFT and ML results

        Parameters:
        -----------
        dft_results : dict
            DFT计算结果
        ml_prediction : np.ndarray
            ML预测结果
        target_property : str
            目标性质

        Returns:
        --------
        comparison : dict
            比较结果
        """
        print("\nComparing DFT and ML results...")

        comparison = {
            'dft_value': None,
            'ml_value': ml_prediction,
            'difference': None,
            'relative_error': None,
        }

        if target_property in dft_results:
            dft_value = dft_results[target_property]
            if isinstance(dft_value, dict) and 'coupling_strength' in dft_value:
                dft_value = dft_value['coupling_strength']

            comparison['dft_value'] = dft_value
            comparison['difference'] = np.abs(dft_value - ml_prediction)

            if dft_value != 0:
                comparison['relative_error'] = (
                    comparison['difference'] / np.abs(dft_value) * 100
                )

        print("Comparison:")
        for key, value in comparison.items():
            print(f"  {key}: {value}")

        return comparison

    def run_full_simulation(self,
                           structure_type: str = 'monolayer',
                           size: Tuple[int, int] = (3, 3),
                           use_dft: bool = False,
                           use_ml: bool = True) -> Dict:
        """
        运行完整模拟
        Run full simulation

        Parameters:
        -----------
        structure_type : str
            结构类型
        size : tuple
            超胞大小
        use_dft : bool
            是否运行DFT计算
        use_ml : bool
            是否使用ML预测

        Returns:
        --------
        results : dict
            完整模拟结果
        """
        print("\n" + "="*60)
        print("Starting Full TMD Simulation")
        print("="*60)

        results = {}

        # 1. 创建结构
        structure = self.create_structure(structure_type, size)
        results['structure'] = structure

        # 2. DFT计算
        if use_dft:
            self.setup_dft_calculator()
            dft_results = self.run_dft_calculation()
            results['dft'] = dft_results

        # 3. ML预测
        if use_ml:
            if self.ml_model is None:
                self.load_ml_model()
            ml_prediction = self.predict_with_ml()
            results['ml'] = ml_prediction

        # 4. 比较（如果两者都运行）
        if use_dft and use_ml:
            comparison = self.compare_dft_ml(dft_results, ml_prediction)
            results['comparison'] = comparison

        print("\n" + "="*60)
        print("Simulation Completed")
        print("="*60)

        return results

    def save_results(self, results: Dict, output_dir: str = './results'):
        """
        保存结果
        Save results
        """
        import json
        from datetime import datetime

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.material}_{timestamp}_results.json"

        # 转换结果为可序列化格式
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, Atoms):
                serializable_results[key] = {
                    'formula': value.get_chemical_formula(),
                    'n_atoms': len(value),
                }
            else:
                try:
                    json.dumps(value)
                    serializable_results[key] = value
                except:
                    serializable_results[key] = str(value)

        save_path = output_path / filename
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=4)

        print(f"\n✓ Results saved to {save_path}")


def run_quick_simulation(material: str = 'MoS2',
                        structure_type: str = 'monolayer',
                        use_ml: bool = True) -> Dict:
    """
    快速模拟接口
    Quick simulation interface

    Parameters:
    -----------
    material : str
        材料名称
    structure_type : str
        结构类型
    use_ml : bool
        是否使用ML

    Returns:
    --------
    results : dict
        模拟结果

    Example:
    --------
    >>> results = run_quick_simulation('MoS2', 'monolayer')
    """
    sim = TMDSimulation(material=material, ml_model_type='gnn')
    results = sim.run_full_simulation(
        structure_type=structure_type,
        use_dft=False,  # DFT太慢，默认不运行
        use_ml=use_ml
    )
    return results


if __name__ == "__main__":
    print("Testing TMD Simulation Framework...")

    # 快速测试
    results = run_quick_simulation('MoS2', 'monolayer')

    print("\n✓ Simulation test completed!")
