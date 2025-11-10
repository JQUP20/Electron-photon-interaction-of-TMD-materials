# TMD材料的电子-光子相互作用研究

## Electron-Photon Interaction in Transition Metal Dichalcogenides (TMDs)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 项目简介 | Project Overview

### 中文

本项目旨在通过结合**密度泛函理论（DFT）**和**深度学习方法**，研究二维过渡金属二硫化物（TMD）材料（如MoS₂、WS₂等）的电子-光子相互作用机制。

**主要研究内容：**
- 使用DFT计算TMD材料的电子结构和光学性质
- 建立深度学习模型预测电子-光子耦合强度
- 模拟光激发下的电子动力学过程
- 研究不同TMD材料的光学响应特性

**技术特点：**
- 🔬 基于第一性原理的DFT计算
- 🤖 深度神经网络加速模拟
- 📊 高效的数据处理和可视化
- 🔄 DFT与机器学习的无缝集成

### English

This project investigates the **electron-photon interaction mechanisms** in two-dimensional Transition Metal Dichalcogenide (TMD) materials (such as MoS₂, WS₂) by combining **Density Functional Theory (DFT)** and **Deep Learning** approaches.

**Key Research Topics:**
- DFT calculations of electronic structure and optical properties in TMD materials
- Deep learning models for predicting electron-photon coupling strength
- Simulation of electron dynamics under photoexcitation
- Investigation of optical response characteristics in various TMD materials

**Technical Features:**
- 🔬 First-principles DFT calculations
- 🤖 Deep neural networks for accelerated simulations
- 📊 Efficient data processing and visualization
- 🔄 Seamless integration of DFT and machine learning

---

## 🗂️ 项目结构 | Project Structure

```
Electron-photon-interaction-of-TMD-materials/
├── src/                          # 源代码 | Source code
│   ├── dft/                      # DFT计算模块 | DFT calculation modules
│   │   ├── structure.py          # 结构生成 | Structure generation
│   │   ├── calculator.py         # DFT计算器 | DFT calculator
│   │   └── properties.py         # 性质计算 | Properties calculation
│   ├── models/                   # 深度学习模型 | Deep learning models
│   │   ├── gnn.py               # 图神经网络 | Graph Neural Networks
│   │   ├── transformer.py        # Transformer模型 | Transformer models
│   │   └── trainer.py            # 训练器 | Training utilities
│   ├── utils/                    # 工具函数 | Utility functions
│   │   ├── data_loader.py        # 数据加载 | Data loading
│   │   ├── preprocessing.py      # 数据预处理 | Data preprocessing
│   │   └── metrics.py            # 评估指标 | Evaluation metrics
│   └── visualization/            # 可视化 | Visualization
│       ├── plotter.py            # 绘图工具 | Plotting tools
│       └── analysis.py           # 分析工具 | Analysis tools
├── data/                         # 数据目录 | Data directory
│   ├── raw/                      # 原始数据 | Raw data
│   ├── processed/                # 处理后数据 | Processed data
│   └── results/                  # 结果数据 | Results
├── notebooks/                    # Jupyter笔记本 | Jupyter notebooks
│   ├── 01_dft_calculations.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_analysis.ipynb
├── config/                       # 配置文件 | Configuration files
│   ├── dft_config.yaml
│   └── model_config.yaml
├── tests/                        # 测试代码 | Test code
├── docs/                         # 文档 | Documentation
├── requirements.txt              # Python依赖 | Dependencies
└── README.md                     # 本文件 | This file
```

---

## 🚀 快速开始 | Quick Start

### 1. 环境配置 | Environment Setup

```bash
# 克隆仓库 | Clone repository
git clone https://github.com/yourusername/Electron-photon-interaction-of-TMD-materials.git
cd Electron-photon-interaction-of-TMD-materials

# 创建虚拟环境 | Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# 安装依赖 | Install dependencies
pip install -r requirements.txt
```

### 2. DFT计算示例 | DFT Calculation Example

```python
from src.dft.structure import create_tmd_structure
from src.dft.calculator import DFTCalculator
from src.dft.properties import calculate_optical_properties

# 创建MoS₂结构 | Create MoS₂ structure
structure = create_tmd_structure('MoS2', lattice_constant=3.16)

# 初始化DFT计算器 | Initialize DFT calculator
calc = DFTCalculator(xc='PBE', kpts=(12, 12, 1))

# 计算光学性质 | Calculate optical properties
optical_props = calculate_optical_properties(structure, calc)
```

### 3. 深度学习模型训练 | Deep Learning Model Training

```python
from src.models.gnn import ElectronPhotonGNN
from src.models.trainer import Trainer
from src.utils.data_loader import TMDDataLoader

# 加载数据 | Load data
data_loader = TMDDataLoader('data/processed/')

# 创建模型 | Create model
model = ElectronPhotonGNN(
    input_dim=128,
    hidden_dim=256,
    output_dim=1
)

# 训练模型 | Train model
trainer = Trainer(model, data_loader)
trainer.train(epochs=100)
```

---

## 📊 主要功能 | Main Features

### 1. DFT计算模块 | DFT Calculation Module

- ✅ TMD材料结构生成（MoS₂, WS₂, MoSe₂等）
- ✅ 能带结构计算
- ✅ 光学吸收谱计算
- ✅ 介电函数计算
- ✅ 电子-声子耦合计算

### 2. 深度学习模型 | Deep Learning Models

- ✅ **图神经网络（GNN）**：处理原子结构图
- ✅ **Transformer模型**：捕获长程相互作用
- ✅ **物理信息神经网络（PINN）**：融合物理约束
- ✅ **迁移学习**：跨材料预测

### 3. 数据处理与分析 | Data Processing & Analysis

- ✅ DFT数据自动提取和处理
- ✅ 特征工程和数据增强
- ✅ 高维数据可视化
- ✅ 统计分析和不确定性量化

---

## 🔬 研究方法 | Research Methodology

### 工作流程 | Workflow

```
┌─────────────────┐
│  TMD结构生成     │
│  Structure Gen  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   DFT计算       │
│  DFT Calc       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  数据提取与处理  │
│  Data Process   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  深度学习训练   │
│  DL Training    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  预测与验证     │
│  Prediction     │
└─────────────────┘
```

### 理论基础 | Theoretical Foundation

1. **DFT计算**：基于Kohn-Sham方程求解电子结构
2. **光学响应**：通过时间依赖DFT（TDDFT）或RPA方法计算
3. **机器学习**：学习DFT结果与材料结构的映射关系
4. **加速预测**：使用训练好的模型快速预测新材料性质

---

## 📈 示例结果 | Example Results

### MoS₂的能带结构 | Band Structure of MoS₂
*(待添加 | To be added)*

### 光学吸收谱 | Optical Absorption Spectrum
*(待添加 | To be added)*

### 模型预测性能 | Model Prediction Performance
*(待添加 | To be added)*

---

## 🛠️ 依赖库 | Dependencies

主要依赖 | Main dependencies:
- Python >= 3.8
- PyTorch >= 2.0
- ASE (Atomic Simulation Environment)
- NumPy, SciPy, Pandas
- Matplotlib, Seaborn
- PyTorch Geometric (for GNN)
- GPAW or Quantum ESPRESSO (for DFT)

---

## 📚 参考文献 | References

1. Mak, K. F., & Shan, J. (2016). *Photonics and optoelectronics of 2D semiconductor transition metal dichalcogenides*. Nature Photonics, 10(4), 216-226.

2. Qiu, D. Y., et al. (2016). *Optical spectrum of MoS₂: many-body effects and diversity of exciton states*. Physical Review Letters, 111(21), 216805.

3. Xie, T., & Grossman, J. C. (2018). *Crystal graph convolutional neural networks for an accurate and interpretable prediction of material properties*. Physical Review Letters, 120(14), 145301.

4. Ramprasad, R., et al. (2017). *Machine learning in materials informatics: recent applications and prospects*. npj Computational Materials, 3(1), 1-13.

---

## 🤝 贡献指南 | Contributing

欢迎贡献代码、报告问题或提出建议！

We welcome contributions, bug reports, and suggestions!

1. Fork 本仓库 | Fork this repository
2. 创建特性分支 | Create feature branch (`git checkout -b feature/AmazingFeature`)
3. 提交更改 | Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 | Push to branch (`git push origin feature/AmazingFeature`)
5. 开启Pull Request | Open a Pull Request

---

## 📝 许可证 | License

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details

---

## 👥 作者与联系方式 | Authors & Contact

- **项目维护者 | Maintainer**: [Your Name]
- **邮箱 | Email**: your.email@example.com
- **GitHub**: [@yourusername](https://github.com/yourusername)

---

## 🙏 致谢 | Acknowledgments

感谢以下开源项目的支持：
- ASE (Atomic Simulation Environment)
- PyTorch and PyTorch Geometric
- GPAW / Quantum ESPRESSO
- Materials Project

---

## 📌 项目状态 | Project Status

🚧 **开发中 | In Development** - 活跃维护 | Actively maintained

**最后更新 | Last Updated**: 2025-11-10

**版本 | Version**: 0.1.0-alpha
