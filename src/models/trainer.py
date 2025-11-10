"""
模型训练器
Model Trainer

提供训练、验证和测试深度学习模型的工具
Provides utilities for training, validating, and testing deep learning models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Optional, Callable, Tuple
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime


class TMDDataset(Dataset):
    """
    TMD材料数据集
    TMD Materials Dataset
    """

    def __init__(self,
                 structures: List,
                 targets: np.ndarray,
                 transform: Optional[Callable] = None):
        """
        Parameters:
        -----------
        structures : list
            原子结构列表
        targets : np.ndarray
            目标值（如吸收强度、耦合强度等）
        transform : callable, optional
            数据转换函数
        """
        self.structures = structures
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, idx: int) -> Tuple:
        structure = self.structures[idx]
        target = self.targets[idx]

        if self.transform:
            structure = self.transform(structure)

        return structure, target


class Trainer:
    """
    深度学习模型训练器
    Deep Learning Model Trainer
    """

    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 optimizer: Optional[optim.Optimizer] = None,
                 criterion: Optional[nn.Module] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 checkpoint_dir: str = './checkpoints',
                 log_dir: str = './logs'):
        """
        初始化训练器

        Parameters:
        -----------
        model : nn.Module
            要训练的模型
        train_loader : DataLoader
            训练数据加载器
        val_loader : DataLoader, optional
            验证数据加载器
        optimizer : optim.Optimizer, optional
            优化器
        criterion : nn.Module, optional
            损失函数
        device : str
            计算设备
        checkpoint_dir : str
            检查点保存目录
        log_dir : str
            日志保存目录
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir

        # 默认优化器和损失函数
        self.optimizer = optimizer or optim.Adam(model.parameters(), lr=1e-3)
        self.criterion = criterion or nn.MSELoss()

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
        }

        # 创建目录
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        self.best_val_loss = float('inf')

    def train_epoch(self) -> float:
        """
        训练一个epoch
        Train one epoch

        Returns:
        --------
        avg_loss : float
            平均训练损失
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            # 解析batch（根据具体数据格式）
            inputs, targets = batch
            inputs = self._to_device(inputs)
            targets = targets.to(self.device)

            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(**inputs) if isinstance(inputs, dict) else self.model(*inputs)

            # 计算损失
            loss = self.criterion(outputs, targets)

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 记录
            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self) -> float:
        """
        验证模型
        Validate model

        Returns:
        --------
        avg_loss : float
            平均验证损失
        """
        if self.val_loader is None:
            return 0.0

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                inputs, targets = batch
                inputs = self._to_device(inputs)
                targets = targets.to(self.device)

                outputs = self.model(**inputs) if isinstance(inputs, dict) else self.model(*inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def train(self,
              num_epochs: int,
              early_stopping_patience: int = 20,
              save_best: bool = True) -> Dict:
        """
        训练模型
        Train model

        Parameters:
        -----------
        num_epochs : int
            训练轮数
        early_stopping_patience : int
            早停耐心值
        save_best : bool
            是否保存最佳模型

        Returns:
        --------
        history : dict
            训练历史
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*60}")

            # 训练
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)

            # 验证
            val_loss = self.validate()
            self.history['val_loss'].append(val_loss)

            # 学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rate'].append(current_lr)

            # 学习率调度
            self.scheduler.step(val_loss)

            # 打印统计信息
            print(f"\nTrain Loss: {train_loss:.6f}")
            print(f"Val Loss:   {val_loss:.6f}")
            print(f"Learning Rate: {current_lr:.2e}")

            # 保存最佳模型
            if save_best and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                print(f"✓ New best model saved! (Val Loss: {val_loss:.6f})")
                patience_counter = 0
            else:
                patience_counter += 1

            # 早停
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

            # 定期保存检查点
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)

        # 保存训练历史
        self.save_history()

        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        print("="*60)

        return self.history

    def _to_device(self, inputs):
        """
        将输入移动到设备
        Move inputs to device
        """
        if isinstance(inputs, dict):
            return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                   for k, v in inputs.items()}
        elif isinstance(inputs, (list, tuple)):
            return [x.to(self.device) if isinstance(x, torch.Tensor) else x
                   for x in inputs]
        else:
            return inputs.to(self.device)

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        保存检查点
        Save checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
        }

        if is_best:
            path = os.path.join(self.checkpoint_dir, 'best_model.pth')
        else:
            path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """
        加载检查点
        Load checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']

        print(f"Checkpoint loaded from {path}")
        return checkpoint['epoch']

    def save_history(self):
        """
        保存训练历史
        Save training history
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.log_dir, f'training_history_{timestamp}.json')

        with open(path, 'w') as f:
            json.dump(self.history, f, indent=4)

        print(f"Training history saved to {path}")

    def evaluate(self, test_loader: DataLoader) -> Dict:
        """
        评估模型
        Evaluate model

        Parameters:
        -----------
        test_loader : DataLoader
            测试数据加载器

        Returns:
        --------
        metrics : dict
            评估指标
        """
        self.model.eval()

        predictions = []
        targets_list = []
        losses = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Evaluating'):
                inputs, targets = batch
                inputs = self._to_device(inputs)
                targets = targets.to(self.device)

                outputs = self.model(**inputs) if isinstance(inputs, dict) else self.model(*inputs)
                loss = self.criterion(outputs, targets)

                predictions.append(outputs.cpu().numpy())
                targets_list.append(targets.cpu().numpy())
                losses.append(loss.item())

        predictions = np.concatenate(predictions, axis=0)
        targets_array = np.concatenate(targets_list, axis=0)

        # 计算指标
        metrics = {
            'test_loss': np.mean(losses),
            'mae': np.mean(np.abs(predictions - targets_array)),
            'rmse': np.sqrt(np.mean((predictions - targets_array)**2)),
            'r2': self._r2_score(targets_array, predictions),
        }

        print("\nTest Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")

        return metrics

    @staticmethod
    def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算R²分数
        Calculate R² score
        """
        ss_res = np.sum((y_true - y_pred)**2)
        ss_tot = np.sum((y_true - np.mean(y_true))**2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0


def create_trainer(model: nn.Module,
                  train_loader: DataLoader,
                  val_loader: Optional[DataLoader] = None,
                  **kwargs) -> Trainer:
    """
    便捷函数：创建训练器
    Convenience function: Create trainer

    Examples:
    ---------
    >>> model = ElectronPhotonGNN(...)
    >>> trainer = create_trainer(model, train_loader, val_loader)
    >>> trainer.train(num_epochs=100)
    """
    return Trainer(model, train_loader, val_loader, **kwargs)


if __name__ == "__main__":
    print("Testing Trainer...")

    # 创建虚拟数据
    class DummyDataset(Dataset):
        def __len__(self):
            return 100

        def __getitem__(self, idx):
            x = torch.randn(10, 3)
            y = torch.randn(1)
            return x, y

    # 创建虚拟模型
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(30, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )

    # 创建数据加载器
    train_dataset = DummyDataset()
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # 创建训练器
    trainer = Trainer(model, train_loader)

    print("✓ Trainer initialization successful!")
