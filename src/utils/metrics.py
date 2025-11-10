"""
评估指标模块
Evaluation Metrics Module

用于评估模型预测性能的各种指标
Various metrics for evaluating model prediction performance
"""

import numpy as np
from typing import Dict, Optional
from scipy.stats import pearsonr, spearmanr


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    平均绝对误差 (MAE)
    Mean Absolute Error
    """
    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    均方误差 (MSE)
    Mean Squared Error
    """
    return np.mean((y_true - y_pred)**2)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    均方根误差 (RMSE)
    Root Mean Squared Error
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_percentage_error(y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   epsilon: float = 1e-8) -> float:
    """
    平均绝对百分比误差 (MAPE)
    Mean Absolute Percentage Error
    """
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    决定系数 (R²)
    Coefficient of Determination
    """
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0


def pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    皮尔逊相关系数
    Pearson Correlation Coefficient
    """
    corr, _ = pearsonr(y_true, y_pred)
    return corr


def spearman_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    斯皮尔曼相关系数
    Spearman Correlation Coefficient
    """
    corr, _ = spearmanr(y_true, y_pred)
    return corr


def max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    最大误差
    Maximum Error
    """
    return np.max(np.abs(y_true - y_pred))


def explained_variance_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    解释方差分数
    Explained Variance Score
    """
    var_y = np.var(y_true)
    return 1 - np.var(y_true - y_pred) / var_y if var_y != 0 else 0.0


def spectrum_similarity(spectrum1: np.ndarray,
                       spectrum2: np.ndarray,
                       method: str = 'cosine') -> float:
    """
    光谱相似度
    Spectrum Similarity

    Parameters:
    -----------
    spectrum1, spectrum2 : np.ndarray
        两个光谱
    method : str
        相似度方法: 'cosine', 'euclidean', 'manhattan'

    Returns:
    --------
    similarity : float
        相似度分数
    """
    if method == 'cosine':
        # 余弦相似度
        dot_product = np.dot(spectrum1, spectrum2)
        norm1 = np.linalg.norm(spectrum1)
        norm2 = np.linalg.norm(spectrum2)
        return dot_product / (norm1 * norm2) if norm1 * norm2 != 0 else 0.0

    elif method == 'euclidean':
        # 欧氏距离（转换为相似度）
        distance = np.linalg.norm(spectrum1 - spectrum2)
        return 1 / (1 + distance)

    elif method == 'manhattan':
        # 曼哈顿距离（转换为相似度）
        distance = np.sum(np.abs(spectrum1 - spectrum2))
        return 1 / (1 + distance)

    else:
        raise ValueError(f"Unknown method: {method}")


def calculate_all_metrics(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         prefix: str = '') -> Dict[str, float]:
    """
    计算所有评估指标
    Calculate all evaluation metrics

    Parameters:
    -----------
    y_true : np.ndarray
        真实值
    y_pred : np.ndarray
        预测值
    prefix : str
        指标名称前缀

    Returns:
    --------
    metrics : dict
        所有指标的字典
    """
    metrics = {}

    try:
        metrics[f'{prefix}MAE'] = mean_absolute_error(y_true, y_pred)
        metrics[f'{prefix}MSE'] = mean_squared_error(y_true, y_pred)
        metrics[f'{prefix}RMSE'] = root_mean_squared_error(y_true, y_pred)
        metrics[f'{prefix}R2'] = r2_score(y_true, y_pred)
        metrics[f'{prefix}Pearson'] = pearson_correlation(y_true, y_pred)
        metrics[f'{prefix}Spearman'] = spearman_correlation(y_true, y_pred)
        metrics[f'{prefix}MaxError'] = max_error(y_true, y_pred)
        metrics[f'{prefix}ExplainedVar'] = explained_variance_score(y_true, y_pred)
    except Exception as e:
        print(f"Warning: Error calculating metrics: {e}")

    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Metrics"):
    """
    打印指标
    Print metrics

    Parameters:
    -----------
    metrics : dict
        指标字典
    title : str
        标题
    """
    print(f"\n{title}")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"{key:20s}: {value:10.6f}")
    print("=" * 60)


class MetricsTracker:
    """
    指标追踪器
    Metrics Tracker

    用于跟踪训练过程中的指标变化
    Track metrics changes during training
    """

    def __init__(self):
        self.history = {}

    def update(self, epoch: int, metrics: Dict[str, float]):
        """
        更新指标
        Update metrics

        Parameters:
        -----------
        epoch : int
            当前epoch
        metrics : dict
            指标字典
        """
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append((epoch, value))

    def get_best(self, metric_name: str, mode: str = 'min') -> tuple:
        """
        获取最佳指标
        Get best metric

        Parameters:
        -----------
        metric_name : str
            指标名称
        mode : str
            'min' 或 'max'

        Returns:
        --------
        best_epoch, best_value : tuple
            最佳epoch和值
        """
        if metric_name not in self.history:
            return None, None

        values = self.history[metric_name]
        if mode == 'min':
            best_idx = np.argmin([v[1] for v in values])
        else:
            best_idx = np.argmax([v[1] for v in values])

        return values[best_idx]

    def get_history(self, metric_name: str) -> np.ndarray:
        """
        获取指标历史
        Get metric history
        """
        if metric_name not in self.history:
            return np.array([])

        return np.array(self.history[metric_name])

    def summary(self):
        """
        打印摘要
        Print summary
        """
        print("\nMetrics Summary")
        print("=" * 60)
        for metric_name in self.history.keys():
            values = [v[1] for v in self.history[metric_name]]
            print(f"{metric_name:20s}:")
            print(f"  Current: {values[-1]:.6f}")
            print(f"  Best:    {np.min(values):.6f}")
            print(f"  Mean:    {np.mean(values):.6f}")
            print(f"  Std:     {np.std(values):.6f}")
        print("=" * 60)


if __name__ == "__main__":
    print("Testing Metrics...")

    # 生成测试数据
    y_true = np.random.randn(100)
    y_pred = y_true + np.random.randn(100) * 0.1

    # 计算指标
    metrics = calculate_all_metrics(y_true, y_pred)
    print_metrics(metrics, "Test Metrics")

    # 测试指标追踪器
    tracker = MetricsTracker()
    for epoch in range(10):
        tracker.update(epoch, {'loss': np.random.rand()})

    tracker.summary()

    print("\n✓ Metrics test passed!")
