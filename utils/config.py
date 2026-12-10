from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelConfig:
    """模型配置"""
    name: str  # 模型名称
    model_type: str  # 'bert', 'electra', 'xlnet', 'roberta'
    pretrained_path: str  # 预训练模型路径
    classifier_class: str  # 分类器类名
    num_classes: int  # 类别数量
    class_names: List[str]  # 类别名称列表


@dataclass
class TaskConfig:
    """任务配置"""
    task_type: str  # 'sentiment' or 'sensory'
    output_name: str  # 输出文件前缀
    file_path: str = str(PROJECT_ROOT / 'data_wash_clean.csv')


@dataclass
class TrainingConfig:
    """训练配置"""
    epochs: int = 10
    batch_size: int = 64
    max_length: int = 128
    learning_rate: float = 1e-5
    weight_decay: float = 1e-7
    grad_clip: Optional[float] = None  # 梯度裁剪阈值
    debug_mode: bool = False
    debug_size: int = 500
    num_workers: int = 0
    indices_dir: str = str(PROJECT_ROOT / 'utils' / 'cucp_benchmark_splits')
    seed: int = 42
