"""
位置编码注入工具函数

提供统一的接口来创建和使用不同类型的位置编码。

主要功能：
1. 工厂函数：根据配置创建位置编码器
2. 统一注入函数：处理不同类型位置编码的注入方式
3. 配置管理：支持从字典或参数创建编码器

注入方式说明：
    - 绝对编码（正弦、可学习）：直接相加
    - 相对编码（RoPE）：在注意力计算时应用旋转
    - 相对编码（ALiBi）：在注意力分数上添加偏置
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union, Tuple

from ..absolute.sinusoidal import SinusoidalPositionalEncoding
from ..absolute.learnable import (
    LearnablePositionalEncoding, 
    LearnablePositionalEncodingWithSinInit
)


PositionalEncoderType = Union[
    SinusoidalPositionalEncoding,
    LearnablePositionalEncoding,
    LearnablePositionalEncodingWithSinInit
]


def create_positional_encoder(
    encoding_type: str,
    d_model: int,
    max_len: int = 5000,
    dropout: float = 0.1,
    **kwargs
) -> PositionalEncoderType:
    """
    工厂函数：根据类型创建位置编码器
    
    统一的创建接口，便于在不同编码类型之间切换
    
    Args:
        encoding_type: 编码类型，可选：
            - 'sinusoidal': 正弦余弦绝对编码
            - 'learnable': 可学习位置嵌入
            - 'learnable_sin_init': 用正弦编码初始化的可学习嵌入
        d_model: 模型维度
        max_len: 最大序列长度（或最大位置数）
        dropout: Dropout 概率
        **kwargs: 其他参数，传递给具体的编码器
        
        对于 sinusoidal：
            - scale_factor: 缩放因子
        
        对于 learnable：
            - padding_idx: 填充位置索引
            - max_position_embeddings: 最大位置数（覆盖 max_len）
    
    Returns:
        位置编码器实例
    
    Example:
        >>> # 创建正弦编码器
        >>> pe_sin = create_positional_encoder('sinusoidal', d_model=512)
        >>> 
        >>> # 创建可学习编码器
        >>> pe_learn = create_positional_encoder('learnable', d_model=512, max_len=1024)
        >>> 
        >>> # 统一接口使用
        >>> x = torch.randn(32, 50, 512)
        >>> out_sin = pe_sin(x)
        >>> out_learn = pe_learn(x)
    """
    encoding_type = encoding_type.lower()
    
    if encoding_type == 'sinusoidal':
        return SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
            scale_factor=kwargs.get('scale_factor', 1.0)
        )
    
    elif encoding_type == 'learnable':
        max_pos = kwargs.get('max_position_embeddings', max_len)
        return LearnablePositionalEncoding(
            d_model=d_model,
            max_position_embeddings=max_pos,
            dropout=dropout,
            padding_idx=kwargs.get('padding_idx', None)
        )
    
    elif encoding_type in ['learnable_sin_init', 'learnable_with_sin_init']:
        max_pos = kwargs.get('max_position_embeddings', max_len)
        return LearnablePositionalEncodingWithSinInit(
            d_model=d_model,
            max_position_embeddings=max_pos,
            dropout=dropout,
            padding_idx=kwargs.get('padding_idx', None)
        )
    
    else:
        raise ValueError(
            f"Unknown encoding type: {encoding_type}. "
            f"Available: 'sinusoidal', 'learnable', 'learnable_sin_init'"
        )


def inject_positional_encoding(
    x: torch.Tensor,
    encoder: PositionalEncoderType,
    **kwargs
) -> torch.Tensor:
    """
    统一的位置编码注入函数
    
    对于绝对位置编码（正弦、可学习），直接调用编码器的 forward 方法。
    这个函数作为统一的接口层。
    
    注意：相对位置编码（RoPE、ALiBi）有不同的注入方式：
        - RoPE: 在注意力计算中对 query 和 key 应用旋转
        - ALiBi: 在注意力分数上添加偏置
    
    Args:
        x: 输入张量，形状为 (batch_size, seq_len, d_model)
        encoder: 位置编码器实例
        **kwargs: 其他参数传递给 encoder.forward()
            - offset: 位置偏移量（正弦编码）
            - position_ids: 自定义位置 ID（可学习编码）
            - extrapolation_strategy: 外推策略（可学习编码）
    
    Returns:
        注入位置编码后的张量
    """
    return encoder(x, **kwargs)


def check_positional_encoding(
    encoder: PositionalEncoderType,
    x: torch.Tensor,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    检查位置编码的正确性
    
    进行一系列验证：
    1. 形状检查：输出形状与输入相同
    2. 数值检查：位置编码被正确添加
    3. 确定性检查（正弦编码）：同一位置输出相同
    4. 唯一性检查：不同位置的编码应该不同
    
    Args:
        encoder: 位置编码器
        x: 输入张量
        verbose: 是否打印详细信息
    
    Returns:
        检查结果字典
    """
    results = {}
    
    batch_size, seq_len, d_model = x.shape
    
    was_training = encoder.training
    encoder.eval()
    
    with torch.no_grad():
        x_clone = x.clone()
        output = encoder(x_clone)
        
        if output.shape == x.shape:
            results['shape_check'] = {'status': 'PASS', 'shape': output.shape}
        else:
            results['shape_check'] = {
                'status': 'FAIL', 
                'expected': x.shape, 
                'got': output.shape
            }
        
        if isinstance(encoder, SinusoidalPositionalEncoding):
            pe = encoder.get_pe_matrix(seq_len)
            expected = x + pe.unsqueeze(0)
            diff = torch.abs(output - expected).max().item()
            
            if diff < 1e-5:
                results['value_check'] = {'status': 'PASS', 'max_diff': diff}
            else:
                results['value_check'] = {'status': 'FAIL', 'max_diff': diff}
            
            output2 = encoder(x.clone())
            if torch.allclose(output, output2):
                results['determinism_check'] = {'status': 'PASS'}
            else:
                results['determinism_check'] = {'status': 'FAIL'}
    
    if was_training:
        encoder.train()
    
    if seq_len > 1 and d_model > 0:
        if isinstance(encoder, SinusoidalPositionalEncoding):
            pe = encoder.get_pe_matrix(min(seq_len, 10))
            if len(torch.unique(pe, dim=0)) == pe.shape[0]:
                results['uniqueness_check'] = {'status': 'PASS', 'checked_positions': pe.shape[0]}
            else:
                results['uniqueness_check'] = {'status': 'WARN', 'message': 'Some positions have identical encoding'}
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Positional Encoding Check: {type(encoder).__name__}")
        print(f"{'='*60}")
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        
        for check_name, result in results.items():
            status = result.get('status', 'UNKNOWN')
            if status == 'PASS':
                status_str = "[\u2713 PASS]"
            elif status == 'FAIL':
                status_str = "[\u2717 FAIL]"
            else:
                status_str = f"[{status}]"
            
            print(f"\n{check_name.replace('_', ' ').title()}: {status_str}")
            for key, value in result.items():
                if key != 'status':
                    print(f"  {key}: {value}")
    
    all_passed = all(r.get('status') == 'PASS' for r in results.values())
    results['all_passed'] = all_passed
    
    return results


class PositionalEncodingWrapper(nn.Module):
    """
    位置编码器包装器
    
    提供统一的接口，支持：
    1. 配置化创建
    2. 状态保存和加载
    3. 类型信息
    
    用法：
        >>> wrapper = PositionalEncodingWrapper(
        ...     encoding_type='sinusoidal',
        ...     d_model=512,
        ...     max_len=1000
        ... )
        >>> x = torch.randn(32, 50, 512)
        >>> out = wrapper(x)
    """
    
    def __init__(
        self,
        encoding_type: str,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        **kwargs
    ):
        super().__init__()
        
        self.encoding_type = encoding_type
        self.d_model = d_model
        self.max_len = max_len
        
        self.encoder = create_positional_encoder(
            encoding_type=encoding_type,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
            **kwargs
        )
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.encoder(x, **kwargs)
    
    def get_config(self) -> Dict[str, Any]:
        """
        获取配置字典，用于重建编码器
        """
        return {
            'encoding_type': self.encoding_type,
            'd_model': self.d_model,
            'max_len': self.max_len,
        }
    
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'PositionalEncodingWrapper':
        """
        从配置字典创建编码器
        """
        return cls(**config)
