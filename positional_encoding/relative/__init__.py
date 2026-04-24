"""
相对位置编码模块

包含两种相对位置编码实现：
- RoPE (Rotary Position Embedding)：旋转位置嵌入
- ALiBi (Attention with Linear Biases)：线性偏置注意力
"""

from .rope import RoPEPositionalEncoding, apply_rope, verify_rope_relative_property
from .alibi import ALiBiPositionalEncoding, get_alibi_slopes, visualize_alibi_bias

__all__ = [
    "RoPEPositionalEncoding",
    "apply_rope",
    "verify_rope_relative_property",
    "ALiBiPositionalEncoding",
    "get_alibi_slopes",
    "visualize_alibi_bias",
]
