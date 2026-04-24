"""
绝对位置编码模块

包含两种绝对位置编码实现：
- 正弦余弦编码 (SinusoidalPositionalEncoding)
- 可学习位置嵌入 (LearnablePositionalEncoding)
"""

from .sinusoidal import SinusoidalPositionalEncoding, create_sinusoidal_pe_matrix
from .learnable import (
    LearnablePositionalEncoding,
    LearnablePositionalEncodingWithSinInit
)

__all__ = [
    "SinusoidalPositionalEncoding",
    "create_sinusoidal_pe_matrix",
    "LearnablePositionalEncoding",
    "LearnablePositionalEncodingWithSinInit",
]
