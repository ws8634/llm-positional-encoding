"""
位置编码模块集合

提供多种位置编码实现：
- 绝对位置编码：正弦余弦编码、可学习位置嵌入
- 相对位置编码：RoPE、ALiBi
- 实验模块：外推与插值验证
"""

from .absolute.sinusoidal import SinusoidalPositionalEncoding, create_sinusoidal_pe_matrix
from .absolute.learnable import (
    LearnablePositionalEncoding,
    LearnablePositionalEncodingWithSinInit
)
from .relative.rope import RoPEPositionalEncoding, apply_rope, verify_rope_relative_property
from .relative.alibi import ALiBiPositionalEncoding, get_alibi_slopes, visualize_alibi_bias
from .utils.injection import (
    create_positional_encoder,
    inject_positional_encoding,
    check_positional_encoding,
    PositionalEncodingWrapper
)

__version__ = "1.0.0"

__all__ = [
    "SinusoidalPositionalEncoding",
    "create_sinusoidal_pe_matrix",
    "LearnablePositionalEncoding",
    "LearnablePositionalEncodingWithSinInit",
    "RoPEPositionalEncoding",
    "apply_rope",
    "verify_rope_relative_property",
    "ALiBiPositionalEncoding",
    "get_alibi_slopes",
    "visualize_alibi_bias",
    "create_positional_encoder",
    "inject_positional_encoding",
    "check_positional_encoding",
    "PositionalEncodingWrapper",
]
