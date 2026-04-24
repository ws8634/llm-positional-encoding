"""
工具函数模块

提供位置编码的统一接口和辅助函数：
- 工厂函数：create_positional_encoder
- 统一注入：inject_positional_encoding
- 验证检查：check_positional_encoding
"""

from .injection import (
    create_positional_encoder,
    inject_positional_encoding,
    check_positional_encoding,
    PositionalEncodingWrapper,
)

__all__ = [
    "create_positional_encoder",
    "inject_positional_encoding",
    "check_positional_encoding",
    "PositionalEncodingWrapper",
]
