#!/usr/bin/env python3
"""
位置编码演示主入口

运行方式:
    python main.py
    或
    python -m positional_encoding.experiments
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from positional_encoding.experiments import run_demo

if __name__ == '__main__':
    results = run_demo()
    
    print("\n" + "="*60)
    print("项目说明")
    print("="*60)
    print("""
项目结构:
    positional_encoding/
    ├── __init__.py          # 包入口
    ├── absolute.py          # 绝对位置编码
    │   ├── PositionalEncodingBase (基类)
    │   ├── SinusoidalPositionalEncoding (正弦余弦)
    │   └── LearnedPositionalEncoding (可学习嵌入)
    ├── relative.py          # 相对位置编码
    │   ├── RotaryPositionalEncoding (RoPE)
    │   └── ALiBiPositionalEncoding (ALiBi)
    ├── attention.py         # 带位置编码的多头注意力
    │   └── MultiHeadAttentionWithPE
    └── experiments.py       # 实验与演示
        ├── ExtrapolationExperiment
        └── run_demo()

位置编码类型对比:
┌─────────────────────┬────────────────┬──────────┬─────────────┐
│ 类型                 │ 注入方式       │ 外推能力 │ 参数数量    │
├─────────────────────┼────────────────┼──────────┼─────────────┤
│ Sinusoidal (正弦)    │ 加法 (q,k前)  │ ✓ 优秀   │ 0           │
│ Learned (可学习)     │ 加法 (q,k前)  │ ✗ 无    │ max_len*d   │
│ RoPE (旋转)          │ 旋转 (q,k上)  │ ✓ 优秀   │ 0           │
│ ALiBi (线性偏置)     │ 偏置 (分数上) │ ✓ 优秀   │ num_heads   │
│ None (无位置编码)    │ 无            │ -        │ 0           │
└─────────────────────┴────────────────┴──────────┴─────────────┘

使用场景建议:
1. 序列长度可能超过训练长度 → 使用 Sinusoidal, RoPE, 或 ALiBi
2. 需要学习复杂位置模式 → 使用 Learned
3. 长序列生成任务 (如 LLaMA) → 使用 RoPE
4. 极度追求长序列外推 → 使用 ALiBi
5. 简单 baseline 对比 → 使用 Sinusoidal

关键约定:
- d_model 必须为偶数 (Sinusoidal, RoPE)
- d_model 必须能被 num_heads 整除
- 对于 RoPE, d_k = d_model/num_heads 也必须为偶数

依赖安装:
    pip install -r requirements.txt

从零克隆运行:
    git clone <repo>
    cd 07-llm-positional-encoding
    pip install -r requirements.txt
    python main.py
""")
