#!/usr/bin/env python3
"""
位置编码演示脚本

主入口脚本，用于演示和验证所有位置编码实现。

运行方式：
    python demo.py

功能：
    1. 基本自检：验证所有位置编码模块的正确性
    2. 形状检查：打印关键张量形状
    3. 外推实验：验证超过训练长度时的行为
    4. RoPE 性质验证：验证相对位置性质
    5. ALiBi 可视化：展示偏置矩阵
    6. 可视化保存：生成位置编码热力图

约定：
    - d_model 必须为偶数（用于正弦编码和 RoPE）
    - 位置索引从 0 开始
    - 所有实现支持 batch 维度和变长序列
"""

import torch
import torch.nn as nn
import sys
from typing import Dict, Any

sys.path.insert(0, '.')

from positional_encoding import (
    SinusoidalPositionalEncoding,
    LearnablePositionalEncoding,
    LearnablePositionalEncodingWithSinInit,
    RoPEPositionalEncoding,
    ALiBiPositionalEncoding,
    create_positional_encoder,
    check_positional_encoding,
    verify_rope_relative_property,
    visualize_alibi_bias,
)
from positional_encoding.experiments import run_all_experiments


def print_header(title: str, width: int = 70):
    """打印标题"""
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def run_basic_sanity_checks() -> Dict[str, Any]:
    """
    运行基本自检：验证所有位置编码的基本功能
    
    检查内容：
        1. 张量形状正确性
        2. 数值计算正确性
        3. 确定性（正弦编码）
        4. 唯一性（不同位置编码不同）
    """
    print_header("1. 基本自检 (Basic Sanity Checks)")
    
    results = {}
    
    D_MODEL = 64
    BATCH_SIZE = 4
    SEQ_LEN = 32
    
    print(f"\n[配置]")
    print(f"  d_model: {D_MODEL}")
    print(f"  batch_size: {BATCH_SIZE}")
    print(f"  seq_len: {SEQ_LEN}")
    
    x = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    print(f"\n输入张量形状: {x.shape}")
    
    print_header("1.1 正弦余弦绝对位置编码")
    
    pe_sin = SinusoidalPositionalEncoding(
        d_model=D_MODEL,
        max_len=5000,
        dropout=0.1
    )
    
    print(f"\n编码器信息:")
    print(f"  类型: {type(pe_sin).__name__}")
    print(f"  d_model: {pe_sin.d_model}")
    print(f"  预计算 max_len: {pe_sin.max_len}")
    print(f"  位置编码 buffer 形状: {pe_sin.pe.shape}")
    
    output = pe_sin(x)
    print(f"\n前向传播输出形状: {output.shape}")
    
    check_result = check_positional_encoding(pe_sin, x, verbose=True)
    results['sinusoidal'] = check_result
    
    pe_matrix = pe_sin.get_pe_matrix(SEQ_LEN)
    print(f"\n位置编码矩阵形状: {pe_matrix.shape}")
    print(f"位置 0 的前 5 个维度: {pe_matrix[0, :5].numpy()}")
    print(f"位置 1 的前 5 个维度: {pe_matrix[1, :5].numpy()}")
    
    print_header("1.2 可学习位置嵌入")
    
    pe_learn = LearnablePositionalEncoding(
        d_model=D_MODEL,
        max_position_embeddings=512,
        dropout=0.1
    )
    
    print(f"\n编码器信息:")
    print(f"  类型: {type(pe_learn).__name__}")
    print(f"  d_model: {pe_learn.d_model}")
    print(f"  最大位置数: {pe_learn.max_position_embeddings}")
    print(f"  位置嵌入权重形状: {pe_learn.position_embeddings.weight.shape}")
    
    output_learn = pe_learn(x)
    print(f"\n前向传播输出形状: {output_learn.shape}")
    
    print(f"\n尝试超出范围的位置（演示外推策略）：")
    x_long = torch.randn(2, 600, D_MODEL)
    try:
        _ = pe_learn(x_long)
        print(f"  意外成功！")
    except ValueError as e:
        print(f"  预期错误（超出范围）: {str(e)[:80]}...")
    
    print(f"\n使用 clamp 策略外推：")
    output_clamp = pe_learn(x_long, extrapolation_strategy='clamp')
    print(f"  输出形状: {output_clamp.shape}")
    
    results['learnable'] = {'output_shape': tuple(output_learn.shape)}
    
    print_header("1.3 正弦初始化的可学习嵌入")
    
    pe_sin_init = LearnablePositionalEncodingWithSinInit(
        d_model=D_MODEL,
        max_position_embeddings=512
    )
    
    pe_sin_ref = SinusoidalPositionalEncoding(d_model=D_MODEL, max_len=512)
    
    init_embeds = pe_sin_init.get_position_embeddings()
    sin_embeds = pe_sin_ref.get_pe_matrix(512)
    
    diff = torch.abs(init_embeds - sin_embeds).max().item()
    print(f"\n验证正弦初始化：")
    print(f"  与纯正弦编码的最大差异: {diff:.2e}")
    print(f"  初始化正确: {diff < 1e-5}")
    
    results['learnable_sin_init'] = {'max_diff_from_sin': diff}
    
    print_header("1.4 工厂函数测试")
    
    print(f"\n使用 create_positional_encoder 创建各种编码器：")
    
    encoder_types = ['sinusoidal', 'learnable', 'learnable_sin_init']
    for enc_type in encoder_types:
        encoder = create_positional_encoder(enc_type, d_model=D_MODEL)
        output_test = encoder(x)
        print(f"  {enc_type}: 输出形状 {output_test.shape}")
    
    results['factory_function'] = {'tested_types': encoder_types}
    
    return results


def run_rope_demo() -> Dict[str, Any]:
    """
    RoPE 演示：验证相对位置性质
    """
    print_header("2. RoPE (旋转位置嵌入) 演示")
    
    D_MODEL = 64
    results = {}
    
    rope = RoPEPositionalEncoding(d_model=D_MODEL, max_len=1000)
    
    print(f"\n编码器信息:")
    print(f"  类型: {type(rope).__name__}")
    print(f"  d_model: {rope.d_model}")
    print(f"  预计算 max_len: {rope.max_len}")
    print(f"  cos 缓存形状: {rope.freqs_cos.shape}")
    print(f"  sin 缓存形状: {rope.freqs_sin.shape}")
    
    print(f"\n[关键性质验证]")
    print(f"RoPE 的核心性质：相同相对距离的位置对具有相同的注意力分数")
    
    verify_result = verify_rope_relative_property(
        d_model=D_MODEL,
        positions=[(0, 2), (10, 12), (50, 52)],
        verbose=True
    )
    results['relative_property'] = verify_result
    
    print(f"\n[旋转矩阵可视化]")
    print(f"位置 0 的旋转矩阵（前 4x4 子矩阵）：")
    rot_matrix_0 = rope.get_rotation_matrix(0, d=8)
    print(rot_matrix_0[:4, :4].numpy())
    
    print(f"\n位置 1 的旋转矩阵（前 4x4 子矩阵）：")
    rot_matrix_1 = rope.get_rotation_matrix(1, d=8)
    print(rot_matrix_1[:4, :4].numpy())
    
    print(f"\n[实际应用示例]")
    print(f"模拟多头注意力中的 RoPE 应用：")
    
    BATCH = 2
    NUM_HEADS = 4
    SEQ_LEN = 16
    D_PER_HEAD = D_MODEL // NUM_HEADS
    
    q = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, D_PER_HEAD)
    k = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, D_PER_HEAD)
    
    print(f"\n  Query 形状: {q.shape}")
    print(f"  Key 形状: {k.shape}")
    
    rope_per_head = RoPEPositionalEncoding(d_model=D_PER_HEAD, max_len=1000)
    
    q_rot = torch.stack([
        rope_per_head(q[:, h, :, :]) 
        for h in range(NUM_HEADS)
    ], dim=1)
    
    k_rot = torch.stack([
        rope_per_head(k[:, h, :, :]) 
        for h in range(NUM_HEADS)
    ], dim=1)
    
    print(f"  旋转后 Query 形状: {q_rot.shape}")
    print(f"  旋转后 Key 形状: {k_rot.shape}")
    
    attn_scores = torch.matmul(q_rot, k_rot.transpose(-1, -2)) / (D_PER_HEAD ** 0.5)
    print(f"  注意力分数形状: {attn_scores.shape}")
    
    results['application_example'] = {
        'q_shape': tuple(q.shape),
        'q_rot_shape': tuple(q_rot.shape),
        'attn_scores_shape': tuple(attn_scores.shape)
    }
    
    return results


def run_alibi_demo() -> Dict[str, Any]:
    """
    ALiBi 演示：展示线性偏置注意力
    """
    print_header("3. ALiBi (线性偏置注意力) 演示")
    
    NUM_HEADS = 4
    SEQ_LEN = 10
    
    results = {}
    
    alibi = ALiBiPositionalEncoding(num_heads=NUM_HEADS, max_len=1000)
    
    print(f"\n编码器信息:")
    print(f"  类型: {type(alibi).__name__}")
    print(f"  注意力头数: {alibi.num_heads}")
    print(f"  预计算 max_len: {alibi.max_len}")
    
    print(f"\n[斜率计算]")
    print(f"ALiBi 斜率按几何级数排列: m_k = 2^(-8/n * k)")
    print(f"其中 n = {NUM_HEADS} 是头数")
    
    slopes = alibi.slopes
    print(f"\n各头的斜率:")
    for i, s in enumerate(slopes):
        print(f"  头 {i}: {s.item():.6f} (1/{2**(i+1) if 2**(i+1) <= 256 else '...'})")
    
    print(f"\n[偏置矩阵可视化]")
    viz_result = visualize_alibi_bias(
        num_heads=NUM_HEADS,
        seq_len=SEQ_LEN,
        verbose=True
    )
    results['visualization'] = viz_result
    
    print(f"\n[实际应用示例]")
    print(f"模拟因果注意力中的 ALiBi 应用：")
    
    BATCH = 2
    D_PER_HEAD = 16
    
    q = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, D_PER_HEAD)
    k = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, D_PER_HEAD)
    
    attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (D_PER_HEAD ** 0.5)
    print(f"\n  原始注意力分数形状: {attn_scores.shape}")
    
    attn_scores_with_bias = alibi(attn_scores, is_causal=True)
    print(f"  添加 ALiBi 偏置后形状: {attn_scores_with_bias.shape}")
    
    causal_bias = alibi.get_causal_alibi_bias(seq_len=SEQ_LEN)
    print(f"\n  因果偏置矩阵形状: {causal_bias.shape}")
    print(f"  第一个头的因果偏置（前 5x5）：")
    print(causal_bias[0, 0, :5, :5].numpy())
    
    results['application_example'] = {
        'original_scores_shape': tuple(attn_scores.shape),
        'biased_scores_shape': tuple(attn_scores_with_bias.shape)
    }
    
    return results


def run_comparison_summary():
    """
    打印各种位置编码的对比总结
    """
    print_header("4. 位置编码对比总结")
    
    summary = """
编码类型        | 参数 | 注入方式       | 外推能力 | 相对位置感知 | 典型应用场景
----------------|------|----------------|----------|--------------|------------------
正弦编码        | 无   | 与嵌入相加     | 优秀     | 隐式         | 传统Transformer
可学习编码      | 有   | 与嵌入相加     | 需处理   | 从数据学习   | BERT, GPT-2
RoPE            | 无   | 旋转Q/K        | 优秀     | 显式         | LLaMA, GPT-NeoX
ALiBi           | 无   | 注意力分数偏置 | 最好     | 显式         | 长序列模型

关键差异说明：

1. 绝对编码 vs 相对编码：
   - 绝对编码：每个位置有独立的编码，关注"在哪里"
   - 相对编码：编码只依赖位置差，关注"距离多远"

2. 使用场景：
   - 正弦编码：简单、无参数、可解释，适合基线模型
   - 可学习编码：表达能力强，但外推差，适合固定长度任务
   - RoPE：相对位置性质明确，是当前大模型的主流选择
   - ALiBi：实现最简单，外推最强，适合长序列建模

3. 外推能力（处理超过训练长度的序列）：
   - ALiBi > RoPE ≈ 正弦编码 > 可学习编码
   
4. 实现复杂度：
   - ALiBi（最简单）< 正弦编码 < RoPE < 可学习编码
"""
    print(summary)


def main():
    """
    主函数：运行所有演示和验证
    """
    print("\n" + "#" * 70)
    print("# 位置编码完整演示")
    print("# Positional Encoding Complete Demo")
    print("#" * 70)
    
    print(f"\n[环境信息]")
    print(f"  PyTorch 版本: {torch.__version__}")
    print(f"  CPU 可用: {torch.device('cpu')}")
    print(f"  运行设备: CPU")
    
    all_results = {}
    
    all_results['basic_checks'] = run_basic_sanity_checks()
    
    all_results['rope_demo'] = run_rope_demo()
    
    all_results['alibi_demo'] = run_alibi_demo()
    
    run_comparison_summary()
    
    print_header("5. 外推与插值综合实验")
    
    exp_results = run_all_experiments(
        d_model=64,
        train_max_len=64,
        test_len=128,
        save_visualization=True
    )
    all_results['experiments'] = exp_results
    
    print_header("6. 最终检查总结")
    
    print(f"\n{'='*70}")
    print("检查结果汇总")
    print(f"{'='*70}")
    
    basic_pass = all_results['basic_checks']['sinusoidal'].get('all_passed', False)
    rope_pass = all_results['rope_demo']['relative_property'].get('relative_property_verified', False)
    alibi_pass = all_results['alibi_demo']['visualization'].get('all_checks_passed', False)
    
    print(f"\n  正弦编码检查: {'[\u2713 PASS]' if basic_pass else '[\u2717 FAIL]'}")
    print(f"  RoPE 性质验证: {'[\u2713 PASS]' if rope_pass else '[\u2717 FAIL]'}")
    print(f"  ALiBi 检查: {'[\u2713 PASS]' if alibi_pass else '[\u2717 FAIL]'}")
    
    all_passed = basic_pass and rope_pass and alibi_pass
    
    print(f"\n{'='*70}")
    if all_passed:
        print("[\u2713] 所有检查通过！位置编码实现正确。")
    else:
        print("[\u2717] 部分检查失败，请检查实现。")
    print(f"{'='*70}")
    
    print(f"\n[生成的文件]")
    print(f"  可视化图表: positional_encoding_visualization.png")
    
    return all_results


if __name__ == "__main__":
    main()
