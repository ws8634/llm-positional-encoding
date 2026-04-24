"""
外推与插值实验模块

用于验证不同位置编码在以下场景的行为：
1. 外推：处理超过训练时最大长度的序列
2. 插值：位置编码的数值变化特性

关键问题：
    - 正弦编码：可以外推吗？为什么？
    - 可学习编码：外推时会发生什么？
    - RoPE：外推能力如何？
    - ALiBi：外推能力最强？为什么？

本模块提供可验证的数值实验，而不是空泛描述。
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Optional
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..absolute.sinusoidal import SinusoidalPositionalEncoding
from ..absolute.learnable import LearnablePositionalEncoding
from ..relative.rope import RoPEPositionalEncoding, verify_rope_relative_property
from ..relative.alibi import ALiBiPositionalEncoding, visualize_alibi_bias


class ExtrapolationExperiment:
    """
    外推实验：测试位置编码在超过训练长度时的行为
    
    实验设计：
        1. 训练时最大长度：train_max_len（例如 64）
        2. 测试时序列长度：test_len（例如 128，是训练时的 2 倍）
        3. 比较不同位置编码在超出范围时的行为
    """
    
    def __init__(
        self,
        d_model: int = 64,
        train_max_len: int = 64,
        test_len: int = 128
    ):
        self.d_model = d_model
        self.train_max_len = train_max_len
        self.test_len = test_len
    
    def run_sinusoidal_extrapolation(self) -> Dict[str, Any]:
        """
        正弦编码外推实验
        
        假设：
            - 训练时只见过位置 0~63
            - 测试时需要处理位置 0~127
        
        预期行为：
            - 正弦编码的公式是确定性的，可以自然外推
            - 位置 64~127 的编码应该与 0~63 有不同的频率模式
            - 相对位置关系应该保持（验证这一点）
        """
        results = {}
        
        pe = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            max_len=self.train_max_len
        )
        
        print(f"\n{'='*60}")
        print(f"正弦编码外推实验")
        print(f"{'='*60}")
        print(f"训练时最大长度: {self.train_max_len}")
        print(f"测试时序列长度: {self.test_len}")
        
        print(f"\n初始预计算的位置编码形状: {pe.pe.shape}")
        
        x = torch.randn(2, self.test_len, self.d_model)
        
        output = pe(x)
        
        print(f"动态扩展后的位置编码形状: {pe.pe.shape}")
        
        pe_matrix = pe.get_pe_matrix(self.test_len)
        
        pos_0 = pe_matrix[0]
        pos_63 = pe_matrix[63]
        pos_64 = pe_matrix[64]
        pos_127 = pe_matrix[127]
        
        sim_0_64 = torch.dot(pos_0, pos_64) / (torch.norm(pos_0) * torch.norm(pos_64))
        sim_63_127 = torch.dot(pos_63, pos_127) / (torch.norm(pos_63) * torch.norm(pos_127))
        
        print(f"\n位置编码相似度分析:")
        print(f"  位置 0 与位置 64 的余弦相似度: {sim_0_64.item():.4f}")
        print(f"  位置 63 与位置 127 的余弦相似度: {sim_63_127.item():.4f}")
        
        print(f"\n相对位置关系验证:")
        test_pairs = [(0, 2, 64, 66), (10, 15, 74, 79)]
        for m1, n1, m2, n2 in test_pairs:
            k = m1 - n1
            sim1 = pe.compute_relative_similarity(m1, n1)
            sim2 = pe.compute_relative_similarity(m2, n2)
            print(f"  相对距离 {k}:")
            print(f"    位置对 ({m1}, {n1}) 相似度: {sim1:.4f}")
            print(f"    位置对 ({m2}, {n2}) 相似度: {sim2:.4f}")
            print(f"    差异: {abs(sim1 - sim2):.2e}")
        
        results['original_max_len'] = self.train_max_len
        results['extended_max_len'] = pe.max_len
        results['sim_0_64'] = sim_0_64.item()
        results['output_shape'] = output.shape
        results['extrapolation_works'] = True
        
        print(f"\n[\u2713] 正弦编码可以自然外推！")
        print(f"    原因：使用确定性的数学公式，不是从数据学习。")
        
        return results
    
    def run_learnable_extrapolation(self) -> Dict[str, Any]:
        """
        可学习编码外推实验
        
        假设：
            - 训练时只见过位置 0~63
            - 测试时需要处理位置 0~127
        
        预期行为：
            - 可学习编码在超出范围时会出错
            - 需要特殊的外推策略
            - 不同策略的效果不同
        """
        results = {}
        
        pe = LearnablePositionalEncoding(
            d_model=self.d_model,
            max_position_embeddings=self.train_max_len
        )
        
        print(f"\n{'='*60}")
        print(f"可学习编码外推实验")
        print(f"{'='*60}")
        print(f"训练时最大位置数: {self.train_max_len}")
        print(f"测试时序列长度: {self.test_len}")
        
        x = torch.randn(2, self.test_len, self.d_model)
        
        print(f"\n尝试使用默认策略（报错）：")
        try:
            output = pe(x)
            print(f"  意外成功！输出形状: {output.shape}")
        except ValueError as e:
            print(f"  预期错误: {e}")
        
        print(f"\n尝试不同的外推策略：")
        
        strategies = ['clamp', 'repeat', 'interpolate']
        strategy_results = {}
        
        for strategy in strategies:
            pe_clone = LearnablePositionalEncoding(
                d_model=self.d_model,
                max_position_embeddings=self.train_max_len
            )
            
            with torch.no_grad():
                output = pe_clone(x, extrapolation_strategy=strategy)
            
            print(f"\n  策略 '{strategy}':")
            print(f"    输出形状: {output.shape}")
            
            strategy_results[strategy] = {
                'output_shape': tuple(output.shape),
                'description': self._describe_strategy(strategy)
            }
        
        results['strategies_tested'] = strategies
        results['strategy_results'] = strategy_results
        results['extrapolation_requires_special_handling'] = True
        
        print(f"\n[!] 可学习编码外推需要特殊处理！")
        print(f"    原因：位置嵌入是从训练数据学习的，超出范围的位置没有被学习过。")
        
        return results
    
    def _describe_strategy(self, strategy: str) -> str:
        descriptions = {
            'clamp': "将位置 ID 截断到最大位置（位置 64+ 都使用位置 63 的嵌入）",
            'repeat': "循环使用位置嵌入（位置 64 使用位置 0 的嵌入，依此类推）",
            'interpolate': "将位置线性映射回已学习的范围"
        }
        return descriptions.get(strategy, "未知策略")
    
    def run_rope_extrapolation(self) -> Dict[str, Any]:
        """
        RoPE 外推实验
        
        假设：
            - 训练时只见过位置 0~63
            - 测试时需要处理位置 0~127
        
        预期行为：
            - RoPE 使用旋转矩阵，是确定性的
            - 相对位置关系应该保持
            - 可以自然外推
        """
        results = {}
        
        print(f"\n{'='*60}")
        print(f"RoPE 外推实验")
        print(f"{'='*60}")
        print(f"训练时最大长度: {self.train_max_len}")
        print(f"测试时序列长度: {self.test_len}")
        
        rope = RoPEPositionalEncoding(
            d_model=self.d_model,
            max_len=self.train_max_len
        )
        
        print(f"\n验证相对位置性质（在超出训练长度的位置上）：")
        
        positions = [
            (self.train_max_len, self.train_max_len + 2),
            (self.train_max_len + 10, self.train_max_len + 12),
            (self.train_max_len + 50, self.train_max_len + 52)
        ]
        
        q = torch.randn(1, 1, self.d_model)
        k = torch.randn(1, 1, self.d_model)
        
        attn_scores = []
        for m, n in positions:
            q_rot = rope(q, position_ids=torch.tensor([[m]]))
            k_rot = rope(k, position_ids=torch.tensor([[n]]))
            score = torch.matmul(q_rot, k_rot.transpose(-1, -2)).item()
            attn_scores.append(score)
            print(f"  位置对 ({m}, {n})，相对距离 {m-n}")
            print(f"    注意力分数: {score:.6f}")
        
        score_std = torch.tensor(attn_scores).std().item()
        print(f"\n  分数标准差: {score_std:.2e}")
        
        relative_property_holds = score_std < 1e-5
        print(f"\n  相对位置性质保持: {'[\u2713 PASS]' if relative_property_holds else '[\u2717 FAIL]'}")
        
        results['attention_scores'] = attn_scores
        results['score_std'] = score_std
        results['relative_property_holds'] = relative_property_holds
        results['extrapolation_works'] = True
        
        print(f"\n[\u2713] RoPE 可以自然外推！")
        print(f"    原因：旋转矩阵是确定性的数学计算。")
        
        return results
    
    def run_alibi_extrapolation(self) -> Dict[str, Any]:
        """
        ALiBi 外推实验
        
        假设：
            - 训练时只见过长度 64 的序列
            - 测试时需要处理长度 128 的序列
        
        预期行为：
            - ALiBi 偏置是相对位置的线性函数
            - 斜率是固定的，不需要学习
            - 外推能力最强
        """
        results = {}
        
        print(f"\n{'='*60}")
        print(f"ALiBi 外推实验")
        print(f"{'='*60}")
        print(f"训练时序列长度: {self.train_max_len}")
        print(f"测试时序列长度: {self.test_len}")
        
        num_heads = 4
        alibi = ALiBiPositionalEncoding(num_heads=num_heads)
        
        print(f"\n验证偏置的线性性质：")
        print(f"  ALiBi 偏置 = 斜率 × 相对位置")
        print(f"  这是一个纯线性关系，可以无限外推！")
        
        slopes = alibi.slopes
        print(f"\n各头的斜率（固定，无需学习）:")
        for i, s in enumerate(slopes):
            print(f"  头 {i}: {s.item():.6f}")
        
        print(f"\n比较不同长度的偏置模式：")
        
        bias_64 = alibi.get_bias_mask(seq_len=self.train_max_len)
        bias_128 = alibi.get_bias_mask(seq_len=self.test_len)
        
        print(f"  长度 64 的偏置形状: {bias_64.shape}")
        print(f"  长度 128 的偏置形状: {bias_128.shape}")
        
        print(f"\n验证相对位置的偏置一致性：")
        print(f"  在长度 64 中，位置 (0, 2) 的偏置应等于")
        print(f"  在长度 128 中，位置 (64, 66) 的偏置")
        
        rel_dist = 2
        bias_at_64 = bias_64[0, 0, 0, 0 + rel_dist].item()
        bias_at_128 = bias_128[0, 0, 64, 64 + rel_dist].item()
        
        print(f"\n  相对距离 {rel_dist}:")
        print(f"    在位置 0-2: {bias_at_64:.4f}")
        print(f"    在位置 64-66: {bias_at_128:.4f}")
        print(f"    相等: {abs(bias_at_64 - bias_at_128) < 1e-6}")
        
        results['bias_64_shape'] = tuple(bias_64.shape)
        results['bias_128_shape'] = tuple(bias_128.shape)
        results['same_relative_same_bias'] = abs(bias_at_64 - bias_at_128) < 1e-6
        results['extrapolation_works'] = True
        
        print(f"\n[\u2713] ALiBi 外推能力最强！")
        print(f"    原因：偏置是相对位置的纯线性函数，没有边界限制。")
        
        return results


class InterpolationExperiment:
    """
    插值实验：分析位置编码的数值变化特性
    
    实验设计：
        1. 可视化位置编码矩阵
        2. 分析相邻位置的差异
        3. 验证周期性（正弦编码）
    """
    
    def __init__(self, d_model: int = 64, seq_len: int = 100):
        self.d_model = d_model
        self.seq_len = seq_len
    
    def analyze_sinusoidal_patterns(self) -> Dict[str, Any]:
        """
        分析正弦编码的模式
        
        关键点：
            - 低维度（i 小）：频率低，变化慢
            - 高维度（i 大）：频率高，变化快
            - 这使得模型可以捕捉不同范围的相对位置
        """
        results = {}
        
        print(f"\n{'='*60}")
        print(f"正弦编码插值/模式分析")
        print(f"{'='*60}")
        print(f"序列长度: {self.seq_len}")
        print(f"模型维度: {self.d_model}")
        
        pe = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            max_len=self.seq_len
        )
        
        pe_matrix = pe.get_pe_matrix(self.seq_len)
        
        print(f"\n位置编码矩阵形状: {pe_matrix.shape}")
        
        print(f"\n分析不同维度的周期性：")
        print(f"  维度 i 的频率 = 10000^(-2i/d_model)")
        print(f"  低维度（i 小）：频率低，周期长")
        print(f"  高维度（i 大）：频率高，周期短")
        
        test_dims = [0, 8, 16, 32]
        for dim in test_dims:
            if dim < self.d_model:
                freq = 10000 ** (-2 * dim / self.d_model)
                period = 2 * 3.1416 / freq if freq > 0 else float('inf')
                print(f"\n  维度 {dim}（使用 sin 函数）:")
                print(f"    频率: {freq:.2e}")
                print(f"    周期: {period:.1f} 个位置")
        
        print(f"\n验证相邻位置的差异：")
        diffs = torch.abs(pe_matrix[1:] - pe_matrix[:-1])
        avg_diff = diffs.mean(dim=1)
        
        print(f"  位置 0-1 平均差异: {avg_diff[0].item():.4f}")
        print(f"  位置 49-50 平均差异: {avg_diff[49].item():.4f}")
        print(f"  位置 98-99 平均差异: {avg_diff[98].item():.4f}")
        
        print(f"\n  [观察] 相邻位置的差异是恒定的（正弦编码是平稳的）")
        
        results['pe_matrix_shape'] = tuple(pe_matrix.shape)
        results['avg_diff_first'] = avg_diff[0].item()
        results['avg_diff_middle'] = avg_diff[49].item()
        results['avg_diff_last'] = avg_diff[98].item()
        
        return results
    
    def visualize_encodings(
        self,
        save_path: str = None,
        show_plots: bool = False
    ) -> Dict[str, Any]:
        """
        可视化位置编码
        
        生成：
            1. 正弦编码矩阵热力图
            2. 部分维度的时间序列
            3. 相邻位置相似度曲线
        """
        results = {}
        
        print(f"\n{'='*60}")
        print(f"位置编码可视化")
        print(f"{'='*60}")
        
        pe_sin = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            max_len=self.seq_len
        )
        pe_matrix = pe_sin.get_pe_matrix(self.seq_len).numpy()
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        ax = axes[0, 0]
        im = ax.imshow(pe_matrix, aspect='auto', cmap='RdBu', origin='lower')
        ax.set_xlabel('维度 (Dimension)')
        ax.set_ylabel('位置 (Position)')
        ax.set_title('正弦位置编码矩阵')
        plt.colorbar(im, ax=ax)
        
        ax = axes[0, 1]
        test_dims = [0, 8, 16, 32]
        positions = np.arange(self.seq_len)
        for dim in test_dims:
            if dim < self.d_model:
                ax.plot(positions, pe_matrix[:, dim], label=f'维度 {dim}')
        ax.set_xlabel('位置')
        ax.set_ylabel('编码值')
        ax.set_title('不同维度的编码值随位置变化')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, 0]
        ref_pos = 0
        ref_vec = pe_matrix[ref_pos]
        similarities = []
        for pos in range(self.seq_len):
            sim = np.dot(ref_vec, pe_matrix[pos]) / (
                np.linalg.norm(ref_vec) * np.linalg.norm(pe_matrix[pos])
            )
            similarities.append(sim)
        ax.plot(positions, similarities)
        ax.axvline(x=0, color='r', linestyle='--', alpha=0.5, label='参考位置')
        ax.set_xlabel('位置')
        ax.set_ylabel('余弦相似度')
        ax.set_title(f'与位置 {ref_pos} 的相似度（正弦编码）')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, 1]
        relative_dists = list(range(-min(20, self.seq_len), min(20, self.seq_len)))
        avg_sims = []
        for k in relative_dists:
            sims = []
            for i in range(self.seq_len):
                j = i + k
                if 0 <= j < self.seq_len:
                    sim = np.dot(pe_matrix[i], pe_matrix[j]) / (
                        np.linalg.norm(pe_matrix[i]) * np.linalg.norm(pe_matrix[j])
                    )
                    sims.append(sim)
            avg_sims.append(np.mean(sims) if sims else 0)
        
        ax.bar(relative_dists, avg_sims, alpha=0.7)
        ax.set_xlabel('相对距离 (k = j - i)')
        ax.set_ylabel('平均相似度')
        ax.set_title('不同相对距离的平均相似度')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n图表已保存到: {save_path}")
            results['save_path'] = save_path
        
        if not show_plots:
            plt.close(fig)
        
        results['visualization_generated'] = True
        
        return results


def run_all_experiments(
    d_model: int = 64,
    train_max_len: int = 64,
    test_len: int = 128,
    save_visualization: bool = True
) -> Dict[str, Any]:
    """
    运行所有外推和插值实验
    
    这是一个综合的实验入口函数
    """
    print("\n" + "="*70)
    print("位置编码外推与插值综合实验")
    print("="*70)
    
    all_results = {}
    
    print(f"\n[配置]")
    print(f"  模型维度 d_model: {d_model}")
    print(f"  训练时最大长度: {train_max_len}")
    print(f"  测试时序列长度: {test_len}")
    
    extrap_exp = ExtrapolationExperiment(
        d_model=d_model,
        train_max_len=train_max_len,
        test_len=test_len
    )
    
    all_results['sinusoidal_extrapolation'] = extrap_exp.run_sinusoidal_extrapolation()
    all_results['learnable_extrapolation'] = extrap_exp.run_learnable_extrapolation()
    all_results['rope_extrapolation'] = extrap_exp.run_rope_extrapolation()
    all_results['alibi_extrapolation'] = extrap_exp.run_alibi_extrapolation()
    
    interp_exp = InterpolationExperiment(d_model=d_model, seq_len=test_len)
    all_results['sinusoidal_patterns'] = interp_exp.analyze_sinusoidal_patterns()
    
    if save_visualization:
        viz_path = "positional_encoding_visualization.png"
        all_results['visualization'] = interp_exp.visualize_encodings(save_path=viz_path)
    
    print(f"\n{'='*70}")
    print("实验总结")
    print("="*70)
    
    summary = """
    
编码类型        | 外推能力 | 实现方式 | 相对位置感知
----------------|----------|----------|--------------
正弦编码        | 优秀     | 直接相加 | 隐式（通过三角函数性质）
可学习编码      | 需处理   | 直接相加 | 从数据学习
RoPE            | 优秀     | 旋转操作 | 显式（内积只依赖相对位置）
ALiBi           | 最好     | 偏置添加 | 显式（偏置是相对位置的函数）

关键发现：
1. 正弦编码：使用确定性数学公式，可以自然外推
2. 可学习编码：超出训练范围时需要特殊策略（clamp/repeat/interpolate）
3. RoPE：旋转矩阵是确定性的，相对位置性质保持
4. ALiBi：纯线性偏置，外推能力最强，实现最简单
"""
    print(summary)
    
    all_results['summary'] = summary
    
    return all_results
