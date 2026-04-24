"""
ALiBi (Attention with Linear Biases) 线性偏置注意力

基于论文 "Train Short, Test Long: Attention with Linear Biases Enables 
Input Length Extrapolation" 实现。

核心思想：
    不在输入中添加显式的位置编码，而是在注意力分数上添加
    与相对位置相关的线性偏置。

与其他位置编码的区别：
    - 绝对编码：将位置向量与 token 嵌入相加
    - RoPE：对 query 和 key 应用旋转
    - ALiBi：在注意力分数上直接添加偏置（最简洁）

数学公式：
    标准注意力分数：
        score(q_i, k_j) = (q_i · k_j^T) / sqrt(d_k)
    
    ALiBi 注意力分数：
        score(q_i, k_j) = (q_i · k_j^T) / sqrt(d_k) + m * (j - i)
    
    其中：
        - i 是 query 的位置
        - j 是 key 的位置
        - m 是每个注意力头的斜率（超参数，无需学习）

斜率设置（按几何级数）：
    对于 n 个注意力头：
        m_k = 2^(-8/n * k), 其中 k = 1, 2, ..., n
    
    例如 n=8: [1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256]

特点：
    1. 无参数：斜率是固定的，不需要学习
    2. 强外推性：偏置是相对位置的线性函数，可以很好地外推
    3. 实现简单：不需要预计算或缓存
    4. 不需要修改 q, k, v：只在注意力分数上添加偏置
"""

import torch
import torch.nn as nn
from typing import Optional, List


def get_alibi_slopes(num_heads: int) -> torch.Tensor:
    """
    计算 ALiBi 的斜率（按几何级数排列）
    
    公式：
        m_k = 2^(-8/num_heads * k), 其中 k = 1, 2, ..., num_heads
    
    这是论文中推荐的设置，不同的头使用不同的斜率，
    使得模型能够捕捉不同范围的相对位置关系。
    
    Args:
        num_heads: 注意力头的数量
    
    Returns:
        斜率张量，形状为 (num_heads,)
    
    Example:
        >>> slopes = get_alibi_slopes(8)
        >>> print(slopes)
        tensor([0.5000, 0.2500, 0.1250, 0.0625, 0.0312, 0.0156, 0.0078, 0.0039])
    
    Reference:
        Press et al., 2022. "Train Short, Test Long: Attention with Linear Biases
        Enables Input Length Extrapolation"
    """
    base = 2 ** (-8 / num_heads)
    
    slopes = base ** torch.arange(1, num_heads + 1, dtype=torch.float)
    
    return slopes


class ALiBiPositionalEncoding(nn.Module):
    """
    ALiBi 位置编码模块
    
    ALiBi 的使用方式与其他位置编码不同：
        - 它不直接与 token 嵌入相加
        - 它在注意力分数计算时添加偏置
    
    本模块提供两种使用方式：
        1. 获取完整的偏置掩码（用于标准注意力）
        2. 获取相对位置偏置（用于自定义注意力实现）
    
    Args:
        num_heads: 注意力头的数量
        max_len: 预计算的最大序列长度
        use_causal_mask: 是否使用因果掩码（解码器风格）
    
    Shape:
        - 偏置掩码形状: (1, num_heads, query_len, key_len)
    
    Example:
        >>> alibi = ALiBiPositionalEncoding(num_heads=8, max_len=1024)
        >>> 
        >>> # 标准注意力流程
        >>> q = torch.randn(32, 8, 10, 64)  # (batch, heads, seq_len, d_k)
        >>> k = torch.randn(32, 8, 10, 64)
        >>> 
        >>> # 计算注意力分数
        >>> attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (64 ** 0.5)
        >>> 
        >>> # 添加 ALiBi 偏置
        >>> alibi_bias = alibi.get_bias_mask(seq_len=10)
        >>> attn_scores = attn_scores + alibi_bias
        >>> 
        >>> # 继续 softmax 和加权
        >>> attn_weights = torch.softmax(attn_scores, dim=-1)
    """
    
    def __init__(
        self,
        num_heads: int,
        max_len: int = 4096,
        use_causal_mask: bool = True
    ):
        super().__init__()
        
        self.num_heads = num_heads
        self.max_len = max_len
        self.use_causal_mask = use_causal_mask
        
        slopes = get_alibi_slopes(num_heads)
        self.register_buffer('slopes', slopes)
        
        self._cached_bias = None
        self._cached_len = None
    
    def get_relative_position_matrix(
        self,
        query_len: int,
        key_len: int,
        device: torch.device = None
    ) -> torch.Tensor:
        """
        计算相对位置矩阵
        
        对于 query 位置 i 和 key 位置 j：
            relative_pos = j - i
        
        例如 query_len=3, key_len=3:
            [[ 0,  1,  2],
             [-1,  0,  1],
             [-2, -1,  0]]
        
        Args:
            query_len: query 序列长度
            key_len: key 序列长度
            device: 计算设备
        
        Returns:
            相对位置矩阵，形状为 (query_len, key_len)
        """
        if device is None:
            device = self.slopes.device
        
        query_pos = torch.arange(query_len, device=device)
        key_pos = torch.arange(key_len, device=device)
        
        relative_pos = key_pos[None, :] - query_pos[:, None]
        
        return relative_pos
    
    def get_bias_mask(
        self,
        seq_len: int = None,
        query_len: int = None,
        key_len: int = None
    ) -> torch.Tensor:
        """
        获取 ALiBi 偏置掩码
        
        偏置计算：
            bias[h, i, j] = slope[h] * (j - i)
        
        对于因果掩码（解码器风格），未来位置（j > i）的偏置会被保留，
        但实际使用时需要与因果掩码结合。
        
        Args:
            seq_len: 序列长度（当 query_len == key_len 时使用）
            query_len: query 序列长度
            key_len: key 序列长度
        
        Returns:
            偏置掩码，形状为 (1, num_heads, query_len, key_len)
        """
        if seq_len is not None:
            query_len = key_len = seq_len
        
        if query_len is None or key_len is None:
            raise ValueError("Must provide either seq_len or both query_len and key_len")
        
        relative_pos = self.get_relative_position_matrix(query_len, key_len)
        
        slopes = self.slopes.view(self.num_heads, 1, 1)
        
        bias = slopes * relative_pos.unsqueeze(0)
        
        bias = bias.unsqueeze(0)
        
        return bias
    
    def get_causal_alibi_bias(
        self,
        seq_len: int,
        future_weight: float = 0.0
    ) -> torch.Tensor:
        """
        获取带因果掩码的 ALiBi 偏置
        
        在解码器中使用，防止查看未来位置。
        
        实现方式：
            - 对于未来位置（j > i），将偏置设置为 -inf（或很小的负数）
            - 这样 softmax 后这些位置的注意力权重为 0
        
        Args:
            seq_len: 序列长度
            future_weight: 未来位置的权重（默认 0.0 表示完全屏蔽）
        
        Returns:
            偏置掩码，形状为 (1, num_heads, seq_len, seq_len)
        """
        bias = self.get_bias_mask(seq_len=seq_len)
        
        if future_weight == 0.0:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=bias.device),
                diagonal=1
            )
            
            bias = bias.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), float('-inf'))
        else:
            relative_pos = self.get_relative_position_matrix(seq_len, seq_len)
            future_mask = relative_pos > 0
            
            bias[:, :, future_mask] = future_weight * bias[:, :, future_mask]
        
        return bias
    
    def forward(
        self,
        attn_scores: torch.Tensor,
        is_causal: bool = False
    ) -> torch.Tensor:
        """
        直接将 ALiBi 偏置添加到注意力分数上
        
        这是最便捷的使用方式。
        
        Args:
            attn_scores: 注意力分数，形状为 (batch, num_heads, query_len, key_len)
            is_causal: 是否使用因果掩码
        
        Returns:
            添加偏置后的注意力分数
        """
        batch_size, num_heads, query_len, key_len = attn_scores.shape
        
        if num_heads != self.num_heads:
            raise ValueError(
                f"Number of heads {num_heads} does not match ALiBi num_heads {self.num_heads}"
            )
        
        if is_causal:
            bias = self.get_causal_alibi_bias(seq_len=query_len)
        else:
            bias = self.get_bias_mask(query_len=query_len, key_len=key_len)
        
        return attn_scores + bias.to(attn_scores.device)


def visualize_alibi_bias(
    num_heads: int = 4,
    seq_len: int = 10,
    verbose: bool = True
) -> dict:
    """
    可视化并验证 ALiBi 偏置
    
    展示 ALiBi 的关键特性：
        1. 对角线上（i == j）的偏置为 0
        2. 同一对角线上的偏置相同（相对位置相同）
        3. 不同的头有不同的斜率
    
    Args:
        num_heads: 注意力头数量
        seq_len: 序列长度
        verbose: 是否打印详细信息
    
    Returns:
        验证结果字典
    """
    alibi = ALiBiPositionalEncoding(num_heads=num_heads, max_len=seq_len)
    
    bias = alibi.get_bias_mask(seq_len=seq_len)
    slopes = alibi.slopes
    
    results = {}
    results['slopes'] = slopes.tolist()
    results['bias_shape'] = bias.shape
    
    diagonal_zero = torch.allclose(bias[0, :, range(seq_len), range(seq_len)], torch.tensor(0.0))
    results['diagonal_is_zero'] = diagonal_zero
    
    relative_diag_same = True
    for k in range(-seq_len + 1, seq_len):
        start_i = max(0, -k)
        end_i = min(seq_len, seq_len - k)
        diag_indices = [(i, i + k) for i in range(start_i, end_i)]
        if len(diag_indices) > 1:
            row_indices = [d[0] for d in diag_indices]
            col_indices = [d[1] for d in diag_indices]
            diag_values = bias[0, 0, row_indices, col_indices]
            if not torch.allclose(diag_values, diag_values[0]):
                relative_diag_same = False
                break
    
    results['same_relative_same_bias'] = relative_diag_same
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"ALiBi 偏置可视化")
        print(f"{'='*60}")
        print(f"注意力头数: {num_heads}")
        print(f"序列长度: {seq_len}")
        print(f"\n各头的斜率 (按几何级数):")
        for i, s in enumerate(slopes):
            print(f"  头 {i}: {s.item():.6f}")
        
        print(f"\n第一个头的偏置矩阵 (shape: {seq_len}x{seq_len}):")
        bias_head0 = bias[0, 0].numpy()
        for i in range(min(seq_len, 8)):
            row_str = "  ["
            for j in range(min(seq_len, 8)):
                val = bias_head0[i, j]
                if val == 0:
                    row_str += "  0.00  "
                else:
                    row_str += f"{val:>7.2f} "
            row_str += "]"
            print(row_str)
        
        print(f"\n验证结果:")
        print(f"  对角线偏置为 0: {'[\u2713 PASS]' if diagonal_zero else '[\u2717 FAIL]'}")
        print(f"  相同相对位置偏置相同: {'[\u2713 PASS]' if relative_diag_same else '[\u2717 FAIL]'}")
    
    results['all_checks_passed'] = diagonal_zero and relative_diag_same
    
    return results
