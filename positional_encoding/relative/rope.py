"""
RoPE (Rotary Position Embedding) 旋转位置嵌入

基于论文 "RoFormer: Enhanced Transformer with Rotary Position Embedding" 实现。

核心思想：
    通过旋转操作将位置信息注入到 query 和 key 中，
    使得注意力分数只依赖于相对位置，而不依赖于绝对位置。

与绝对编码的区别：
    - 绝对编码：位置编码是独立的向量，与 token 嵌入直接相加
    - RoPE：位置通过旋转操作"绑定"到 query 和 key 的表示上
    
数学原理：
    对于位置 m，维度对 (2i, 2i+1)：
        R_m(Θ) = [[cos(mθ_i), -sin(mθ_i)],
                   [sin(mθ_i),  cos(mθ_i)]]
    
    旋转后的 query：q̃_m = R_m(Θ) · q_m
    
    内积性质：<R_m q, R_n k> = <q, R_{m-n} k>
    这意味着注意力分数只依赖于相对位置 m-n！

频率参数：
    θ_i = 10000^(-2i/d)，与正弦编码的频率相同

特点：
    1. 相对位置感知：内积只依赖于相对位置
    2. 可外推：可以处理超过训练长度的序列
    3. 无额外参数：确定性计算，不需要学习
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class RoPEPositionalEncoding(nn.Module):
    """
    RoPE 旋转位置编码模块
    
    实现方式：
        - 预计算旋转矩阵的 sin 和 cos 分量
        - 在注意力计算时，对 query 和 key 应用旋转
    
    注意：RoPE 不直接与 token 嵌入相加，而是在注意力计算中应用。
    
    Args:
        d_model: 模型维度（必须为偶数）
        max_len: 预计算的最大序列长度
        base: 频率基数，默认 10000（与正弦编码一致）
    
    Shape:
        - 输入 x: (batch_size, num_heads, seq_len, d_model // num_heads)
          或 (batch_size, seq_len, d_model)
        - 输出: 与输入相同的形状，已应用旋转
    
    Example:
        >>> rope = RoPEPositionalEncoding(d_model=64, max_len=1000)
        >>> 
        >>> # 单头注意力的 q 和 k
        >>> q = torch.randn(32, 10, 64)  # (batch, seq_len, d_model)
        >>> k = torch.randn(32, 10, 64)
        >>> 
        >>> q_rot = rope(q)  # 应用旋转
        >>> k_rot = rope(k)
        >>> 
        >>> # 注意力分数只依赖于相对位置
        >>> attn_scores = torch.matmul(q_rot, k_rot.transpose(-1, -2))
    
    Reference:
        Su et al., 2021. "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    """
    
    def __init__(
        self,
        d_model: int,
        max_len: int = 4096,
        base: float = 10000.0
    ):
        super().__init__()
        
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for RoPE, got {d_model}")
        
        self.d_model = d_model
        self.max_len = max_len
        self.base = base
        
        self._register_rope_buffers(max_len)
    
    def _register_rope_buffers(self, max_len: int):
        """
        预计算旋转矩阵的 sin 和 cos 分量
        
        计算：
            频率：θ_i = base^(-2i/d)  for i = 0, 1, ..., d/2 - 1
            位置：pos = 0, 1, ..., max_len - 1
            
            对于每对维度 (2i, 2i+1)，使用相同的 cos 和 sin：
            cos_cached[pos, 2i] = cos_cached[pos, 2i+1] = cos(pos*θ_i)
            sin_cached[pos, 2i] = sin_cached[pos, 2i+1] = sin(pos*θ_i)
        """
        d_model = self.d_model
        base = self.base
        
        theta = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * 
            (-torch.log(torch.tensor(base)) / d_model)
        )
        
        position = torch.arange(max_len, dtype=torch.float)
        
        freqs = torch.outer(position, theta)
        
        freqs_cos = torch.cos(freqs)
        freqs_sin = torch.sin(freqs)
        
        freqs_cos = freqs_cos.repeat_interleave(2, dim=-1)
        freqs_sin = freqs_sin.repeat_interleave(2, dim=-1)
        
        freqs_cos = freqs_cos.unsqueeze(0)
        freqs_sin = freqs_sin.unsqueeze(0)
        
        self.register_buffer('freqs_cos', freqs_cos)
        self.register_buffer('freqs_sin', freqs_sin)
    
    def _rotate_every_two(self, x: torch.Tensor) -> torch.Tensor:
        """
        实现旋转操作的关键步骤：交换每一对维度并取反
        
        对于向量 [a1, b1, a2, b2, ..., ad, bd]，
        输出为 [-b1, a1, -b2, a2, ..., -bd, ad]
        
        这样旋转可以通过简单的线性组合实现：
            x_rot = x * cos + rotate_every_two(x) * sin
        """
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        
        x_rot = torch.stack([-x2, x1], dim=-1)
        
        return x_rot.flatten(-2)
    
    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        offset: int = 0
    ) -> torch.Tensor:
        """
        对输入张量应用 RoPE 旋转
        
        支持两种输入格式：
            1. 单头格式：(batch_size, seq_len, d_model)
            2. 多头格式：(batch_size, num_heads, seq_len, d_model // num_heads)
        
        Args:
            x: 输入张量（query 或 key）
            position_ids: 可选的自定义位置 ID，形状为 (batch_size, seq_len)
            offset: 位置偏移量（当 position_ids 为 None 时使用）
        
        Returns:
            应用旋转后的张量，形状与输入相同
        """
        seq_len = x.shape[-2]
        d = x.shape[-1]
        
        if d != self.d_model:
            raise ValueError(
                f"Input last dimension {d} does not match RoPE d_model {self.d_model}"
            )
        
        if position_ids is None:
            position_ids = torch.arange(
                offset, offset + seq_len, 
                dtype=torch.long, 
                device=x.device
            )
            position_ids = position_ids.unsqueeze(0)
        
        max_pos_needed = position_ids.max().item() + 1
        if max_pos_needed > self.freqs_cos.size(1):
            self._extend_rope(max_pos_needed)
        
        cos = self.freqs_cos[:, position_ids[0], :]
        sin = self.freqs_sin[:, position_ids[0], :]
        
        if x.dim() == 4:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        elif x.dim() == 3:
            pass
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")
        
        x_rot = self._rotate_every_two(x)
        
        x_out = x * cos + x_rot * sin
        
        return x_out
    
    def _extend_rope(self, new_len: int):
        """
        动态扩展 RoPE 到新的长度
        
        体现 RoPE 的可外推性
        """
        new_max_len = max(new_len, self.max_len * 2)
        self._register_rope_buffers(new_max_len)
        self.max_len = new_max_len
    
    def get_rotation_matrix(
        self, 
        position: int, 
        d: Optional[int] = None
    ) -> torch.Tensor:
        """
        获取指定位置的完整旋转矩阵（用于分析）
        
        这是一个 d x d 的矩阵，是多个 2x2 旋转矩阵的块对角矩阵
        
        Args:
            position: 位置索引
            d: 维度，默认使用 d_model
        
        Returns:
            旋转矩阵，形状为 (d, d)
        """
        if d is None:
            d = self.d_model
        
        if position >= self.freqs_cos.size(1):
            self._extend_rope(position + 1)
        
        cos_vals = self.freqs_cos[0, position]
        sin_vals = self.freqs_sin[0, position]
        
        rot_matrix = torch.eye(d)
        
        for i in range(0, d, 2):
            c = cos_vals[i // 2]
            s = sin_vals[i // 2]
            
            rot_matrix[i, i] = c
            rot_matrix[i, i + 1] = -s
            rot_matrix[i + 1, i] = s
            rot_matrix[i + 1, i + 1] = c
        
        return rot_matrix


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    d_model: int,
    max_len: int = 4096,
    base: float = 10000.0,
    position_ids: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    自由函数：对 query 和 key 应用 RoPE
    
    这是一个轻量级的实现，不需要创建 nn.Module 实例
    
    Args:
        q: query 张量，形状为 (batch, num_heads, seq_len, d_k) 或 (batch, seq_len, d_model)
        k: key 张量，形状与 q 相同
        d_model: 模型维度（或每头维度 d_k）
        max_len: 最大序列长度
        base: 频率基数
        position_ids: 可选的位置 ID
    
    Returns:
        (q_rot, k_rot): 应用旋转后的 query 和 key
    """
    rope = RoPEPositionalEncoding(d_model=d_model, max_len=max_len, base=base)
    rope = rope.to(q.device)
    
    q_rot = rope(q, position_ids=position_ids)
    k_rot = rope(k, position_ids=position_ids)
    
    return q_rot, k_rot


def verify_rope_relative_property(
    d_model: int = 64,
    positions: list = None,
    verbose: bool = True
) -> dict:
    """
    验证 RoPE 的相对位置性质
    
    关键验证：
        对于 query 位置 m, m' 和 key 位置 n, n'，
        如果 m - n = m' - n' = k（相同的相对距离），
        则 <R_m q, R_n k> 应该近似等于 <R_{m'} q, R_{n'} k>
    
    这证明 RoPE 实现了真正的相对位置感知！
    
    Args:
        d_model: 模型维度
        positions: 要测试的位置对列表，例如 [(0, 2), (3, 5), (10, 12)]
                   这些对的相对距离都是 2
        verbose: 是否打印详细信息
    
    Returns:
        验证结果字典
    """
    if positions is None:
        positions = [(0, 2), (3, 5), (10, 12)]
    
    rope = RoPEPositionalEncoding(d_model=d_model, max_len=100)
    
    q = torch.randn(1, 1, d_model)
    k = torch.randn(1, 1, d_model)
    
    results = {}
    attn_scores = []
    
    for m, n in positions:
        q_rot = rope(q, position_ids=torch.tensor([[m]]))
        k_rot = rope(k, position_ids=torch.tensor([[n]]))
        
        score = torch.matmul(q_rot, k_rot.transpose(-1, -2)).item()
        attn_scores.append(score)
        
        if verbose:
            print(f"位置对 ({m}, {n})，相对距离 {m-n}")
            print(f"  注意力分数: {score:.6f}")
    
    attn_scores_tensor = torch.tensor(attn_scores)
    score_std = attn_scores_tensor.std().item()
    score_mean = attn_scores_tensor.mean().item()
    
    results['attention_scores'] = attn_scores
    results['score_mean'] = score_mean
    results['score_std'] = score_std
    
    rel_tol = 1e-5
    all_close = all(abs(s - score_mean) < rel_tol * abs(score_mean) + 1e-8 for s in attn_scores)
    
    results['relative_property_verified'] = all_close
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"RoPE 相对位置性质验证")
        print(f"{'='*60}")
        print(f"测试的位置对 (m, n) 具有相同的相对距离")
        print(f"分数平均值: {score_mean:.6f}")
        print(f"分数标准差: {score_std:.2e}")
        if all_close:
            print(f"\n[\u2713 PASS] 所有注意力分数近似相等！")
            print(f"    这证明 RoPE 正确实现了相对位置感知。")
        else:
            print(f"\n[\u2717 FAIL] 注意力分数差异较大")
            print(f"    可能存在实现错误。")
    
    return results
