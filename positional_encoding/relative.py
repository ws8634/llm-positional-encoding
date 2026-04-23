import torch
import torch.nn as nn
import math
from typing import Optional


class RotaryPositionalEncoding(nn.Module):
    """
    旋转位置编码 (Rotary Position Embedding, RoPE)
    
    公式约定 (与 "RoFormer: Enhanced Transformer with Rotary Position Embedding" 论文一致):
        对于查询向量 q 和键向量 k，在位置 m 和 n 处：
            R_q = R_m · q
            R_k = R_n · k
        
        其中 R_m 是旋转矩阵，对于维度 2i 和 2i+1：
            [cos(mθ_i)  -sin(mθ_i)]
            [sin(mθ_i)   cos(mθ_i)]
        
        其中 θ_i = 10000^(-2i/d)
        
    简化实现方式 (在实际应用中常用):
        对于每对维度 (x1, x2) = (q[2i], q[2i+1])：
            rotated_q[2i]   = x1 * cos(mθ_i) - x2 * sin(mθ_i)
            rotated_q[2i+1] = x1 * sin(mθ_i) + x2 * cos(mθ_i)
    
    特点:
        1. 相对位置属性：q 和 k 的点积只依赖于它们的相对位置 m-n
        2. 外推性：可以自然地外推到训练时未见过的长序列
        3. 注入方式：在注意力计算前直接对 q、k 进行旋转
        4. 无额外参数：完全是确定性的变换
    
    使用场景:
        - 需要保留相对位置信息
        - 序列长度可能超过训练长度（需要外推）
        - 适用于生成式模型（如 LLaMA 系列）
    
    与绝对编码的差异:
        - 绝对编码：位置信息作为偏置添加到 token 嵌入
        - RoPE：位置信息通过旋转操作注入到 q、k 中
        - 绝对编码在短序列上表现稳定，RoPE 在长序列外推上更优
    """
    
    def __init__(self, d_model: int, max_len: int = 4096, base: float = 10000.0):
        """
        Args:
            d_model: 模型维度，必须为偶数
            max_len: 最大支持的序列长度
            base: 角度基数，默认 10000
        """
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.base = base
        
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for RoPE")
        
        self._build_freqs_cis()
    
    def _build_freqs_cis(self):
        """
        预计算频率和复数表示
        
        细节:
            - 我们使用复数形式来简化旋转操作
            - 每对维度表示为一个复数：cos + i·sin
        """
        theta = 1.0 / (
            self.base ** (torch.arange(0, self.d_model, 2, dtype=torch.float) / self.d_model)
        )
        
        m = torch.arange(self.max_len, dtype=torch.float)
        
        freqs = torch.outer(m, theta)
        
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        
        if '_freqs_cis' in self._buffers:
            del self._buffers['_freqs_cis']
        self.register_buffer('_freqs_cis', freqs_cis)
    
    def get_rotary_embedding(self, seq_len: int, start_pos: int = 0) -> torch.Tensor:
        """
        获取指定长度的旋转嵌入（复数形式）
        
        注意: 支持外推
        """
        end_pos = start_pos + seq_len
        if end_pos <= self.max_len:
            return self._freqs_cis[start_pos:end_pos]
        else:
            new_max_len = max(self.max_len, end_pos)
            self.max_len = new_max_len
            self._build_freqs_cis()
            return self._freqs_cis[start_pos:end_pos]
    
    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """
        辅助函数：将 x 的后半部分取负并与前半部分交换
        
        例如: x = [a, b, c, d] -> [-c, -d, a, b]
        """
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.cat((-x2, x1), dim=-1)
    
    def apply_rotary_emb(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        对 q 和 k 应用旋转位置编码
        
        这是 RoPE 的核心方法，应该在注意力计算前调用
        
        Args:
            q: 查询张量，形状为 (batch_size, num_heads, seq_len, d_k)
            k: 键张量，形状为 (batch_size, num_heads, seq_len, d_k)
            start_pos: 起始位置（用于增量解码）
        
        Returns:
            旋转后的 q 和 k，形状与输入相同
        
        注意: 这里假设 d_k 是偶数，且 d_k = d_model / num_heads
        """
        batch_size, num_heads, seq_len, d_k = q.shape
        
        freqs_cis = self.get_rotary_embedding(seq_len, start_pos)
        
        freqs_cis = freqs_cis.to(q.device)
        
        if d_k != self.d_model:
            factor = d_k // (self.d_model // 2)
            freqs_cis = freqs_cis.repeat_interleave(factor, dim=-1)
        
        freqs_cis = freqs_cis[None, None, :, :]
        
        q_complex = torch.view_as_complex(q.reshape(*q.shape[:-1], -1, 2))
        k_complex = torch.view_as_complex(k.reshape(*k.shape[:-1], -1, 2))
        
        q_rotated = q_complex * freqs_cis
        k_rotated = k_complex * freqs_cis
        
        q_out = torch.view_as_real(q_rotated).flatten(3)
        k_out = torch.view_as_real(k_rotated).flatten(3)
        
        return q_out, k_out
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播，对 q 和 k 应用 RoPE
        """
        return self.apply_rotary_emb(q, k, start_pos)


class ALiBiPositionalEncoding(nn.Module):
    """
    Attention with Linear Biases (ALiBi)
    
    公式约定 (与 "Train Short, Test Long: Attention with Linear Biases Enables 
    Input Length Extrapolation" 论文一致):
    
        Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k) + m * B) @ V
        
        其中 B 是偏置矩阵，B_{i,j} = -(i - j)
        m 是每个注意力头的斜率
    
    简化实现方式:
        可以通过两种方式实现：
        1. 掩码式：在注意力分数上直接添加偏置掩码
        2. 斜率式：每个头有不同的斜率 m
        
    本实现采用掩码式注入，这是最常见的实现方式
    
    特点:
        1. 无位置编码：不使用任何显式的位置编码（无论是 sinusoidal 还是 learned）
        2. 外推性极强：专门设计用于长序列外推
        3. 注入方式：在注意力分数上添加线性偏置
        4. 极少参数：只有每个头的斜率（可选学习）
        
    使用场景:
        - 需要处理远长于训练长度的序列
        - 希望简化模型结构（无需额外的位置编码层）
        - 模型主要依赖相对位置信息
    
    与绝对编码的差异:
        - 绝对编码：在 token 嵌入级别注入位置信息
        - ALiBi：在注意力分数级别注入位置偏置
        - 绝对编码需要位置嵌入，ALiBi 不需要
        - ALiBi 的外推能力远超绝对编码
    
    斜率约定:
        对于 n 个注意力头，斜率为几何级数：
        m_1, m_2, ..., m_n = 2^(-8/n), 2^(-16/n), ..., 2^(-8)
        
        例如 n=8: [1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256]
    """
    
    def __init__(self, num_heads: int, max_len: int = 4096, learnable_slopes: bool = False):
        """
        Args:
            num_heads: 注意力头的数量
            max_len: 最大支持的序列长度
            learnable_slopes: 是否让斜率可学习
        """
        super().__init__()
        self.num_heads = num_heads
        self.max_len = max_len
        self.learnable_slopes = learnable_slopes
        
        slopes = self._get_geometric_series(num_heads)
        
        if learnable_slopes:
            self.slopes = nn.Parameter(slopes)
        else:
            self.register_buffer('slopes', slopes)
    
    @staticmethod
    def _get_geometric_series(num_heads: int) -> torch.Tensor:
        """
        生成几何级数的斜率
        
        按照论文，对于 n 个头：
        m = [2^(-8/n), 2^(-16/n), ..., 2^(-8)]
        """
        return torch.tensor([2 ** (-8 * (i + 1) / num_heads) for i in range(num_heads)])
    
    def get_alibi_bias(self, q_len: int, k_len: int) -> torch.Tensor:
        """
        生成 ALiBi 偏置矩阵
        
        Args:
            q_len: 查询序列长度
            k_len: 键序列长度
        
        Returns:
            偏置张量，形状为 (1, num_heads, q_len, k_len)
        """
        q_pos = torch.arange(q_len, dtype=torch.float)
        k_pos = torch.arange(k_len, dtype=torch.float)
        
        relative_pos = q_pos[:, None] - k_pos[None, :]
        
        alibi_bias = -torch.abs(relative_pos)
        
        alibi_bias = alibi_bias[None, None, :, :] * self.slopes[None, :, None, None]
        
        return alibi_bias
    
    def apply_alibi(
        self, 
        attention_scores: torch.Tensor, 
        causal: bool = True
    ) -> torch.Tensor:
        """
        对注意力分数应用 ALiBi 偏置
        
        Args:
            attention_scores: 注意力分数，形状为 (batch_size, num_heads, q_len, k_len)
            causal: 是否是因果注意力（仅看前面的位置）
        
        Returns:
            添加 ALiBi 偏置后的注意力分数
        """
        batch_size, num_heads, q_len, k_len = attention_scores.shape
        
        alibi_bias = self.get_alibi_bias(q_len, k_len)
        alibi_bias = alibi_bias.to(attention_scores.device)
        
        attention_scores = attention_scores + alibi_bias
        
        if causal:
            causal_mask = torch.triu(
                torch.ones(q_len, k_len, dtype=torch.bool),
                diagonal=1
            ).to(attention_scores.device)
            attention_scores = attention_scores.masked_fill(
                causal_mask[None, None, :, :],
                float('-inf')
            )
        
        return attention_scores
    
    def forward(
        self, 
        attention_scores: torch.Tensor, 
        causal: bool = True
    ) -> torch.Tensor:
        """
        前向传播，应用 ALiBi 偏置
        """
        return self.apply_alibi(attention_scores, causal)
