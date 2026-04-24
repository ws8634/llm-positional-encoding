"""
正弦余弦绝对位置编码 (Sinusoidal Positional Encoding)

基于 Transformer 论文 "Attention Is All You Need" 中的公式实现：

对于位置 pos 和维度 i（偶数）：
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

特点：
1. 确定性：同一位置的编码是固定的，无需学习
2. 可外推：可以处理超过训练时最大长度的序列
3. 相对位置关系：sin(a+b) = sin(a)cos(b) + cos(a)sin(b)
                  cos(a+b) = cos(a)cos(b) - sin(a)sin(b)
   使得位置编码可以表示相对位置关系

约定：
- d_model 必须为偶数（为了对称的 sin/cos 配对）
- 序列索引从 0 开始
- 位置编码与词嵌入直接相加
"""

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    正弦余弦绝对位置编码模块
    
    公式约定（与 Transformer 论文一致）：
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    Args:
        d_model: 模型维度，必须为偶数
        max_len: 预计算的最大序列长度（用于缓存）
        dropout: Dropout 概率
        scale_factor: 位置编码的缩放因子（可选，某些实现中使用）
    
    Shape:
        - 输入 x: (batch_size, seq_len, d_model)
        - 输出: (batch_size, seq_len, d_model)，与输入形状相同
    
    Example:
        >>> d_model = 512
        >>> pe = SinusoidalPositionalEncoding(d_model=d_model, max_len=1000)
        >>> x = torch.randn(32, 50, d_model)  # batch=32, seq_len=50
        >>> out = pe(x)  # 输出形状: (32, 50, 512)
    """
    
    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        scale_factor: float = 1.0
    ):
        super().__init__()
        
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for sinusoidal encoding, got {d_model}")
        
        self.d_model = d_model
        self.max_len = max_len
        self.scale_factor = scale_factor
        
        self.dropout = nn.Dropout(p=dropout)
        
        self._register_pe_buffer(max_len)
    
    def _register_pe_buffer(self, max_len: int):
        """
        预计算并注册位置编码 buffer
        
        计算方式：
            位置: pos = 0, 1, 2, ..., max_len-1
            频率: 10000^(2i/d_model) 对于 i = 0, 1, ..., d_model/2 - 1
        """
        pe = torch.zeros(max_len, self.d_model)
        
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float) * 
            (-torch.log(torch.tensor(10000.0)) / self.d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """
        前向传播：将位置编码添加到输入张量
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, d_model)
            offset: 位置偏移量（用于解码器的 masked attention 或流式场景）
        
        Returns:
            添加位置编码后的张量，形状与输入相同
        
        Note:
            支持变长序列：如果 x 的 seq_len 超过预计算的 max_len，
            会动态扩展位置编码
        """
        batch_size, seq_len, d_model = x.shape
        
        if d_model != self.d_model:
            raise ValueError(
                f"Input dimension {d_model} does not match model dimension {self.d_model}"
            )
        
        if seq_len + offset > self.pe.size(1):
            self._extend_pe(seq_len + offset)
        
        pe_slice = self.pe[:, offset:offset + seq_len, :]
        
        x = x + self.scale_factor * pe_slice
        
        return self.dropout(x)
    
    def _extend_pe(self, new_len: int):
        """
        动态扩展位置编码到新的长度
        
        这用于处理超过预计算 max_len 的序列，
        体现了正弦编码的可外推性
        """
        new_max_len = max(new_len, self.max_len * 2)
        self._register_pe_buffer(new_max_len)
        self.max_len = new_max_len
    
    def get_pe_matrix(self, seq_len: int = None) -> torch.Tensor:
        """
        获取位置编码矩阵（用于分析和可视化）
        
        Args:
            seq_len: 需要的序列长度，如果为 None 则返回全部预计算的编码
        
        Returns:
            位置编码矩阵，形状为 (seq_len, d_model)
        """
        if seq_len is None:
            return self.pe[0]
        return self.pe[0, :seq_len, :]
    
    def compute_relative_similarity(
        self, 
        pos_a: int, 
        pos_b: int, 
        eps: float = 1e-8
    ) -> float:
        """
        计算两个位置编码的余弦相似度
        
        用于验证：相对位置相同的两个位置对应该有相似的内积
        
        数学验证：
            对于位置 p 和 q，相对距离 k = |p - q|
            PE(p) · PE(q) 应该只依赖于 k，而不依赖于 p 和 q 的绝对值
        
        Args:
            pos_a: 位置 a
            pos_b: 位置 b
            eps: 数值稳定性小量
        
        Returns:
            余弦相似度值，范围 [-1, 1]
        """
        max_pos = max(pos_a, pos_b) + 1
        if max_pos > self.pe.size(1):
            self._extend_pe(max_pos)
        
        pe_a = self.pe[0, pos_a]
        pe_b = self.pe[0, pos_b]
        
        norm_a = torch.norm(pe_a) + eps
        norm_b = torch.norm(pe_b) + eps
        
        similarity = torch.dot(pe_a, pe_b) / (norm_a * norm_b)
        
        return similarity.item()


def create_sinusoidal_pe_matrix(
    d_model: int,
    seq_len: int,
    device: torch.device = None
) -> torch.Tensor:
    """
    自由函数：创建正弦余弦位置编码矩阵（不依赖 nn.Module）
    
    这是一个轻量级的实现，用于不需要 nn.Module 的场景
    
    Args:
        d_model: 模型维度
        seq_len: 序列长度
        device: 计算设备
    
    Returns:
        位置编码矩阵，形状为 (1, seq_len, d_model)，可直接广播到 batch
    
    Example:
        >>> pe_matrix = create_sinusoidal_pe_matrix(512, 100)
        >>> x = torch.randn(32, 100, 512)
        >>> x_with_pe = x + pe_matrix
    """
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even, got {d_model}")
    
    if device is None:
        device = torch.device('cpu')
    
    pe = torch.zeros(seq_len, d_model, device=device)
    
    position = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(1)
    
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float, device=device) * 
        (-torch.log(torch.tensor(10000.0, device=device)) / d_model)
    )
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    return pe.unsqueeze(0)
