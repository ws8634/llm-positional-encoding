import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal
from .absolute import SinusoidalPositionalEncoding, LearnedPositionalEncoding
from .relative import RotaryPositionalEncoding, ALiBiPositionalEncoding


class MultiHeadAttentionWithPE(nn.Module):
    """
    带位置编码的多头注意力机制
    
    支持多种位置编码注入方式：
    1. 'absolute': 在 q、k 计算前添加绝对位置编码
    2. 'rotary': 对 q、k 应用旋转位置编码 (RoPE)
    3. 'alibi': 在注意力分数上添加 ALiBi 偏置
    4. 'none': 不使用位置编码（用于对比）
    
    关键约定:
        - d_model 必须能被 num_heads 整除
        - d_k = d_model // num_heads
        - 对于 RoPE，d_k 必须为偶数
    """
    
    PE_TYPE = Literal['absolute_sinusoidal', 'absolute_learned', 'rotary', 'alibi', 'none']
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_len: int = 512,
        pe_type: PE_TYPE = 'absolute_sinusoidal',
        dropout: float = 0.1,
    ):
        """
        Args:
            d_model: 模型维度
            num_heads: 注意力头数量
            max_len: 最大序列长度
            pe_type: 位置编码类型
                - 'absolute_sinusoidal': 正弦余弦绝对位置编码
                - 'absolute_learned': 可学习绝对位置编码
                - 'rotary': 旋转位置编码 (RoPE)
                - 'alibi': 线性偏置注意力
                - 'none': 不使用位置编码
            dropout: dropout 比率
        """
        super().__init__()
        
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.pe_type = pe_type
        self.max_len = max_len
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self._init_positional_encoding(max_len, dropout)
    
    def _init_positional_encoding(self, max_len: int, dropout: float):
        """
        初始化位置编码模块
        """
        self.pos_encoder = None
        self.rotary_encoder = None
        self.alibi_encoder = None
        
        if self.pe_type == 'absolute_sinusoidal':
            self.pos_encoder = SinusoidalPositionalEncoding(
                self.d_model, max_len, dropout
            )
        elif self.pe_type == 'absolute_learned':
            self.pos_encoder = LearnedPositionalEncoding(
                self.d_model, max_len, dropout
            )
        elif self.pe_type == 'rotary':
            if self.d_k % 2 != 0:
                raise ValueError(
                    f"d_k ({self.d_k}) must be even for RoPE. "
                    f"Try d_model that is divisible by 2*num_heads."
                )
            self.rotary_encoder = RotaryPositionalEncoding(
                self.d_k, max_len
            )
        elif self.pe_type == 'alibi':
            self.alibi_encoder = ALiBiPositionalEncoding(
                self.num_heads, max_len
            )
        elif self.pe_type == 'none':
            pass
        else:
            raise ValueError(f"Unknown pe_type: {self.pe_type}")
    
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将最后一维切分为多个头
        
        输入: (batch_size, seq_len, d_model)
        输出: (batch_size, num_heads, seq_len, d_k)
        """
        batch_size = x.shape[0]
        return x.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
    
    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将多个头合并
        
        输入: (batch_size, num_heads, seq_len, d_k)
        输出: (batch_size, seq_len, d_model)
        """
        batch_size = x.shape[0]
        return x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
    
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        start_pos: int = 0,
        causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            q: 查询张量，形状为 (batch_size, seq_len_q, d_model)
            k: 键张量，形状为 (batch_size, seq_len_k, d_model)
            v: 值张量，形状为 (batch_size, seq_len_v, d_model)
            mask: 可选的注意力掩码，形状为 (batch_size, seq_len_q, seq_len_k)
            start_pos: 起始位置（用于增量解码）
            causal: 是否使用因果注意力（仅用于 ALiBi）
        
        Returns:
            output: 注意力输出，形状为 (batch_size, seq_len_q, d_model)
            attn_weights: 注意力权重，形状为 (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = q.shape[0]
        seq_len_q = q.shape[1]
        seq_len_k = k.shape[1]
        
        if self.pos_encoder is not None:
            q = self.pos_encoder(q, start_pos)
            k = self.pos_encoder(k, start_pos)
        
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)
        
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)
        
        if self.rotary_encoder is not None:
            q, k = self.rotary_encoder(q, k, start_pos)
        
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(self.d_k, dtype=torch.float)
        )
        
        if self.alibi_encoder is not None:
            attn_scores = self.alibi_encoder(attn_scores, causal=causal)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        output = self._combine_heads(output)
        output = self.w_o(output)
        
        return output, attn_weights
