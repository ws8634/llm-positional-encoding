"""
可学习位置嵌入 (Learnable Positional Embedding)

与正弦余弦编码不同，可学习位置编码让模型从数据中学习位置表示。

特点：
1. 数据驱动：位置表示从训练数据中学习
2. 表达能力强：可以学习更复杂的位置模式
3. 外推受限：超过训练时最大长度的位置无法正确处理

约定：
- 位置索引从 0 开始
- 最大位置数 max_position_embeddings 需要预定义
- 位置嵌入与词嵌入直接相加（与正弦编码相同的注入方式）

与正弦编码的对比：
    正弦编码：固定公式，可外推，不需要训练
    可学习编码：从数据学习，表达能力强，外推能力弱
"""

import torch
import torch.nn as nn
from typing import Optional


class LearnablePositionalEncoding(nn.Module):
    """
    可学习位置嵌入模块
    
    实现方式：
        - 使用 nn.Embedding 层，词汇大小为 max_position_embeddings
        - 每个位置对应一个可学习的向量
        - 前向时，位置 [0, 1, ..., seq_len-1] 对应的嵌入被取出并添加到输入
    
    Args:
        d_model: 模型维度（嵌入维度）
        max_position_embeddings: 最大支持的位置数量（训练时的最大序列长度）
        dropout: Dropout 概率
        padding_idx: 填充位置的索引（如果需要忽略某些位置）
    
    Shape:
        - 输入 x: (batch_size, seq_len, d_model)
        - 输出: (batch_size, seq_len, d_model)，与输入形状相同
    
    Example:
        >>> d_model = 512
        >>> pe = LearnablePositionalEncoding(d_model=d_model, max_position_embeddings=1024)
        >>> x = torch.randn(32, 50, d_model)  # batch=32, seq_len=50
        >>> out = pe(x)  # 输出形状: (32, 50, 512)
    
    Note:
        - 外推警告：如果 seq_len > max_position_embeddings，需要特殊处理
        - 本实现提供了外推策略选项（复制、插值等）
    """
    
    def __init__(
        self,
        d_model: int,
        max_position_embeddings: int = 512,
        dropout: float = 0.1,
        padding_idx: Optional[int] = None
    ):
        super().__init__()
        
        self.d_model = d_model
        self.max_position_embeddings = max_position_embeddings
        
        self.position_embeddings = nn.Embedding(
            num_embeddings=max_position_embeddings,
            embedding_dim=d_model,
            padding_idx=padding_idx
        )
        
        self.dropout = nn.Dropout(p=dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        """
        初始化位置嵌入权重
        
        使用与 Transformer 词嵌入类似的初始化策略
        """
        nn.init.normal_(self.position_embeddings.weight, mean=0.0, std=0.02)
    
    def forward(
        self, 
        x: torch.Tensor, 
        position_ids: Optional[torch.Tensor] = None,
        extrapolation_strategy: str = 'error'
    ) -> torch.Tensor:
        """
        前向传播：将位置嵌入添加到输入张量
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, d_model)
            position_ids: 可选的位置 ID 张量，形状为 (batch_size, seq_len) 或 (seq_len,)
                          如果为 None，默认使用 [0, 1, ..., seq_len-1]
            extrapolation_strategy: 外推策略，当 seq_len > max_position_embeddings 时使用
                - 'error': 抛出错误（默认，训练时推荐）
                - 'clamp': 将位置 ID 截断到 max_position_embeddings - 1
                - 'repeat': 循环使用位置嵌入
                - 'interpolate': 线性插值（实验性，用于推理）
        
        Returns:
            添加位置嵌入后的张量，形状与输入相同
        
        Raises:
            ValueError: 当外推策略为 'error' 且位置 ID 超出范围时
        """
        batch_size, seq_len, d_model = x.shape
        
        if d_model != self.d_model:
            raise ValueError(
                f"Input dimension {d_model} does not match model dimension {self.d_model}"
            )
        
        if position_ids is None:
            position_ids = torch.arange(
                seq_len, 
                dtype=torch.long, 
                device=x.device
            )
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        if extrapolation_strategy != 'error':
            position_ids = self._handle_extrapolation(position_ids, extrapolation_strategy)
        else:
            max_pos = position_ids.max().item()
            if max_pos >= self.max_position_embeddings:
                raise ValueError(
                    f"Position ID {max_pos} exceeds max_position_embeddings "
                    f"({self.max_position_embeddings}). Use extrapolation_strategy to handle this."
                )
        
        position_embeds = self.position_embeddings(position_ids)
        
        x = x + position_embeds
        
        return self.dropout(x)
    
    def _handle_extrapolation(
        self, 
        position_ids: torch.Tensor, 
        strategy: str
    ) -> torch.Tensor:
        """
        处理外推情况
        
        Args:
            position_ids: 原始位置 ID
            strategy: 外推策略
        
        Returns:
            处理后的位置 ID
        """
        max_embeds = self.max_position_embeddings
        
        if strategy == 'clamp':
            return position_ids.clamp_max(max_embeds - 1)
        
        elif strategy == 'repeat':
            return position_ids % max_embeds
        
        elif strategy == 'interpolate':
            return self._interpolate_position_ids(position_ids)
        
        else:
            raise ValueError(f"Unknown extrapolation strategy: {strategy}")
    
    def _interpolate_position_ids(self, position_ids: torch.Tensor) -> torch.Tensor:
        """
        位置插值策略（实验性）
        
        思想：将超出范围的位置映射回已学习的范围
        例如：max_embeds=512，位置 600 可以插值到位置 511 和 0 之间
        
        注意：这是一个简化的实现，生产环境可能需要更复杂的策略
        
        Returns:
            插值后的位置 ID（用于索引嵌入）
        """
        max_embeds = self.max_position_embeddings
        max_pos = position_ids.max().item()
        
        if max_pos < max_embeds:
            return position_ids
        
        scale = (max_embeds - 1) / max_pos
        interpolated = (position_ids.float() * scale).long()
        
        return interpolated.clamp_max(max_embeds - 1)
    
    def get_position_embeddings(self) -> torch.Tensor:
        """
        获取所有位置嵌入（用于分析和可视化）
        
        Returns:
            位置嵌入矩阵，形状为 (max_position_embeddings, d_model)
        """
        return self.position_embeddings.weight.detach()
    
    def resize_position_embeddings(self, new_max_position: int):
        """
        调整位置嵌入的大小（用于微调时扩展序列长度）
        
        例如：预训练时 max_len=512，微调时扩展到 1024
        
        策略：
            - 创建新的 Embedding 层
            - 将旧的嵌入复制到新嵌入的对应位置
            - 新位置使用相同的初始化策略
        
        Args:
            new_max_position: 新的最大位置数
        """
        old_embeds = self.position_embeddings.weight
        old_num_embeds = self.max_position_embeddings
        embedding_dim = self.d_model
        
        new_embeds = nn.Embedding(new_max_position, embedding_dim)
        nn.init.normal_(new_embeds.weight, mean=0.0, std=0.02)
        
        copy_len = min(old_num_embeds, new_max_position)
        new_embeds.weight.data[:copy_len] = old_embeds.data[:copy_len]
        
        self.position_embeddings = new_embeds
        self.max_position_embeddings = new_max_position


class LearnablePositionalEncodingWithSinInit(LearnablePositionalEncoding):
    """
    使用正弦编码初始化的可学习位置嵌入
    
    这是一种混合策略：
    - 初始化为正弦余弦编码
    - 在训练过程中允许微调
    
    理论优势：
    - 利用正弦编码的良好初始特性（可外推、相对位置关系）
    - 允许模型从数据中学习更好的表示
    
    参考：一些实际部署中会这样做
    """
    
    def __init__(
        self,
        d_model: int,
        max_position_embeddings: int = 512,
        dropout: float = 0.1,
        padding_idx: Optional[int] = None
    ):
        if d_model % 2 != 0:
            raise ValueError(
                f"d_model must be even for sinusoidal initialization, got {d_model}"
            )
        
        super().__init__(
            d_model=d_model,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout,
            padding_idx=padding_idx
        )
    
    def _init_weights(self):
        """
        用正弦余弦编码初始化位置嵌入
        """
        d_model = self.d_model
        max_len = self.max_position_embeddings
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * 
            (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        with torch.no_grad():
            self.position_embeddings.weight.copy_(pe)
