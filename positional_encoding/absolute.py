import torch
import torch.nn as nn


class PositionalEncodingBase(nn.Module):
    """
    位置编码基类，定义统一接口
    """
    def __init__(self, d_model: int, max_len: int = 512):
        """
        Args:
            d_model: 模型维度，位置编码维度必须与 d_model 对齐
            max_len: 最大支持的序列长度
        """
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
    
    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        应用位置编码
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, d_model)
            start_pos: 起始位置，用于推理阶段的增量解码
        
        Returns:
            添加位置编码后的张量，形状为 (batch_size, seq_len, d_model)
        """
        raise NotImplementedError
    
    def get_encoding(self, seq_len: int, start_pos: int = 0) -> torch.Tensor:
        """
        获取指定长度的位置编码
        
        Args:
            seq_len: 序列长度
            start_pos: 起始位置
        
        Returns:
            位置编码张量，形状为 (1, seq_len, d_model)
        """
        raise NotImplementedError


class SinusoidalPositionalEncoding(PositionalEncodingBase):
    """
    正弦余弦绝对位置编码
    
    公式约定 (与 "Attention Is All You Need" 论文一致):
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    其中:
        - pos: 位置索引
        - i: 维度索引 (0 <= i < d_model/2)
        - d_model: 模型维度（必须为偶数）
    
    特点:
        1. 确定性：位置编码是确定的，不依赖训练数据
        2. 周期性：具有三角函数的周期性，有助于捕捉相对位置关系
        3. 外推性：理论上可以外推到任意长的序列
        4. 维度要求：d_model 必须为偶数（每对维度使用 sin/cos）
    
    使用场景:
        - 序列长度不确定或可能变化
        - 不需要学习位置模式
        - 序列长度可能超过训练时的最大长度
    """
    
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        """
        Args:
            d_model: 模型维度，必须为偶数
            max_len: 最大支持的序列长度
            dropout: dropout 比率
        """
        super().__init__(d_model, max_len)
        self.dropout = nn.Dropout(p=dropout)
        
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal positional encoding")
        
        self._build_positional_encoding()
    
    def _build_positional_encoding(self):
        """
        预构建位置编码
        
        实现细节:
            - 计算 10000^(2i/d_model) 时使用指数形式: exp(2i * ln(10000) / d_model)
            - 这是为了数值稳定性
        """
        pe = torch.zeros(self.max_len, self.d_model)
        position = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float) * 
            (-torch.log(torch.tensor(10000.0)) / self.d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        
        if '_pe' in self._buffers:
            del self._buffers['_pe']
        self.register_buffer('_pe', pe)
    
    def get_encoding(self, seq_len: int, start_pos: int = 0) -> torch.Tensor:
        """
        获取指定长度的位置编码
        
        注意: 支持外推，当 seq_len > max_len 时会重新计算
        """
        if start_pos + seq_len <= self.max_len:
            return self._pe[:, start_pos:start_pos + seq_len, :]
        else:
            new_max_len = max(self.max_len, start_pos + seq_len)
            self.max_len = new_max_len
            self._build_positional_encoding()
            return self._pe[:, start_pos:start_pos + seq_len, :]
    
    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        应用位置编码
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, d_model)
            start_pos: 起始位置
        
        Returns:
            添加位置编码后的张量
        """
        seq_len = x.size(1)
        pe = self.get_encoding(seq_len, start_pos)
        x = x + pe
        return self.dropout(x)
    
    def interpolate(self, target_len: int, method: str = 'linear') -> torch.Tensor:
        """
        对位置编码进行插值
        
        场景: 当推理时序列长度与训练时不同时使用
        
        Args:
            target_len: 目标序列长度
            method: 插值方法 ('linear', 'nearest')
        
        Returns:
            插值后的位置编码，形状为 (1, target_len, d_model)
        """
        if target_len == self.max_len:
            return self._pe
        
        pe = self._pe.squeeze(0)
        original_len = pe.size(0)
        
        target_positions = torch.linspace(0, original_len - 1, target_len)
        
        if method == 'linear':
            floor_pos = torch.floor(target_positions).long()
            ceil_pos = torch.ceil(target_positions).long()
            weight = target_positions - floor_pos.float()
            
            floor_pos = torch.clamp(floor_pos, 0, original_len - 1)
            ceil_pos = torch.clamp(ceil_pos, 0, original_len - 1)
            
            weight = weight.unsqueeze(1)
            
            interpolated_pe = (1 - weight) * pe[floor_pos] + weight * pe[ceil_pos]
        else:
            indices = torch.round(target_positions).long()
            indices = torch.clamp(indices, 0, original_len - 1)
            interpolated_pe = pe[indices]
        
        return interpolated_pe.unsqueeze(0)


class LearnedPositionalEncoding(PositionalEncodingBase):
    """
    可学习位置嵌入
    
    公式约定:
        PE(pos) = Embedding(pos)
    
    其中:
        - Embedding 是一个可学习的嵌入层
        - 位置编码通过反向传播学习得到
    
    特点:
        1. 灵活性：可以学习数据中的特定位置模式
        2. 表达能力强：不受三角函数形式限制
        3. 无法外推：只能处理训练时见过的位置（最多到 max_len）
        4. 参数化：引入额外的可学习参数
    
    使用场景:
        - 序列长度相对固定
        - 需要学习复杂的位置模式
        - 有足够的训练数据
    """
    
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        """
        Args:
            d_model: 模型维度
            max_len: 最大支持的序列长度（可学习的位置数量）
            dropout: dropout 比率
        """
        super().__init__(d_model, max_len)
        self.dropout = nn.Dropout(p=dropout)
        
        self.pos_embedding = nn.Embedding(max_len, d_model)
    
    def get_encoding(self, seq_len: int, start_pos: int = 0) -> torch.Tensor:
        """
        获取指定长度的位置编码
        
        注意: 不支持外推，当 start_pos + seq_len > max_len 时会抛出错误
        """
        if start_pos + seq_len > self.max_len:
            raise ValueError(
                f"Learned positional encoding does not support extrapolation. "
                f"Requested positions {start_pos}:{start_pos + seq_len} "
                f"exceeds max_len={self.max_len}"
            )
        
        positions = torch.arange(start_pos, start_pos + seq_len, dtype=torch.long)
        positions = positions.unsqueeze(0)
        return self.pos_embedding(positions)
    
    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """
        应用位置编码
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, d_model)
            start_pos: 起始位置
        
        Returns:
            添加位置编码后的张量
        """
        seq_len = x.size(1)
        pe = self.get_encoding(seq_len, start_pos)
        x = x + pe
        return self.dropout(x)
