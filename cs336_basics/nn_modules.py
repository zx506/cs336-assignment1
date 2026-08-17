import torch
import math
class Linear(torch.nn.Module):

    def __init__(self, in_features, out_features, device = None, dtype = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty((out_features, in_features), device =device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty((d_model,), device=device, dtype=dtype))
        torch.nn.init.ones_(self.weight)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(self.eps + torch.mean(x ** 2, dim=-1, keepdim=True))
        x = x / rms * self.weight
        return x.to(in_dtype)


class positionwise_feedforward(torch.nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.weight1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.weight2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.weight3 = Linear(d_model, d_ff, device=device, dtype=dtype)
    def forward(self, x):
        w1x = self.weight1(x)
        gate = w1x * torch.sigmoid(w1x)
        w3x = self.weight3(x)
        hidden = gate * w3x
        return self.weight2(hidden)


class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = float(theta)
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        # 频率：theta^(-2i / d_k)，其中 i = 0, 1, ..., d_k/2 - 1
        inv_freq = self.theta ** (
            -torch.arange(
                0,
                d_k,
                2,
                dtype=torch.float32,
                device=device,
            ) / d_k
        )

        # 每个位置对应的旋转角度，形状为：
        # (max_seq_len, d_k // 2)
        positions = torch.arange(
            max_seq_len,
            dtype=torch.float32,
            device=device,
        )
        angles = torch.outer(positions, inv_freq)
        # buffer 不参与训练，但会保存在模块中并随 .to(device) 移动
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor):
        token_positions = token_positions.to(device=self.cos_cached.device, dtype=torch.long)
        # x shape (..., seq_len, d_k)
        # token_positions shape (..., seq_len)
        # (..., seq_len, d_k // 2)
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]

        # 转换成与输入一致的设备和精度
        cos = cos.to(device=x.device, dtype=x.dtype)
        sin = sin.to(device=x.device, dtype=x.dtype)

        # 将最后一维按相邻元素分组：
        # (x0, x1), (x2, x3), ...
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        # 恢复为 (..., seq_len, d_k)
        output = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        ).flatten(start_dim=-2)

        return output


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max = torch.amax(x, dim, keepdim=True)
    x = x - max
    x = torch.exp(x)
    
    sum = torch.sum(x, dim, keepdim = True)
    return x / sum

def scaled_dot_product_attention(queries, keys, values, mask = None):
    attention_scores = torch.einsum("...qd, ...kd->...qk", queries, keys) / math.sqrt(queries.size(-1))
    if mask is not None:
        attention_scores.masked_fill_(~mask, float("-inf"))

    return softmax(attention_scores, -1) @ values

from einops import rearrange
class multihead_self_attention(torch.nn.Module):
    def __init__(self, d_model, num_heads, rope = None, dtype=None, device=None):
        super().__init__()
        self.Wo = Linear(d_model, d_model, device=device, dtype=dtype)
        self.Wk = Linear(d_model, d_model, device=device, dtype=dtype)
        self.Wv = Linear(d_model, d_model, device=device, dtype=dtype)
        self.Wq = Linear(d_model, d_model, device=device, dtype=dtype)
        self.dk = d_model // num_heads
        self.dv = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.rope = rope
    def forward(self, x, token_positions=None, mask =None):
        queries = self.Wq(x)
        keys = self.Wk(x)
        values = self.Wv(x)
        queries = rearrange(queries, "... l (h d) -> ... h l d", h=self.num_heads)
        keys = rearrange(keys, "... l (h d) -> ... h l d", h=self.num_heads)
        values = rearrange(values, "... l (h d) -> ... h l d", h=self.num_heads)
        if self.rope is not None:
            queries = self.rope(queries, token_positions)
            keys = self.rope(keys, token_positions)
        if mask is None:
            seq_len = x.shape[-2]
            mask = ~torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=1)
        output = scaled_dot_product_attention(queries, keys, values, mask)
        output = rearrange(output, "... h l d -> ... l (h d)")
        return self.Wo(output)


class transformer_block(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, rope = None, dtype=None, device=None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.multihead_self_attention = multihead_self_attention(d_model, num_heads, rope = rope, dtype=dtype, device=device)
        self.norm2 = RMSNorm(d_model)
        self.positionwise_feedforward = positionwise_feedforward(d_model, d_ff, device=device, dtype=dtype)
    def forward(self, x, token_positions=None, mask = None):
        x = self.multihead_self_attention(self.norm1(x), token_positions, mask) + x
        x = self.positionwise_feedforward(self.norm2(x)) + x
        return x

class transformer(torch.nn.Module):
    def __init__(self,vocab_size, d_model, num_heads, d_ff, num_layers, context_length, theta = 10000, dtype=None, device=None):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.num_layers = num_layers
        self.blocks = torch.nn.ModuleList([
            transformer_block(d_model, num_heads, d_ff, rope = RotaryPositionalEmbedding(theta, d_model // num_heads, context_length, device=device), dtype=dtype, device=device)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.linear = Linear(d_model, vocab_size, device=device, dtype=dtype)
    def forward(self, token_ids, token_positions, mask = None):
        x = self.embedding(token_ids)
        for block in self.blocks:
            x = block(x, token_positions, mask)
        x = self.norm(x)
        x = self.linear(x)
        return x
