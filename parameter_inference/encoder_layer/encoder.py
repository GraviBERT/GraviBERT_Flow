from library import *

"""
Inspired from https://github.com/ludovicobuizza/HAR-Transformer
This is encoder layer with batch normalization instead of layer normalization. This encoder layer was not used in our latest experiments.
"""
class BatchNormEncoderLayer(nn.modules.Module):

  def __init__(self,
               d_model,
               n_head,
               dim_feedforward = 1024,
               dropout = 0.1,
               activation = "relu"):
    super(BatchNormEncoderLayer,self).__init__()

    self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout)

    self.linear1 = nn.Linear(d_model, dim_feedforward)
    self.linear2 = nn.Linear(dim_feedforward, d_model)
    self.dropout = nn.Dropout(dropout)

    self.norm = nn.BatchNorm1d(d_model, eps=1e-5)
    self.activation = nn.GELU()
    if activation == "relu":
        self.activation = nn.ReLU()

  def forward(self,
              src,
              src_mask = None,
              src_key_padding_mask = None,
              is_causal= False,):

        src2 = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout(src2)
        src = src.permute(1, 2, 0)
        src = self.norm(src)
        src = src.permute(2, 0, 1)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout(src2)
        src = src.permute(1, 2, 0)
        src = self.norm(src)
        src = src.permute(2, 0, 1)
        return src


    
# classic version
class TransformerBlock(nn.Module):
    """
    Transformer encoder block with multi-head self-attention
    and feed-forward network.
    """
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
        nn.init.kaiming_normal_(self.ff[0].weight, nonlinearity='relu')
        nn.init.constant_(self.ff[0].bias, 0.001)
        nn.init.kaiming_normal_(self.ff[3].weight, nonlinearity='linear')
        nn.init.constant_(self.ff[3].bias, 0.001)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: [seq_len, batch_size, embed_dim]
        attended, _ = self.attention(x, x, x)
        x = x + self.dropout(attended)
        x = self.norm1(x)
        ff_output = self.ff(x)
        x = x + ff_output
        x = self.norm2(x)

        return x


def build_rope_cache(head_dim, max_positions, base=160000.0):
    """Precompute RoPE cos/sin tables in fp32, shape [max_positions, head_dim // 2]."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = torch.arange(max_positions, dtype=torch.float32).unsqueeze(1) * inv_freq
    return torch.cos(angles), torch.sin(angles)


def _rotate_half(x, cos, sin):
    x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2 :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class RoPESelfAttention(nn.Module):
    """Self-attention with rotary position embedding applied to Q/K.

    Parameter names (in_proj_weight, in_proj_bias, out_proj) mirror
    nn.MultiheadAttention so state dicts are interchangeable with the
    stock nn.TransformerEncoderLayer.
    """

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.constant_(self.in_proj_bias, 0.0)
        nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(self, x, cos, sin, key_padding_mask=None, num_prefix_tokens=1):
        batch, seq_len, d_model = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Rotate content tokens only; prefix tokens (CLS) pass unrotated,
        # which is equivalent to rotating them at position 0. Rotation in fp32.
        p = num_prefix_tokens
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        q = torch.cat((q[:, :, :p], _rotate_half(q[:, :, p:].float(), cos, sin).to(q.dtype)), dim=2)
        k = torch.cat((k[:, :, :p], _rotate_half(k[:, :, p:].float(), cos, sin).to(k.dtype)), dim=2)

        # key_padding_mask arrives pre-normalized by the encoder (None when
        # there is no actual padding), so attn_mask=None keeps SDPA on the
        # fused (flash) path in the common all-real case.
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = ~key_padding_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        return self.out_proj(out)


class RoPEEncoderLayer(nn.Module):
    """Post-LN encoder layer; module names match nn.TransformerEncoderLayer."""

    def __init__(self, d_model, n_heads, dim_feedforward, dropout=0.0):
        super().__init__()
        self.self_attn = RoPESelfAttention(d_model, n_heads, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src, cos, sin, src_key_padding_mask=None, num_prefix_tokens=1):
        attn = self.self_attn(src, cos, sin, src_key_padding_mask, num_prefix_tokens)
        src = self.norm1(src + self.dropout1(attn))
        ff = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff))
        return src


class RoPETransformerEncoder(nn.Module):
    """Drop-in replacement for nn.TransformerEncoder with rotary positions.

    The cos/sin cache lives in non-persistent buffers, so state_dict() carries
    only `layers.*` — byte-identical keys to nn.TransformerEncoder built from
    nn.TransformerEncoderLayer with the same hyperparameters.
    """

    def __init__(self, num_layers, d_model, n_heads, dim_feedforward, dropout,
                 max_content_len, rope_base=160000.0):
        super().__init__()
        self.layers = nn.ModuleList([
            RoPEEncoderLayer(d_model, n_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.rope_base = float(rope_base)
        cos, sin = build_rope_cache(d_model // n_heads, max_content_len, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=False,
                num_prefix_tokens=1, pos_offset=None):
        # pos_offset=None end-aligns content positions to [C-L .. C-1] (C =
        # cache size); an explicit pos_offset is a test hook.
        if mask is not None:
            raise ValueError(
                "RoPETransformerEncoder does not support attn_mask "
                "(it would force SDPA off the fused path)"
            )
        content_len = src.size(1) - num_prefix_tokens
        if pos_offset is None:
            pos_offset = self.rope_cos.size(0) - content_len
        if pos_offset < 0 or pos_offset + content_len > self.rope_cos.size(0):
            raise ValueError(
                f"content length {content_len} (+offset {pos_offset}) exceeds "
                f"the RoPE cache ({self.rope_cos.size(0)}); check dataset.t_samples_max"
            )
        cos = self.rope_cos[pos_offset:pos_offset + content_len]
        sin = self.rope_sin[pos_offset:pos_offset + content_len]
        # normalize the mask ONCE (one host sync), not per layer: all-real
        # masks become None so every layer stays on the fused SDPA path
        if src_key_padding_mask is not None and not src_key_padding_mask.any():
            src_key_padding_mask = None
        for layer in self.layers:
            src = layer(src, cos, sin, src_key_padding_mask, num_prefix_tokens)
        return src
