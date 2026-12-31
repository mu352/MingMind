"""MingMind 的基础组件，参考 model_minimind.py，全部只依赖 PyTorch。

KV Cache 采用 [batch, cached_tokens, kv_heads, head_dim]，保存 RoPE 后的 K。
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .configuration_mingmind import MingMindConfig


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        values = x.float()
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values * self.weight.float()).to(x.dtype)


def precompute_freqs_cis(dim, end, rope_base=1e6, rope_scaling=None):
    """与参考文件相同的 half-split RoPE，可选 MiniMind YaRN 扩展。"""
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2).float() / dim))
    attention_factor = 1.0
    if rope_scaling is not None:
        original_max = rope_scaling.get("original_max_position_embeddings", 2048)
        factor = rope_scaling.get("factor", 16)
        attention_factor = rope_scaling.get("attention_factor", 1.0)
        if end > original_max:
            def correction(beta):
                return dim * math.log(original_max / (beta * 2 * math.pi)) / (2 * math.log(rope_base))
            low = max(math.floor(correction(rope_scaling.get("beta_fast", 32))), 0)
            high = min(math.ceil(correction(rope_scaling.get("beta_slow", 1))), dim // 2 - 1)
            ramp = ((torch.arange(dim // 2).float() - low) / max(high - low, 0.001)).clamp(0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    angles = torch.outer(torch.arange(end), freqs).float()
    return (torch.cat([angles.cos(), angles.cos()], -1) * attention_factor,
            torch.cat([angles.sin(), angles.sin()], -1) * attention_factor)


def apply_rotary_pos_emb(q, k, cos, sin):
    # q/k: [B,T,H,D]；cos/sin: [B或1,T,D]。
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)
    cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    return ((q * cos + rotate_half(q) * sin).to(q.dtype),
            (k * cos + rotate_half(k) * sin).to(k.dtype))


def repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    batch, length, heads, dim = x.shape
    return x[:, :, :, None, :].expand(batch, length, heads, n_rep, dim).reshape(
        batch, length, heads * n_rep, dim)


class Attention(nn.Module):
    """GQA + Q/K RMSNorm + RoPE + 因果注意力；训练时通常关闭缓存。"""

    def __init__(self, config: MingMindConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)
        self.flash = config.flash_attn and hasattr(F, "scaled_dot_product_attention")

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        batch, length, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(batch, length, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim))
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        past_length = 0
        if past_key_value is not None:
            past_length = past_key_value[0].shape[1]
            k = torch.cat((past_key_value[0], k), dim=1)
            v = torch.cat((past_key_value[1], v), dim=1)
        present = (k, v) if use_cache else None
        q = q.transpose(1, 2)
        k = repeat_kv(k, self.n_rep).transpose(1, 2)
        v = repeat_kv(v, self.n_rep).transpose(1, 2)
        # 有缓存时 query/key 长度不等，不能直接使用 SDPA 的左上对齐 is_causal。
        simple_causal = attention_mask is None and past_length == 0
        allowed = None
        if not simple_causal or not self.flash:
            query_positions = torch.arange(past_length, past_length + length, device=x.device)
            key_positions = torch.arange(k.shape[2], device=x.device)
            allowed = key_positions[None, :] <= query_positions[:, None]
            allowed = allowed[None, None, :, :]
            if attention_mask is not None:
                allowed = allowed & attention_mask[:, None, None, :].bool()
        if self.flash:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, is_causal=simple_causal,
                dropout_p=self.dropout if self.training else 0.0)
        else:
            scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            # 全部被屏蔽的 padding query 输出置零，防止 softmax(-inf) 产生 NaN。
            scores = scores.masked_fill(~allowed, float("-inf"))
            empty = ~allowed.any(-1, keepdim=True)
            probs = F.softmax(scores.masked_fill(empty, 0.0), -1).masked_fill(empty, 0.0).to(v.dtype)
            out = F.dropout(probs, p=self.dropout, training=self.training) @ v
        out = out.transpose(1, 2).contiguous().view(batch, length, self.num_heads * self.head_dim)
        return self.resid_dropout(self.o_proj(out)), present


class FeedForward(nn.Module):
    """SwiGLU：down(silu(gate(x)) * up(x))。"""

    def __init__(self, config: MingMindConfig, intermediate_size=None):
        super().__init__()
        size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, size, bias=False)
        self.down_proj = nn.Linear(size, config.hidden_size, bias=False)
        self.act_fn = {"silu": F.silu, "gelu": F.gelu, "relu": F.relu}[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MOEFeedForward(nn.Module):
    """可选 Top-k 专家网络，默认不启用。辅助损失由主模型单独返回。"""

    def __init__(self, config: MingMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([
            FeedForward(config, config.moe_intermediate_size) for _ in range(config.num_experts)])

    def forward(self, x, route_cache=None):
        flat = x.reshape(-1, x.shape[-1])
        if route_cache is not None and self.training:
            raise ValueError("固定专家路由仅用于循环推理")
        if route_cache is not None and 'topk' in route_cache:
            weights, indices = route_cache['topk']
        else:
            scores = F.softmax(self.gate(flat).float(), dim=-1)
            weights, indices = scores.topk(self.config.num_experts_per_tok, dim=-1)
            if self.config.norm_topk_prob:
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
            if route_cache is not None:
                route_cache['topk'] = weights, indices
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_indices, slots = torch.where(indices == expert_id)
            if token_indices.numel():
                value = expert(flat[token_indices]) * weights[token_indices, slots, None]
                output = output.index_add(0, token_indices, value.to(flat.dtype))
            elif self.training:
                # DDP 下未分配到 token 的专家也参与计算图。
                output = output + sum(parameter.sum() * 0 for parameter in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(indices, self.config.num_experts).float().mean((0, 1))
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = flat.new_zeros(())
        return output.view_as(x)


class MingMindBlock(nn.Module):
    """Pre-Norm Decoder Block：注意力残差，再接前馈网络残差。"""

    def __init__(self, layer_id: int, config: MingMindConfig):
        super().__init__()
        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MOEFeedForward(config) if config.use_moe else FeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False,
                attention_mask=None, route_cache=None):
        attention_output, present = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask)
        hidden_states = hidden_states + attention_output
        x = self.post_attention_layernorm(hidden_states)
        output = self.mlp(x) if route_cache is None else self.mlp(x, route_cache=route_cache)
        return hidden_states + output, present


if __name__ == '__main__':
    pass
