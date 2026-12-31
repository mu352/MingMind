"""MingMind 模型参数。训练长度由数据管线指定，上下文容量由这里指定。"""

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class MingMindConfig:
    vocab_size: int = 7450
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: Optional[int] = None
    intermediate_size: int = 2048
    hidden_act: str = "silu"
    max_position_embeddings: int = 20480
    rope_theta: float = 1e6
    rope_scaling: Optional[dict] = None
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    flash_attn: bool = True  # PyTorch SDPA；不保证底层实际采用 FlashAttention。
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 3
    document_end_token_id: int = 0
    use_moe: bool = False
    num_experts: int = 4
    num_experts_per_tok: int = 1
    moe_intermediate_size: Optional[int] = None
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 5e-4

    def __post_init__(self):
        for name in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                     "num_key_value_heads", "intermediate_size", "max_position_embeddings"):
            if getattr(self, name) <= 0:
                raise ValueError(name + " 必须大于 0")
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads:
                raise ValueError("hidden_size 必须能被 num_attention_heads 整除")
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim <= 0 or self.head_dim % 2:
            raise ValueError("RoPE 要求 head_dim 为正偶数")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Query 头数必须能被 KV 头数整除")
        if self.hidden_act not in ("silu", "gelu", "relu"):
            raise ValueError("hidden_act 只支持 silu/gelu/relu")
        if not 0 <= self.dropout < 1 or self.rope_theta <= 1 or self.rms_norm_eps <= 0:
            raise ValueError("dropout、rope_theta 或 rms_norm_eps 无效")
        if self.initializer_range <= 0 or self.router_aux_loss_coef < 0:
            raise ValueError("初始化标准差必须为正，路由辅助损失系数不能为负")
        for token in (self.bos_token_id, self.eos_token_id, self.pad_token_id, self.document_end_token_id):
            if not 0 <= token < self.vocab_size:
                raise ValueError("特殊 token ID 必须落在词表内")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("每个 token 选择的专家数必须在 [1, num_experts] 内")
        if self.moe_intermediate_size is None:
            self.moe_intermediate_size = self.intermediate_size
        if self.moe_intermediate_size <= 0:
            raise ValueError("moe_intermediate_size 必须大于 0")
        if self.rope_scaling is not None:
            scaling = self.rope_scaling
            if scaling.get("type", "yarn") != "yarn":
                raise ValueError("目前只支持 MiniMind 的 YaRN RoPE 扩展")
            if scaling.get("factor", 16) <= 0 or scaling.get("original_max_position_embeddings", 2048) <= 0:
                raise ValueError("RoPE 扩展因子和原始上下文长度必须为正")
            if not scaling.get("beta_fast", 32) > scaling.get("beta_slow", 1) > 0:
                raise ValueError("YaRN 要求 beta_fast > beta_slow > 0")

    def to_dict(self):
        return asdict(self)

if __name__ == '__main__':
    pass
