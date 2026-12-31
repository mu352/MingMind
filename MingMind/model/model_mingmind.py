"""将独立组件组装为 MingMind Decoder-only 模型，只依赖 PyTorch。

使用示例（在项目根目录运行）：
    from model.model_mingmind import MingMindConfig, MingMindForCausalLM
    model = MingMindForCausalLM(MingMindConfig())
    output = model(input_ids, attention_mask=mask, labels=labels)
    (output.loss + output.aux_loss).backward()

labels 与 input_ids 对齐，padding 位置设为 -100；本文件内部执行 next-token 移位。
使用 nn.Module，不提供 Hugging Face PreTrainedModel/GenerationMixin 接口。
"""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .configuration_mingmind import MingMindConfig
from .mingmind_modules import MOEFeedForward, MingMindBlock, RMSNorm, precompute_freqs_cis


@dataclass
class MingMindCausalLMOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None
    past_key_values: Optional[list] = None
    hidden_states: Optional[torch.Tensor] = None


class MingMindModel(nn.Module):
    def __init__(self, config: MingMindConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MingMindBlock(i, config) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        cos, sin = precompute_freqs_cis(config.head_dim, config.max_position_embeddings,
                                      config.rope_theta, config.rope_scaling)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, position_ids=None,
                loop=None):
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids 必须是非空的 [batch, sequence] 张量")
        batch, length = input_ids.shape
        if loop is not None and loop.steps == 1:
            loop = None
        if loop is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("循环仅用于推理，请调用 eval() 并使用 torch.inference_mode()")
        if past_key_values is not None and getattr(past_key_values, 'loop', None) != loop:
            raise ValueError("KV Cache 的循环配置不一致，更改配置请重新计算提示词")
        depth = len(self.layers) if loop is None else loop.depth(len(self.layers))
        caches = [None] * depth if past_key_values is None else past_key_values
        if len(caches) != depth:
            raise ValueError("KV Cache 层数与模型不一致")
        past_length = caches[0][0].shape[1] if caches[0] is not None else 0
        for cache in caches:
            if cache is None:
                if past_length:
                    raise ValueError("各层缓存必须同时存在且长度相同")
            else:
                expected = (batch, past_length, self.config.num_key_value_heads, self.config.head_dim)
                if len(cache) != 2 or cache[0].shape != expected or cache[1].shape != expected:
                    raise ValueError("KV Cache 的 batch、长度、头数或维度不匹配")
        total_length = past_length + length
        if total_length > self.config.max_position_embeddings:
            raise ValueError("输入加缓存长度超出 max_position_embeddings；本版本不自动截断历史")
        if attention_mask is not None and attention_mask.shape != (batch, total_length):
            raise ValueError("attention_mask 必须覆盖完整的历史缓存和当前输入")
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -length:]
            else:
                position_ids = torch.arange(past_length, total_length, device=input_ids.device).unsqueeze(0)
        if position_ids.shape not in ((1, length), (batch, length)):
            raise ValueError("position_ids 应为 [1或batch, 当前输入长度]")
        if position_ids.min() < 0 or position_ids.max() >= self.config.max_position_embeddings:
            raise ValueError("位置编号超出 RoPE 缓存范围")
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        positions = (self.freqs_cos[position_ids], self.freqs_sin[position_ids])
        if loop is None:
            presents = [] if use_cache else None
            for layer, cache in zip(self.layers, caches):
                hidden_states, present = layer(hidden_states, positions, cache, use_cache, attention_mask)
                if use_cache:
                    presents.append(present)
        else:
            hidden_states, presents = loop.run(self.layers, hidden_states, positions, caches, use_cache, attention_mask)
        hidden_states = self.norm(hidden_states)
        aux_loss = hidden_states.new_zeros(())
        for layer in self.layers:
            if isinstance(layer.mlp, MOEFeedForward):
                aux_loss = aux_loss + layer.mlp.aux_loss
        return hidden_states, presents, aux_loss


class MingMindForCausalLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or MingMindConfig()
        self.model = MingMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False,
                logits_to_keep=0, labels=None, position_ids=None, loop=None):
        if not isinstance(logits_to_keep, int) or logits_to_keep < 0:
            raise ValueError("logits_to_keep 必须为非负整数，0 表示全部位置")
        if labels is not None and (labels.shape != input_ids.shape or logits_to_keep != 0):
            raise ValueError("训练时 labels 必须与 input_ids 同形状，且 logits_to_keep=0")
        hidden, presents, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, position_ids,
                                                loop=loop)
        logits = self.lm_head(hidden[:, -logits_to_keep:, :])
        loss = None
        if labels is not None:
            targets = labels[:, 1:].contiguous()
            predictions = logits[:, :-1, :].contiguous()
            # 空序列目标或全部为 -100 时，返回可反传的零值而不是 NaN。
            if targets.numel() and targets.ne(-100).any():
                loss = F.cross_entropy(predictions.float().view(-1, self.config.vocab_size),
                                       targets.reshape(-1), ignore_index=-100)
            else:
                loss = predictions.float().sum() * 0
        return MingMindCausalLMOutput(logits, loss, aux_loss, presents, hidden)

    @torch.inference_mode()
    def generate(self, input_ids, attention_mask=None, max_new_tokens=128,
                 temperature=0.85, top_k=50, top_p=0.85, do_sample=True,
                 eos_token_id=None, use_cache=True, token_callback=None, loop=None):
        """固定上下文窗口生成，支持 KV Cache；返回 prompt 加新 tokens。

        批量不同长度 prompt 请左侧 padding 并传 attention_mask。
        默认 EOS 为配置中的 im_end；生成预训练文档可传 document_end_token_id。
        token_callback 可接收每步的 [batch, 1] token，供 API 流式返回。
        loop 可传入 LoopConfig，在提示词和逐 token 解码阶段使用相同的循环方案。
        """
        if max_new_tokens < 0 or top_k < 0 or not 0 < top_p <= 1 or temperature <= 0:
            raise ValueError("生成长度、temperature、top_k 或 top_p 无效")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids 必须是非空的 [batch, sequence] 张量")
        if input_ids.shape[1] + max_new_tokens > self.config.max_position_embeddings:
            raise ValueError("prompt + max_new_tokens 超出上下文窗口，请减少生成预算")
        mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        if mask.shape != input_ids.shape or not mask[:, -1].bool().all():
            raise ValueError("生成时 mask 应与输入同形状，且每条 prompt 的末位不能为 padding")
        eos = self.config.eos_token_id if eos_token_id is None else eos_token_id
        if not 0 <= eos < self.config.vocab_size:
            raise ValueError("eos_token_id 超出词表")
        was_training = self.training
        self.eval()
        try:
            generated = input_ids
            finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            cache = None
            for _ in range(max_new_tokens):
                current = generated[:, -1:] if cache is not None else generated
                output = self(current, mask, cache, use_cache=use_cache, logits_to_keep=1, loop=loop)
                scores = output.logits[:, -1].float() / temperature
                if do_sample:
                    if top_k:
                        threshold = scores.topk(min(top_k, scores.shape[-1])).values[:, -1:]
                        scores = scores.masked_fill(scores < threshold, float("-inf"))
                    if top_p < 1:
                        ordered, indices = scores.sort(descending=True)
                        remove = ordered.softmax(-1).cumsum(-1) > top_p
                        remove[:, 1:] = remove[:, :-1].clone()
                        remove[:, 0] = False
                        scores = scores.masked_fill(torch.zeros_like(remove).scatter(1, indices, remove), float("-inf"))
                    next_token = torch.multinomial(scores.softmax(-1), 1)
                else:
                    next_token = scores.argmax(-1, keepdim=True)
                next_token = torch.where(finished[:, None], self.config.pad_token_id, next_token)
                generated = torch.cat((generated, next_token), dim=1)
                mask = torch.cat((mask, (~finished[:, None]).to(mask.dtype)), dim=1)
                cache = output.past_key_values
                finished |= next_token[:, 0].eq(eos)
                if token_callback is not None:
                    token_callback(next_token)
                if finished.all():
                    break
            return generated
        finally:
            self.train(was_training)


if __name__ == '__main__':
    # 创建模型；查看 MoE 结构可改为 MingMindConfig(use_moe=True)
    config = MingMindConfig()
    model = MingMindForCausalLM(config)

    print('模型配置：')
    print(config)

    print('\n模型完整结构：')
    print(model)

    print('\n所有全连接层：')
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            print(f'{name}: {module.in_features} -> {module.out_features}')

    print('\n各参数的名字和形状：')
    for name, parameter in model.named_parameters():
        print(f'{name}: {tuple(parameter.shape)}')

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n总参数量：{total:,}（{total / 1e6:.2f}M）')
    print(f'可训练参数量：{trainable:,}')
