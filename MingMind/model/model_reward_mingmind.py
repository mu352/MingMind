"""MingMind 奖励模型，在候选回答的最后一个有效 token 上预测标量分数。"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .configuration_mingmind import MingMindConfig
from .model_mingmind import MingMindModel


@dataclass
class MingMindRewardOutput:
    scores: torch.Tensor
    aux_loss: torch.Tensor


class MingMindForRewardModel(nn.Module):
    def __init__(self, config: Optional[MingMindConfig] = None):
        super().__init__()
        self.config = config or MingMindConfig()
        self.model = MingMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, 1)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def load_backbone(self, state_dict):
        """严格恢复全部 model.* 参数，只舍弃原语言模型的 lm_head.weight。"""
        unexpected = [key for key in state_dict if not key.startswith('model.') and key != 'lm_head.weight']
        if unexpected:
            raise ValueError('来源不是本项目的语言模型主干：' + ', '.join(unexpected[:5]))
        backbone = {key[len('model.'):]: value for key, value in state_dict.items() if key.startswith('model.')}
        self.model.load_state_dict(backbone, strict=True)

    def forward(self, input_ids, attention_mask=None):
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError('input_ids 必须是非空的 [batch, sequence]')
        mask = input_ids.ne(self.config.pad_token_id) if attention_mask is None else attention_mask
        if mask.shape != input_ids.shape or not ((mask == 0) | (mask == 1)).all():
            raise ValueError('attention_mask 必须与输入同形状，且只包含 0/1')
        valid_tokens = mask.bool()
        if not valid_tokens.any(dim=1).all():
            raise ValueError('每条待评分序列至少需要一个有效 token')
        hidden, _, aux_loss = self.model(input_ids, attention_mask=mask, use_cache=False)
        # 奖励数据以回答 EOS 结束，mask 也支持调用方使用左侧 padding。
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        last_token = positions.masked_fill(~valid_tokens, -1).amax(dim=1)
        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        scores = self.lm_head(hidden[batch_indices, last_token]).squeeze(-1)
        return MingMindRewardOutput(scores, aux_loss)

    @torch.no_grad()
    def get_score(self, tokenizer, messages, max_length=None, max_prompt_length=None):
        """使用训练时的对话编码方式，返回裁剪前的原始奖励分数。"""
        from utiles.reward_format import encode_reward_messages
        max_length = min(1024, self.config.max_position_embeddings) if max_length is None else max_length
        if max_length > self.config.max_position_embeddings:
            raise ValueError('评分长度超出模型上下文上限')
        max_prompt_length = max_length // 2 if max_prompt_length is None else max_prompt_length
        ids = encode_reward_messages(tokenizer, messages, max_length, max_prompt_length)
        input_ids = torch.tensor([ids], dtype=torch.long, device=next(self.parameters()).device)
        was_training = self.training
        self.eval()
        try:
            return float(self(input_ids, attention_mask=torch.ones_like(input_ids)).scores.float().item())
        finally:
            self.train(was_training)
