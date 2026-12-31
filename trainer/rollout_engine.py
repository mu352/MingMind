"""用 MingMind 策略在线采样，保留更新策略所需的 token、掩码和旧 logprob。"""

from dataclasses import dataclass

import torch
from torch import Tensor

from trainer.trainer_utils import amp_context, unwrap_model
from utiles.reward_format import encode_reward_prompt


def encode_prompts(tokenizer, histories, max_prompt_length, device):
    """使用项目对话模板，左侧补齐，使生成从每条提示的最后一个 token 开始。"""
    ids = [encode_reward_prompt(tokenizer, history, max_prompt_length)[1] for history in histories]
    width = max(map(len, ids))
    padded = [[tokenizer.pad_token_id] * (width - len(row)) + row for row in ids]
    masks = [[0] * (width - len(row)) + [1] * len(row) for row in ids]
    return (torch.tensor(padded, dtype=torch.long, device=device),
            torch.tensor(masks, dtype=torch.bool, device=device))


def completion_logps(logits, completion_ids, temperature):
    """logits 多保留一个位置，因为第一个回答 token 是由提示末位预测的。"""
    logps = (logits[:, :-1].float() / temperature).log_softmax(dim=-1)
    return logps.gather(dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)


@dataclass
class RolloutResult:
    output_ids: Tensor
    attention_mask: Tensor
    completion_ids: Tensor
    completion_mask: Tensor
    per_token_logps: Tensor
    completions: list[str]


class TorchRolloutEngine:
    def __init__(self, policy_model, tokenizer, device, dtype):
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def rollout(self, prompt_ids, attention_mask, num_generations, max_new_tokens, temperature):
        """同一提示的候选相邻排列，组内每条回答独立采样。"""
        policy = unwrap_model(self.policy_model)
        prompt_ids = prompt_ids.repeat_interleave(num_generations, dim=0)
        prompt_mask = attention_mask.repeat_interleave(num_generations, dim=0)
        eos_id = self.tokenizer.eos_token_id
        was_training = policy.training
        policy.eval()
        try:
            with amp_context(self.device, self.dtype):
                # 采样与更新使用同一个温度及完整词表的 softmax。
                output_ids = policy.generate(
                    prompt_ids, attention_mask=prompt_mask, max_new_tokens=max_new_tokens,
                    do_sample=True, temperature=temperature, top_k=0, top_p=1,
                    eos_token_id=eos_id,
                ).clone()
                completion_ids = output_ids[:, prompt_ids.shape[1]:]
                eos = completion_ids.eq(eos_id)
                # 第一枚 EOS 是策略采样出的动作。其后的补齐位置不参与打分或更新。
                completion_mask = (eos.long().cumsum(dim=1) - eos.long()).eq(0)
                full_mask = torch.cat([prompt_mask, completion_mask], dim=1)
                logits = policy(output_ids, attention_mask=full_mask,
                                logits_to_keep=completion_ids.size(1) + 1).logits
                old_logps = completion_logps(logits, completion_ids, temperature)
        finally:
            policy.train(was_training)
        valid_ids = [ids[mask].tolist() for ids, mask in zip(completion_ids, completion_mask)]
        texts = self.tokenizer.batch_decode(valid_ids, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        return RolloutResult(output_ids, full_mask, completion_ids, completion_mask,
                             old_logps, texts)
