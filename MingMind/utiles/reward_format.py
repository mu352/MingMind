"""奖励训练和评分共用的对话校验与分词。"""
from copy import deepcopy

if __package__:
    from .chat_format import render_chat_prompt
else:
    from chat_format import render_chat_prompt


REWARD_FORMAT_VERSION = 1


def validate_reward_lengths(max_length, max_prompt_length):
    if not 1 <= max_prompt_length <= max_length - 2:
        raise ValueError('max-prompt-length 必须在 [1, seq-len-2] 内')


def preference_messages(row):
    """支持完整 chosen/rejected 对话，或 prompt + chosen(accepted)/rejected 文本。"""
    chosen = row.get('chosen')
    if chosen is None:
        chosen = row.get('accepted')
    rejected = row.get('rejected')
    if isinstance(chosen, str) and isinstance(rejected, str):
        prompt = row.get('prompt')
        if isinstance(prompt, str):
            history = [{'role': 'user', 'content': prompt}]
        elif isinstance(prompt, list):
            history = prompt
        else:
            raise ValueError('文本偏好对需要 prompt 字符串或历史消息列表')
        chosen = history + [{'role': 'assistant', 'content': chosen}]
        rejected = history + [{'role': 'assistant', 'content': rejected}]
    if not isinstance(chosen, list) or not isinstance(rejected, list):
        raise ValueError('偏好样本需要 chosen（或 accepted）和 rejected')
    for messages in (chosen, rejected):
        if not messages or any(not isinstance(message, dict) for message in messages):
            raise ValueError('chosen/rejected 必须是非空的消息列表')
        validate_reward_answer(messages[-1])
    if chosen[:-1] != rejected[:-1]:
        raise ValueError('偏好对必须共享完全相同的对话历史')
    return deepcopy(chosen), deepcopy(rejected)


def validate_reward_answer(answer):
    if not isinstance(answer, dict) or answer.get('role') != 'assistant' or not isinstance(answer.get('content'), str):
        raise ValueError('每条候选对话必须以 assistant 文本回答结束')


def encode_reward_prompt(tokenizer, history, max_prompt_length):
    prefix = render_chat_prompt(tokenizer, history, add_generation_prompt=True)
    header_ids = tokenizer.encode(tokenizer.bos_token + 'assistant\n', add_special_tokens=False)
    if max_prompt_length < len(header_ids):
        raise ValueError('max-prompt-length 太短，无法保留 assistant 头部')
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    return prefix, prefix_ids[-max_prompt_length:]


def encode_reward_answer(tokenizer, messages, prefix, budget):
    rendered = render_chat_prompt(tokenizer, messages)
    if not rendered.startswith(prefix):
        raise ValueError('当前对话模板的 assistant 前缀不一致，不能用于奖励评分')
    answer_ids = tokenizer.encode(rendered[len(prefix):], add_special_tokens=False)
    eos = tokenizer.eos_token_id
    # 结束标记后的模板换行不参与评分。
    while answer_ids and answer_ids[-1] != eos:
        answer_ids.pop()
    if not answer_ids:
        raise ValueError('奖励对话模板必须在回答后包含 eos_token')
    if len(answer_ids) > budget:
        return answer_ids[:budget - 1] + [eos]
    return answer_ids


def encode_reward_messages(tokenizer, messages, max_length, max_prompt_length):
    """将单个候选编码到回答 EOS，供奖励模型评分。"""
    validate_reward_lengths(max_length, max_prompt_length)
    if not messages:
        raise ValueError('待评分对话不能为空')
    validate_reward_answer(messages[-1])
    prefix, prompt_ids = encode_reward_prompt(tokenizer, messages[:-1], max_prompt_length)
    answer_ids = encode_reward_answer(tokenizer, messages, prefix, max_length - len(prompt_ids))
    return prompt_ids + answer_ids


def encode_reward_pair(tokenizer, row, max_length, max_prompt_length):
    """共享截断后的历史，为两个候选分配相同的回答预算。"""
    validate_reward_lengths(max_length, max_prompt_length)
    chosen, rejected = preference_messages(row)
    prefix, prompt_ids = encode_reward_prompt(tokenizer, chosen[:-1], max_prompt_length)
    budget = max_length - len(prompt_ids)
    chosen_ids = prompt_ids + encode_reward_answer(tokenizer, chosen, prefix, budget)
    rejected_ids = prompt_ids + encode_reward_answer(tokenizer, rejected, prefix, budget)
    return chosen_ids, rejected_ids
