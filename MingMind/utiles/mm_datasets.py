from pathlib import Path
import os
import hashlib
import random
import json
import re

import torch
from datasets import load_dataset_builder, Features, Sequence, Value
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from utiles.chat_format import render_chat_prompt
from utiles.reward_format import REWARD_FORMAT_VERSION, encode_reward_pair, validate_reward_lengths
from utiles.reward_format import preference_messages, encode_reward_prompt
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_json_dataset(data_path, features=None):
    """Cache local JSONL on the project drive and repair missing Arrow shards once."""
    source = Path(data_path).expanduser().resolve(strict=True)
    cache_dir = Path(os.environ.get('HF_DATASETS_CACHE') or
                     Path(__file__).resolve().parents[1] / '.cache/huggingface/datasets')
    cache_dir = cache_dir.expanduser().resolve()
    builder = load_dataset_builder('json', data_files=str(source),
                                   features=features, cache_dir=str(cache_dir))
    builder.download_and_prepare()
    try:
        return builder.as_dataset(split='train')
    except FileNotFoundError as error:
        # Only repair a missing Arrow shard inside this builder's own cache.
        # Missing input files and unrelated failures must retain their errors.
        filename = getattr(error, 'filename', None)
        if not filename:
            match = re.search(r"['\"]([^'\"]+\.arrow)['\"]", str(error))
            filename = match.group(1) if match else None
        if not filename:
            raise
        missing = Path(filename).resolve()
        try:
            missing.relative_to(Path(builder.cache_dir).resolve())
        except ValueError:
            raise error
        if missing.suffix != '.arrow' or missing.exists() or not source.is_file():
            raise
        print(f'数据集缓存分片缺失，正在从原始 JSONL 重建：{source.name}', flush=True)
        builder.download_and_prepare(download_mode='reuse_cache_if_exists')
        return builder.as_dataset(split='train')


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # datasets 3.x 在 Windows 下要求 data_files 为字符串或字符串列表，
        # 不能直接传 pathlib.WindowsPath。
        self.samples = load_json_dataset(data_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels

def pre_processing_chat(conversations, add_system_ratio=0.2):
    # 如果对话中有某个消息包含非空的 tools 字段，就直接返回，不添加 system 消息。
    # 工具调用格式比较严格，不能随意插入额外的 system 消息，避免破坏工具调用结构。
    # tool use 数据完整保留不做处理
    if any(conv.get('tools') for conv in conversations): return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model."
    ]
    # 概率性添加system
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    # 以80%概率移除空思考标签
    if '<think>\n\n</think>\n\n' in prompt_content and random.random() > empty_think_ratio:
        prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content

class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, add_system_ratio=0.2, empty_think_ratio=0.2):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        if max_length < 2 or not 0 <= add_system_ratio <= 1 or not 0 <= empty_think_ratio <= 1:
            raise ValueError('max_length 至少为 2，增强概率必须在 [0, 1] 内')
        self.add_system_ratio = add_system_ratio
        self.empty_think_ratio = empty_think_ratio
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string'), 'tool_call_id': Value('string')}]})
        self.samples = load_json_dataset(jsonl_path, features=features)
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        return render_chat_prompt(self.tokenizer, conversations)

    # def create_chat_prompt(self, conversations):
    #     messages = []
    #     tools = None
    #     for message in conversations:
    #         message = dict(message)
    #         if message.get("role") == "system" and message.get("tools"):
    #             tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
    #         if message.get("tool_calls") and isinstance(message["tool_calls"], str):
    #             message["tool_calls"] = json.loads(message["tool_calls"])
    #         messages.append(message)
    #     return self.tokenizer.apply_chat_template(
    #         messages,
    #         tokenize=False,
    #         add_generation_prompt=False,
    #         tools=tools
    #     )

    def generate_labels(self, input_ids):
        """仅监督 assistant；真实 EOS 保留，截断处不补 EOS，padding 永远屏蔽。"""
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                i += len(self.bos_id)
                while i < len(input_ids):
                    token = input_ids[i]
                    if token in (self.tokenizer.pad_token_id, self.tokenizer.bos_token_id):
                        break
                    labels[i] = token
                    i += 1
                    if token == self.tokenizer.eos_token_id:
                        # 保留消息结尾的换行，但不越过下一消息或 padding。
                        suffix = self.eos_id[1:]
                        if suffix and input_ids[i:i + len(suffix)] == suffix:
                            for j in range(i, i + len(suffix)):
                                if input_ids[j] != self.tokenizer.pad_token_id:
                                    labels[j] = input_ids[j]
                            i += len(suffix)
                        break
            else:
                i += 1
        return labels

    def inspect_sample(self, index):
        """训练和命令行查看共用渲染逻辑，查看不改变 __getitem__ 的张量接口。"""
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'], self.add_system_ratio)
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt, self.empty_think_ratio)
        input_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        return sample, conversations, prompt, input_ids

    def __getitem__(self, index):
        _, _, _, input_ids = self.inspect_sample(index)
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
        # return sample, conversations, prompt, input_ids


class RewardPairDataset(Dataset):
    """一条样本包含同一段对话的 chosen 和 rejected 两个候选。"""

    def __init__(self, data_path, tokenizer, max_length=1024, max_prompt_length=512, *, pad_to_max_length=True):
        super().__init__()
        validate_reward_lengths(max_length, max_prompt_length)
        self.pad_token_id = tokenizer.pad_token_id
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.pad_to_max_length = pad_to_max_length
        self.samples, self.source_length = load_reward_pairs(data_path, tokenizer, max_length, max_prompt_length)
        self.skipped_pairs = self.source_length - len(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chosen_ids, chosen_mask = self._candidate_tensors(sample['chosen_ids'])
        rejected_ids, rejected_mask = self._candidate_tensors(sample['rejected_ids'])
        return {
            'chosen_input_ids': chosen_ids,
            'chosen_attention_mask': chosen_mask,
            'rejected_input_ids': rejected_ids,
            'rejected_attention_mask': rejected_mask,
        }

    def _candidate_tensors(self, ids):
        padding = self.max_length - len(ids) if self.pad_to_max_length else 0
        input_ids = ids + [self.pad_token_id] * padding
        attention_mask = [1] * len(ids) + [0] * padding
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(attention_mask, dtype=torch.long)

    def collate_pairs(self, samples):
        """将两组候选补到同一长度，供训练拼接后一次前向。"""
        chosen_ids = [sample['chosen_input_ids'] for sample in samples]
        rejected_ids = [sample['rejected_input_ids'] for sample in samples]
        chosen_masks = [sample['chosen_attention_mask'] for sample in samples]
        rejected_masks = [sample['rejected_attention_mask'] for sample in samples]

        input_ids = pad_sequence(chosen_ids + rejected_ids, batch_first=True, padding_value=self.pad_token_id)
        attention_mask = pad_sequence(chosen_masks + rejected_masks, batch_first=True, padding_value=0)
        pair_count = len(samples)
        return {
            'chosen_input_ids': input_ids[:pair_count],
            'chosen_attention_mask': attention_mask[:pair_count],
            'rejected_input_ids': input_ids[pair_count:],
            'rejected_attention_mask': attention_mask[pair_count:],
        }


def load_reward_pairs(data_path, tokenizer, max_length, max_prompt_length):
    """读取 JSONL，缓存分词结果，过滤编码后完全相同的候选对。"""
    source = load_json_dataset(data_path)
    # 数据、模板、分词器或截断长度变化时，重新生成分词缓存。
    identity = {
        'source': source._fingerprint,
        'format_version': REWARD_FORMAT_VERSION,
        'tokenizer': tokenizer.backend_tokenizer.to_str(),
        'template': tokenizer.get_chat_template(),
        'max_length': max_length,
        'max_prompt_length': max_prompt_length,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def encode_sample(sample, index):
        try:
            chosen_ids, rejected_ids = encode_reward_pair(tokenizer, sample, max_length, max_prompt_length)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f'{data_path} 第 {index + 1} 条偏好样本无效：{error}') from error
        return {
            'chosen_ids': chosen_ids,
            'rejected_ids': rejected_ids,
            'valid_pair': chosen_ids != rejected_ids,
        }

    encoded = source.map(encode_sample, with_indices=True, remove_columns=source.column_names,
                         new_fingerprint=fingerprint, desc='编码偏好对')
    kept_fingerprint = hashlib.sha256((fingerprint + ':different').encode()).hexdigest()
    samples = encoded.filter(lambda sample: sample['valid_pair'], new_fingerprint=kept_fingerprint,
                             desc='过滤相同候选')
    if not len(samples):
        raise ValueError('没有有效偏好对；候选相同或截断后完全相同的样本不能用于排序训练')
    return samples, len(source)


class DPODataset(Dataset):
    """完整偏好对，只有最后一个 assistant 回答参与 DPO 序列概率计算。"""

    def __init__(self, data_path, tokenizer, max_length=1024, max_prompt_length=512):
        validate_reward_lengths(max_length, max_prompt_length)
        self.pad_token_id = tokenizer.pad_token_id
        source = load_json_dataset(data_path)
        identity = dict(source=source._fingerprint, version='dpo-v1', max_length=max_length,
                        max_prompt_length=max_prompt_length, tokenizer=tokenizer.backend_tokenizer.to_str(),
                        template=tokenizer.get_chat_template())
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

        def encode(sample, index):
            try:
                chosen, rejected = preference_messages(sample)
                prefix, prompt_ids = encode_reward_prompt(tokenizer, chosen[:-1], max_prompt_length)
                result = {}
                answers = []
                for name, messages in [('chosen', chosen), ('rejected', rejected)]:
                    rendered = render_chat_prompt(tokenizer, messages)
                    if not rendered.startswith(prefix):
                        raise ValueError('完整对话与 assistant 生成前缀不一致')
                    answer = tokenizer.encode(rendered[len(prefix):], add_special_tokens=False)
                    while answer and answer[-1] != tokenizer.eos_token_id:
                        answer.pop()
                    if not answer:
                        raise ValueError('回答缺少 EOS')
                    # 截断直接保留可见 token，避免把未完成的回答训练成主动结束。
                    answer = answer[:max_length - len(prompt_ids)]
                    result[name + '_ids'] = prompt_ids + answer
                    result[name + '_labels'] = [-100] * len(prompt_ids) + answer
                    answers.append(answer)
                result['valid_pair'] = answers[0] != answers[1]
                return result
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f'{data_path} 第 {index + 1} 条 DPO 样本无效：{error}') from error

        encoded = source.map(encode, with_indices=True, remove_columns=source.column_names,
                             new_fingerprint=fingerprint, desc='编码 DPO 偏好对')
        kept = hashlib.sha256((fingerprint + ':different').encode()).hexdigest()
        self.samples = encoded.filter(lambda row: row['valid_pair'], new_fingerprint=kept,
                                      desc='过滤相同 DPO 候选')
        self.source_length = len(source)
        self.skipped_pairs = len(source) - len(self.samples)
        if not len(self.samples):
            raise ValueError('DPO 数据没有有效偏好对')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]

    def collate_pairs(self, samples):
        """chosen 在前，rejected 在后，动态补齐到同一长度。"""
        ids = [torch.tensor(row[name + '_ids']) for name in ('chosen', 'rejected') for row in samples]
        labels = [torch.tensor(row[name + '_labels']) for name in ('chosen', 'rejected') for row in samples]
        mask = [torch.ones_like(row) for row in ids]
        return {'input_ids': pad_sequence(ids, batch_first=True, padding_value=self.pad_token_id),
                'attention_mask': pad_sequence(mask, batch_first=True, padding_value=0),
                'labels': pad_sequence(labels, batch_first=True, padding_value=-100)}


class RLAIFDataset(Dataset):
    """每条样本只提供对话历史，最后的空 assistant 由在线采样填充。"""
    def __init__(self, jsonl_path):
        self.samples = load_json_dataset(jsonl_path)
        if not len(self.samples):
            raise ValueError('RLAIF 数据集为空')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        messages = self.samples[index].get('conversations')
        if (not isinstance(messages, list) or len(messages) < 2
                or any(not isinstance(message, dict) for message in messages)):
            raise ValueError(f'RLAIF 样本 {index} 需要对话历史和 assistant 占位')
        placeholder = messages[-1]
        if placeholder.get('role') != 'assistant' or placeholder.get('content') != '':
            raise ValueError(f'RLAIF 样本 {index} 必须以空 assistant 消息结尾')
        return messages[:-1]

    @staticmethod
    def collate_fn(batch):
        """保留每条样本的消息列表，允许同一批对话的轮数不同。"""
        return batch
