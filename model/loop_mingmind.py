"""推理时逐层循环。层号从 1 开始，steps 包括第一次执行。"""

from dataclasses import dataclass
from typing import Optional

import torch

from .mingmind_modules import MOEFeedForward


class LoopCache(list):
    """按实际执行顺序保存每一步的 KV，防止相同深度的不同循环方案混用。"""

    def __init__(self, loop):
        super().__init__()
        self.loop = loop


@dataclass(frozen=True)
class LoopConfig:
    layers: tuple = (6, 7)
    steps: int = 2
    alpha: Optional[float] = None
    fixed_routing: bool = True

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError('循环次数必须是正整数，1 表示原模型')
        if not self.layers or any(type(i) is not int or i < 1 for i in self.layers):
            raise ValueError('循环层号从 1 开始，至少指定一层')
        if len(set(self.layers)) != len(self.layers):
            raise ValueError('循环层号不能重复')
        if self.alpha is not None and not 0 < self.alpha <= 1:
            raise ValueError('循环步长 alpha 必须在 (0, 1] 内')
        object.__setattr__(self, 'layers', tuple(sorted(self.layers)))
        if self.alpha is None:
            object.__setattr__(self, 'alpha', 1.0 / self.steps)

    def depth(self, num_layers):
        if self.steps > 1 and self.layers[-1] > num_layers:
            raise ValueError(f'模型只有 {num_layers} 层，无法循环第 {self.layers[-1]} 层')
        return num_layers + len(self.layers) * (self.steps - 1)

    def run(self, layers, hidden_states, positions, caches, use_cache, attention_mask):
        """对每个选中层连续做 K 次残差更新，再进入下一层。"""
        presents = LoopCache(self) if use_cache else None
        cache_iter = iter(caches)
        for index, layer in enumerate(layers, start=1):
            if index not in self.layers:
                hidden_states, present = layer(hidden_states, positions, next(cache_iter), use_cache, attention_mask)
                if use_cache:
                    presents.append(present)
                continue

            # 路由仅在当前层的 K 次迭代间共享，每个新 token 都会重新选择专家。
            fixed = self.fixed_routing and isinstance(layer.mlp, MOEFeedForward)
            route = {} if fixed else None
            for _ in range(self.steps):
                # 同一个位置，不推进 RoPE。各次迭代只读取自己在历史位置的 KV。
                updated, present = layer(hidden_states, positions, next(cache_iter), use_cache,
                                         attention_mask, route_cache=route)
                hidden_states = torch.lerp(hidden_states, updated, self.alpha)
                if use_cache:
                    presents.append(present)
        return hidden_states, presents
