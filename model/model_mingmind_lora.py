"""MingMind LoRA：保留原实现的 W(x) + B(A(x))，不额外添加缩放系数。"""

import torch
from torch import nn

from trainer.trainer_utils import atomic_torch_save, unwrap_model


class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank):
        super().__init__()
        if rank <= 0:
            raise ValueError('LoRA rank 必须大于 0')
        self.rank = rank
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        nn.init.normal_(self.A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.B(self.A(x))


def apply_lora(model, rank=16, target_modules=('q_proj', 'v_proj')):
    """按层名挂载 LoRA，兼容 Dense/MoE 和 GQA 的非方阵投影。"""
    targets = set(target_modules)
    layers = [(name, module) for name, module in model.named_modules()
              if isinstance(module, nn.Linear) and name.rsplit('.', 1)[-1] in targets]
    found = {name.rsplit('.', 1)[-1] for name, _ in layers}
    if not targets or targets - found:
        raise ValueError('未找到 LoRA 目标层：' + ', '.join(sorted(targets - found)))
    if any(hasattr(module, 'lora') for _, module in layers):
        raise ValueError('目标层已挂载 LoRA，请勿重复调用 apply_lora')
    for _, module in layers:
        module.lora = LoRA(module.in_features, module.out_features, rank).to(
            device=module.weight.device, dtype=module.weight.dtype)
        original_forward = module.forward

        # 默认参数固定当前层，避免循环中的闭包引用最后一层。
        def forward_with_lora(x, layer=original_forward, lora=module.lora):
            return layer(x) + lora(x)

        module.forward = forward_with_lora
    return model


def load_lora(model, path):
    """先 apply_lora，再加载相同 rank 和目标层的适配器。"""
    raw = unwrap_model(model)
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    expected = {key for key in raw.state_dict() if '.lora.' in key}
    if not expected or set(state) != expected:
        raise ValueError('LoRA 权重与当前挂载层不一致')
    raw.load_state_dict(state, strict=False)


def save_lora(model, path):
    """只保存 A/B 参数；续训所需状态由训练脚本另存 latest.pt。"""
    state = {key: value.detach().cpu() for key, value in unwrap_model(model).state_dict().items()
             if '.lora.' in key}
    if not state:
        raise ValueError('模型尚未挂载 LoRA')
    atomic_torch_save(state, path)


@torch.no_grad()
def merge_lora(model, lora_path, save_path, **metadata):
    """导出 W + B@A，不修改内存中的模型；文件可直接用于 inference.py。"""
    raw = unwrap_model(model)
    if lora_path is not None:
        load_lora(raw, lora_path)
    state = {key: value.detach().cpu().clone() for key, value in raw.state_dict().items()
             if '.lora.' not in key}
    for name, module in raw.named_modules():
        if hasattr(module, 'lora'):
            # FP32 合并后恢复原 dtype，和 forward 使用相同的 B@A 公式。
            delta = module.lora.B.weight.float().cpu() @ module.lora.A.weight.float().cpu()
            weight = state[f'{name}.weight']
            state[f'{name}.weight'] = (weight.float() + delta).to(weight.dtype)
    atomic_torch_save({**metadata, 'stage': 'full_sft',
                       'config': raw.config.to_dict(), 'model': state}, save_path)
