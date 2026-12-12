"""Conservative transfer learning for a small real-texture dataset."""

import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from models.custom_modules import (
    collect_custom_branch,
    register_custom_modules,
    verify_frozen_layers_transferred,
)


class TrafficTransferTrainer(DetectionTrainer):
    """冻结主干并为新增分支和预训练层配置不同学习率，减少微调遗忘。

    Freeze prefix layers via args.freeze; protect pretrained neck/head from rapid forgetting.

    New custom branch uses lr0. Existing trainable layers use lr0 * pretrained_lr_scale
    (defaults to 0.01; when model has no custom branch modules, uses lr0 directly).
    Existing BatchNorm running statistics stay fixed when custom branch modules exist.
    Strictly forbids freezing randomly initialized layers without pretrained transfer."""

    pretrained_lr_scale = 0.01

    def __init__(self, *args, **kwargs):
        register_custom_modules()
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        register_custom_modules()
        loaded = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        freeze_n = getattr(self.args, "freeze", 0)
        if isinstance(freeze_n, (list, tuple)):
            freeze_n = len(freeze_n)
        freeze_n = int(freeze_n or 0)

        transferred_keys = set()
        if weights is not None:
            src_module = weights if isinstance(weights, nn.Module) else None
            if src_module is not None:
                prior_keys = getattr(src_module, "_transferred_param_keys", None)
                src_sd = src_module.state_dict()
                dst_sd = loaded.state_dict()
                for name, _ in loaded.named_parameters():
                    if name in src_sd and src_sd[name].shape == dst_sd[name].shape:
                        if prior_keys is None or name in prior_keys:
                            transferred_keys.add(name)
                # Ensure shifted Detect head is also mapped if raw checkpoint was supplied
                if hasattr(src_module, "model") and hasattr(loaded, "model"):
                    sh, dh = src_module.model[-1], loaded.model[-1]
                    sh_sd, dh_sd = sh.state_dict(), dh.state_dict()
                    if set(sh_sd) == set(dh_sd) and all(
                        sh_sd[k].shape == dh_sd[k].shape for k in dh_sd
                    ):
                        dh.load_state_dict(sh_sd, strict=True)
                        last_idx = len(loaded.model) - 1
                        for sub_name, _ in dh.named_parameters():
                            transferred_keys.add(f"model.{last_idx}.{sub_name}")
            loaded._transferred_param_keys = transferred_keys

        if freeze_n > 0:
            verify_frozen_layers_transferred(loaded, transferred_keys, freeze=freeze_n)
        return loaded

    def build_optimizer(
        self,
        model,
        name="SGD",
        lr=0.01,
        momentum=0.937,
        decay=0.0005,
        iterations=100000,
    ):
        """按自定义模块实例类型动态识别新增分支参数，建立无重复的 SGD 参数组。"""
        register_custom_modules()
        _, custom_param_ids = collect_custom_branch(model)
        has_custom = bool(custom_param_ids)
        lr_scale = float(getattr(self, "pretrained_lr_scale", 0.01)) if has_custom else 1.0
        buckets = {
            (new, kind): []
            for new in (True, False)
            for kind in ("bias", "decay", "norm")
        }
        seen_params = set()
        for module in model.modules():
            for parameter_name, parameter in module.named_parameters(recurse=False):
                if not parameter.requires_grad or id(parameter) in seen_params:
                    continue
                seen_params.add(id(parameter))
                is_new = id(parameter) in custom_param_ids
                kind = (
                    "bias"
                    if parameter_name == "bias"
                    else (
                        "norm"
                        if isinstance(module, nn.BatchNorm2d) or parameter.ndim == 1
                        else "decay"
                    )
                )
                buckets[is_new, kind].append(parameter)
        groups = []
        for (is_new, kind), parameters in buckets.items():
            if parameters:
                rate = lr if is_new else lr * lr_scale
                groups.append(
                    {
                        "params": parameters,
                        "lr": rate,
                        "initial_lr": rate,
                        "weight_decay": decay if kind == "decay" else 0.0,
                        "traffic_group": f"{'new_branch' if is_new else 'pretrained'}_{kind}",
                    }
                )
        LOGGER.info(
            f"Traffic transfer SGD: new branch lr={lr}; pretrained lr={lr * lr_scale}; freeze={self.args.freeze}"
        )
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)

    def _model_train(self):
        """恢复训练模式；当存在自定义分支且处于小学习率保护模式时冻结预训练层 BN 统计。"""
        super()._model_train()
        custom_modules, _ = collect_custom_branch(self.model)
        if not custom_modules:
            return
        if not getattr(self, "freeze_pretrained_bn", True):
            return
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d) and module not in custom_modules:
                module.eval()
