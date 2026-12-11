"""Conservative transfer learning for a small real-texture dataset."""

import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER


class TrafficTransferTrainer(DetectionTrainer):
    """冻结主干并为新增分支和预训练层配置不同学习率，减少小数据微调遗忘。

    Freeze backbone 0..9; protect pretrained neck/head from rapid forgetting.

    New BiFPN/CBAM branch uses lr0. Existing trainable neck/head uses lr0*0.01.
    Existing BatchNorm running statistics stay fixed; affine weights still train.
    This keeps all requested new modules and the detection head trainable."""

    def build_optimizer(
        self,
        model,
        name="SGD",
        lr=0.01,
        momentum=0.937,
        decay=0.0005,
        iterations=100000,
    ):
        """按新增分支、预训练参数及衰减类型建立无重复的 SGD 参数组。"""
        buckets = {
            (new, kind): []
            for new in (True, False)
            for kind in ("bias", "decay", "norm")
        }
        for module_name, module in model.named_modules():
            for parameter_name, parameter in module.named_parameters(recurse=False):
                if not parameter.requires_grad:
                    continue
                is_new = module_name == "model.22" or module_name.startswith(
                    "model.22."
                )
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
                rate = lr if is_new else lr * 0.01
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
            f"Traffic transfer SGD: new branch lr={lr}; pretrained neck/head lr={lr * 0.01}; freeze={self.args.freeze}"
        )
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)

    def _model_train(self):
        """恢复训练模式，同时冻结已有 BatchNorm 的运行统计。"""
        super()._model_train()
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d) and not name.startswith("model.22."):
                module.eval()
