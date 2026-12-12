"""Trainable CBAM, EMA and bidirectional weighted feature fusion.

The parser extension is scoped to YAMLs containing BiFPN. Upstream Ultralytics
files are never edited; register_custom_modules() is idempotent.
"""

from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from configs import MODEL_YAML


class CBAM(nn.Module):
    """串联通道注意力与空间注意力，增强车辆区域响应。"""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        """初始化串联通道注意力与空间注意力所需的参数与状态。"""
        super().__init__()
        hidden = max(1, channels // reduction)
        self.channel = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(
            2, 1, kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x):
        """对输入特征依次施加通道门控和空间门控。"""
        gate = self.channel(F.adaptive_avg_pool2d(x, 1))
        gate = gate + self.channel(F.adaptive_max_pool2d(x, 1))
        x = x * gate.sigmoid()
        return (
            x
            * self.spatial(
                torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
            ).sigmoid()
        )


class EMA(nn.Module):
    """按通道分组进行多尺度空间交互的轻量注意力模块。

    Efficient multi-scale attention with grouped cross-spatial aggregation."""

    def __init__(self, channels: int, groups: int = 8):
        """初始化按通道分组进行多尺度空间交互的轻量注意力模块所需的参数与状态。"""
        super().__init__()
        if channels % groups:
            raise ValueError("channels must be divisible by EMA groups")
        self.groups = groups
        c = channels // groups
        self.conv1 = nn.Conv2d(c, c, 1)
        self.conv3 = nn.Conv2d(c, c, 3, padding=1)
        self.norm = nn.GroupNorm(c, c)

    def forward(self, x):
        """计算分组方向特征与交叉空间权重，恢复原通道布局。"""
        b, c, h, w = x.shape
        grouped = x.reshape(b * self.groups, c // self.groups, h, w)
        height = grouped.mean(3, keepdim=True)
        width = grouped.mean(2, keepdim=True).transpose(2, 3)
        hw = self.conv1(torch.cat([height, width], dim=2))
        gh, gw = torch.split(hw, [h, w], dim=2)
        local = self.norm(grouped * gh.sigmoid() * gw.transpose(2, 3).sigmoid())
        spatial = self.conv3(grouped)
        a = F.adaptive_avg_pool2d(local, 1).flatten(2).transpose(1, 2).softmax(-1)
        b_weights = (
            F.adaptive_avg_pool2d(spatial, 1).flatten(2).transpose(1, 2).softmax(-1)
        )
        weights = (a @ spatial.flatten(2) + b_weights @ local.flatten(2)).reshape(
            -1, 1, h, w
        )
        return (grouped * weights.sigmoid()).reshape(b, c, h, w)


class WeightedFusion(nn.Module):
    """归一化可学习权重融合多尺度特征，并使用深度可分离卷积细化。"""

    def __init__(self, inputs: int, channels: int):
        """初始化归一化可学习权重融合多尺度特征所需的参数与状态。"""
        super().__init__()
        self.weights = nn.Parameter(torch.ones(inputs))
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )

    def forward(self, features):
        """对融合权重归一化后按静态索引累加并细化特征（消除 ONNX TracerWarning）。"""
        weights = F.relu(self.weights)
        weights = weights / (weights.sum() + 1e-4)
        fused = features[0] * weights[0]
        for idx in range(1, len(features)):
            fused = fused + features[idx] * weights[idx]
        return self.refine(fused)


class BiFPN(nn.Module):
    """在 P3/P4/P5 之间执行自顶向下及自底向上的双向特征融合。

    P3/P4/P5 lateral projections, top-down AND bottom-up weighted paths."""

    def __init__(self, in_channels=(64, 128, 256), out_channels=96):
        """初始化在 P3/P4/P5 之间执行自顶向下及自底向上的双向特征融合所需的参数与状态。"""
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)
            )
            for c in in_channels
        )
        self.p4_top = WeightedFusion(2, out_channels)
        self.p3_out = WeightedFusion(2, out_channels)
        self.p4_out = WeightedFusion(3, out_channels)
        self.p5_out = WeightedFusion(2, out_channels)

    @staticmethod
    def resize(x, reference):
        """按参考特征尺寸执行最近邻插值。"""
        return F.interpolate(x, size=reference.shape[-2:], mode="nearest")

    def forward(self, features):
        """通过两个方向的融合路径输出三层特征金字塔。"""
        p3, p4, p5 = [layer(x) for layer, x in zip(self.projections, features)]
        p4_td = self.p4_top([p4, self.resize(p5, p4)])
        p3_out = self.p3_out([p3, self.resize(p4_td, p3)])
        p4_out = self.p4_out([p4, p4_td, self.resize(p3_out, p4)])
        p5_out = self.p5_out([p5, self.resize(p4_out, p5)])
        return [p3_out, p4_out, p5_out]


class FeatureIndex(nn.Module):
    """从多尺度特征列表中选择指定检测尺度。"""

    def __init__(self, index):
        """初始化从多尺度特征列表中选择指定检测尺度所需的参数与状态。"""
        super().__init__()
        self.index = index

    def forward(self, features):
        """返回配置索引对应的特征张量。"""
        return features[self.index]


class ResidualBiFPN(nn.Module):
    """保留预训练颈部特征，通过可学习残差接入 BiFPN 与 CBAM。

    Learn BiFPN+CBAM residuals while retaining the pretrained neck/head.

    Small nonzero gates give every new layer gradients from the first update."""

    def __init__(self, in_channels=(64, 128, 256), fusion_channels=96):
        """初始化保留预训练颈部特征所需的参数与状态。"""
        super().__init__()
        self.fusion = BiFPN(in_channels, fusion_channels)
        self.attention = nn.ModuleList(CBAM(fusion_channels) for _ in in_channels)
        self.output = nn.ModuleList(
            nn.Conv2d(fusion_channels, c, 1) for c in in_channels
        )
        self.gates = nn.Parameter(torch.full((3,), 0.01))

    def forward(self, features):
        """将注意力融合结果投影回原通道数并按残差门控相加。"""
        fused = self.fusion(features)
        return [
            x + self.gates[i].tanh() * project(attention(f))
            for i, (x, f, attention, project) in enumerate(
                zip(features, fused, self.attention, self.output)
            )
        ]


class ChannelGate(nn.Module):
    """极简无 GroupNorm/无大核空间归约的轻量通道注意力，适配 ONNX Runtime / FP16 低延迟推理。"""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class SlimResidualBiFPN(nn.Module):
    """瘦身版残差 BiFPN：剔除高分辨率 P3/P4 重访存 CBAM，仅在低分辨率 P5 挂载轻量注意力。"""

    def __init__(
        self,
        in_channels=(64, 128, 256),
        fusion_channels=48,
        p5_attn="channel_gate",
    ):
        super().__init__()
        self.fusion = BiFPN(in_channels, fusion_channels)
        attn_kind = (p5_attn or "channel_gate").strip().lower()
        if attn_kind == "ema":
            groups = 8 if fusion_channels % 8 == 0 else 4
            self.p5_attention = EMA(fusion_channels, groups=groups)
        elif attn_kind in ("channel_gate", "se", "eca"):
            self.p5_attention = ChannelGate(fusion_channels)
        elif attn_kind in ("none", "identity", ""):
            self.p5_attention = nn.Identity()
        else:
            raise ValueError(f"Unsupported SlimResidualBiFPN p5_attn: {p5_attn!r}")
        self.output = nn.ModuleList(
            nn.Conv2d(fusion_channels, c, 1) for c in in_channels
        )
        self.gates = nn.Parameter(torch.full((len(in_channels),), 0.05))

    def forward(self, features):
        fused = self.fusion(features)
        p3_f, p4_f, p5_f = fused[0], fused[1], self.p5_attention(fused[2])
        refined = (p3_f, p4_f, p5_f)
        return [
            x + self.gates[i].tanh() * self.output[i](refined[i])
            for i, x in enumerate(features)
        ]


CUSTOM_BRANCH_MODULES = (
    CBAM,
    EMA,
    ChannelGate,
    WeightedFusion,
    BiFPN,
    FeatureIndex,
    ResidualBiFPN,
    SlimResidualBiFPN,
)


def collect_custom_branch(model):
    """按模块类型动态收集所有自定义新增分支子树（含内部 BN/Conv）及参数 ID 集合。"""
    custom_modules = set()
    custom_param_ids = set()
    for module in model.modules():
        if isinstance(module, CUSTOM_BRANCH_MODULES):
            custom_modules.update(module.modules())
            custom_param_ids.update(id(param) for param in module.parameters())
    return custom_modules, custom_param_ids


def register_custom_modules():
    """幂等向 Ultralytics 模块空间注册本项目全部自定义层与 YAML 解析钩子。"""
    import ultralytics.nn.modules as ultralytics_modules
    import ultralytics.nn.tasks as tasks
    from ultralytics.nn.modules import Conv, C2f, SPPF, Detect, Concat

    for cls in CUSTOM_BRANCH_MODULES:
        setattr(tasks, cls.__name__, cls)
        setattr(ultralytics_modules, cls.__name__, cls)

    if getattr(tasks.parse_model, "_traffic_custom", False):
        return
    original = tasks.parse_model
    custom_layer_names = {cls.__name__ for cls in CUSTOM_BRANCH_MODULES}

    def parse_model(config, ch, verbose=True):
        """解析包含自定义层的模型结构，其余标准模型委托原始 Ultralytics 解析器。"""
        specs = config["backbone"] + config["head"]
        if not any(spec[2] in custom_layer_names for spec in specs):
            return original(config, ch, verbose)
        channels, layers, save = [], [], []
        for i, (source, repeats, name, raw_args) in enumerate(specs):
            args = deepcopy(raw_args)

            def channel(index):
                """根据层索引解析输入通道数。"""
                return ch if index == -1 and i == 0 else channels[index]

            incoming = (
                [channel(j) for j in source]
                if isinstance(source, list)
                else channel(source)
            )
            if name in ("Conv", "C2f", "SPPF"):
                out = args[0]
                cls = {"Conv": Conv, "C2f": C2f, "SPPF": SPPF}[name]
                arguments = [incoming, out, *args[1:]]
                if name == "C2f":
                    arguments.insert(2, repeats)
                    repeats = 1
                if repeats != 1:
                    raise ValueError("Only C2f may repeat in the traffic YAML")
                module = cls(*arguments)
            elif name == "BiFPN":
                module = BiFPN(incoming, args[0])
                out = [args[0]] * 3
            elif name == "FeatureIndex":
                module, out = FeatureIndex(args[0]), incoming[args[0]]
            elif name == "ResidualBiFPN":
                module, out = ResidualBiFPN(incoming, args[0]), incoming
            elif name == "SlimResidualBiFPN":
                module, out = SlimResidualBiFPN(incoming, *args), incoming
            elif name == "nn.Upsample":
                module, out = nn.Upsample(*args), incoming
            elif name == "Concat":
                module, out = Concat(*args), sum(incoming)
            elif name in ("CBAM", "EMA", "ChannelGate"):
                module = {"CBAM": CBAM, "EMA": EMA, "ChannelGate": ChannelGate}[name](
                    incoming, *args
                )
                out = incoming
            elif name == "Detect":
                # Explicit YOLOv8 legacy classification convolutions. The newer
                # Ultralytics default uses depthwise heads with incompatible keys.
                use_legacy = any(
                    layer[2] in ("ResidualBiFPN", "SlimResidualBiFPN")
                    for layer in specs
                )
                previous_legacy = Detect.legacy
                try:
                    Detect.legacy = use_legacy
                    module = Detect(config["nc"], incoming)
                finally:
                    Detect.legacy = previous_legacy
                module.legacy = use_legacy
                out = sum(incoming)
            else:
                raise ValueError(f"Unsupported custom architecture layer: {name}")
            module.i, module.f, module.type = i, source, name
            module.np = sum(p.numel() for p in module.parameters())
            layers.append(module)
            channels.append(out)
            save.extend(
                j % i
                for j in ([source] if isinstance(source, int) else source)
                if j != -1
            )
        return nn.Sequential(*layers), sorted(set(save))

    parse_model._traffic_custom = True
    tasks.parse_model = parse_model


def verify_frozen_layers_transferred(nn_model, transferred_keys, freeze=0):
    """硬断言被 --freeze 冻结的前缀层参数均成功从预训练权重迁移，严禁冻结随机初始化层。"""
    freeze_n = int(freeze or 0)
    if freeze_n <= 0:
        return
    if not transferred_keys:
        raise RuntimeError(
            f"Refusing to train with freeze={freeze_n} without transferred pretrained weights "
            "(freezing randomly initialized layers is forbidden)."
        )
    seq = getattr(nn_model, "model", None)
    if seq is None:
        return
    unmatched_frozen = []
    for idx in range(min(freeze_n, len(seq))):
        prefix = f"model.{idx}."
        layer_param_keys = [
            f"{prefix}{name}" for name, _ in seq[idx].named_parameters()
        ]
        if not layer_param_keys:
            continue
        missing = [k for k in layer_param_keys if k not in transferred_keys]
        if missing:
            unmatched_frozen.append((idx, seq[idx].__class__.__name__, len(missing)))
    if unmatched_frozen:
        raise RuntimeError(
            f"Refusing to freeze untransferred/randomly-initialized layers (freeze={freeze_n}): "
            f"{unmatched_frozen}"
        )


def transfer_pretrained_weights(model, pretrained, *, freeze=0, verbose=False):
    """显式将预训练权重迁移至目标 YOLO 模型（含移位后的 Detect 检测头），返回并校验迁移比例。"""
    from ultralytics import YOLO

    register_custom_modules()
    model.load(str(pretrained))
    # Prevent Model.train() from re-loading raw path without Detect-index remapping
    model.overrides["pretrained"] = True

    source = YOLO(str(pretrained), task="detect")
    src_sd = source.model.state_dict()
    dst_sd = model.model.state_dict()
    dst_param_keys = {name for name, _ in model.model.named_parameters()}

    transferred_keys = {
        k
        for k in dst_param_keys
        if k in src_sd and src_sd[k].shape == dst_sd[k].shape
    }

    # Map Detect head even when custom neck layers shift Detect from index 22 to last index
    src_head = source.model.model[-1]
    dst_head = model.model.model[-1]
    src_head_sd = src_head.state_dict()
    dst_head_sd = dst_head.state_dict()
    head_compatible = set(src_head_sd) == set(dst_head_sd) and all(
        src_head_sd[k].shape == dst_head_sd[k].shape for k in dst_head_sd
    )
    if head_compatible:
        dst_head.load_state_dict(src_head_sd, strict=True)
        last_idx = len(model.model.model) - 1
        for sub_name, _ in dst_head.named_parameters():
            transferred_keys.add(f"model.{last_idx}.{sub_name}")

    if getattr(source, "names", None):
        model.model.names = source.names

    total_params = sum(p.numel() for p in model.model.parameters())
    matched_params = sum(
        p.numel()
        for name, p in model.model.named_parameters()
        if name in transferred_keys
    )
    param_layers_total = 0
    param_layers_matched = 0
    for idx, layer in enumerate(model.model.model):
        p_keys = [f"model.{idx}.{n}" for n, _ in layer.named_parameters()]
        if not p_keys:
            continue
        param_layers_total += 1
        if all(k in transferred_keys for k in p_keys):
            param_layers_matched += 1

    verify_frozen_layers_transferred(model.model, transferred_keys, freeze=freeze)

    summary = {
        "pretrained": str(pretrained),
        "matched_param_tensors": len(transferred_keys),
        "total_param_tensors": len(dst_param_keys),
        "matched_params": int(matched_params),
        "total_params": int(total_params),
        "param_match_ratio": round(matched_params / max(1, total_params), 4),
        "matched_param_layers": param_layers_matched,
        "total_param_layers": param_layers_total,
        "head_transferred": bool(head_compatible),
        "transferred_keys": sorted(transferred_keys),
    }
    model.transfer_summary = summary
    model.model._transferred_param_keys = set(transferred_keys)
    if verbose:
        print(
            f"[Pretrained Transfer] {pretrained} -> {getattr(model, 'model_name', 'custom YAML')}: "
            f"layers {param_layers_matched}/{param_layers_total}, "
            f"tensors {len(transferred_keys)}/{len(dst_param_keys)}, "
            f"params {matched_params:,}/{total_params:,} ({summary['param_match_ratio'] * 100:.1f}%)",
            flush=True,
        )
    return summary


def build_custom_model(pretrained=None, model_yaml=None, *, freeze=0, verbose=False):
    """按指定或默认集中式 YAML 构建模型，并迁移主干、颈部及原始检测头权重。"""
    from ultralytics import YOLO

    register_custom_modules()
    target_yaml = MODEL_YAML if model_yaml is None else model_yaml
    model = YOLO(str(target_yaml), task="detect")
    model.model_name = str(target_yaml)
    if pretrained:
        transfer_pretrained_weights(
            model, pretrained, freeze=freeze, verbose=verbose
        )
    elif int(freeze or 0) > 0:
        verify_frozen_layers_transferred(model.model, set(), freeze=freeze)
    return model


def model_complexity(model, image_size=640, batch_size=1):
    """复制模型并通过前向钩子统计参数和 Conv/Linear FLOPs，不改变原模型状态。

    Parameters and approximate Conv/Linear FLOPs (multiply+add = 2 FLOPs).

    Hooks count actual feature dimensions. Attention elementwise ops, pooling,
    normalization, interpolation and decoding are excluded and disclosed.
    The supplied model is copied so profiling cannot change its train/eval state."""
    network = deepcopy(model).cpu().eval()
    macs = 0
    hooks = []

    def count(module, inputs, output):
        """使用实际输出张量尺寸累计卷积或全连接乘加次数。"""
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            macs += (
                output.numel()
                * (module.in_channels // module.groups)
                * module.kernel_size[0]
                * module.kernel_size[1]
            )
        elif isinstance(module, nn.Linear):
            macs += output.numel() * module.in_features

    for module in network.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(count))
    try:
        with torch.inference_mode():
            height, width = (
                (image_size, image_size) if isinstance(image_size, int) else image_size
            )
            network(torch.zeros(batch_size, 3, height, width))
    finally:
        for hook in hooks:
            hook.remove()
    return {
        "parameters": sum(p.numel() for p in network.parameters()),
        "gflops_conv_linear": 2 * macs / 1e9,
        "image_size": image_size,
        "profile_batch": batch_size,
        "flops_scope": "Conv/Linear only; multiply+add=2; excludes elementwise/pool/decode",
    }
