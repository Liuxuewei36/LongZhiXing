"""跨平台中文字体匹配；缺字时使用调用方提供的英文标签。"""

from functools import lru_cache
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np

FONT_FAMILIES = (
    "PingFang SC",
    "Heiti TC",
    "SimHei",
    "Microsoft YaHei",
    "WenQuanYi Zen Hei",
    "Noto Sans CJK SC",
)


@lru_cache(maxsize=1)
def chinese_font_path():
    """按 macOS、Windows、Linux 常用中文字体顺序寻找真实安装的字体。"""
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font

    for family in FONT_FAMILIES:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=[family]), fallback_to_default=False
            )
            if all(
                ord(char) in FT2Font(path).get_charmap() for char in "上下行轿车公交货"
            ):
                ImageFont.truetype(path, 20)
                return path
        except (ValueError, OSError, RuntimeError):
            continue
    return None


@lru_cache(maxsize=32)
def font_resources(path, size):
    """缓存字体对象与字形表，避免车辆计数变化时重复读取系统字体。"""
    from matplotlib.ft2font import FT2Font

    return FT2Font(path).get_charmap(), ImageFont.truetype(path, size)


@lru_cache(maxsize=128)
def font_for_text(text, size):
    """检查实际标签的每个字形；字体不包含所需文字时返回空值。"""
    path = chinese_font_path()
    if path is None:
        return None
    try:
        glyphs, font = font_resources(path, size)
        if all(char.isspace() or ord(char) in glyphs for char in text):
            return font
    except (OSError, RuntimeError):
        pass
    return None


def draw_labels(image, labels, size=20):
    """批量绘制 BGR 图像标签；每项为 (中文, 英文, 坐标, BGR颜色)。"""
    chinese = []
    for text, fallback, position, color in labels:
        font = font_for_text(text, size)
        if font is None:
            cv2.putText(
                image,
                fallback,
                tuple(map(int, position)),
                cv2.FONT_HERSHEY_SIMPLEX,
                size / 32,
                color,
                1,
                cv2.LINE_AA,
            )
        else:
            chinese.append((text, font, position, color))
    if chinese:
        canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas)
        for text, font, (x, y), color in chinese:
            draw.text(
                (int(x), max(0, int(y) - size)),
                text,
                font=font,
                fill=tuple(reversed(color)),
            )
        image = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return image


def configure_matplotlib():
    """配置 Matplotlib 字体并返回是否支持中文，调用方据此选择英文标题。"""
    import matplotlib
    from matplotlib import font_manager

    path = chinese_font_path()
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["font.family"] = (
        font_manager.FontProperties(fname=path).get_name() if path else "DejaVu Sans"
    )
    return path is not None
