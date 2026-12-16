"""单比特条带式 SAR 序列通用几何参数解析工具。

统一管理不同成像滑窗几何（默认旧协议 9×512×512 / step=128，以及新几何 33×128×128 / step=8 等）
的物理坐标、条带划分与步长比例，确保数据集、损失、模型与网络模块使用完全一致的几何口径。
"""

from __future__ import annotations

from dataclasses import dataclass

LEGACY_NUM_FRAMES = 9
LEGACY_FRAME_HEIGHT = 512
LEGACY_FRAME_WIDTH = 512
LEGACY_FRAME_STEP = 128
LEGACY_GRID_W = 4
LEGACY_LOGIC_LENGTH = 1536.0
LEGACY_VALID_MARGIN = 344.0
LEGACY_APERTURE_LENGTH = 600.0
LEGACY_H_INTERVALS: tuple[tuple[int, int], ...] = ((0, 513), (1025, 1536))


def normalize_h_intervals(
    h_intervals: tuple[tuple[int, int], ...] | list[list[int]] | list[tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...] | None:
    """将 YAML / Python 中的 H 区区间列表规范化为不可变整数二元组元组。"""
    if h_intervals is None:
        return None
    return tuple((int(pair[0]), int(pair[1])) for pair in h_intervals)


@dataclass(frozen=True)
class SARGeometry:
    """条带 SAR 滑窗序列的完整几何规格。"""

    num_frames: int = LEGACY_NUM_FRAMES
    frame_height: int = LEGACY_FRAME_HEIGHT
    frame_width: int = LEGACY_FRAME_WIDTH
    frame_step: int = LEGACY_FRAME_STEP
    grid_w: int = LEGACY_GRID_W
    logic_length: float = LEGACY_LOGIC_LENGTH
    valid_margin: float = LEGACY_VALID_MARGIN
    aperture_length: float = LEGACY_APERTURE_LENGTH
    h_intervals: tuple[tuple[int, int], ...] = LEGACY_H_INTERVALS

    @property
    def center_frame(self) -> int:
        """序列正中帧索引（9 帧为 F4，33 帧为 F16）。"""
        return (self.num_frames - 1) // 2

    @property
    def right_anchor_min_fid(self) -> int:
        """右半侧 H 锚点的最小帧号阈值（9 帧为 5，33 帧为 17）。"""
        return self.num_frames // 2 + 1

    def step_at_width(self, width: int) -> int:
        """按 frame_step / frame_width 比例换算任意特征宽度下的帧间步长（至少为 1）。"""
        return max(1, int(round(float(width) * float(self.frame_step) / float(self.frame_width))))


def resolve_sar_geometry(
    *,
    num_frames: int | None = None,
    frame_height: int | None = None,
    frame_width: int | None = None,
    frame_step: int | None = None,
    grid_w: int | None = None,
    logic_length: float | None = None,
    valid_margin: float | None = None,
    aperture_length: float | None = None,
    h_intervals: tuple[tuple[int, int], ...] | list[list[int]] | None = None,
) -> SARGeometry:
    """按给定参数解析完整 SAR 序列几何；缺省项严格保持旧 9×512×512 协议向后兼容。

    当显式指定非 512 宽度或非 128 步长时，未单独提供的 `logic_length`、`valid_margin`、
    `aperture_length`、`h_intervals` 与 `grid_w` 会按物理缩放比例自动推导，避免局部硬编码错位。
    """
    nf = int(LEGACY_NUM_FRAMES if num_frames is None else num_frames)
    fw = int(LEGACY_FRAME_WIDTH if frame_width is None else frame_width)
    fh = int((fw if frame_width is not None else LEGACY_FRAME_HEIGHT) if frame_height is None else frame_height)
    fs = int(LEGACY_FRAME_STEP if frame_step is None else frame_step)

    if nf < 1 or fw < 1 or fh < 1 or fs < 1:
        raise ValueError(
            f'Invalid SAR geometry: num_frames={nf}, frame_height={fh}, frame_width={fw}, frame_step={fs}.'
        )

    is_legacy = (nf == LEGACY_NUM_FRAMES and fw == LEGACY_FRAME_WIDTH and fs == LEGACY_FRAME_STEP)
    scale = float(fw) / float(LEGACY_FRAME_WIDTH)

    if grid_w is None:
        if is_legacy:
            gw = LEGACY_GRID_W
        elif fw % fs == 0:
            gw = fw // fs
        else:
            gw = LEGACY_GRID_W
    else:
        gw = int(grid_w)

    if logic_length is None:
        ll = LEGACY_LOGIC_LENGTH if is_legacy else float(fw + (nf - 1) * fs)
    else:
        ll = float(logic_length)

    if valid_margin is None:
        vm = LEGACY_VALID_MARGIN if is_legacy else float(LEGACY_VALID_MARGIN * scale)
    else:
        vm = float(valid_margin)

    if aperture_length is None:
        al = LEGACY_APERTURE_LENGTH if is_legacy else float(LEGACY_APERTURE_LENGTH * scale)
    else:
        al = float(aperture_length)

    hi_norm = normalize_h_intervals(h_intervals)
    if hi_norm is None:
        if is_legacy and abs(ll - LEGACY_LOGIC_LENGTH) < 1e-6:
            hi = LEGACY_H_INTERVALS
        else:
            # 标准 H-L-H 三段对称区间：[0, W) 与 [L - W, L)
            ll_int = int(round(ll))
            hi = ((0, fw), (max(fw, ll_int - fw), ll_int))
    else:
        hi = hi_norm

    return SARGeometry(
        num_frames=nf,
        frame_height=fh,
        frame_width=fw,
        frame_step=fs,
        grid_w=gw,
        logic_length=ll,
        valid_margin=vm,
        aperture_length=al,
        h_intervals=hi,
    )


def resolve_geometry_from_opt(opt: dict | None) -> SARGeometry:
    """从 YAML 配置字典（支持顶层/datasets/network_g/train 层级回退）提取统一 SAR 几何。"""
    if not opt:
        return resolve_sar_geometry()

    def _pick(key: str):
        for scope in (
            opt.get('train') or {},
            opt.get('network_g') or {},
            (opt.get('datasets') or {}).get('train') or {},
            (opt.get('datasets') or {}).get('val') or {},
            opt,
        ):
            if isinstance(scope, dict) and key in scope and scope[key] is not None:
                return scope[key]
        return None

    return resolve_sar_geometry(
        num_frames=_pick('num_frames'),
        frame_height=_pick('frame_height'),
        frame_width=_pick('frame_width'),
        frame_step=_pick('frame_step'),
        grid_w=_pick('grid_w'),
        logic_length=_pick('logic_length'),
        valid_margin=_pick('valid_margin'),
        aperture_length=_pick('aperture_length'),
        h_intervals=_pick('h_intervals'),
    )
