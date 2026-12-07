"""Pygame UI, 2D/3D warehouse renderer, and live parallel benchmark bar.

Implements Member 4's deliverables for the Parallel Warehouse Simulation:
- Cross-platform Windows & Linux entry point (supports ``python -m app.main``,
  ``python app/main.py``, and PyInstaller bundles).
- Setup screen for warehouse size (12 / 24 / 48 shelves), robot count,
  Single PC vs Cluster LAN worker discovery, and Advanced MPI ranks x OpenMP
  threads controls.
- Main simulation view with toggleable 2D top-down and 3D isometric rendering,
  smooth sub-tick robot interpolation, shelf stock bars, drop-zone flash
  effects, interactive SKU order submission, and SQLite run logging via
  ``app.db.RunLogger``.
- Bottom benchmark UI showing each computer / MPI rank, its CPU threads
  (``C0``, ``C1``, ...), live utilization %, kernel timings (K1/K3/K4/total),
  and which robots (``R0``, ``R1``, ...) are assigned to each CPU thread.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import random
import socket
import sys
import threading
import time
from typing import Any, Callable

# Ensure repository root is importable when launched as ``python app/main.py``
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows high-DPI crisp rendering (wrapped in sys.platform check per TEAM_PLAN.md)
if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import pygame

try:
    import psutil
except ImportError:  # pragma: no cover - optional runtime fallback
    psutil = None  # type: ignore[assignment]

from app import cluster, db
from app.engine_client import EngineClient, PyEngine
from app.warehouse import Warehouse


# ---------------------------------------------------------------------------
# Color Palette & Theme Constants
# ---------------------------------------------------------------------------

BG_APP = (15, 20, 30)
BG_PANEL = (24, 31, 46)
BG_CARD = (30, 39, 58)
BG_CARD_ALT = (24, 31, 46)
BG_INPUT = (15, 20, 30)
BORDER_SUBTLE = (52, 65, 92)
BORDER_FOCUS = (56, 168, 255)

TEXT_PRIMARY = (236, 241, 250)
TEXT_MUTED = (144, 158, 184)
TEXT_DIM = (110, 125, 150)

ACCENT_CYAN = (56, 168, 255)
ACCENT_INDIGO = (129, 140, 248)
ACCENT_GREEN = (52, 211, 153)
ACCENT_AMBER = (251, 191, 36)
ACCENT_RED = (248, 113, 113)
ACCENT_VIOLET = (167, 139, 250)

FLOOR_EVEN = (33, 42, 61)
FLOOR_ODD = (29, 37, 54)
GRID_LINE = (22, 28, 42)
HOME_PAD = (42, 54, 82)
DOCK_BASE = (16, 78, 60)
DOCK_BORDER = (52, 211, 153)
SHELF_BODY = (51, 65, 85)
SHELF_TOP = (71, 85, 105)
SHELF_LEFT = (45, 57, 75)
SHELF_RIGHT = (34, 44, 58)

SKU_PALETTE: tuple[tuple[int, int, int], ...] = (
    (231, 111, 81),   # Coral
    (244, 162, 97),   # Peach
    (233, 196, 106),  # Sand
    (42, 157, 143),   # Teal
    (56, 168, 255),   # Sky
    (167, 139, 250),  # Violet
    (244, 114, 182),  # Pink
    (52, 211, 153),   # Mint
    (251, 191, 36),   # Gold
    (96, 165, 250),   # Blue
    (163, 230, 53),   # Lime
    (251, 146, 60),   # Orange
)


def sku_color(pid: int) -> tuple[int, int, int]:
    """Return a distinct, vibrant product/shelf color for ``pid``."""
    return SKU_PALETTE[pid % len(SKU_PALETTE)]


def shade_color(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Scale an RGB color by ``factor`` and clamp to [0, 255]."""
    return tuple(max(0, min(255, int(v * factor))) for v in rgb)


def draw_robot_sprite(
    surface: pygame.Surface,
    fonts: "FontCache",
    x: float,
    y: float,
    sz: float,
    idle: bool,
    fdx: float,
    fdy: float,
    carry_col: tuple[int, int, int] | None,
    label: str,
    moving: bool = False,
    phase: float = 0.0,
) -> None:
    """Draw an unmistakable robot silhouette (antenna, visor head with ear-bolts, neck, arms+claws, torso, 2 wheels)."""
    ix = int(x)
    bob = int(round(math.sin(phase) * 1.5)) if moving else 0
    iy = int(y) + bob

    # Overall scale (clamped so it stays crisp even on dense grids)
    s = max(28.0, float(sz))
    torso_w = max(16, int(s * 0.44))
    torso_h = max(13, int(s * 0.34))
    head_w = max(15, int(s * 0.42))
    head_h = max(11, int(s * 0.28))
    trim = (56, 189, 248) if idle else (251, 146, 60)
    metal_hi = (190, 206, 230)
    metal_mid = (118, 134, 162)
    metal_dark = (30, 38, 54)

    # Ground shadow
    pygame.draw.ellipse(surface, (8, 10, 16), (ix - torso_w // 2 - 7, int(y) + torso_h // 2 + 2, torso_w + 14, max(6, torso_h // 2)))

    # Motion trail when moving
    if moving and (fdx != 0 or fdy != 0):
        nlen = math.hypot(fdx, fdy) or 1.0
        bx, by = -fdx / nlen, -fdy / nlen
        px_n, py_n = -by, bx
        trail_col = (56, 189, 248) if carry_col is None else carry_col
        for off in (-torso_w * 0.28, 0.0, torso_w * 0.28):
            sx = ix + int(bx * (torso_w * 0.5) + px_n * off)
            sy = iy + int(by * (torso_h * 0.5) + py_n * off)
            ex = sx + int(bx * max(6, s * 0.22))
            ey = sy + int(by * max(6, s * 0.22))
            pygame.draw.line(surface, shade_color(trail_col, 0.75), (sx, sy), (ex, ey), 2)

    # Torso rectangle
    torso = pygame.Rect(ix - torso_w // 2, iy - torso_h // 3, torso_w, torso_h)

    # Two distinct bottom wheels / treads with axle & metallic hubcaps
    wheel_w = max(6, int(torso_w * 0.34))
    wheel_h = max(6, int(s * 0.16))
    wheel_y = torso.bottom - 1
    pygame.draw.line(surface, metal_dark, (ix - torso_w // 3, wheel_y + wheel_h // 2), (ix + torso_w // 3, wheel_y + wheel_h // 2), 2)
    for side in (-1, 1):
        wx = ix + side * max(3, torso_w // 4 + 1) - wheel_w // 2
        pygame.draw.rect(surface, (18, 22, 32), (wx, wheel_y, wheel_w, wheel_h), border_radius=3)
        pygame.draw.rect(surface, (130, 148, 175), (wx, wheel_y, wheel_w, wheel_h), 1, border_radius=3)
        pygame.draw.circle(surface, trim, (wx + wheel_w // 2, wheel_y + wheel_h // 2), max(1, wheel_h // 5))

    # Articulated arms + shoulder joints + C-claw grippers
    arm_len = max(5, int(s * 0.15))
    swing = int(math.sin(phase) * 2) if moving and carry_col is None else 0
    shoulder_y = torso.top + 4
    for side in (-1, 1):
        sx_s = torso.left if side == -1 else torso.right
        ex_e = sx_s + side * arm_len
        ey_e = shoulder_y + (2 if carry_col is not None else side * swing)
        # Shoulder joint
        pygame.draw.circle(surface, trim, (sx_s, shoulder_y), max(2, int(s * 0.05)))
        # Upper arm + forearm
        pygame.draw.line(surface, metal_hi, (sx_s, shoulder_y), (ex_e, ey_e), max(2, int(s * 0.08)))
        # Claw pincer (C-shaped gripper)
        cx_c = ex_e + side * 2
        pygame.draw.line(surface, trim, (ex_e, ey_e - 3), (cx_c, ey_e - 3), 2)
        pygame.draw.line(surface, trim, (ex_e, ey_e + 3), (cx_c, ey_e + 3), 2)
        pygame.draw.line(surface, trim, (ex_e, ey_e - 3), (ex_e, ey_e + 3), 2)

    # Metallic 3D-beveled torso + chest screen
    pygame.draw.rect(surface, metal_mid, torso, border_radius=4)
    pygame.draw.line(surface, metal_hi, (torso.left + 3, torso.top + 1), (torso.right - 3, torso.top + 1), 1)
    pygame.draw.rect(surface, trim, torso, 2, border_radius=4)
    panel = pygame.Rect(torso.x + 3, torso.y + 3, max(4, torso.w - 6), max(4, torso.h - 6))
    pygame.draw.rect(surface, metal_dark, panel, border_radius=2)

    # Neck joint (visible metallic neck between head and torso)
    neck_w = max(5, int(torso_w * 0.30))
    neck_h = max(3, int(s * 0.08))
    pygame.draw.rect(surface, (76, 90, 114), (ix - neck_w // 2, torso.top - neck_h, neck_w, neck_h + 1))

    # Head with side ear-bolts & metallic highlight
    head = pygame.Rect(ix - head_w // 2, torso.top - neck_h - head_h + 1, head_w, head_h)
    ear_r = max(2, int(head_h * 0.24))
    for side in (-1, 1):
        ex_e = head.left - 1 if side == -1 else head.right
        pygame.draw.circle(surface, trim, (ex_e, head.centery), ear_r)
    pygame.draw.rect(surface, metal_hi, head, border_radius=5)
    pygame.draw.rect(surface, trim, head, 1, border_radius=5)

    # Dark visor + two bright glowing LED eyes
    visor = pygame.Rect(head.x + 2, head.y + 2, max(6, head.w - 4), max(4, head.h - 4))
    pygame.draw.rect(surface, (10, 16, 28), visor, border_radius=3)
    ex_off = int(max(-1.0, min(1.0, fdx)) * max(1, head_w * 0.08))
    ey_off = int(max(-1.0, min(1.0, fdy)) * max(1, head_h * 0.08))
    eye_col = (110, 231, 255) if idle else (253, 224, 71)
    eye_r = max(2, head_w // 7)
    for es in (-1, 1):
        ex_c = visor.centerx + es * max(3, visor.w // 4) + ex_off
        ey_c = visor.centery + ey_off
        pygame.draw.circle(surface, eye_col, (ex_c, ey_c), eye_r)
        if eye_r >= 3:
            pygame.draw.circle(surface, (255, 255, 255), (ex_c, ey_c), 1)

    # Tall antenna with glowing beacon on top of head
    ant_h = max(6, int(s * 0.16))
    pygame.draw.line(surface, (220, 232, 248), (ix, head.top), (ix, head.top - ant_h), 2)
    pulse = moving and int(phase) % 2 == 0
    led_col = (110, 255, 200) if pulse else ((56, 189, 248) if idle else (253, 224, 71))
    pygame.draw.circle(surface, led_col, (ix, head.top - ant_h), max(2, int(s * 0.06)))

    # Chest label / carried crate (drawn on chest so head & eyes stay 100% visible!)
    f10 = fonts.get(10, bold=True)
    if carry_col is not None:
        cw = max(10, int(torso_w * 0.86))
        ch = max(9, int(torso_h * 0.82))
        cr = pygame.Rect(ix - cw // 2, torso.centery - ch // 2 + 1, cw, ch)
        pygame.draw.rect(surface, shade_color(carry_col, 0.7), (cr.x, cr.y + 2, cr.w, cr.h), border_radius=2)
        pygame.draw.rect(surface, carry_col, cr, border_radius=2)
        pygame.draw.rect(surface, (255, 255, 255), cr, 1, border_radius=2)
        draw_text(surface, f10, label, cr.center, (15, 20, 30) if sum(carry_col) > 380 else (255, 255, 255), anchor="center")
    else:
        core_col = (56, 189, 248) if idle else ((52, 211, 153) if moving else (250, 204, 21))
        draw_text(surface, f10, label, panel.center, core_col, anchor="center")

ROBOT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 189, 248),   # Cyan
    (52, 211, 153),   # Emerald
    (251, 191, 36),   # Amber
    (244, 114, 182),  # Pink
    (167, 139, 250),  # Violet
    (251, 146, 60),   # Orange
    (45, 212, 191),   # Teal
    (96, 165, 250),   # Blue
    (163, 230, 53),   # Lime
    (248, 113, 113),  # Coral
    (232, 121, 249),  # Fuchsia
    (250, 204, 21),   # Yellow
)

MIN_WINDOW_W = 960
MIN_WINDOW_H = 640
DEFAULT_WINDOW_W = 1380
DEFAULT_WINDOW_H = 840


def robot_color(robot_id: int) -> tuple[int, int, int]:
    """Return a consistent accent color for ``robot_id``."""
    return ROBOT_PALETTE[robot_id % len(ROBOT_PALETTE)]


def clamp_color(rgb: tuple[int, int, int], delta: int) -> tuple[int, int, int]:
    """Shift an RGB color by ``delta``, clamping each channel to [0, 255]."""
    return (
        max(0, min(255, rgb[0] + delta)),
        max(0, min(255, rgb[1] + delta)),
        max(0, min(255, rgb[2] + delta)),
    )


def lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between ``a`` and ``b`` at factor ``t``."""
    return a + (b - a) * t


def lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    """Linearly interpolate two RGB colors."""
    t = max(0.0, min(1.0, t))
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


# ---------------------------------------------------------------------------
# Cross-Platform Font Cache & CPU Monitor
# ---------------------------------------------------------------------------


class FontCache:
    """Cross-platform system font loader with ``SysFont(None, size)`` fallback."""

    _SANS_CANDIDATES = (
        "segoeui",
        "inter",
        "dejavusans",
        "liberationsans",
        "ubuntu",
        "arial",
        "helvetica",
    )
    _MONO_CANDIDATES = (
        "consolas",
        "dejavusansmono",
        "liberationmono",
        "ubuntumono",
        "couriernew",
    )

    def __init__(self) -> None:
        self._cache: dict[tuple[int, bool, bool], pygame.font.Font] = {}
        self._resolved_sans: str | None = None
        self._resolved_mono: str | None = None
        self._scanned = False

    def _resolve_family(self, candidates: tuple[str, ...]) -> str | None:
        for name in candidates:
            try:
                matched = pygame.font.match_font(name)
                if matched:
                    return name
            except Exception:
                continue
        return None

    def get(self, size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
        """Return a cached font matching size, weight, and monospace preference."""
        eff_size = max(10, int(round(size * 1.22)))
        key = (eff_size, bold, mono)
        if key in self._cache:
            return self._cache[key]

        if not self._scanned:
            self._resolved_sans = self._resolve_family(self._SANS_CANDIDATES)
            self._resolved_mono = self._resolve_family(self._MONO_CANDIDATES)
            self._scanned = True

        family = self._resolved_mono if mono else self._resolved_sans
        font: pygame.font.Font | None = None
        if family is not None:
            try:
                font = pygame.font.SysFont(family, eff_size, bold=bold)
            except Exception:
                font = None
        if font is None:
            font = pygame.font.SysFont(None, eff_size, bold=bold)

        self._cache[key] = font
        return font


class CpuMonitor:
    """Non-blocking per-core CPU utilization sampler backed by ``psutil``."""

    def __init__(self, sample_interval: float = 0.45) -> None:
        self.sample_interval = sample_interval
        self.logical_cores = os.cpu_count() or 1
        self._per_core: list[float] = [0.0] * self.logical_cores
        self._last_sample = 0.0
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None, percpu=True)
            except Exception:
                pass

    def poll(self, now: float) -> list[float]:
        """Return latest cached per-core utilization percentages in [0, 100]."""
        if psutil is not None and (now - self._last_sample) >= self.sample_interval:
            self._last_sample = now
            try:
                vals = psutil.cpu_percent(interval=None, percpu=True)
                if vals:
                    self._per_core = [float(v) for v in vals]
                    self.logical_cores = len(self._per_core)
            except Exception:
                pass
        return self._per_core


# ---------------------------------------------------------------------------
# Lightweight Immediate-Mode UI Helpers
# ---------------------------------------------------------------------------


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    bg: tuple[int, int, int] = BG_PANEL,
    border: tuple[int, int, int] = BORDER_SUBTLE,
    radius: int = 10,
    border_width: int = 1,
) -> None:
    """Draw a rounded card/panel with subtle 1px border."""
    pygame.draw.rect(surface, bg, rect, border_radius=radius)
    if border_width > 0:
        pygame.draw.rect(surface, border, rect, width=border_width, border_radius=radius)


def draw_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    pos: tuple[int, int],
    color: tuple[int, int, int] = TEXT_PRIMARY,
    anchor: str = "topleft",
) -> pygame.Rect:
    """Render anti-aliased text anchored at ``pos`` and return its rect."""
    surf = font.render(text, True, color)
    rect = surf.get_rect(**{anchor: pos})
    surface.blit(surf, rect)
    return rect


def draw_text_clipped(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    rect: pygame.Rect,
    color: tuple[int, int, int] = TEXT_PRIMARY,
    align: str = "left",
) -> None:
    """Render text truncated with '...' if wider than ``rect.width``."""
    rendered = text
    if font.size(rendered)[0] > rect.width and rect.width > 12:
        while len(rendered) > 1 and font.size(rendered + "...")[0] > rect.width:
            rendered = rendered[:-1]
        rendered += "..."
    if align == "center":
        draw_text(surface, font, rendered, rect.center, color, anchor="center")
    elif align == "right":
        draw_text(surface, font, rendered, (rect.right, rect.centery), color, anchor="midright")
    else:
        draw_text(surface, font, rendered, (rect.left, rect.centery), color, anchor="midleft")


class HitRegistry:
    """Per-frame clickable UI hitbox registry for buttons and interactive regions."""

    def __init__(self) -> None:
        self._items: list[tuple[pygame.Rect, Callable[[], None]]] = []

    def clear(self) -> None:
        self._items.clear()

    def register(self, rect: pygame.Rect, callback: Callable[[], None]) -> None:
        self._items.append((rect.copy(), callback))

    def handle_click(self, pos: tuple[int, int]) -> bool:
        for rect, cb in reversed(self._items):
            if rect.collidepoint(pos):
                cb()
                return True
        return False


def ui_button(
    surface: pygame.Surface,
    hits: HitRegistry,
    fonts: FontCache,
    rect: pygame.Rect,
    label: str,
    on_click: Callable[[], None],
    mouse_pos: tuple[int, int],
    *,
    active: bool = False,
    accent: bool = False,
    disabled: bool = False,
    font_size: int = 14,
    mono: bool = False,
    radius: int = 7,
) -> None:
    """Draw a clickable button and register its hitbox."""
    hovered = (not disabled) and rect.collidepoint(mouse_pos)
    if disabled:
        bg = BG_INPUT
        border = BORDER_SUBTLE
        fg = TEXT_DIM
    elif accent:
        bg = (34, 150, 212) if hovered else (24, 128, 186)
        border = ACCENT_CYAN
        fg = TEXT_PRIMARY
    elif active:
        bg = (31, 58, 86) if not hovered else (40, 74, 108)
        border = ACCENT_CYAN
        fg = ACCENT_CYAN
    else:
        bg = (42, 51, 64) if hovered else BG_CARD
        border = (78, 92, 112) if hovered else BORDER_SUBTLE
        fg = TEXT_PRIMARY

    draw_panel(surface, rect, bg=bg, border=border, radius=radius)
    f = fonts.get(font_size, bold=(accent or active), mono=mono)
    draw_text_clipped(surface, f, label, rect.inflate(-10, 0), fg, align="center")
    if not disabled:
        hits.register(rect, on_click)


def ui_stepper(
    surface: pygame.Surface,
    hits: HitRegistry,
    fonts: FontCache,
    rect: pygame.Rect,
    label: str,
    value_text: str,
    on_dec: Callable[[], None],
    on_inc: Callable[[], None],
    mouse_pos: tuple[int, int],
    *,
    can_dec: bool = True,
    can_inc: bool = True,
    label_width: int | None = None,
) -> None:
    """Draw a labeled ``[-] value [+]`` stepper control."""
    lw = label_width if label_width is not None else max(90, int(rect.width * 0.48))
    label_rect = pygame.Rect(rect.x, rect.y, lw, rect.height)
    draw_text_clipped(
        surface, fonts.get(14), label, label_rect, TEXT_MUTED, align="left"
    )

    ctrl_x = rect.x + lw + 6
    ctrl_w = max(90, rect.right - ctrl_x)
    btn_w = min(30, max(24, ctrl_w // 4))

    dec_rect = pygame.Rect(ctrl_x, rect.y, btn_w, rect.height)
    inc_rect = pygame.Rect(ctrl_x + ctrl_w - btn_w, rect.y, btn_w, rect.height)
    val_rect = pygame.Rect(
        dec_rect.right + 4,
        rect.y,
        max(30, inc_rect.left - dec_rect.right - 8),
        rect.height,
    )

    ui_button(
        surface, hits, fonts, dec_rect, "-", on_dec, mouse_pos,
        disabled=not can_dec, font_size=16, mono=True, radius=6,
    )
    draw_panel(surface, val_rect, bg=BG_INPUT, border=BORDER_SUBTLE, radius=6)
    draw_text_clipped(
        surface,
        fonts.get(14, bold=True, mono=True),
        value_text,
        val_rect.inflate(-6, 0),
        TEXT_PRIMARY,
        align="center",
    )
    ui_button(
        surface, hits, fonts, inc_rect, "+", on_inc, mouse_pos,
        disabled=not can_inc, font_size=16, mono=True, radius=6,
    )


def ui_segmented(
    surface: pygame.Surface,
    hits: HitRegistry,
    fonts: FontCache,
    rect: pygame.Rect,
    options: list[tuple[str, Any]],
    selected: Any,
    on_select: Callable[[Any], None],
    mouse_pos: tuple[int, int],
    *,
    font_size: int = 13,
    gap: int = 6,
) -> None:
    """Draw a horizontal group of mutually exclusive choice buttons."""
    if not options:
        return
    n = len(options)
    item_w = max(36, (rect.width - gap * (n - 1)) // n)
    x = rect.x
    for idx, (label, val) in enumerate(options):
        w = (rect.right - x) if idx == n - 1 else item_w
        r = pygame.Rect(x, rect.y, w, rect.height)
        ui_button(
            surface,
            hits,
            fonts,
            r,
            label,
            lambda v=val: on_select(v),
            mouse_pos,
            active=(selected == val),
            font_size=font_size,
            radius=6,
        )
        x += w + gap


# ---------------------------------------------------------------------------
# Configuration & Simulation Controller State
# ---------------------------------------------------------------------------


PICK_TICKS = 2
DROP_TICKS = 1


@dataclass
class SimConfig:
    """User-configurable setup parameters for a warehouse simulation run."""

    n_shelves: int = 24
    n_robots: int = 4
    shelf_cap: int = 20
    carry_cap: int = 1
    pick_ticks: int = PICK_TICKS
    drop_ticks: int = DROP_TICKS
    cluster_mode: str = "single"   # "single" | "cluster"
    engine_mode: str = "omp"       # "omp" | "serial" | "auto" | "py"
    mpi_ranks: int = 1
    omp_threads: int = min(4, os.cpu_count() or 1)
    omp_schedule: str = "static"
    auto_seed_burst: bool = False
    seed_orders_count: int = 6
    remote_workers: list[dict[str, Any]] = field(default_factory=list)


def map_execution_mode_name(backend_name: str) -> str:
    """Map an ``EngineClient.backend_name`` to ``app.db`` execution_mode label."""
    mapping = {
        "engine_serial": "Serial",
        "engine_omp": "OpenMP",
        "engine_mpi": "MPI+OpenMP",
        "cluster": "Cluster",
        "py": "PyEngine",
    }
    return mapping.get(backend_name, "PyEngine")


def detect_available_binaries() -> dict[str, Path | None]:
    """Probe local compiled C engine binaries via ``app.cluster``."""
    return {
        "omp": cluster.find_engine_binary("engine_omp"),
        "mpi": cluster.find_engine_binary("engine_mpi"),
        "serial": cluster.find_engine_binary("engine_serial"),
    }


@dataclass
class PulseEffect:
    """Animated floor/cell pulse used for drop-zone flash and pick highlights."""

    gx: int
    gy: int
    color: tuple[int, int, int]
    life: float = 1.0
    duration: float = 0.75
    label: str = ""


class SimSession:
    """Holds live ``Warehouse``, ``EngineClient``, ``RunLogger``, and visual state."""

    def __init__(
        self,
        cfg: SimConfig,
        db_path: Path | str | None = None,
        seed_orders: list[tuple[int, int]] | None = None,
        enable_db: bool = True,
    ) -> None:
        self.cfg = cfg
        self.wh = Warehouse(
            n_shelves=cfg.n_shelves,
            n_robots=cfg.n_robots,
            carry_cap=cfg.carry_cap,
            shelf_cap=cfg.shelf_cap,
        )
        self.hostname = socket.gethostname()
        self.os_label = "win32" if sys.platform == "win32" else "linux"

        client_mode = "cluster" if cfg.cluster_mode == "cluster" else cfg.engine_mode
        self.engine = EngineClient(
            mode=client_mode,
            ranks=cfg.mpi_ranks,
            remote_workers=cfg.remote_workers,
        )
        self.fallback_py = PyEngine()
        self.using_fallback = False

        self.logger: db.RunLogger | None = None
        self.db_error = ""
        if enable_db:
            try:
                self.logger = db.RunLogger(
                    self.wh,
                    execution_mode=map_execution_mode_name(self.engine.backend_name),
                    mpi_ranks=self._effective_ranks(),
                    omp_threads=cfg.omp_threads,
                    omp_schedule=cfg.omp_schedule,
                    db_path=db_path,
                )
            except Exception as exc:
                self.db_error = str(exc)

        self.paused = False
        self.ticks_per_sec = 4.0
        self.tick_progress = 1.0  # [0, 1] interpolation progress between px,py and x,y
        self.view_mode = "3D"
        self.show_paths = True
        self.iso_zoom = 1.0
        self.iso_pan = [0.0, 0.0]

        self.selected_sku = 0
        self.order_qty = 2
        self.pulses: list[PulseEffect] = []
        self.timing_history: deque[dict[str, float]] = deque(maxlen=40)
        self.active_thread_activity: dict[tuple[int, int], float] = {}
        self.last_robot_worker: dict[int, tuple[int, int]] = {}
        self.start_wall = time.monotonic()

        # Cumulative metrics for live telemetry and Serial-vs-Parallel comparison
        self.cum_k1_ms = 0.0
        self.cum_k3_ms = 0.0
        self.cum_k4_ms = 0.0
        self.cum_total_ms = 0.0
        self.peak_total_ms = 0.0
        self.plan_calls = 0
        self.total_robot_steps = 0
        self.finished = False
        self.finish_wall: float | None = None
        self.finish_tick: int | None = None

        self.status_message = f"Backend: {self.engine.backend_name}"
        self.status_color = ACCENT_CYAN
        self.status_until = time.monotonic() + 3.5

        if seed_orders is not None:
            for pid, qty in seed_orders:
                self.wh.submit_request(pid, qty)
        elif cfg.auto_seed_burst:
            self.submit_burst(cfg.seed_orders_count)

    def is_done(self) -> bool:
        """Return True when all submitted requests are finished and robots are idle."""
        if not self.wh.requests:
            return False
        return (
            not self.wh.pending
            and self.wh.busy_count() == 0
            and all(r.is_completed or r.is_rejected for r in self.wh.requests)
        )

    def _effective_ranks(self) -> int:
        if self.engine.backend_name == "cluster":
            return max(1, len(self.cfg.remote_workers))
        if self.engine.backend_name == "engine_mpi":
            return max(1, self.cfg.mpi_ranks)
        return 1

    def set_toast(self, msg: str, color: tuple[int, int, int] = ACCENT_CYAN, sec: float = 3.0) -> None:
        self.status_message = msg
        self.status_color = color
        self.status_until = time.monotonic() + sec

    def submit_order(self, pid: int, qty: int) -> None:
        req = self.wh.submit_request(pid, qty)
        if req.is_rejected:
            self.set_toast(
                f"Order #{req.id} rejected ({req.reason})", ACCENT_RED, 3.0
            )
        else:
            self.set_toast(
                f"Order #{req.id} accepted: SKU-{pid:03d} x{qty}", ACCENT_GREEN, 2.5
            )

    def submit_burst(self, count: int = 5) -> None:
        """Submit ``count`` random valid orders across available SKUs."""
        avail_pids = [
            pid for pid in self.wh.products if self.wh.available_stock(pid) > 0
        ]
        if not avail_pids:
            self.set_toast("No stock remaining for burst orders", ACCENT_AMBER, 2.5)
            return

        placed = 0
        for _ in range(count):
            avail_pids = [
                pid for pid in self.wh.products if self.wh.available_stock(pid) > 0
            ]
            if not avail_pids:
                break
            pid = random.choice(avail_pids)
            max_avail = self.wh.available_stock(pid)
            qty = min(max_avail, random.randint(1, max(1, min(3, max_avail))))
            req = self.wh.submit_request(pid, qty)
            if not req.is_rejected:
                placed += 1
        self.set_toast(f"Submitted {placed} burst orders", ACCENT_CYAN, 2.5)

    def advance_tick(self) -> None:
        """Run planning (if idle robots & pending trips) and advance one simulation tick."""
        plan_cfg = {
            "pick_ticks": PICK_TICKS,
            "drop_ticks": DROP_TICKS,
            "omp_threads": self.cfg.omp_threads,
            "omp_schedule": self.cfg.omp_schedule,
        }

        has_available_robot = any(
            r.trip is None or (r.trip.dropped and r.carrying == 0)
            for r in self.wh.robots
        )
        serial_one_by_one = self.cfg.engine_mode == "serial"
        active_delivery = any(
            r.trip is not None and not r.trip.dropped
            for r in self.wh.robots
        )
        returning_robots = [
            r for r in self.wh.robots
            if r.trip is not None and r.trip.dropped and r.carrying == 0
        ]
        if has_available_robot and self.wh.pending and (not serial_one_by_one or not active_delivery):
            if serial_one_by_one and returning_robots:
                plan_cfg["only_robot_id"] = returning_robots[0].id
            deferred_pending: list[Any] = []
            if serial_one_by_one and len(self.wh.pending) > 1:
                deferred_pending = self.wh.pending[1:]
                self.wh.pending = self.wh.pending[:1]
            try:
                try:
                    res = self.wh.plan(self.engine, plan_cfg)
                except Exception as exc:
                    self.using_fallback = True
                    res = self.wh.plan(self.fallback_py, plan_cfg)
                    self.set_toast(
                        f"Engine fallback to PyEngine ({exc})", ACCENT_AMBER, 4.0
                    )
            finally:
                if deferred_pending:
                    self.wh.pending.extend(deferred_pending)

            timing = res.get("timing", {})
            k1_v = float(timing.get("k1", 0.0))
            k3_v = float(timing.get("k3", 0.0))
            k4_v = float(timing.get("k4", 0.0))
            tot_v = float(timing.get("total", 0.0))
            self.cum_k1_ms += k1_v
            self.cum_k3_ms += k3_v
            self.cum_k4_ms += k4_v
            self.cum_total_ms += tot_v
            self.peak_total_ms = max(self.peak_total_ms, tot_v)
            self.plan_calls += 1
            self.timing_history.append(
                {
                    "k1": k1_v,
                    "k3": k3_v,
                    "k4": k4_v,
                    "total": tot_v,
                }
            )
            workers = res.get("workers", {}) or {}
            for rid, info in workers.items():
                key = (int(info[0]), int(info[1]))
                self.last_robot_worker[int(rid)] = key
                self.active_thread_activity[key] = 1.0

        # Track pick/drop states prior to step() to trigger exact visual effects
        before_state: dict[int, tuple[int, bool, bool]] = {
            r.id: (r.trip.id, r.trip.picked, r.trip.dropped)
            for r in self.wh.robots
            if r.trip is not None
        }

        self.wh.step()
        self.tick_progress = 0.0
        for r in self.wh.robots:
            if (r.x, r.y) != (r.px, r.py):
                self.total_robot_steps += 1

        if not self.finished and self.is_done():
            self.finished = True
            self.finish_wall = time.monotonic() - self.start_wall
            self.finish_tick = self.wh.tick

        for r in self.wh.robots:
            trip = r.trip
            # Check completed pick/drop transitions
            prev = before_state.get(r.id)
            if prev is not None:
                prev_tid, was_picked, was_dropped = prev
                matching_trip = next(
                    (
                        t
                        for req in self.wh.requests
                        for t in req.trips
                        if t.id == prev_tid
                    ),
                    None,
                )
                if matching_trip is not None:
                    if not was_picked and matching_trip.picked:
                        self.pulses.append(
                            PulseEffect(
                                matching_trip.access_x,
                                matching_trip.access_y,
                                ACCENT_AMBER,
                                duration=0.55,
                                label=f"PICK +{matching_trip.qty}",
                            )
                        )
                    if not was_dropped and matching_trip.dropped:
                        dock_pos = (
                            matching_trip.path[matching_trip.dropT]
                            if 0 <= matching_trip.dropT < len(matching_trip.path)
                            else (r.x, r.y)
                        )
                        self.pulses.append(
                            PulseEffect(
                                dock_pos[0],
                                dock_pos[1],
                                ACCENT_GREEN,
                                duration=0.85,
                                label=f"DROP +{matching_trip.qty}",
                            )
                        )
            if trip is not None:
                self.active_thread_activity[(r.cpu_rank, r.cpu_thread)] = max(
                    self.active_thread_activity.get((r.cpu_rank, r.cpu_thread), 0.0),
                    0.75,
                )

        if self.logger is not None:
            try:
                self.logger.record_tick(tick=self.wh.tick, timing=self.wh.last_timing)
            except Exception:
                pass

    def update(self, dt: float) -> None:
        """Update smooth interpolation, pulse animations, and tick stepping."""
        # Decay pulses
        if self.pulses:
            alive: list[PulseEffect] = []
            for p in self.pulses:
                p.life -= dt / max(0.05, p.duration)
                if p.life > 0.0:
                    alive.append(p)
            self.pulses = alive

        # Decay CPU thread activity glow
        for k in list(self.active_thread_activity.keys()):
            val = self.active_thread_activity[k] - dt * 1.4
            if val <= 0.0:
                del self.active_thread_activity[k]
            else:
                self.active_thread_activity[k] = val

        if self.paused:
            self.tick_progress = 1.0
            return

        self.tick_progress += dt * self.ticks_per_sec
        steps = 0
        while self.tick_progress >= 1.0 and steps < 4:
            self.advance_tick()
            steps += 1
        if self.tick_progress > 1.0:
            self.tick_progress = 1.0

    def close(self, status: str = "COMPLETED") -> None:
        """Flush SQLite RunLogger and close the planning engine cleanly."""
        if self.logger is not None:
            try:
                elapsed = time.monotonic() - self.start_wall
                self.logger.finish(status=status, total_execution_time=elapsed)
            except Exception:
                pass
        try:
            self.engine.close()
        except Exception:
            pass
        self.fallback_py.close()


@dataclass
class CompareConfig:
    """User-customizable test parameters for Serial vs Parallel comparison."""

    n_shelves: int = 192
    n_robots: int = 16
    shelf_cap: int = 20
    carry_cap: int = 1
    pick_ticks: int = PICK_TICKS
    drop_ticks: int = DROP_TICKS
    n_orders: int = 48
    seed: int = 42
    parallel_mode: str = "omp"   # OpenMP for single-PC multi-core
    mpi_ranks: int = 1
    omp_threads: int = max(2, min(16, os.cpu_count() or 8))
    omp_schedule: str = "static"
    race_mode: bool = True       # False: synchronized ticks, True: max-speed race


def generate_deterministic_orders(
    n_shelves: int,
    n_robots: int,
    carry_cap: int,
    shelf_cap: int,
    n_orders: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Generate a deterministic list of valid ``(pid, qty)`` orders for fair comparison."""
    probe = Warehouse(
        n_shelves=n_shelves,
        n_robots=n_robots,
        carry_cap=carry_cap,
        shelf_cap=shelf_cap,
    )
    rng = random.Random(seed)
    orders: list[tuple[int, int]] = []
    for _ in range(n_orders):
        avail = [pid for pid in probe.products if probe.available_stock(pid) > 0]
        if not avail:
            break
        pid = rng.choice(avail)
        max_av = probe.available_stock(pid)
        qty = min(max_av, rng.randint(1, max(1, min(3, max_av))))
        req = probe.submit_request(pid, qty)
        if not req.is_rejected:
            orders.append((pid, qty))
    return orders


class CompareSession:
    """Runs Serial and Parallel simulations side-by-side on the exact same workload."""

    def __init__(self, ccfg: CompareConfig) -> None:
        self.ccfg = ccfg
        self.orders = generate_deterministic_orders(
            n_shelves=ccfg.n_shelves,
            n_robots=ccfg.n_robots,
            carry_cap=ccfg.carry_cap,
            shelf_cap=ccfg.shelf_cap,
            n_orders=ccfg.n_orders,
            seed=ccfg.seed,
        )

        serial_cfg = SimConfig(
            n_shelves=ccfg.n_shelves,
            n_robots=1,
            shelf_cap=ccfg.shelf_cap,
            carry_cap=ccfg.carry_cap,
            pick_ticks=PICK_TICKS,
            drop_ticks=DROP_TICKS,
            cluster_mode="single",
            engine_mode="serial",
            mpi_ranks=1,
            omp_threads=1,
            omp_schedule="static",
            auto_seed_burst=False,
        )
        parallel_cfg = SimConfig(
            n_shelves=ccfg.n_shelves,
            n_robots=ccfg.n_robots,
            shelf_cap=ccfg.shelf_cap,
            carry_cap=ccfg.carry_cap,
            pick_ticks=PICK_TICKS,
            drop_ticks=DROP_TICKS,
            cluster_mode="single",
            engine_mode="omp",
            mpi_ranks=1,
            omp_threads=ccfg.omp_threads,
            omp_schedule=ccfg.omp_schedule,
            auto_seed_burst=False,
        )

        self.serial = SimSession(serial_cfg, seed_orders=self.orders, enable_db=False)
        self.parallel = SimSession(parallel_cfg, seed_orders=self.orders, enable_db=False)

        self.paused = False
        self.ticks_per_sec = 4.0
        self.view_mode = "3D"
        self.show_paths = True
        self.iso_zoom = 1.0
        self.iso_pan = [0.0, 0.0]

        self.both_done = False
        self.show_summary = False
        self._summary_triggered = False

    def sync_visual_settings(self) -> None:
        for sess in (self.serial, self.parallel):
            sess.view_mode = self.view_mode
            sess.show_paths = self.show_paths
            sess.iso_zoom = self.iso_zoom
            sess.iso_pan[0] = self.iso_pan[0]
            sess.iso_pan[1] = self.iso_pan[1]
            sess.ticks_per_sec = self.ticks_per_sec

    def step_once(self) -> None:
        self.paused = True
        if not self.serial.finished:
            self.serial.advance_tick()
        if not self.parallel.finished:
            self.parallel.advance_tick()
        self._check_done()

    def _decay_effects(self, sess: SimSession, dt: float) -> None:
        if sess.pulses:
            alive: list[PulseEffect] = []
            for p in sess.pulses:
                p.life -= dt / max(0.05, p.duration)
                if p.life > 0.0:
                    alive.append(p)
            sess.pulses = alive
        for k in list(sess.active_thread_activity.keys()):
            val = sess.active_thread_activity[k] - dt * 1.4
            if val <= 0.0:
                del sess.active_thread_activity[k]
            else:
                sess.active_thread_activity[k] = val

    def _check_done(self) -> None:
        if self.serial.finished and self.parallel.finished:
            self.both_done = True
            if not self._summary_triggered:
                self._summary_triggered = True
                self.show_summary = True

    def update(self, dt: float) -> None:
        self.sync_visual_settings()
        self._decay_effects(self.serial, dt)
        self._decay_effects(self.parallel, dt)

        if self.paused or self.both_done:
            if self.serial.finished:
                self.serial.tick_progress = 1.0
            if self.parallel.finished:
                self.parallel.tick_progress = 1.0
            return

        if self.ccfg.race_mode or self.ticks_per_sec >= 50.0:
            s_steps = 12 if (self.parallel.finished and not self.serial.finished) else 3
            p_steps = 6
            for sess, n_steps in ((self.serial, s_steps), (self.parallel, p_steps)):
                if not sess.finished:
                    for _ in range(n_steps):
                        if sess.finished:
                            break
                        sess.advance_tick()
                    sess.tick_progress = 1.0
        else:
            for sess in (self.serial, self.parallel):
                if sess.finished:
                    sess.tick_progress = 1.0
                    continue
                sess.tick_progress += dt * self.ticks_per_sec
                steps = 0
                while sess.tick_progress >= 1.0 and steps < 4 and not sess.finished:
                    sess.advance_tick()
                    steps += 1
                if sess.tick_progress > 1.0 or sess.finished:
                    sess.tick_progress = 1.0

        self._check_done()

    def close(self) -> None:
        self.serial.close()
        self.parallel.close()


# ---------------------------------------------------------------------------
# Setup Screen Rendering & Interaction
# ---------------------------------------------------------------------------


def _schedule_guide_text(sched: str) -> str:
    """Return a concise plain-English guide for the selected OpenMP schedule."""
    s = str(sched).strip().lower()
    if s == "dynamic":
        return "Dynamic: Threads grab 1 task at a time — best when paths vary in difficulty."
    if s == "guided":
        return "Guided: Big chunks first, smaller at the end — balances speed & load sharing."
    return "Static: Splits work evenly upfront — fastest when all robots have similar paths."


class SetupScreen:
    """Interactive configuration screen before launching a warehouse run."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.binaries = detect_available_binaries()
        self.discovering = False
        self.discovery_note = "Scanning LAN..."
        self.show_advanced = False
        self.show_engine_adv = False
        self._lock = threading.Lock()
        self._worker_stop: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self.embedded_worker_active = False

    def ensure_embedded_worker(self) -> None:
        """Start an embedded LAN worker on this PC so no separate terminal is needed."""
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            stop_ev = threading.Event()
            self._worker_stop = stop_ev

            def _run() -> None:
                try:
                    with self._lock:
                        self.embedded_worker_active = True
                    cluster.run_worker(stop_event=stop_ev)
                except OSError:
                    # Another worker or app instance is already listening on 50550/50551
                    with self._lock:
                        self.embedded_worker_active = True
                except Exception:
                    with self._lock:
                        self.embedded_worker_active = False

            t = threading.Thread(target=_run, daemon=True)
            self._worker_thread = t
            t.start()

    def stop_embedded_worker(self) -> None:
        """Stop the embedded LAN worker if it was started by this app."""
        with self._lock:
            if self._worker_stop is not None:
                self._worker_stop.set()
            self._worker_stop = None
            self._worker_thread = None
            self.embedded_worker_active = False

    def set_cluster_mode(self, mode: str) -> None:
        """Switch between Single PC and Cluster LAN, auto-starting/stopping LAN worker."""
        self.cfg.cluster_mode = str(mode)
        if self.cfg.cluster_mode == "cluster":
            self.ensure_embedded_worker()
            self.start_discovery()
        else:
            self.stop_embedded_worker()

    def start_discovery(self) -> None:
        with self._lock:
            if self.discovering:
                return
            self.discovering = True
            self.discovery_note = "Scanning LAN for WarehouseSim instances..."

        def _scan() -> None:
            try:
                found = cluster.discover_workers(timeout=1.0)
                with self._lock:
                    self.cfg.remote_workers = found
                    if found:
                        self.discovery_note = f"Found {len(found)} LAN PC(s) ready"
                    else:
                        self.discovery_note = (
                            "No LAN PCs found yet — click Refresh LAN or + Add This PC"
                        )
            except Exception as exc:
                with self._lock:
                    self.discovery_note = f"Discovery error: {exc}"
            finally:
                with self._lock:
                    self.discovering = False

        threading.Thread(target=_scan, daemon=True).start()

    def add_localhost_worker(self) -> None:
        """Convenience helper to test Cluster mode against a local worker."""
        with self._lock:
            existing = {
                (w.get("ip"), int(w.get("port", cluster.WORKER_PORT)))
                for w in self.cfg.remote_workers
            }
            if ("127.0.0.1", cluster.WORKER_PORT) not in existing:
                self.cfg.remote_workers.append(
                    {
                        "ip": "127.0.0.1",
                        "port": cluster.WORKER_PORT,
                        "host": socket.gethostname(),
                        "os": "win32" if sys.platform == "win32" else "linux",
                        "cores": os.cpu_count() or 1,
                    }
                )
            self.discovery_note = f"{len(self.cfg.remote_workers)} worker(s) configured"

    def draw(
        self,
        surface: pygame.Surface,
        hits: HitRegistry,
        fonts: FontCache,
        mouse_pos: tuple[int, int],
        on_start: Callable[[], None],
        on_compare: Callable[[], None] | None = None,
    ) -> None:
        surface.fill(BG_APP)
        w, h = surface.get_size()
        margin = max(20, min(36, w // 32))

        # Clean Reference Header
        draw_text(
            surface,
            fonts.get(26, bold=True),
            "Parallel Warehouse Management",
            (margin, 16),
            TEXT_PRIMARY,
        )
        host_tag = (
            f"Multi-Robot Box Retrieval Simulation  •  MPI + OpenMP Planning Engine  •  "
            f"{socket.gethostname()} ({os.cpu_count() or 1} cores)"
        )
        draw_text(
            surface,
            fonts.get(13),
            host_tag,
            (margin, 48),
            TEXT_MUTED,
        )

        # Left column: Stacked Warehouse Config + Compute/CPU Pooling
        # Right column: How It Works & Visual Guide + Legend
        cards_top = 78
        cards_bottom = h - 74
        total_h = max(360, cards_bottom - cards_top)
        gap = 16
        left_w = max(380, min(560, int((w - 2 * margin - gap) * 0.48)))
        right_x = margin + left_w + gap
        right_w = max(300, w - margin - right_x)

        top_h = int(total_h * 0.50)
        bot_h = total_h - top_h - 12
        top_card = pygame.Rect(margin, cards_top, left_w, top_h)
        bot_card = pygame.Rect(margin, cards_top + top_h + 12, left_w, bot_h)
        guide_card = pygame.Rect(right_x, cards_top, right_w, total_h)

        self._draw_warehouse_card(surface, hits, fonts, top_card, mouse_pos)
        self._draw_compute_card(surface, hits, fonts, bot_card, mouse_pos)
        self._draw_guide_card(surface, fonts, guide_card)

        # Bottom Launch Bar (aligned cleanly under left column or centered)
        btn_y = h - 58
        if on_compare is not None:
            btn_gap = 12
            cta_w = min(280, max(200, (left_w - btn_gap) // 2))
            cmp_w = min(280, max(200, left_w - cta_w - btn_gap))
            cta_rect = pygame.Rect(margin, btn_y, cta_w, 42)
            cmp_rect = pygame.Rect(margin + cta_w + btn_gap, btn_y, cmp_w, 42)
            ui_button(
                surface,
                hits,
                fonts,
                cta_rect,
                "START SIMULATION  [Enter]",
                on_start,
                mouse_pos,
                accent=True,
                font_size=14,
                radius=8,
            )
            ui_button(
                surface,
                hits,
                fonts,
                cmp_rect,
                "Compare Fast vs Slow",
                on_compare,
                mouse_pos,
                active=True,
                font_size=13,
                radius=8,
            )
        else:
            cta_rect = pygame.Rect(margin, btn_y, min(300, left_w), 42)
            ui_button(
                surface,
                hits,
                fonts,
                cta_rect,
                "START SIMULATION  [Enter]",
                on_start,
                mouse_pos,
                accent=True,
                font_size=14,
                radius=8,
            )

    def _draw_guide_card(
        self,
        surface: pygame.Surface,
        fonts: FontCache,
        rect: pygame.Rect,
    ) -> None:
        draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
        draw_text(surface, fonts.get(12, bold=True), "QUICK GUIDE", (rect.x + 14, rect.y + 10), ACCENT_CYAN)
        pygame.draw.line(surface, BORDER_SUBTLE, (rect.x + 14, rect.y + 30), (rect.right - 14, rect.y + 30), 1)

        lines = [
            "1. Pick a warehouse size and how you want to run it on the left.",
            "2. Click Start Simulation (or Compare Fast vs Slow to race 1 core vs multi-core).",
            "3. During the demo, click any shelf or use Dispatch Order to send robots.",
            "4. Each robot shows its CPU & core badge above it (e.g. CPU0:C2).",
        ]
        legend_h = min(210, max(165, int(rect.height * 0.44)))
        legend_y = rect.bottom - legend_h - 14
        gy = rect.y + 44
        max_tw = rect.width - 36
        guide_f = fonts.get(13)
        line_step = 22
        for line in lines:
            words = line.split(" ")
            cur = ""
            for w_tok in words:
                cand = (cur + " " + w_tok).strip()
                if guide_f.size(cand)[0] <= max_tw:
                    cur = cand
                else:
                    if gy + line_step <= legend_y - 8:
                        draw_text(surface, guide_f, cur, (rect.x + 18, gy), TEXT_PRIMARY)
                        gy += line_step
                    cur = "   " + w_tok
            if cur and gy + line_step <= legend_y - 8:
                draw_text(surface, guide_f, cur, (rect.x + 18, gy), TEXT_PRIMARY)
                gy += line_step + 8

        # Mini visual legend inside right card
        leg_r = pygame.Rect(rect.x + 14, legend_y, rect.width - 28, legend_h)
        draw_panel(surface, leg_r, bg=BG_APP, border=BORDER_SUBTLE, radius=10)
        draw_text(surface, fonts.get(12, bold=True), "LEGEND", (leg_r.x + 14, leg_r.y + 8), ACCENT_CYAN)
        pygame.draw.line(surface, BORDER_SUBTLE, (leg_r.x + 14, leg_r.y + 26), (leg_r.right - 14, leg_r.y + 26), 1)

        lx0 = leg_r.x + 22
        tx0 = lx0 + 70
        dz = pygame.Rect(lx0, leg_r.y + 36, 54, 30)
        pygame.draw.rect(surface, DOCK_BASE, dz, border_radius=5)
        pygame.draw.rect(surface, DOCK_BORDER, dz, 2, border_radius=5)
        draw_text(surface, fonts.get(11, bold=True), "DZ1", dz.center, (180, 255, 220), anchor="center")
        draw_text_clipped(surface, fonts.get(12), "Drop Zone (Collection bay — flashes on delivery)", pygame.Rect(tx0, dz.y + 6, leg_r.right - tx0 - 10, 20), TEXT_PRIMARY)

        sh = pygame.Rect(lx0, leg_r.y + 76, 54, 34)
        pygame.draw.rect(surface, (231, 111, 81), sh, border_radius=5)
        draw_text(surface, fonts.get(10, bold=True), "SKU-0", (sh.centerx, sh.y + 10), (15, 20, 30), anchor="center")
        draw_text(surface, fonts.get(9, bold=True), "20/20", (sh.centerx, sh.y + 24), (15, 20, 30), anchor="center")
        draw_text_clipped(surface, fonts.get(12), "Shelf (1 SKU per shelf; click on map to select)", pygame.Rect(tx0, sh.y + 8, leg_r.right - tx0 - 10, 20), TEXT_PRIMARY)

        rbx, rby = lx0 + 27, leg_r.y + legend_h - 24
        badge = pygame.Rect(rbx - 42, rby - 34, 84, 16)
        pygame.draw.rect(surface, (231, 111, 81), badge, border_radius=8)
        draw_text(surface, fonts.get(9, bold=True, mono=True), "CPU0:C2 · #7", badge.center, (15, 20, 30), anchor="center")
        draw_robot_sprite(surface, fonts, rbx, rby, 26, False, 0, -1, (231, 111, 81), "R0")
        draw_text_clipped(surface, fonts.get(12), "Robot with CPU & Core badge + Request ID", pygame.Rect(tx0, rby - 10, leg_r.right - tx0 - 10, 20), TEXT_PRIMARY)

    def _draw_warehouse_card(
        self,
        surface: pygame.Surface,
        hits: HitRegistry,
        fonts: FontCache,
        rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
        pad = 14
        cx = rect.x + pad
        cw = rect.width - 2 * pad
        draw_text(surface, fonts.get(12, bold=True), "1. WAREHOUSE", (cx, rect.y + 10), ACCENT_CYAN)
        pygame.draw.line(surface, BORDER_SUBTLE, (cx, rect.y + 30), (rect.right - pad, rect.y + 30), 1)
        y = rect.y + 38

        def _default_robots_for_shelves(shelves: int) -> int:
            if shelves <= 12:
                return 4
            if shelves <= 24:
                return 6
            return 8

        def _set_size(shelves: int) -> None:
            self.cfg.n_shelves = int(shelves)
            is_serial = self.cfg.cluster_mode == "single" and self.cfg.engine_mode == "serial"
            self.cfg.n_robots = 1 if is_serial else _default_robots_for_shelves(int(shelves))

        ui_segmented(
            surface,
            hits,
            fonts,
            pygame.Rect(cx, y, cw, 32),
            [("Small (12)", 12), ("Medium (24)", 24), ("Large (48)", 48), ("XL (96)", 96)],
            self.cfg.n_shelves,
            _set_size,
            mouse_pos,
            font_size=12,
        )
        y += 38

        col_gap = 10
        half_w = (cw - col_gap) // 2
        row_h = 28
        gap = 8
        lw = int(half_w * 0.50)

        is_serial_mode = self.cfg.cluster_mode == "single" and self.cfg.engine_mode == "serial"
        if is_serial_mode:
            self.cfg.n_robots = 1
            rob_box = pygame.Rect(cx, y, half_w, row_h)
            draw_panel(surface, rob_box, bg=BG_INPUT, border=BORDER_SUBTLE, radius=6)
            draw_text_clipped(
                surface, fonts.get(11, bold=True),
                "Robots: 1 (Serial)",
                rob_box.inflate(-10, 0),
                TEXT_MUTED,
                align="center",
            )
        else:
            ui_stepper(
                surface, hits, fonts, pygame.Rect(cx, y, half_w, row_h),
                "Robots", str(self.cfg.n_robots),
                lambda: setattr(self.cfg, "n_robots", max(1, self.cfg.n_robots - 1)),
                lambda: setattr(self.cfg, "n_robots", min(16, self.cfg.n_robots + 1)),
                mouse_pos, can_dec=self.cfg.n_robots > 1, can_inc=self.cfg.n_robots < 16, label_width=lw,
            )
        ui_segmented(
            surface,
            hits,
            fonts,
            pygame.Rect(cx + half_w + col_gap, y, cw - half_w - col_gap, row_h),
            [("Demo Orders", True), ("Empty", False)],
            self.cfg.auto_seed_burst,
            lambda v: setattr(self.cfg, "auto_seed_burst", bool(v)),
            mouse_pos,
            font_size=11,
        )

    def _draw_compute_card(
        self,
        surface: pygame.Surface,
        hits: HitRegistry,
        fonts: FontCache,
        rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
        pad = 14
        cx = rect.x + pad
        cw = rect.width - 2 * pad
        draw_text(surface, fonts.get(12, bold=True), "2. HOW TO RUN", (cx, rect.y + 10), ACCENT_CYAN)
        pygame.draw.line(surface, BORDER_SUBTLE, (cx, rect.y + 30), (rect.right - pad, rect.y + 30), 1)
        y = rect.y + 38

        # Simple 3-way top-level mode
        simple_mode = "lan" if self.cfg.cluster_mode == "cluster" else (
            "serial" if self.cfg.engine_mode == "serial" else "fast"
        )

        def _pick_simple_mode(val: str) -> None:
            if val == "lan":
                self.set_cluster_mode("cluster")
                if self.cfg.n_robots <= 1:
                    self.cfg.n_robots = 4 if self.cfg.n_shelves <= 12 else (6 if self.cfg.n_shelves <= 24 else 8)
            elif val == "serial":
                self.set_cluster_mode("single")
                self.cfg.engine_mode = "serial"
                self.cfg.n_robots = 1
            else:
                self.set_cluster_mode("single")
                self.cfg.engine_mode = "omp"
                if self.cfg.n_robots <= 1:
                    self.cfg.n_robots = 4 if self.cfg.n_shelves <= 12 else (6 if self.cfg.n_shelves <= 24 else 8)

        ui_segmented(
            surface,
            hits,
            fonts,
            pygame.Rect(cx, y, cw, 32),
            [("Fast (Multi-Core)", "fast"), ("Slow (1 Core)", "serial"), ("LAN Cluster", "lan")],
            simple_mode,
            _pick_simple_mode,
            mouse_pos,
            font_size=12,
        )
        y += 40

        max_threads = max(1, os.cpu_count() or 1)
        self.cfg.omp_threads = max(1, min(max_threads, self.cfg.omp_threads))
        if self.cfg.cluster_mode == "single":
            if self.cfg.engine_mode == "serial":
                ready = self.binaries.get("serial") is not None
                info_txt = (
                    "Ready: Serial baseline on 1 CPU core"
                    if ready else "engine_serial not built — will fall back to Python"
                )
                info_col = ACCENT_GREEN if ready else ACCENT_AMBER
                draw_text_clipped(
                    surface,
                    fonts.get(12, bold=True),
                    info_txt,
                    pygame.Rect(cx, y + 6, cw, 22),
                    info_col,
                )
            else:
                # Multi-Core always uses OpenMP
                self.cfg.engine_mode = "omp"
                ui_stepper(
                    surface, hits, fonts, pygame.Rect(cx, y, cw, 28),
                    "CPU Threads", str(self.cfg.omp_threads),
                    lambda: setattr(self.cfg, "omp_threads", max(1, self.cfg.omp_threads - 1)),
                    lambda: setattr(self.cfg, "omp_threads", min(max_threads, self.cfg.omp_threads + 1)),
                    mouse_pos, can_dec=self.cfg.omp_threads > 1, can_inc=self.cfg.omp_threads < max_threads,
                    label_width=int(cw * 0.42),
                )
                y += 36
                ui_segmented(
                    surface,
                    hits,
                    fonts,
                    pygame.Rect(cx, y, cw, 28),
                    [("static", "static"), ("dynamic", "dynamic"), ("guided", "guided")],
                    self.cfg.omp_schedule,
                    lambda v: setattr(self.cfg, "omp_schedule", str(v)),
                    mouse_pos,
                    font_size=11,
                )
                y += 32
                draw_text_clipped(
                    surface, fonts.get(10), _schedule_guide_text(self.cfg.omp_schedule),
                    pygame.Rect(cx, y, cw, 18), ACCENT_CYAN,
                )
                y += 24
                ready = self.binaries.get("omp") is not None
                info_txt = (
                    f"Ready: OpenMP parallel on {self.cfg.omp_threads} CPU threads"
                    if ready else "engine_omp not built — will fall back to Python"
                )
                info_col = ACCENT_GREEN if ready else ACCENT_AMBER
                draw_text_clipped(
                    surface,
                    fonts.get(11, bold=True),
                    info_txt,
                    pygame.Rect(cx, y + 2, cw, 20),
                    info_col,
                )
        else:
            # Cluster LAN UI (auto-starts embedded worker on this PC)
            self.ensure_embedded_worker()
            btn_w = (cw - 10) // 2
            disc_rect = pygame.Rect(cx, y, btn_w, 32)
            add_rect = pygame.Rect(cx + btn_w + 10, y, cw - btn_w - 10, 32)
            ui_button(
                surface, hits, fonts, disc_rect,
                "Scanning..." if self.discovering else "Refresh LAN",
                self.start_discovery, mouse_pos,
                accent=not self.discovering, disabled=self.discovering, font_size=12,
            )
            ui_button(
                surface, hits, fonts, add_rect,
                "+ Add This PC",
                self.add_localhost_worker, mouse_pos, font_size=12,
            )
            y += 38

            with self._lock:
                note = self.discovery_note
                workers_snap = list(self.cfg.remote_workers)
                emb_ok = self.embedded_worker_active

            status_txt = f"This PC is discoverable  •  {note}" if emb_ok else note
            draw_text_clipped(
                surface,
                fonts.get(11, bold=True),
                status_txt,
                pygame.Rect(cx, y, cw, 18),
                ACCENT_GREEN if workers_snap else ACCENT_CYAN,
            )
            y += 22

            list_h = max(56, rect.bottom - y - 102)
            list_rect = pygame.Rect(cx, y, cw, list_h)
            draw_panel(surface, list_rect, bg=BG_INPUT, border=BORDER_SUBTLE, radius=8)
            if not workers_snap:
                draw_text_clipped(
                    surface,
                    fonts.get(12),
                    "Open Cluster LAN on another PC (or click + Add This PC)",
                    list_rect.inflate(-16, 0),
                    TEXT_DIM,
                    align="center",
                )
            else:
                wy = list_rect.y + 6
                for idx, winfo in enumerate(workers_snap[:3]):
                    row_r = pygame.Rect(list_rect.x + 8, wy, list_rect.width - 16, 24)
                    draw_panel(surface, row_r, bg=BG_CARD, border=BORDER_SUBTLE, radius=5)
                    txt = (
                        f"CPU{idx}: {winfo.get('host', '?')} ({winfo.get('cores', 1)} cores) "
                        f"| {winfo.get('ip')}:{winfo.get('port')}"
                    )
                    draw_text_clipped(
                        surface, fonts.get(11, mono=True), txt, row_r.inflate(-10, 0), TEXT_PRIMARY
                    )
                    wy += 28
                    if wy + 24 > list_rect.bottom:
                        break
            y = list_rect.bottom + 8

            ui_stepper(
                surface, hits, fonts, pygame.Rect(cx, y, cw, 28),
                "Threads / PC", str(self.cfg.omp_threads),
                lambda: setattr(self.cfg, "omp_threads", max(1, self.cfg.omp_threads - 1)),
                lambda: setattr(self.cfg, "omp_threads", min(max_threads, self.cfg.omp_threads + 1)),
                mouse_pos,
                can_dec=self.cfg.omp_threads > 1,
                can_inc=self.cfg.omp_threads < max_threads,
                label_width=int(cw * 0.42),
            )
            y += 34
            ui_segmented(
                surface,
                hits,
                fonts,
                pygame.Rect(cx, y, cw, 28),
                [("static", "static"), ("dynamic", "dynamic"), ("guided", "guided")],
                self.cfg.omp_schedule,
                lambda v: setattr(self.cfg, "omp_schedule", str(v)),
                mouse_pos,
                font_size=11,
            )
            y += 30
            draw_text_clipped(
                surface, fonts.get(10), _schedule_guide_text(self.cfg.omp_schedule),
                pygame.Rect(cx, y, cw, 18), ACCENT_CYAN,
            )


class CompareSetupScreen:
    """Test customizer screen for side-by-side Serial vs Parallel comparison."""

    def __init__(self, ccfg: CompareConfig) -> None:
        self.ccfg = ccfg
        self.binaries = detect_available_binaries()
        self.show_workload_adv = False
        self.show_engine_adv = False

    def draw(
        self,
        surface: pygame.Surface,
        hits: HitRegistry,
        fonts: FontCache,
        mouse_pos: tuple[int, int],
        on_back: Callable[[], None],
        on_launch: Callable[[], None],
    ) -> None:
        surface.fill(BG_APP)
        w, h = surface.get_size()
        margin = max(24, min(48, w // 28))

        # Header
        header_rect = pygame.Rect(margin, 22, w - 2 * margin, 74)
        draw_panel(surface, header_rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=12)
        draw_text(
            surface,
            fonts.get(23, bold=True),
            "Compare Serial vs Parallel  —  Customize Test",
            (header_rect.x + 22, header_rect.y + 13),
            TEXT_PRIMARY,
        )
        draw_text(
            surface,
            fonts.get(13),
            "Both engines execute the exact same deterministic warehouse layout, seed, and order burst side-by-side.",
            (header_rect.x + 22, header_rect.y + 45),
            ACCENT_CYAN,
        )

        # Two config cards
        cards_top = header_rect.bottom + 18
        cards_bottom = h - 92
        cards_h = max(360, cards_bottom - cards_top)
        gap = 20
        col_w = (w - 2 * margin - gap) // 2
        left_card = pygame.Rect(margin, cards_top, col_w, cards_h)
        right_card = pygame.Rect(margin + col_w + gap, cards_top, w - margin - (margin + col_w + gap), cards_h)

        self._draw_workload_card(surface, hits, fonts, left_card, mouse_pos)
        self._draw_engines_card(surface, hits, fonts, right_card, mouse_pos)

        # Bottom action bar
        btn_gap = 16
        back_w = 180
        cta_w = min(360, max(240, w // 3))
        total_w = back_w + btn_gap + cta_w
        sx = (w - total_w) // 2
        ui_button(
            surface, hits, fonts, pygame.Rect(sx, h - 72, back_w, 48),
            "< Back to Setup", on_back, mouse_pos, font_size=14, radius=10,
        )
        ui_button(
            surface, hits, fonts, pygame.Rect(sx + back_w + btn_gap, h - 72, cta_w, 48),
            "Run Side-by-Side Comparison  [Enter]",
            on_launch, mouse_pos, accent=True, font_size=15, radius=10,
        )

    def _draw_workload_card(
        self,
        surface: pygame.Surface,
        hits: HitRegistry,
        fonts: FontCache,
        rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=12)
        pad = 22
        cx = rect.x + pad
        cw = rect.width - 2 * pad
        y = rect.y + 18

        draw_text(surface, fonts.get(18, bold=True), "1. Test Workload", (cx, y), TEXT_PRIMARY)
        y += 32

        draw_text(surface, fonts.get(13), "Warehouse Size", (cx, y), TEXT_MUTED)
        y += 22
        ui_segmented(
            surface, hits, fonts, pygame.Rect(cx, y, cw, 34),
            [("Small (24)", 24), ("Medium (48)", 48), ("Large (96)", 96), ("Heavy (192)", 192)],
            self.ccfg.n_shelves,
            lambda v: setattr(self.ccfg, "n_shelves", int(v)),
            mouse_pos,
            font_size=12,
        )
        y += 46

        row_h = 34
        step_gap = 12
        ui_stepper(
            surface, hits, fonts, pygame.Rect(cx, y, cw, row_h),
            "Robots", str(self.ccfg.n_robots),
            lambda: setattr(self.ccfg, "n_robots", max(1, self.ccfg.n_robots - 1)),
            lambda: setattr(self.ccfg, "n_robots", min(16, self.ccfg.n_robots + 1)),
            mouse_pos, can_dec=self.ccfg.n_robots > 1, can_inc=self.ccfg.n_robots < 16,
        )
        y += row_h + step_gap

        ui_stepper(
            surface, hits, fonts, pygame.Rect(cx, y, cw, row_h),
            "Orders", str(self.ccfg.n_orders),
            lambda: setattr(self.ccfg, "n_orders", max(2, self.ccfg.n_orders - 2)),
            lambda: setattr(self.ccfg, "n_orders", min(80, self.ccfg.n_orders + 2)),
            mouse_pos, can_dec=self.ccfg.n_orders > 2, can_inc=self.ccfg.n_orders < 80,
        )

    def _draw_engines_card(
        self,
        surface: pygame.Surface,
        hits: HitRegistry,
        fonts: FontCache,
        rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=12)
        pad = 22
        cx = rect.x + pad
        cw = rect.width - 2 * pad
        y = rect.y + 18

        draw_text(surface, fonts.get(18, bold=True), "2. Serial vs Parallel Engines", (cx, y), TEXT_PRIMARY)
        y += 32

        # Serial Baseline Box
        serial_box = pygame.Rect(cx, y, cw, 54)
        draw_panel(surface, serial_box, bg=BG_CARD, border=BORDER_SUBTLE, radius=8)
        serial_ok = self.binaries.get("serial") is not None
        draw_text(
            surface, fonts.get(13, bold=True),
            "Baseline (Left):  Serial Engine  (1 Rank x 1 Thread)",
            (serial_box.x + 12, serial_box.y + 8), ACCENT_AMBER,
        )
        draw_text(
            surface, fonts.get(11, mono=True),
            "engine_serial ready" if serial_ok else "Fallback: PyEngine (build C engines for true Serial)",
            (serial_box.x + 12, serial_box.y + 30),
            ACCENT_GREEN if serial_ok else TEXT_MUTED,
        )
        y += 66

        # Parallel Engine Box (OpenMP)
        omp_box = pygame.Rect(cx, y, cw, 54)
        draw_panel(surface, omp_box, bg=BG_CARD, border=BORDER_SUBTLE, radius=8)
        omp_ok = self.binaries.get("omp") is not None
        draw_text(
            surface, fonts.get(13, bold=True),
            "Parallel (Right):  OpenMP Multi-Core",
            (omp_box.x + 12, omp_box.y + 8), ACCENT_CYAN,
        )
        draw_text(
            surface, fonts.get(11, mono=True),
            "engine_omp ready" if omp_ok else "Fallback: PyEngine (build C engines for OpenMP)",
            (omp_box.x + 12, omp_box.y + 30),
            ACCENT_GREEN if omp_ok else TEXT_MUTED,
        )
        y += 66

        max_threads = max(2, os.cpu_count() or 4)
        ui_stepper(
            surface, hits, fonts, pygame.Rect(cx, y, cw, 34),
            "Parallel Threads", str(self.ccfg.omp_threads),
            lambda: setattr(self.ccfg, "omp_threads", max(2, self.ccfg.omp_threads - 1)),
            lambda: setattr(self.ccfg, "omp_threads", min(max_threads, self.ccfg.omp_threads + 1)),
            mouse_pos, can_dec=self.ccfg.omp_threads > 2, can_inc=self.ccfg.omp_threads < max_threads,
        )
        y += 44

        draw_text(surface, fonts.get(13), "Comparison Speed", (cx, y), TEXT_MUTED)
        y += 22
        ui_segmented(
            surface, hits, fonts, pygame.Rect(cx, y, cw, 34),
            [("Sync View", False), ("Race (Max Speed)", True)],
            self.ccfg.race_mode,
            lambda v: setattr(self.ccfg, "race_mode", bool(v)),
            mouse_pos,
        )
        y += 42
        note = (
            "Race mode lets the faster engine finish first."
            if self.ccfg.race_mode
            else "Sync view steps both maps together so you can compare them."
        )
        draw_text_clipped(
            surface, fonts.get(11), note, pygame.Rect(cx, y, cw, 20), TEXT_DIM
        )
        y += 28

        draw_text(surface, fonts.get(13), "OpenMP Schedule", (cx, y), TEXT_MUTED)
        y += 22
        ui_segmented(
            surface, hits, fonts, pygame.Rect(cx, y, cw, 30),
            [("static", "static"), ("dynamic", "dynamic"), ("guided", "guided")],
            self.ccfg.omp_schedule,
            lambda v: setattr(self.ccfg, "omp_schedule", str(v)),
            mouse_pos,
        )
        y += 34
        draw_text_clipped(
            surface, fonts.get(10), _schedule_guide_text(self.ccfg.omp_schedule),
            pygame.Rect(cx, y, cw, 20), ACCENT_CYAN,
        )


# ---------------------------------------------------------------------------
# 2D Top-Down & 3D Isometric Map Renderers
# ---------------------------------------------------------------------------


def _robot_status_text(r: Any) -> str:
    """Return a concise human-readable status string for a robot."""
    if r.trip is None:
        return "IDLE"
    if not r.trip.picked:
        if (r.x, r.y) == (r.trip.access_x, r.trip.access_y) and r.k >= r.pickT:
            return "PICKING"
        return "TO PICK"
    if not r.trip.dropped:
        if r.k >= r.dropT:
            return "DROPPING"
        return "TO DOCK"
    return "TO HOME"


def _compute_2d_transform(
    wh: Warehouse, viewport: pygame.Rect
) -> tuple[float, float, float]:
    """Compute ``(cell_size, origin_x, origin_y)`` centering the grid in ``viewport``."""
    gw = max(1, int(wh.layout["W"]))
    gh = max(1, int(wh.layout["H"]))
    pad = 22
    avail_w = max(80, viewport.width - 2 * pad)
    avail_h = max(80, viewport.height - 2 * pad)
    cell = max(10.0, min(avail_w / gw, avail_h / gh))
    ox = viewport.x + (viewport.width - gw * cell) * 0.5
    oy = viewport.y + (viewport.height - gh * cell) * 0.5
    return cell, ox, oy


def render_map_2d(
    surface: pygame.Surface,
    session: SimSession,
    fonts: FontCache,
    viewport: pygame.Rect,
    mouse_pos: tuple[int, int],
) -> tuple[str | None, int | None]:
    """Render the 2D top-down warehouse map and return ``(hover_tooltip, hovered_sku)``."""
    wh = session.wh
    gw = int(wh.layout["W"])
    gh = int(wh.layout["H"])
    grid = wh.layout["grid"]
    docks = set(wh.layout["docks"])
    homes = {pos: idx for idx, pos in enumerate(wh.layout["homes"])}
    dock_idx_map = {pos: idx for idx, pos in enumerate(wh.layout["docks"])}
    shelf_by_pos = {(s.x, s.y): s for s in wh.shelves}

    cell, ox, oy = _compute_2d_transform(wh, viewport)
    hovered_tip: str | None = None
    hovered_sku: int | None = None

    # Outer frame & Drop Zone banner strip
    grid_r = pygame.Rect(int(ox) - 4, int(oy) - 4, int(gw * cell) + 8, int(gh * cell) + 8)
    pygame.draw.rect(surface, (22, 28, 42), grid_r, border_radius=8)
    pygame.draw.rect(surface, BORDER_SUBTLE, grid_r, 1, border_radius=8)
    if oy - viewport.y >= 20:
        dz_banner = pygame.Rect(int(ox), int(oy) - 21, int(gw * cell), 16)
        pygame.draw.rect(surface, (16, 56, 46), dz_banner, border_radius=4)
        pygame.draw.rect(surface, DOCK_BORDER, dz_banner, 1, border_radius=4)
        draw_text(surface, fonts.get(10, bold=True), "DROP ZONE  (COLLECTION BAYS)", dz_banner.center, (167, 243, 208), anchor="center")

    # 1. Floor tiles, home pads, and drop-zone docks
    for gy in range(gh):
        for gx in range(gw):
            rx = int(ox + gx * cell)
            ry = int(oy + gy * cell)
            rw = int(ox + (gx + 1) * cell) - rx
            rh = int(oy + (gy + 1) * cell) - ry
            tile_rect = pygame.Rect(rx, ry, rw, rh)

            if grid[gy][gx] == "#":
                continue

            pos = (gx, gy)
            base_col = FLOOR_EVEN if (gx + gy) % 2 == 0 else FLOOR_ODD
            pygame.draw.rect(surface, base_col, tile_rect.inflate(-1, -1), border_radius=3)

            if pos in homes:
                pad_r = tile_rect.inflate(-max(4, int(cell * 0.18)), -max(4, int(cell * 0.18)))
                pygame.draw.rect(surface, HOME_PAD, pad_r, 1, border_radius=4)
                if cell >= 22:
                    draw_text(
                        surface,
                        fonts.get(max(9, int(cell * 0.28)), mono=True),
                        f"H{homes[pos]}",
                        pad_r.center,
                        TEXT_DIM,
                        anchor="center",
                    )

            if pos in docks:
                pad_r = tile_rect.inflate(-max(2, int(cell * 0.1)), -max(2, int(cell * 0.1)))
                pygame.draw.rect(surface, DOCK_BASE, pad_r, border_radius=5)
                pygame.draw.rect(surface, DOCK_BORDER, pad_r, 2, border_radius=5)
                if cell >= 18:
                    draw_text(
                        surface,
                        fonts.get(max(9, int(cell * 0.28)), bold=True),
                        f"DZ{dock_idx_map[pos] + 1}",
                        pad_r.center,
                        (180, 255, 220),
                        anchor="center",
                    )
                if tile_rect.collidepoint(mouse_pos):
                    hovered_tip = f"Drop Zone DZ{dock_idx_map[pos] + 1} ({gx},{gy})"

    # 2. Warehouse Rack Shelves with stacked cargo & stock bars
    for shelf in wh.shelves:
        rx = int(ox + shelf.x * cell)
        ry = int(oy + shelf.y * cell)
        rw = int(ox + (shelf.x + 1) * cell) - rx
        rh = int(oy + (shelf.y + 1) * cell) - ry
        s_rect = pygame.Rect(rx, ry, rw, rh).inflate(-2, -2)
        is_sel = shelf.pid == session.selected_sku
        is_hov = s_rect.collidepoint(mouse_pos)

        # Steel rack outer frame
        rack_col = (52, 64, 86)
        pygame.draw.rect(surface, rack_col, s_rect, border_radius=4)
        pygame.draw.rect(surface, (110, 128, 158), s_rect, 1, border_radius=4)

        # Inner colored cargo/pallet bay
        inner_r = s_rect.inflate(-4, -4)
        scol = sku_color(shelf.pid)
        if shelf.avail + shelf.reserved == 0:
            scol = shade_color(scol, 0.32)
        pygame.draw.rect(surface, scol, inner_r, border_radius=3)

        # Horizontal rack beam / pallet slats
        if inner_r.height >= 16:
            beam_col = shade_color(scol, 0.65)
            pygame.draw.line(surface, beam_col, (inner_r.x + 1, inner_r.centery), (inner_r.right - 2, inner_r.centery), 1)

        # 4 steel corner posts
        post_col = (180, 196, 222)
        for px, py in (
            (s_rect.x + 1, s_rect.y + 1),
            (s_rect.right - 3, s_rect.y + 1),
            (s_rect.x + 1, s_rect.bottom - 3),
            (s_rect.right - 3, s_rect.bottom - 3),
        ):
            pygame.draw.rect(surface, post_col, (px, py, 2, 2))

        if is_sel or is_hov:
            pygame.draw.rect(surface, (255, 255, 255), s_rect.inflate(3, 3), 2, border_radius=5)

        dark_txt = sum(scol) > 380
        tc = (15, 20, 30) if dark_txt else (255, 255, 255)

        bar_h = max(3, int(inner_r.height * 0.14))
        bar_bg = pygame.Rect(inner_r.x + 2, inner_r.bottom - bar_h - 2, max(4, inner_r.width - 4), bar_h)
        pygame.draw.rect(surface, (12, 16, 24), bar_bg, border_radius=2)
        cap = max(1, shelf.capacity)
        avail_w = int(bar_bg.width * ((shelf.avail + shelf.reserved) / cap))
        if avail_w > 0:
            pygame.draw.rect(surface, tc, pygame.Rect(bar_bg.x, bar_bg.y, avail_w, bar_bg.height), border_radius=2)

        if cell >= 22:
            draw_text(
                surface,
                fonts.get(max(9, int(cell * 0.24)), bold=True),
                f"S{shelf.id}",
                (inner_r.centerx, inner_r.y + max(6, int(inner_r.height * 0.28))),
                tc,
                anchor="center",
            )
            if cell >= 30:
                draw_text(
                    surface,
                    fonts.get(max(8, int(cell * 0.21))),
                    f"{shelf.avail}/{shelf.capacity}",
                    (inner_r.centerx, inner_r.y + int(inner_r.height * 0.58)),
                    tc,
                    anchor="center",
                )

        if is_hov:
            hovered_sku = shelf.pid
            hovered_tip = (
                f"Shelf S{shelf.id} (SKU-{shelf.pid:03d}) | "
                f"Avail {shelf.avail} / Res {shelf.reserved} / Cap {shelf.capacity}"
            )

    # 3. Active pulse / drop-zone flash effects
    for p in session.pulses:
        cx = int(ox + (p.gx + 0.5) * cell)
        cy = int(oy + (p.gy + 0.5) * cell)
        rad = int(cell * (0.45 + (1.0 - p.life) * 0.75))
        ring_col = lerp_color(FLOOR_EVEN, p.color, p.life)
        pygame.draw.circle(surface, ring_col, (cx, cy), max(4, rad), width=max(2, int(cell * 0.09)))
        if p.label and p.life > 0.25:
            draw_text(
                surface,
                fonts.get(11, bold=True, mono=True),
                p.label,
                (cx, cy - int(cell * 0.55) - int((1.0 - p.life) * 14)),
                p.color,
                anchor="center",
            )

    # 4. Planned path overlays
    if session.show_paths:
        for r in wh.robots:
            if r.trip is None or not r.trip.path:
                continue
            rem = r.trip.path[r.k:]
            if len(rem) < 2:
                continue
            pts = [
                (int(ox + (px + 0.5) * cell), int(oy + (py + 0.5) * cell))
                for px, py in rem
            ]
            col = sku_color(r.trip.pid)
            pygame.draw.lines(surface, col, False, pts, max(2, int(cell * 0.07)))

    # 5. Articulated smoothly interpolated robots + Request Badges
    alpha = session.tick_progress
    now_t = time.monotonic()
    for r in wh.robots:
        ix = lerp(r.px, r.x, alpha)
        iy = lerp(r.py, r.y, alpha)
        cx = int(ox + (ix + 0.5) * cell)
        cy = int(oy + (iy + 0.5) * cell)
        st = _robot_status_text(r)
        is_idle = r.trip is None
        moving = (not session.paused) and ((r.x, r.y) != (r.px, r.py))
        carry_col = sku_color(r.trip.pid) if (r.carrying > 0 and r.trip is not None) else None

        draw_robot_sprite(
            surface,
            fonts,
            cx,
            cy,
            cell,
            idle=is_idle,
            fdx=float(r.x - r.px),
            fdy=float(r.y - r.py),
            carry_col=carry_col,
            label=f"R{r.id}",
            moving=moving,
            phase=now_t * 14.0 + r.id * 1.3,
        )

        # CPU / Core badge above robot (always visible when cells are big enough)
        if cell >= 18:
            if r.trip is not None:
                bcol = sku_color(r.trip.pid)
                req_num = getattr(r.trip, "request_id", r.trip.id)
                btxt = f"CPU{r.cpu_rank}:C{r.cpu_thread} · #{req_num}"
                fg = (15, 20, 30) if sum(bcol) > 380 else (255, 255, 255)
                border_c = (15, 20, 30)
            else:
                bcol = (24, 34, 52)
                btxt = f"CPU{r.cpu_rank}:C{r.cpu_thread}"
                fg = (148, 197, 255)
                border_c = (56, 189, 248)
            bf = fonts.get(9, bold=True, mono=True)
            bw = bf.size(btxt)[0] + 10
            by = cy - int(cell * 0.56) - 16
            br = pygame.Rect(cx - bw // 2, by, bw, 15)
            pygame.draw.rect(surface, bcol, br, border_radius=7)
            pygame.draw.rect(surface, border_c, br, 1, border_radius=7)
            draw_text(surface, bf, btxt, br.center, fg, anchor="center")

        if math.hypot(mouse_pos[0] - cx, mouse_pos[1] - cy) <= max(12, cell * 0.45):
            hovered_tip = (
                f"Robot R{r.id} ({r.x},{r.y}) | {st} | "
                f"Carry {r.carrying} | CPU Rank {r.cpu_rank} C{r.cpu_thread}"
            )

    # Check non-shelf cells if no tooltip yet
    if hovered_tip is None and viewport.collidepoint(mouse_pos):
        gx = int((mouse_pos[0] - ox) // cell)
        gy = int((mouse_pos[1] - oy) // cell)
        if 0 <= gx < gw and 0 <= gy < gh and (gx, gy) not in shelf_by_pos:
            hovered_tip = f"Aisle ({gx},{gy})"

    return hovered_tip, hovered_sku


def _iso_project(
    gx: float, gy: float, gz: float, tile_w: float, tile_h: float, z_scale: float,
    origin_x: float, origin_y: float,
) -> tuple[float, float]:
    """Project 3D grid coordinates ``(gx, gy, gz)`` to 2D isometric screen coords."""
    sx = origin_x + (gx - gy) * (tile_w * 0.5)
    sy = origin_y + (gx + gy) * (tile_h * 0.5) - gz * z_scale
    return sx, sy


def _draw_iso_prism(
    surface: pygame.Surface,
    gx: float,
    gy: float,
    footprint: float,
    height: float,
    tile_w: float,
    tile_h: float,
    z_scale: float,
    ox: float,
    oy: float,
    top_col: tuple[int, int, int],
    left_col: tuple[int, int, int],
    right_col: tuple[int, int, int],
    outline_col: tuple[int, int, int] | None = None,
) -> list[tuple[float, float]]:
    """Draw an extruded isometric box and return its top-face vertices."""
    pad = (1.0 - footprint) * 0.5
    x0, x1 = gx + pad, gx + 1.0 - pad
    y0, y1 = gy + pad, gy + 1.0 - pad

    # Bottom vertices (only front 3 needed: (x0,y1), (x1,y1), (x1,y0))
    b_sw = _iso_project(x0, y1, 0.0, tile_w, tile_h, z_scale, ox, oy)
    b_se = _iso_project(x1, y1, 0.0, tile_w, tile_h, z_scale, ox, oy)
    b_ne = _iso_project(x1, y0, 0.0, tile_w, tile_h, z_scale, ox, oy)

    # Top vertices
    t_nw = _iso_project(x0, y0, height, tile_w, tile_h, z_scale, ox, oy)
    t_ne = _iso_project(x1, y0, height, tile_w, tile_h, z_scale, ox, oy)
    t_se = _iso_project(x1, y1, height, tile_w, tile_h, z_scale, ox, oy)
    t_sw = _iso_project(x0, y1, height, tile_w, tile_h, z_scale, ox, oy)

    left_face = [t_sw, t_se, b_se, b_sw]
    right_face = [t_se, t_ne, b_ne, b_se]
    top_face = [t_nw, t_ne, t_se, t_sw]

    pygame.draw.polygon(surface, left_col, left_face)
    pygame.draw.polygon(surface, right_col, right_face)
    pygame.draw.polygon(surface, top_col, top_face)
    if outline_col is not None:
        pygame.draw.polygon(surface, outline_col, left_face, 1)
        pygame.draw.polygon(surface, outline_col, right_face, 1)
        pygame.draw.polygon(surface, outline_col, top_face, 1)
    return top_face


def render_map_3d_iso(
    surface: pygame.Surface,
    session: SimSession,
    fonts: FontCache,
    viewport: pygame.Rect,
    mouse_pos: tuple[int, int],
) -> tuple[str | None, int | None]:
    """Render the 3D isometric warehouse view with depth-sorted shelves and robots."""
    wh = session.wh
    gw = int(wh.layout["W"])
    gh = int(wh.layout["H"])
    grid = wh.layout["grid"]
    docks = set(wh.layout["docks"])
    homes = set(wh.layout["homes"])
    dock_idx_map = {pos: idx for idx, pos in enumerate(wh.layout["docks"])}

    # Auto-fit isometric diamond bounding box inside viewport
    avail_w = max(120.0, viewport.width - 20.0)
    avail_h = max(120.0, viewport.height - 28.0)
    base_tile_w = min(avail_w / max(1.0, (gw + gh) * 0.5), (avail_h * 2.0) / max(1.0, (gw + gh) * 0.5 + 1.5))
    tile_w = max(16.0, base_tile_w * session.iso_zoom)
    tile_h = tile_w * 0.5
    z_scale = tile_w * 0.45

    # Center bounding box of grid
    total_iso_h = (gw + gh) * (tile_h * 0.5)
    ox = viewport.centerx + (gh - gw) * (tile_w * 0.25) + session.iso_pan[0]
    oy = viewport.y + (viewport.height - total_iso_h) * 0.5 + z_scale * 0.45 + session.iso_pan[1]

    # 1. Floor tiles
    for gy in range(gh):
        for gx in range(gw):
            pos = (gx, gy)
            p_nw = _iso_project(gx, gy, 0.0, tile_w, tile_h, z_scale, ox, oy)
            p_ne = _iso_project(gx + 1, gy, 0.0, tile_w, tile_h, z_scale, ox, oy)
            p_se = _iso_project(gx + 1, gy + 1, 0.0, tile_w, tile_h, z_scale, ox, oy)
            p_sw = _iso_project(gx, gy + 1, 0.0, tile_w, tile_h, z_scale, ox, oy)
            poly = [p_nw, p_ne, p_se, p_sw]

            if pos in docks:
                col = DOCK_BASE
                edge = DOCK_BORDER
            elif pos in homes:
                col = HOME_PAD
                edge = GRID_LINE
            elif grid[gy][gx] == "#":
                col = (28, 35, 45)
                edge = GRID_LINE
            else:
                col = FLOOR_EVEN if (gx + gy) % 2 == 0 else FLOOR_ODD
                edge = GRID_LINE
            pygame.draw.polygon(surface, col, poly)
            pygame.draw.polygon(surface, edge, poly, 1)

            if pos in docks and tile_w >= 28:
                dc = _iso_project(gx + 0.5, gy + 0.5, 0.0, tile_w, tile_h, z_scale, ox, oy)
                draw_text(
                    surface,
                    fonts.get(max(9, int(tile_w * 0.18)), bold=True, mono=True),
                    f"D{dock_idx_map[pos]}",
                    (int(dc[0]), int(dc[1])),
                    (216, 180, 254),
                    anchor="center",
                )

    # 2. Floor pulses (drop-zone flash & pick highlights)
    for p in session.pulses:
        pc = _iso_project(p.gx + 0.5, p.gy + 0.5, 0.04, tile_w, tile_h, z_scale, ox, oy)
        rx = max(6, int(tile_w * (0.35 + (1.0 - p.life) * 0.5)))
        ry = max(3, int(rx * 0.5))
        ring_rect = pygame.Rect(int(pc[0]) - rx, int(pc[1]) - ry, rx * 2, ry * 2)
        pygame.draw.ellipse(surface, lerp_color(FLOOR_EVEN, p.color, p.life), ring_rect, 2)
        if p.label and p.life > 0.2:
            draw_text(
                surface,
                fonts.get(11, bold=True, mono=True),
                p.label,
                (int(pc[0]), int(pc[1] - z_scale * (0.4 + (1.0 - p.life) * 0.5))),
                p.color,
                anchor="center",
            )

    # 3. Planned paths on floor
    if session.show_paths:
        for r in wh.robots:
            if r.trip is None or not r.trip.path:
                continue
            rem = r.trip.path[r.k:]
            if len(rem) < 2:
                continue
            pts = [
                _iso_project(px + 0.5, py + 0.5, 0.06, tile_w, tile_h, z_scale, ox, oy)
                for px, py in rem
            ]
            pygame.draw.lines(surface, lerp_color(BG_APP, robot_color(r.id), 0.6), False, pts, 2)

    # 4. Depth-sorted 3D shelves & smoothly interpolated robots
    draw_queue: list[tuple[float, str, Any]] = []
    for s in wh.shelves:
        draw_queue.append((s.x + s.y, "shelf", s))

    alpha = session.tick_progress
    for r in wh.robots:
        ix = lerp(r.px, r.x, alpha)
        iy = lerp(r.py, r.y, alpha)
        # Slight +0.05 bias so robot on access cell draws cleanly in front of rear shelf
        draw_queue.append((ix + iy + 0.05, "robot", (r, ix, iy)))

    draw_queue.sort(key=lambda item: item[0])

    hovered_tip: str | None = None
    hovered_sku: int | None = None

    for _, kind, obj in draw_queue:
        if kind == "shelf":
            s = obj
            is_sel = s.pid == session.selected_sku
            # Steel rack base
            _draw_iso_prism(
                surface, float(s.x), float(s.y), 0.84, 0.14,
                tile_w, tile_h, z_scale, ox, oy,
                (58, 70, 94), (42, 52, 72), (30, 38, 54),
                outline_col=ACCENT_CYAN if is_sel else (96, 114, 138),
            )
            # Colored 3D cargo block proportional to stock level
            cap = max(1, s.capacity)
            fill_f = (s.avail + s.reserved) / cap
            scol = sku_color(s.pid)
            if s.avail + s.reserved == 0:
                scol = shade_color(scol, 0.35)
            cargo_h = 0.18 + 0.72 * fill_f
            outline = (255, 255, 255) if is_sel else shade_color(scol, 0.45)
            top_face = _draw_iso_prism(
                surface, float(s.x), float(s.y), 0.70, cargo_h,
                tile_w, tile_h, z_scale, ox, oy,
                scol, shade_color(scol, 0.78), shade_color(scol, 0.58), outline_col=outline,
            )
            # 4 steel rack corner uprights
            post_col = (148, 166, 196)
            for px_f, py_f in ((0.08, 0.08), (0.92, 0.08), (0.08, 0.92), (0.92, 0.92)):
                p0 = _iso_project(s.x + px_f, s.y + py_f, 0.12, tile_w, tile_h, z_scale, ox, oy)
                p1 = _iso_project(s.x + px_f, s.y + py_f, 0.96, tile_w, tile_h, z_scale, ox, oy)
                pygame.draw.line(surface, post_col, p0, p1, 2)

            if tile_w >= 18:
                tc = (15, 20, 30) if sum(scol) > 380 else (255, 255, 255)
                top_c = _iso_project(s.x + 0.5, s.y + 0.5, cargo_h, tile_w, tile_h, z_scale, ox, oy)
                draw_text(surface, fonts.get(9, bold=True), f"S{s.id}", (int(top_c[0]), int(top_c[1]) - 4), tc, anchor="center")
                draw_text(surface, fonts.get(8), f"{s.avail}", (int(top_c[0]), int(top_c[1]) + 6), tc, anchor="center")

            cx = sum(pt[0] for pt in top_face) / 4.0
            cy = sum(pt[1] for pt in top_face) / 4.0
            if math.hypot(mouse_pos[0] - cx, mouse_pos[1] - cy) <= tile_w * 0.42:
                hovered_sku = s.pid
                hovered_tip = (
                    f"Shelf S{s.id} (SKU-{s.pid:03d}) | "
                    f"Avail {s.avail} / Res {s.reserved} / Cap {s.capacity}"
                )
        else:
            r, ix, iy = obj
            rc = _iso_project(ix + 0.5, iy + 0.5, 0.25, tile_w, tile_h, z_scale, ox, oy)
            is_idle = r.trip is None
            moving = (not session.paused) and ((r.x, r.y) != (r.px, r.py))
            carry_col = sku_color(r.trip.pid) if (r.carrying > 0 and r.trip is not None) else None
            sprite_sz = max(20.0, tile_w * 0.65)
            draw_robot_sprite(
                surface,
                fonts,
                rc[0],
                rc[1],
                sprite_sz,
                idle=is_idle,
                fdx=float(r.x - r.px),
                fdy=float(r.y - r.py),
                carry_col=carry_col,
                label=f"R{r.id}",
                moving=moving,
                phase=time.monotonic() * 14.0 + r.id * 1.3,
            )
            if tile_w >= 14:
                btxt = f"CPU{r.cpu_rank}:C{r.cpu_thread}"
                bf = fonts.get(10 if tile_w >= 26 else 9, bold=True, mono=True)
                bw = bf.size(btxt)[0] + 10
                by = int(rc[1]) - int(max(28.0, sprite_sz) * 0.78) - 16
                br = pygame.Rect(int(rc[0]) - bw // 2, by, bw, 16)
                bcol = sku_color(r.trip.pid) if r.trip is not None else (24, 34, 52)
                fg = (15, 20, 30) if (r.trip is not None and sum(bcol) > 380) else ((255, 255, 255) if r.trip is not None else (148, 197, 255))
                pygame.draw.rect(surface, bcol, br, border_radius=7)
                pygame.draw.rect(surface, (56, 189, 248) if r.trip is None else (15, 20, 30), br, 1, border_radius=7)
                draw_text(surface, bf, btxt, br.center, fg, anchor="center")
            if math.hypot(mouse_pos[0] - rc[0], mouse_pos[1] - rc[1]) <= max(14.0, tile_w * 0.35):
                hovered_tip = (
                    f"Robot R{r.id} ({r.x},{r.y}) | {_robot_status_text(r)} | "
                    f"Carry {r.carrying} | CPU{r.cpu_rank} C{r.cpu_thread}"
                )

    return hovered_tip, hovered_sku


# ---------------------------------------------------------------------------
# Bottom Benchmark UI (Ranks / Computers, C0..Cn Threads, Utilization, Robots)
# ---------------------------------------------------------------------------


def render_bottom_benchmark_bar(
    surface: pygame.Surface,
    session: SimSession,
    cpu_mon: CpuMonitor,
    fonts: FontCache,
    rect: pygame.Rect,
) -> None:
    """Render live kernel timings, computers/MPI ranks, CPU threads, and robot bindings."""
    draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
    wh = session.wh
    lt = wh.last_timing
    now = time.monotonic()
    local_cores = cpu_mon.poll(now)

    # Top strip: Kernel timings & parallel topology summary
    hdr_h = 34
    hdr_rect = pygame.Rect(rect.x + 12, rect.y + 6, rect.width - 24, hdr_h)

    backend_lbl = (
        "PyEngine (fallback)" if session.using_fallback else session.engine.backend_name
    )
    eff_ranks = max(1, int(lt.get("ranks", session._effective_ranks())))
    eff_threads = max(1, int(lt.get("threads", session.cfg.omp_threads)))

    title_txt = (
        f"BENCHMARK  |  Engine: {backend_lbl}  |  "
        f"Ranks: {eff_ranks} x Threads: {eff_threads} ({session.cfg.omp_schedule})"
    )
    draw_text_clipped(
        surface,
        fonts.get(13, bold=True, mono=True),
        title_txt,
        pygame.Rect(hdr_rect.x, hdr_rect.y, int(hdr_rect.width * 0.52), hdr_h),
        ACCENT_CYAN,
    )

    k1 = float(lt.get("k1", 0.0))
    k3 = float(lt.get("k3", 0.0))
    k4 = float(lt.get("k4", 0.0))
    ktot = float(lt.get("total", 0.0))
    rounds = int(lt.get("rounds", 0))
    timing_txt = (
        f"K1(BFS): {k1:.2f}ms   K3(Auc): {k3:.2f}ms   "
        f"K4(A*+ST): {k4:.2f}ms   Total: {ktot:.2f}ms   Rounds: {rounds}"
    )
    draw_text_clipped(
        surface,
        fonts.get(13, mono=True),
        timing_txt,
        pygame.Rect(
            hdr_rect.x + int(hdr_rect.width * 0.50),
            hdr_rect.y,
            int(hdr_rect.width * 0.50),
            hdr_h,
        ),
        TEXT_PRIMARY,
        align="right",
    )

    pygame.draw.line(
        surface,
        BORDER_SUBTLE,
        (rect.x + 12, hdr_rect.bottom + 2),
        (rect.right - 12, hdr_rect.bottom + 2),
        1,
    )

    # Determine per-(rank, thread) robot assignments from active robots
    assigned_map: dict[tuple[int, int], list[int]] = {}
    for r in wh.robots:
        if r.trip is not None:
            assigned_map.setdefault((r.cpu_rank, r.cpu_thread), []).append(r.id)

    # Build node / rank descriptors
    nodes: list[dict[str, Any]] = []
    if session.cfg.cluster_mode == "cluster" and session.cfg.remote_workers:
        for idx, winfo in enumerate(session.cfg.remote_workers):
            nodes.append(
                {
                    "rank": idx,
                    "title": f"Node {idx}: {winfo.get('host', 'worker')} ({winfo.get('os', '?')}) [{winfo.get('ip')}]",
                    "threads": max(1, min(int(winfo.get("cores", session.cfg.omp_threads)), session.cfg.omp_threads)),
                    "is_local": winfo.get("ip") in ("127.0.0.1", "localhost"),
                }
            )
    else:
        for r_idx in range(eff_ranks):
            nodes.append(
                {
                    "rank": r_idx,
                    "title": f"Rank {r_idx}: {session.hostname} ({session.os_label})",
                    "threads": session.cfg.omp_threads,
                    "is_local": (r_idx == 0),
                }
            )

    cards_area = pygame.Rect(
        rect.x + 12, hdr_rect.bottom + 8, rect.width - 24, max(60, rect.bottom - hdr_rect.bottom - 18)
    )
    n_nodes = max(1, len(nodes))
    gap = 10
    card_w = max(180, (cards_area.width - gap * (n_nodes - 1)) // n_nodes)

    for idx, node in enumerate(nodes):
        cx = cards_area.x + idx * (card_w + gap)
        cw = (cards_area.right - cx) if idx == n_nodes - 1 else card_w
        card_r = pygame.Rect(cx, cards_area.y, cw, cards_area.height)
        draw_panel(surface, card_r, bg=BG_CARD, border=BORDER_SUBTLE, radius=8)

        n_threads = max(1, int(node["threads"]))
        rank_id = int(node["rank"])

        # Compute per-thread utilization % (application simulation load only)
        thread_utils: list[float] = []
        for t_idx in range(n_threads):
            r_list = assigned_map.get((rank_id, t_idx), [])
            if r_list:
                pulse = session.active_thread_activity.get((rank_id, t_idx), 0.0)
                sim_load = min(100.0, len(r_list) * 42.0 + pulse * 48.0)
            else:
                sim_load = 0.0
            thread_utils.append(max(0.0, min(100.0, sim_load)))

        avg_util = sum(thread_utils) / max(1, len(thread_utils))
        draw_text_clipped(
            surface,
            fonts.get(12, bold=True),
            node["title"],
            pygame.Rect(card_r.x + 10, card_r.y + 6, card_r.width - 78, 20),
            TEXT_PRIMARY,
        )
        draw_text(
            surface,
            fonts.get(12, bold=True, mono=True),
            f"{avg_util:4.0f}%",
            (card_r.right - 10, card_r.y + 16),
            ACCENT_GREEN if avg_util < 75 else ACCENT_AMBER,
            anchor="midright",
        )

        # Thread tiles (C0, C1, ...)
        threads_top = card_r.y + 30
        threads_h = max(38, card_r.bottom - threads_top - 8)
        t_gap = 6
        cols = min(n_threads, max(1, (card_r.width - 16) // 78))
        rows = math.ceil(n_threads / cols)
        tile_w = max(48, (card_r.width - 16 - t_gap * (cols - 1)) // cols)
        tile_h = max(32, (threads_h - t_gap * (rows - 1)) // rows)

        for t_idx in range(n_threads):
            col_i = t_idx % cols
            row_i = t_idx // cols
            tx = card_r.x + 8 + col_i * (tile_w + t_gap)
            ty = threads_top + row_i * (tile_h + t_gap)
            if ty + tile_h > card_r.bottom - 4:
                break
            tr = pygame.Rect(tx, ty, tile_w, tile_h)
            util = thread_utils[t_idx]
            r_list = assigned_map.get((rank_id, t_idx), [])
            is_busy = len(r_list) > 0

            draw_panel(
                surface,
                tr,
                bg=BG_INPUT,
                border=ACCENT_CYAN if is_busy else BORDER_SUBTLE,
                radius=6,
            )

            # Top row inside thread tile: C{t_idx} and util%
            draw_text(
                surface,
                fonts.get(11, bold=True, mono=True),
                f"C{t_idx}",
                (tr.x + 6, tr.y + 4),
                ACCENT_CYAN if is_busy else TEXT_MUTED,
            )
            draw_text(
                surface,
                fonts.get(11, mono=True),
                f"{util:3.0f}%",
                (tr.right - 6, tr.y + 4),
                TEXT_PRIMARY,
                anchor="topright",
            )

            # Mini utilization bar
            bar_y = tr.y + 20
            bar_r = pygame.Rect(tr.x + 6, bar_y, max(12, tr.width - 12), 5)
            pygame.draw.rect(surface, BG_CARD, bar_r, border_radius=2)
            fill_w = int(bar_r.width * (util / 100.0))
            if fill_w > 0:
                bar_col = ACCENT_GREEN if util < 65 else (ACCENT_AMBER if util < 88 else ACCENT_RED)
                pygame.draw.rect(
                    surface,
                    bar_col,
                    pygame.Rect(bar_r.x, bar_r.y, fill_w, bar_r.height),
                    border_radius=2,
                )

            # Assigned robot tags (R0, R1, ...)
            if tr.height >= 40:
                tag_y = bar_r.bottom + 4
                if r_list:
                    rx = tr.x + 6
                    for rid in r_list:
                        r_txt = f"R{rid}"
                        rw = max(24, fonts.get(10, bold=True, mono=True).size(r_txt)[0] + 8)
                        if rx + rw > tr.right - 4:
                            draw_text(
                                surface,
                                fonts.get(10, mono=True),
                                "+",
                                (rx, tag_y),
                                TEXT_MUTED,
                            )
                            break
                        badge = pygame.Rect(rx, tag_y, rw, 15)
                        rc = robot_color(rid)
                        pygame.draw.rect(surface, rc, badge, border_radius=3)
                        draw_text(
                            surface,
                            fonts.get(10, bold=True, mono=True),
                            r_txt,
                            badge.center,
                            BG_APP,
                            anchor="center",
                        )
                        rx += rw + 3
                else:
                    draw_text(
                        surface,
                        fonts.get(10, mono=True),
                        "idle",
                        (tr.x + 6, tag_y + 1),
                        TEXT_DIM,
                    )


# ---------------------------------------------------------------------------
# Main Simulation View (Toolbar + Viewport + Right Sidebar + Benchmark Bar)
# ---------------------------------------------------------------------------


def render_simulation_view(
    surface: pygame.Surface,
    session: SimSession,
    cpu_mon: CpuMonitor,
    hits: HitRegistry,
    fonts: FontCache,
    mouse_pos: tuple[int, int],
    on_back_to_setup: Callable[[], None],
    on_reset_sim: Callable[[], None],
) -> tuple[pygame.Rect, int | None]:
    """Render the complete live simulation workspace and return ``(map_rect, hovered_sku)``."""
    surface.fill(BG_APP)
    w, h = surface.get_size()
    pad = 12
    wh = session.wh

    # 1. Reference Top Header Bar (Title + Engine Pill + Setup/Reset + Tick)
    toolbar_r = pygame.Rect(0, 0, w, 48)
    pygame.draw.rect(surface, BG_PANEL, toolbar_r)
    pygame.draw.line(surface, BORDER_SUBTLE, (0, 48), (w, 48), 1)

    draw_text(surface, fonts.get(16, bold=True), "PARALLEL WAREHOUSE", (18, 14), TEXT_PRIMARY)
    pill_w = min(280, max(170, int(w * 0.20)))
    eng_pill = pygame.Rect(216, 11, pill_w, 26)
    pygame.draw.rect(surface, BG_CARD, eng_pill, border_radius=13)
    pygame.draw.rect(surface, BORDER_SUBTLE, eng_pill, 1, border_radius=13)
    eng_lbl = f"{session.engine.backend_name} ({session._effective_ranks()}r x {session.cfg.omp_threads}t)"
    draw_text_clipped(surface, fonts.get(12, bold=True), eng_lbl, eng_pill.inflate(-14, 0), ACCENT_CYAN, align="center")

    tx = eng_pill.right + 14
    ui_button(surface, hits, fonts, pygame.Rect(tx, 9, 74, 30), "< Setup", on_back_to_setup, mouse_pos, font_size=12)
    tx += 82
    ui_button(surface, hits, fonts, pygame.Rect(tx, 9, 64, 30), "Reset", on_reset_sim, mouse_pos, font_size=12)
    tx += 72

    db_tag = f"DB #{session.logger.run_id}" if session.logger else "DB Off"
    info_txt = f"Tick {wh.tick}  |  {wh.layout['W']}x{wh.layout['H']}  |  {db_tag}"
    if w - tx > 120:
        draw_text_clipped(
            surface,
            fonts.get(12, bold=True, mono=True),
            info_txt,
            pygame.Rect(tx + 6, 0, w - tx - 22, 48),
            TEXT_MUTED,
            align="right",
        )

    # 2. Layout: Right Sidebar (full height below header) + Left (Map + Benchmark + Control Bar)
    sidebar_w = max(270, min(320, int(w * 0.23)))
    left_w = w - 3 * pad - sidebar_w
    side_r = pygame.Rect(pad + left_w + pad, 48 + 10, sidebar_w, h - 48 - 10 - pad)

    ctrl_h = 44
    ctrl_r = pygame.Rect(pad, h - pad - ctrl_h, left_w, ctrl_h)
    bench_h = max(148, min(188, int(h * 0.22)))
    bench_r = pygame.Rect(pad, ctrl_r.top - 8 - bench_h, left_w, bench_h)
    mid_top = 48 + 10
    mid_h = max(200, bench_r.top - mid_top - 8)
    map_r = pygame.Rect(pad, mid_top, left_w, mid_h)

    render_bottom_benchmark_bar(surface, session, cpu_mon, fonts, bench_r)

    # Bottom Control Bar (Pause, Step, 2D/3D, Paths, Speed, Robot Count)
    draw_panel(surface, ctrl_r, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
    cx = ctrl_r.x + 10
    cy = ctrl_r.y + 7
    bh = 30
    ui_button(
        surface, hits, fonts, pygame.Rect(cx, cy, 68, bh),
        "Play" if session.paused else "Pause",
        lambda: setattr(session, "paused", not session.paused),
        mouse_pos, active=session.paused, accent=session.paused, font_size=12,
    )
    cx += 74
    ui_button(
        surface, hits, fonts, pygame.Rect(cx, cy, 52, bh),
        "Step",
        lambda: (setattr(session, "paused", True), session.advance_tick()),
        mouse_pos, font_size=12,
    )
    cx += 58
    ui_button(
        surface, hits, fonts, pygame.Rect(cx, cy, 58, bh),
        "Paths",
        lambda: setattr(session, "show_paths", not session.show_paths),
        mouse_pos, active=session.show_paths, font_size=11,
    )
    cx += 64
    ui_segmented(
        surface, hits, fonts, pygame.Rect(cx, cy, 144, bh),
        [("1x", 2.0), ("2x", 4.0), ("4x", 8.0), ("8x", 14.0)],
        session.ticks_per_sec,
        lambda v: setattr(session, "ticks_per_sec", float(v)),
        mouse_pos, font_size=11, gap=3,
    )
    cx += 152
    if ctrl_r.right - cx > 100:
        busy = wh.busy_count()
        stat_txt = f"Robots: {len(wh.robots)} (Busy {busy} / Idle {len(wh.robots) - busy})"
        draw_text_clipped(
            surface, fonts.get(12, bold=True), stat_txt,
            pygame.Rect(cx, ctrl_r.y, ctrl_r.right - cx - 12, ctrl_r.height),
            TEXT_PRIMARY, align="right",
        )

    draw_panel(surface, map_r, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
    prev_clip = surface.get_clip()
    surface.set_clip(map_r.inflate(-4, -4))
    hover_tip, hovered_sku = render_map_3d_iso(
        surface, session, fonts, map_r, mouse_pos
    )
    surface.set_clip(prev_clip)

    # Map overlay camera controls / toast / tooltip
    ui_button(
        surface, hits, fonts,
        pygame.Rect(map_r.right - 160, map_r.y + 8, 28, 26),
        "-",
        lambda: setattr(session, "iso_zoom", max(0.45, session.iso_zoom / 1.15)),
        mouse_pos, font_size=13, radius=5,
    )
    ui_button(
        surface, hits, fonts,
        pygame.Rect(map_r.right - 128, map_r.y + 8, 28, 26),
        "+",
        lambda: setattr(session, "iso_zoom", min(2.5, session.iso_zoom * 1.15)),
        mouse_pos, font_size=13, radius=5,
    )
    ui_button(
        surface, hits, fonts,
        pygame.Rect(map_r.right - 96, map_r.y + 8, 86, 26),
        "Reset Cam",
        lambda: (setattr(session, "iso_zoom", 1.0), session.iso_pan.__setitem__(0, 0.0), session.iso_pan.__setitem__(1, 0.0)),
        mouse_pos, font_size=11, radius=5,
    )

    if time.monotonic() < session.status_until and session.status_message:
        toast_r = pygame.Rect(map_r.x + 10, map_r.y + 10, min(360, map_r.width - 20), 26)
        draw_panel(surface, toast_r, bg=BG_CARD, border=session.status_color, radius=6)
        draw_text_clipped(
            surface, fonts.get(12, bold=True), session.status_message,
            toast_r.inflate(-14, 0), session.status_color,
        )

    if hover_tip and map_r.collidepoint(mouse_pos):
        tip_r = pygame.Rect(map_r.x + 10, map_r.bottom - 30, map_r.width - 20, 22)
        draw_panel(surface, tip_r, bg=BG_INPUT, border=BORDER_SUBTLE, radius=5)
        draw_text_clipped(
            surface, fonts.get(12, mono=True), hover_tip, tip_r.inflate(-12, 0), TEXT_PRIMARY
        )

    # 4. Right Sidebar: Stock Conservation + Order Controls + Request Feed
    _render_sidebar(surface, session, hits, fonts, side_r, mouse_pos)

    return map_r, hovered_sku


def _render_sidebar(
    surface: pygame.Surface,
    session: SimSession,
    hits: HitRegistry,
    fonts: FontCache,
    rect: pygame.Rect,
    mouse_pos: tuple[int, int],
) -> None:
    """Render inventory summary, order submission controls, and request feed."""
    draw_panel(surface, rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
    wh = session.wh
    pad = 14
    cx = rect.x + pad
    cw = rect.width - 2 * pad
    y = rect.y + 12

    # Section 1: Inventory Conservation Summary
    summary = wh.stock_summary()
    draw_text(surface, fonts.get(14, bold=True), "Inventory Conservation", (cx, y), TEXT_PRIMARY)
    y += 22

    bar_r = pygame.Rect(cx, y, cw, 12)
    pygame.draw.rect(surface, BG_INPUT, bar_r, border_radius=4)
    init_total = max(1, summary["initial"])
    segs = [
        (summary["avail"], ACCENT_GREEN),
        (summary["reserved"], ACCENT_AMBER),
        (summary["carrying"], ACCENT_CYAN),
        (summary["delivered"], ACCENT_INDIGO),
    ]
    bx = bar_r.x
    for val, col in segs:
        sw = int(bar_r.width * (val / init_total))
        if sw > 0:
            pygame.draw.rect(
                surface, col, pygame.Rect(bx, bar_r.y, min(bar_r.right - bx, sw), bar_r.height)
            )
            bx += sw
    y += 18

    stat_txt = (
        f"Avail {summary['avail']}  Res {summary['reserved']}  "
        f"Carry {summary['carrying']}  Deliv {summary['delivered']}/{summary['initial']}"
    )
    draw_text_clipped(
        surface, fonts.get(11, mono=True), stat_txt, pygame.Rect(cx, y, cw, 18), TEXT_MUTED
    )
    y += 26

    pygame.draw.line(surface, BORDER_SUBTLE, (cx, y), (cx + cw, y), 1)
    y += 10

    # Section 2: Submit Request Card
    draw_text(surface, fonts.get(14, bold=True), "Dispatch Order", (cx, y), TEXT_PRIMARY)
    y += 24

    n_skus = max(1, len(wh.products))
    sku_avail = wh.available_stock(session.selected_sku)
    ui_stepper(
        surface, hits, fonts, pygame.Rect(cx, y, cw, 30),
        f"SKU (av:{sku_avail})", f"SKU-{session.selected_sku:03d}",
        lambda: setattr(session, "selected_sku", (session.selected_sku - 1) % n_skus),
        lambda: setattr(session, "selected_sku", (session.selected_sku + 1) % n_skus),
        mouse_pos, label_width=int(cw * 0.44),
    )
    y += 38

    ui_stepper(
        surface, hits, fonts, pygame.Rect(cx, y, cw, 30),
        "Quantity", str(session.order_qty),
        lambda: setattr(session, "order_qty", max(1, session.order_qty - 1)),
        lambda: setattr(session, "order_qty", min(20, session.order_qty + 1)),
        mouse_pos,
        can_dec=session.order_qty > 1,
        can_inc=session.order_qty < 20,
        label_width=int(cw * 0.44),
    )
    y += 40

    btn_w = (cw - 8) // 2
    ui_button(
        surface, hits, fonts, pygame.Rect(cx, y, btn_w, 32),
        "Submit Order",
        lambda: session.submit_order(session.selected_sku, session.order_qty),
        mouse_pos, accent=True, font_size=13,
    )
    ui_button(
        surface, hits, fonts, pygame.Rect(cx + btn_w + 8, y, cw - btn_w - 8, 32),
        "+5 Burst Orders",
        lambda: session.submit_burst(5),
        mouse_pos, font_size=13,
    )
    y += 44

    pygame.draw.line(surface, BORDER_SUBTLE, (cx, y), (cx + cw, y), 1)
    y += 10

    # Section 3: Live Requests List
    pending_trips = len(wh.pending)
    draw_text_clipped(
        surface,
        fonts.get(14, bold=True),
        f"Requests ({len(wh.requests)})  |  Queue: {pending_trips}",
        pygame.Rect(cx, y, cw, 20),
        TEXT_PRIMARY,
    )
    y += 24

    feed_r = pygame.Rect(cx, y, cw, max(40, rect.bottom - y - 12))
    draw_panel(surface, feed_r, bg=BG_INPUT, border=BORDER_SUBTLE, radius=8)

    if not wh.requests:
        draw_text_clipped(
            surface,
            fonts.get(12),
            "Submit an order or burst to start",
            feed_r.inflate(-14, 0),
            TEXT_DIM,
            align="center",
        )
        return

    ry = feed_r.y + 6
    row_h = 26
    for req in reversed(wh.requests):
        if ry + row_h > feed_r.bottom - 4:
            break
        rr = pygame.Rect(feed_r.x + 6, ry, feed_r.width - 12, row_h)
        draw_panel(surface, rr, bg=BG_CARD, border=BORDER_SUBTLE, radius=5)

        st_col = {
            "PENDING": ACCENT_AMBER,
            "IN_PROGRESS": ACCENT_CYAN,
            "COMPLETED": ACCENT_GREEN,
            "REJECTED": ACCENT_RED,
        }.get(req.status, TEXT_MUTED)

        left_txt = f"#{req.id} SKU-{req.pid:03d} x{req.qty}"
        right_txt = (
            f"{req.delivered}/{req.qty}" if not req.is_rejected else "REJ"
        )
        draw_text_clipped(
            surface,
            fonts.get(11, mono=True),
            left_txt,
            pygame.Rect(rr.x + 6, rr.y, rr.width - 96, rr.height),
            TEXT_PRIMARY,
        )
        draw_text(
            surface,
            fonts.get(11, bold=True, mono=True),
            f"{req.status[:4]} {right_txt}",
            (rr.right - 6, rr.centery),
            st_col,
            anchor="midright",
        )
        ry += row_h + 4


# ---------------------------------------------------------------------------
# Side-by-Side Serial vs Parallel Comparison View
# ---------------------------------------------------------------------------


def _count_robot_differences(serial_sess: SimSession, parallel_sess: SimSession) -> int:
    """Count how many robots currently differ in position or assigned task."""
    diffs = 0
    for sr, pr in zip(serial_sess.wh.robots, parallel_sess.wh.robots):
        s_tid = sr.trip.id if sr.trip is not None else None
        p_tid = pr.trip.id if pr.trip is not None else None
        if (sr.x, sr.y) != (pr.x, pr.y) or s_tid != p_tid:
            diffs += 1
    return diffs


def _render_compare_pane(
    surface: pygame.Surface,
    sess: SimSession,
    title: str,
    accent: tuple[int, int, int],
    fonts: FontCache,
    pane_rect: pygame.Rect,
    mouse_pos: tuple[int, int],
) -> tuple[pygame.Rect, str | None]:
    """Render one half (Serial or Parallel) of the side-by-side propagation view."""
    draw_panel(surface, pane_rect, bg=BG_PANEL, border=accent if sess.finished else BORDER_SUBTLE, radius=10)

    hdr_h = 34
    hdr_r = pygame.Rect(pane_rect.x + 1, pane_rect.y + 1, pane_rect.width - 2, hdr_h)
    pygame.draw.rect(surface, BG_CARD, hdr_r, border_top_left_radius=9, border_top_right_radius=9)
    pygame.draw.line(surface, BORDER_SUBTLE, (hdr_r.x, hdr_r.bottom), (hdr_r.right, hdr_r.bottom), 1)

    wh = sess.wh
    summary = wh.stock_summary()
    deliv = summary["delivered"]
    total_target = summary["reserved"] + summary["carrying"] + summary["delivered"]
    status_tag = "DONE" if sess.finished else f"Tick {wh.tick}"

    draw_text(surface, fonts.get(13, bold=True), title, (hdr_r.x + 12, hdr_r.y + 9), accent)
    meta_txt = (
        f"{status_tag}  |  Deliv {deliv}/{max(1, total_target)}  |  "
        f"Plan {sess.cum_total_ms:.2f} ms"
    )
    draw_text_clipped(
        surface,
        fonts.get(12, bold=True, mono=True),
        meta_txt,
        pygame.Rect(hdr_r.x + 170, hdr_r.y, hdr_r.width - 182, hdr_h),
        ACCENT_GREEN if sess.finished else TEXT_PRIMARY,
        align="right",
    )

    map_r = pygame.Rect(
        pane_rect.x + 4,
        hdr_r.bottom + 2,
        pane_rect.width - 8,
        max(80, pane_rect.bottom - hdr_r.bottom - 6),
    )
    prev_clip = surface.get_clip()
    surface.set_clip(map_r)
    hover_tip, _ = render_map_3d_iso(surface, sess, fonts, map_r, mouse_pos)
    surface.set_clip(prev_clip)

    if hover_tip and map_r.collidepoint(mouse_pos):
        tip_r = pygame.Rect(map_r.x + 8, map_r.bottom - 24, map_r.width - 16, 20)
        draw_panel(surface, tip_r, bg=BG_INPUT, border=BORDER_SUBTLE, radius=4)
        draw_text_clipped(
            surface, fonts.get(11, mono=True), hover_tip, tip_r.inflate(-10, 0), TEXT_PRIMARY
        )

    return map_r, hover_tip


def _render_compare_bottom_bar(
    surface: pygame.Surface,
    cmp_sess: CompareSession,
    fonts: FontCache,
    bar_rect: pygame.Rect,
) -> None:
    """Render live kernel timings, thread utilization, and live speedup delta."""
    draw_panel(surface, bar_rect, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
    pad = 12
    gap = 12
    col_w = (bar_rect.width - 2 * pad - 2 * gap) // 3
    left_r = pygame.Rect(bar_rect.x + pad, bar_rect.y + 10, col_w, bar_rect.height - 20)
    mid_r = pygame.Rect(left_r.right + gap, bar_rect.y + 10, col_w, bar_rect.height - 20)
    right_r = pygame.Rect(mid_r.right + gap, bar_rect.y + 10, bar_rect.right - pad - (mid_r.right + gap), bar_rect.height - 20)

    def _draw_side_card(r: pygame.Rect, sess: SimSession, label: str, accent: tuple[int, int, int], threads: int) -> None:
        draw_panel(surface, r, bg=BG_CARD, border=BORDER_SUBTLE, radius=8)
        x = r.x + 12
        y = r.y + 8
        cw = r.width - 24
        draw_text_clipped(
            surface, fonts.get(13, bold=True),
            f"{label} ({sess.engine.backend_name})",
            pygame.Rect(x, y, cw, 18), accent,
        )
        y += 22
        draw_text_clipped(
            surface, fonts.get(11, mono=True),
            f"Plan Calls: {sess.plan_calls}  |  Steps: {sess.total_robot_steps}",
            pygame.Rect(x, y, cw, 16), TEXT_MUTED,
        )
        y += 18
        draw_text_clipped(
            surface, fonts.get(11, mono=True),
            f"K1 BFS: {sess.cum_k1_ms:.2f}  K3 Auc: {sess.cum_k3_ms:.2f}  K4 A*: {sess.cum_k4_ms:.2f} ms",
            pygame.Rect(x, y, cw, 16), TEXT_PRIMARY,
        )
        y += 20
        # Thread pills (wrap into 2 rows if > 8 threads so all cores are visible)
        n_show = min(16, max(1, threads))
        cols = 8 if n_show > 8 else n_show
        rows_cnt = 2 if n_show > 8 else 1
        pill_gap = 4
        avail_h = max(20, r.bottom - y - 6)
        pill_h = min(30, max(14, (avail_h - (rows_cnt - 1) * 3) // rows_cnt))
        pill_w = max(20, (cw - (cols - 1) * pill_gap) // cols)
        for t_idx in range(n_show):
            row_i = t_idx // cols
            col_i = t_idx % cols
            pr = pygame.Rect(
                x + col_i * (pill_w + pill_gap),
                y + row_i * (pill_h + 3),
                pill_w,
                pill_h,
            )
            act = sess.active_thread_activity.get((0, t_idx), 0.0)
            col = lerp_color(BG_INPUT, accent, min(1.0, act))
            pygame.draw.rect(surface, col, pr, border_radius=4)
            pygame.draw.rect(surface, BORDER_SUBTLE, pr, width=1, border_radius=4)
            draw_text(
                surface, fonts.get(9 if n_show > 8 else 10, bold=True, mono=True),
                f"C{t_idx}", pr.center, TEXT_PRIMARY, anchor="center",
            )

    _draw_side_card(left_r, cmp_sess.serial, "Serial 1T", ACCENT_AMBER, 1)
    _draw_side_card(right_r, cmp_sess.parallel, f"Parallel {cmp_sess.ccfg.omp_threads}T", ACCENT_CYAN, cmp_sess.ccfg.omp_threads)

    # Center: Live Difference & Speedup (based on execution ticks & throughput)
    draw_panel(surface, mid_r, bg=BG_CARD, border=BORDER_SUBTLE, radius=8)
    mx = mid_r.x + 12
    my = mid_r.y + 8
    mcw = mid_r.width - 24
    s_ticks = cmp_sess.serial.finish_tick or cmp_sess.serial.wh.tick
    p_ticks = cmp_sess.parallel.finish_tick or cmp_sess.parallel.wh.tick
    s_done = sum(1 for r in cmp_sess.serial.wh.requests if r.is_completed)
    p_done = sum(1 for r in cmp_sess.parallel.wh.requests if r.is_completed)
    total_reqs = max(1, len(cmp_sess.orders))

    if cmp_sess.both_done:
        speedup = s_ticks / max(1, p_ticks)
        saved_pct = ((s_ticks - p_ticks) / max(1, s_ticks)) * 100.0
        live_lbl = f"Speedup: {speedup:.2f}x Faster  ({p_ticks} vs {s_ticks} ticks)"
    elif cmp_sess.parallel.finished:
        est_s_ticks = max(s_ticks, int(round((s_ticks / max(1, s_done)) * total_reqs))) if s_done > 0 else max(s_ticks, p_ticks)
        speedup = est_s_ticks / max(1, p_ticks)
        live_lbl = f"Parallel FINISHED in {p_ticks}t! (Serial {s_done}/{total_reqs})"
    elif s_done > 0 and p_done > 0:
        s_rate = s_ticks / s_done
        p_rate = p_ticks / p_done
        speedup = s_rate / max(0.01, p_rate)
        live_lbl = f"Live Speedup: {speedup:.2f}x  ({p_done}/{total_reqs} vs {s_done}/{total_reqs} done)"
    else:
        speedup = 1.0
        live_lbl = f"Running...  Serial {s_done}/{total_reqs} | Parallel {p_done}/{total_reqs}"

    diffs = _count_robot_differences(cmp_sess.serial, cmp_sess.parallel)

    draw_text_clipped(
        surface, fonts.get(13, bold=True),
        live_lbl,
        pygame.Rect(mx, my, mcw, 18),
        ACCENT_GREEN if speedup >= 1.0 else ACCENT_AMBER,
    )
    my += 22

    # Horizontal comparison bars (Simulation Ticks — lower is faster)
    max_t = max(1, s_ticks, p_ticks)
    for lbl, val, col in (("Serial  ", s_ticks, ACCENT_AMBER), ("Parallel", p_ticks, ACCENT_CYAN)):
        draw_text(surface, fonts.get(11, mono=True), f"{lbl} {val:5d} t", (mx, my), TEXT_MUTED)
        bar_x = mx + 122
        bar_w = max(40, mcw - 122)
        bg_bar = pygame.Rect(bar_x, my + 2, bar_w, 12)
        pygame.draw.rect(surface, BG_INPUT, bg_bar, border_radius=3)
        fill_w = int(bar_w * min(1.0, val / max_t))
        if fill_w > 0:
            pygame.draw.rect(surface, col, pygame.Rect(bar_x, my + 2, fill_w, 12), border_radius=3)
        my += 20

    s_ms = cmp_sess.serial.cum_total_ms
    p_ms = cmp_sess.parallel.cum_total_ms
    diff_txt = f"Plan CPU: {s_ms:.2f}ms vs {p_ms:.2f}ms  |  Robot Diffs: {diffs}"
    draw_text_clipped(
        surface, fonts.get(11, mono=True), diff_txt,
        pygame.Rect(mx, my + 2, mcw, 16), TEXT_PRIMARY,
    )


def _render_compare_summary_modal(
    surface: pygame.Surface,
    cmp_sess: CompareSession,
    hits: HitRegistry,
    fonts: FontCache,
    mouse_pos: tuple[int, int],
    on_close_modal: Callable[[], None],
    on_customize: Callable[[], None],
    on_rerun: Callable[[], None],
    on_setup: Callable[[], None],
) -> None:
    """Render the final Serial vs Parallel comparison report & chart overlay."""
    w, h = surface.get_size()
    dim = pygame.Surface((w, h), pygame.SRCALPHA)
    dim.fill((6, 10, 18, 195))
    surface.blit(dim, (0, 0))

    mw = min(960, w - 48)
    mh = min(610, h - 44)
    mr = pygame.Rect((w - mw) // 2, (h - mh) // 2, mw, mh)
    draw_panel(surface, mr, bg=BG_PANEL, border=ACCENT_CYAN, radius=14)

    s = cmp_sess.serial
    p = cmp_sess.parallel
    s_ms = s.cum_total_ms
    p_ms = p.cum_total_ms
    s_ticks = s.finish_tick or s.wh.tick
    p_ticks = p.finish_tick or p.wh.tick
    speedup = s_ticks / max(1, p_ticks)
    saved_pct = ((s_ticks - p_ticks) / max(1, s_ticks) * 100.0) if s_ticks > 0 else 0.0
    threads = max(1, cmp_sess.ccfg.omp_threads)
    eff_pct = (speedup / threads) * 100.0

    # Banner
    pad = 20
    banner = pygame.Rect(mr.x + pad, mr.y + 16, mw - 2 * pad, 56)
    draw_panel(surface, banner, bg=BG_CARD, border=ACCENT_GREEN if speedup >= 1.0 else ACCENT_AMBER, radius=10)
    if speedup >= 1.0:
        headline = f"Comparison Complete — Parallel is {speedup:.2f}x Faster ({p_ticks} vs {s_ticks} ticks, {saved_pct:.1f}% Fewer Ticks)"
        hcol = ACCENT_GREEN
    else:
        headline = f"Comparison Complete — Serial vs Parallel ({speedup:.2f}x)"
        hcol = ACCENT_AMBER
    draw_text_clipped(
        surface, fonts.get(18, bold=True), headline,
        pygame.Rect(banner.x + 16, banner.y + 8, banner.width - 32, 24), hcol,
    )
    sub = (
        f"Workload: {cmp_sess.ccfg.n_shelves} shelves, {cmp_sess.ccfg.n_robots} robots, "
        f"{len(cmp_sess.orders)} orders (seed={cmp_sess.ccfg.seed})  |  "
        f"Serial: {s.engine.backend_name} (1T) vs Parallel: {p.engine.backend_name} ({threads}T)"
    )
    draw_text_clipped(
        surface, fonts.get(12, mono=True), sub,
        pygame.Rect(banner.x + 16, banner.y + 33, banner.width - 32, 18), TEXT_MUTED,
    )

    # Body: Left Table + Right Chart
    body_top = banner.bottom + 14
    body_h = mr.bottom - 74 - body_top
    gap = 16
    left_w = int((mw - 2 * pad - gap) * 0.54)
    right_w = mw - 2 * pad - gap - left_w
    table_r = pygame.Rect(mr.x + pad, body_top, left_w, body_h)
    chart_r = pygame.Rect(table_r.right + gap, body_top, right_w, body_h)

    draw_panel(surface, table_r, bg=BG_CARD, border=BORDER_SUBTLE, radius=10)
    draw_panel(surface, chart_r, bg=BG_CARD, border=BORDER_SUBTLE, radius=10)

    # Metrics Table
    tx = table_r.x + 14
    ty = table_r.y + 12
    cw = table_r.width - 28
    c0, c1, c2, c3 = tx, tx + int(cw * 0.42), tx + int(cw * 0.61), tx + int(cw * 0.80)
    draw_text(surface, fonts.get(12, bold=True), "Metric", (c0, ty), TEXT_MUTED)
    draw_text(surface, fonts.get(12, bold=True), "Serial", (c1, ty), ACCENT_AMBER)
    draw_text(surface, fonts.get(12, bold=True), "Parallel", (c2, ty), ACCENT_CYAN)
    draw_text(surface, fonts.get(12, bold=True), "Diff / Speedup", (c3, ty), ACCENT_GREEN)
    ty += 22
    pygame.draw.line(surface, BORDER_SUBTLE, (tx, ty), (tx + cw, ty), 1)
    ty += 6

    def _spd(a: float, b: float) -> str:
        return f"{(a / b):.2f}x" if b > 1e-6 else "—"

    s_avg = s_ms / max(1, s.plan_calls)
    p_avg = p_ms / max(1, p.plan_calls)
    s_sum = s.wh.stock_summary()
    p_sum = p.wh.stock_summary()
    rows = [
        ("Total Plan Time", f"{s_ms:.2f} ms", f"{p_ms:.2f} ms", _spd(s_ms, p_ms)),
        ("K1 BFS Kernel", f"{s.cum_k1_ms:.2f} ms", f"{p.cum_k1_ms:.2f} ms", _spd(s.cum_k1_ms, p.cum_k1_ms)),
        ("K3 Auction Kernel", f"{s.cum_k3_ms:.2f} ms", f"{p.cum_k3_ms:.2f} ms", _spd(s.cum_k3_ms, p.cum_k3_ms)),
        ("K4 A* + Conflict", f"{s.cum_k4_ms:.2f} ms", f"{p.cum_k4_ms:.2f} ms", _spd(s.cum_k4_ms, p.cum_k4_ms)),
        ("Avg / Peak Call", f"{s_avg:.2f}/{s.peak_total_ms:.1f}", f"{p_avg:.2f}/{p.peak_total_ms:.1f}", _spd(s_avg, p_avg)),
        ("Ticks to Finish", f"{s.finish_tick or s.wh.tick}", f"{p.finish_tick or p.wh.tick}", f"{(p.finish_tick or p.wh.tick) - (s.finish_tick or s.wh.tick):+d}"),
        ("Robot Steps", f"{s.total_robot_steps}", f"{p.total_robot_steps}", f"{p.total_robot_steps - s.total_robot_steps:+d}"),
        ("Delivered Stock", f"{s_sum['delivered']}/{s_sum['initial']}", f"{p_sum['delivered']}/{p_sum['initial']}", "CONSERVED" if s_sum["delivered"] == p_sum["delivered"] else "DIFF"),
        ("Parallel Efficiency", "100.0%", f"{eff_pct:.1f}%", f"{threads}T"),
    ]
    row_h = max(24, (table_r.bottom - ty - 10) // len(rows))
    for i, (mname, sv, pv, dv) in enumerate(rows):
        if i % 2 == 0:
            pygame.draw.rect(surface, BG_INPUT, pygame.Rect(tx - 4, ty - 2, cw + 8, row_h - 2), border_radius=4)
        draw_text(surface, fonts.get(12), mname, (c0, ty + 2), TEXT_PRIMARY)
        draw_text(surface, fonts.get(12, mono=True), sv, (c1, ty + 2), TEXT_PRIMARY)
        draw_text(surface, fonts.get(12, mono=True), pv, (c2, ty + 2), TEXT_PRIMARY)
        draw_text(surface, fonts.get(12, bold=True, mono=True), dv, (c3, ty + 2), ACCENT_GREEN if "x" in dv or dv == "CONSERVED" else TEXT_MUTED)
        ty += row_h

    # Grouped Bar Chart in Right Panel
    cx = chart_r.x + 16
    cy = chart_r.y + 12
    draw_text(surface, fonts.get(14, bold=True), "Kernel Time Comparison (ms)", (cx, cy), TEXT_PRIMARY)
    # Legend
    pygame.draw.rect(surface, ACCENT_AMBER, pygame.Rect(cx, cy + 24, 12, 12), border_radius=2)
    draw_text(surface, fonts.get(11), "Serial (1T)", (cx + 18, cy + 23), TEXT_MUTED)
    pygame.draw.rect(surface, ACCENT_CYAN, pygame.Rect(cx + 100, cy + 24, 12, 12), border_radius=2)
    draw_text(surface, fonts.get(11), f"Parallel ({threads}T)", (cx + 118, cy + 23), TEXT_MUTED)

    plot_r = pygame.Rect(cx, cy + 48, chart_r.width - 32, chart_r.height - 86)
    pygame.draw.rect(surface, BG_INPUT, plot_r, border_radius=8)
    groups = [
        ("K1 BFS", s.cum_k1_ms, p.cum_k1_ms),
        ("K3 Auc", s.cum_k3_ms, p.cum_k3_ms),
        ("K4 A*", s.cum_k4_ms, p.cum_k4_ms),
        ("Total", s_ms, p_ms),
    ]
    max_val = max(0.01, max(max(a, b) for _, a, b in groups))
    gw = plot_r.width // len(groups)
    bar_area_h = plot_r.height - 46
    base_y = plot_r.bottom - 26
    pygame.draw.line(surface, BORDER_SUBTLE, (plot_r.x + 10, base_y), (plot_r.right - 10, base_y), 1)
    for idx, (gname, sv, pv) in enumerate(groups):
        gx = plot_r.x + idx * gw + gw // 2
        bw = max(16, min(28, gw // 4))
        sh = int(bar_area_h * (sv / max_val))
        ph = int(bar_area_h * (pv / max_val))
        sr_bar = pygame.Rect(gx - bw - 3, base_y - max(2, sh), bw, max(2, sh))
        pr_bar = pygame.Rect(gx + 3, base_y - max(2, ph), bw, max(2, ph))
        pygame.draw.rect(surface, ACCENT_AMBER, sr_bar, border_top_left_radius=3, border_top_right_radius=3)
        pygame.draw.rect(surface, ACCENT_CYAN, pr_bar, border_top_left_radius=3, border_top_right_radius=3)
        draw_text(surface, fonts.get(11, bold=True), gname, (gx, base_y + 12), TEXT_PRIMARY, anchor="center")
        draw_text(surface, fonts.get(9, mono=True), f"{sv:.1f}", (sr_bar.centerx, sr_bar.y - 8), ACCENT_AMBER, anchor="center")
        draw_text(surface, fonts.get(9, mono=True), f"{pv:.1f}", (pr_bar.centerx, pr_bar.y - 8), ACCENT_CYAN, anchor="center")

    # Bottom action buttons
    by = mr.bottom - 56
    btns = [
        ("Inspect Maps", on_close_modal, False),
        ("Customize Test", on_customize, False),
        ("Re-Run", on_rerun, True),
        ("Back to Setup", on_setup, False),
    ]
    bw = 155
    bgap = 14
    total_bw = len(btns) * bw + (len(btns) - 1) * bgap
    bx = mr.x + (mw - total_bw) // 2
    for label, cb, is_acc in btns:
        ui_button(surface, hits, fonts, pygame.Rect(bx, by, bw, 38), label, cb, mouse_pos, accent=is_acc, font_size=13)
        bx += bw + bgap


def render_compare_view(
    surface: pygame.Surface,
    cmp_sess: CompareSession,
    hits: HitRegistry,
    fonts: FontCache,
    mouse_pos: tuple[int, int],
    on_back_to_setup: Callable[[], None],
    on_customize: Callable[[], None],
    on_rerun: Callable[[], None],
) -> tuple[pygame.Rect, pygame.Rect]:
    """Render side-by-side Serial vs Parallel propagation, live delta bar, and summary."""
    surface.fill(BG_APP)
    w, h = surface.get_size()
    pad = 12

    # 1. Top Toolbar
    toolbar_r = pygame.Rect(pad, pad, w - 2 * pad, 48)
    draw_panel(surface, toolbar_r, bg=BG_PANEL, border=BORDER_SUBTLE, radius=10)
    tx = toolbar_r.x + 12
    ty = toolbar_r.y + 8
    btn_h = 32

    ui_button(surface, hits, fonts, pygame.Rect(tx, ty, 76, btn_h), "< Setup", on_back_to_setup, mouse_pos, font_size=12)
    tx += 82
    ui_button(surface, hits, fonts, pygame.Rect(tx, ty, 88, btn_h), "Customize", on_customize, mouse_pos, font_size=12)
    tx += 94
    ui_button(
        surface, hits, fonts, pygame.Rect(tx, ty, 68, btn_h),
        "Play" if cmp_sess.paused else "Pause",
        lambda: setattr(cmp_sess, "paused", not cmp_sess.paused),
        mouse_pos, active=cmp_sess.paused, accent=cmp_sess.paused, font_size=12,
    )
    tx += 74
    ui_button(
        surface, hits, fonts, pygame.Rect(tx, ty, 52, btn_h),
        "Step", cmp_sess.step_once, mouse_pos, font_size=12,
    )
    tx += 58
    ui_segmented(
        surface, hits, fonts, pygame.Rect(tx, ty, 152, btn_h),
        [("1x", 2.0), ("2x", 4.0), ("4x", 8.0), ("MAX", 60.0)],
        cmp_sess.ticks_per_sec,
        lambda v: setattr(cmp_sess, "ticks_per_sec", float(v)),
        mouse_pos, font_size=11, gap=4,
    )
    tx += 158
    ui_button(
        surface, hits, fonts, pygame.Rect(tx, ty, 58, btn_h),
        "Paths",
        lambda: setattr(cmp_sess, "show_paths", not cmp_sess.show_paths),
        mouse_pos, active=cmp_sess.show_paths, font_size=11,
    )
    tx += 64
    ui_button(surface, hits, fonts, pygame.Rect(tx, ty, 64, btn_h), "Re-Run", on_rerun, mouse_pos, font_size=11)
    tx += 70
    ui_button(
        surface, hits, fonts, pygame.Rect(tx, ty, 28, btn_h), "-",
        lambda: setattr(cmp_sess, "iso_zoom", max(0.45, cmp_sess.iso_zoom / 1.15)),
        mouse_pos, font_size=13,
    )
    tx += 32
    ui_button(
        surface, hits, fonts, pygame.Rect(tx, ty, 28, btn_h), "+",
        lambda: setattr(cmp_sess, "iso_zoom", min(2.5, cmp_sess.iso_zoom * 1.15)),
        mouse_pos, font_size=13,
    )
    tx += 34

    if cmp_sess.both_done:
        ui_button(
            surface, hits, fonts, pygame.Rect(tx, ty, 82, btn_h),
            "Summary",
            lambda: setattr(cmp_sess, "show_summary", not cmp_sess.show_summary),
            mouse_pos, active=cmp_sess.show_summary, accent=True, font_size=12,
        )
        tx += 88

    s_t = cmp_sess.serial.finish_tick or cmp_sess.serial.wh.tick
    p_t = cmp_sess.parallel.finish_tick or cmp_sess.parallel.wh.tick
    s_done_hdr = sum(1 for r in cmp_sess.serial.wh.requests if r.is_completed)
    p_done_hdr = sum(1 for r in cmp_sess.parallel.wh.requests if r.is_completed)
    if cmp_sess.both_done:
        spd = s_t / max(1, p_t)
    elif s_done_hdr > 0 and p_done_hdr > 0:
        spd = (s_t / s_done_hdr) / max(0.01, p_t / p_done_hdr)
    else:
        spd = 1.0
    info_txt = f"Seed #{cmp_sess.ccfg.seed}  |  Orders {len(cmp_sess.orders)}  |  Speedup {spd:.2f}x"
    if toolbar_r.right - tx > 110:
        draw_text_clipped(
            surface, fonts.get(12, bold=True, mono=True), info_txt,
            pygame.Rect(tx + 6, toolbar_r.y, toolbar_r.right - tx - 18, toolbar_r.height),
            ACCENT_GREEN if cmp_sess.both_done else ACCENT_CYAN, align="right",
        )

    # 2. Bottom Comparison Telemetry Bar
    bench_h = max(126, min(155, int(h * 0.20)))
    bench_r = pygame.Rect(pad, h - pad - bench_h, w - 2 * pad, bench_h)
    _render_compare_bottom_bar(surface, cmp_sess, fonts, bench_r)

    # 3. Split-Screen Side-by-Side Maps
    mid_top = toolbar_r.bottom + 10
    mid_h = max(220, bench_r.top - mid_top - 10)
    gap = 12
    pane_w = (w - 2 * pad - gap) // 2
    left_pane = pygame.Rect(pad, mid_top, pane_w, mid_h)
    right_pane = pygame.Rect(left_pane.right + gap, mid_top, w - pad - (left_pane.right + gap), mid_h)

    serial_title = "SERIAL  (1 Core, 1 Robot)"
    parallel_title = f"PARALLEL  (OpenMP, {cmp_sess.ccfg.omp_threads}T, {cmp_sess.ccfg.n_robots} Robots)"

    left_map_r, _ = _render_compare_pane(surface, cmp_sess.serial, serial_title, ACCENT_AMBER, fonts, left_pane, mouse_pos)
    right_map_r, _ = _render_compare_pane(surface, cmp_sess.parallel, parallel_title, ACCENT_CYAN, fonts, right_pane, mouse_pos)

    if cmp_sess.show_summary and cmp_sess.both_done:
        _render_compare_summary_modal(
            surface, cmp_sess, hits, fonts, mouse_pos,
            lambda: setattr(cmp_sess, "show_summary", False),
            on_customize, on_rerun, on_back_to_setup,
        )

    return left_map_r, right_map_r


# ---------------------------------------------------------------------------
# Entry Point & Main Event Loop
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI launch arguments."""
    parser = argparse.ArgumentParser(description="Parallel Warehouse Pygame UI")
    parser.add_argument("--shelves", type=int, default=24, choices=[12, 24, 48])
    parser.add_argument("--robots", type=int, default=4)
    parser.add_argument(
        "--mode", default="auto", choices=["auto", "omp", "mpi", "serial", "py"]
    )
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--start", action="store_true", help="Skip Setup screen and start simulation"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short headless/offscreen verification and exit",
    )
    return parser.parse_args(argv)


def _run_smoke_test(cfg: SimConfig) -> int:
    """Verify UI rendering, simulation stepping, and DB logging offscreen."""
    import tempfile

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode((1280, 760), pygame.RESIZABLE)
    fonts = FontCache()
    cpu_mon = CpuMonitor()
    hits = HitRegistry()

    setup = SetupScreen(cfg)
    setup.draw(screen, hits, fonts, (100, 100), lambda: None, lambda: None)

    ccfg = CompareConfig(
        n_shelves=12,
        n_robots=4,
        n_orders=4,
        seed=42,
        omp_threads=min(4, max(2, os.cpu_count() or 2)),
    )
    cmp_setup = CompareSetupScreen(ccfg)
    hits.clear()
    cmp_setup.draw(screen, hits, fonts, (100, 100), lambda: None, lambda: None)
    cmp_sess = CompareSession(ccfg)
    try:
        for _ in range(15):
            cmp_sess.update(0.25)
            hits.clear()
            render_compare_view(
                screen, cmp_sess, hits, fonts, (400, 300),
                lambda: None, lambda: None, lambda: None,
            )
    finally:
        cmp_sess.close()

    with tempfile.TemporaryDirectory() as tmpdir:
        session = SimSession(cfg, db_path=Path(tmpdir) / "smoke.db")
        session.submit_burst(cfg.seed_orders_count)
        try:
            session.view_mode = "3D"
            for _ in range(12):
                session.advance_tick()
                session.update(0.05)
                hits.clear()
                render_simulation_view(
                    screen, session, cpu_mon, hits, fonts, (400, 300),
                    lambda: None, lambda: None,
                )
            print(
                f"app/main.py smoke-test PASSED (ticks={session.wh.tick}, "
                f"backend={session.engine.backend_name})"
            )
        finally:
            session.close()
            setup.stop_embedded_worker()
        pygame.quit()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Launch the Parallel Warehouse Pygame application."""
    args = parse_args(argv)
    cfg = SimConfig(
        n_shelves=args.shelves,
        n_robots=max(1, min(16, args.robots)),
        engine_mode=args.mode,
        mpi_ranks=max(1, min(8, args.ranks)),
        omp_threads=max(1, args.threads),
    )

    if args.smoke_test:
        return _run_smoke_test(cfg)

    pygame.init()
    pygame.display.set_caption("Parallel Warehouse Simulation & Multi-Robot Retrieval")
    screen = pygame.display.set_mode(
        (DEFAULT_WINDOW_W, DEFAULT_WINDOW_H), pygame.RESIZABLE
    )
    clock = pygame.time.Clock()
    fonts = FontCache()
    cpu_mon = CpuMonitor()
    hits = HitRegistry()

    setup_screen = SetupScreen(cfg)
    ccfg = CompareConfig(
        shelf_cap=cfg.shelf_cap,
        carry_cap=cfg.carry_cap,
        pick_ticks=cfg.pick_ticks,
        drop_ticks=cfg.drop_ticks,
        omp_schedule=cfg.omp_schedule,
    )
    compare_setup_screen = CompareSetupScreen(ccfg)
    session: SimSession | None = SimSession(cfg) if args.start else None
    cmp_session: CompareSession | None = None
    screen_mode = "sim" if args.start else "setup"  # "setup" | "sim" | "compare_setup" | "compare"

    dragging_iso = False
    drag_last = (0, 0)
    last_map_rect = pygame.Rect(0, 0, 0, 0)
    last_cmp_rects: tuple[pygame.Rect, pygame.Rect] = (pygame.Rect(0, 0, 0, 0), pygame.Rect(0, 0, 0, 0))
    last_hovered_sku: int | None = None

    def start_simulation() -> None:
        nonlocal session, cmp_session, screen_mode
        if cmp_session is not None:
            cmp_session.close()
            cmp_session = None
        if session is not None:
            session.close()
        session = SimSession(cfg)
        screen_mode = "sim"

    def open_compare_setup() -> None:
        nonlocal session, cmp_session, screen_mode
        if session is not None:
            session.close()
            session = None
        if cmp_session is not None:
            cmp_session.close()
            cmp_session = None
        ccfg.shelf_cap = cfg.shelf_cap
        ccfg.carry_cap = cfg.carry_cap
        ccfg.pick_ticks = cfg.pick_ticks
        ccfg.drop_ticks = cfg.drop_ticks
        screen_mode = "compare_setup"

    def start_comparison() -> None:
        nonlocal session, cmp_session, screen_mode
        if session is not None:
            session.close()
            session = None
        if cmp_session is not None:
            cmp_session.close()
        cmp_session = CompareSession(ccfg)
        screen_mode = "compare"

    def back_to_setup() -> None:
        nonlocal session, cmp_session, screen_mode
        if session is not None:
            session.close()
            session = None
        if cmp_session is not None:
            cmp_session.close()
            cmp_session = None
        screen_mode = "setup"

    def reset_simulation() -> None:
        start_simulation()

    running = True
    try:
        while running:
            dt = min(0.1, clock.tick(60) / 1000.0)
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    if event.w < MIN_WINDOW_W or event.h < MIN_WINDOW_H:
                        nw = max(MIN_WINDOW_W, event.w)
                        nh = max(MIN_WINDOW_H, event.h)
                        screen = pygame.display.set_mode((nw, nh), pygame.RESIZABLE)
                    else:
                        screen = pygame.display.get_surface() or screen
                elif event.type == pygame.KEYDOWN:
                    if screen_mode == "setup":
                        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            start_simulation()
                        elif event.key == pygame.K_ESCAPE:
                            running = False
                    elif screen_mode == "compare_setup":
                        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            start_comparison()
                        elif event.key == pygame.K_ESCAPE:
                            back_to_setup()
                    elif screen_mode == "compare" and cmp_session is not None:
                        if event.key == pygame.K_SPACE:
                            cmp_session.paused = not cmp_session.paused
                        elif event.key == pygame.K_PERIOD:
                            cmp_session.step_once()
                        elif event.key == pygame.K_p:
                            cmp_session.show_paths = not cmp_session.show_paths
                        elif event.key == pygame.K_r:
                            start_comparison()
                        elif event.key == pygame.K_ESCAPE:
                            if cmp_session.show_summary:
                                cmp_session.show_summary = False
                            else:
                                back_to_setup()
                    elif screen_mode == "sim" and session is not None:
                        if event.key == pygame.K_SPACE:
                            session.paused = not session.paused
                        elif event.key == pygame.K_PERIOD:
                            session.paused = True
                            session.advance_tick()
                        elif event.key == pygame.K_p:
                            session.show_paths = not session.show_paths
                        elif event.key == pygame.K_b:
                            session.submit_burst(5)
                        elif event.key == pygame.K_r:
                            reset_simulation()
                        elif event.key == pygame.K_ESCAPE:
                            back_to_setup()
                elif event.type == pygame.MOUSEWHEEL:
                    if screen_mode == "sim" and session is not None:
                        if last_map_rect.collidepoint(mouse_pos):
                            factor = 1.1 if event.y > 0 else 0.9
                            session.iso_zoom = max(0.45, min(2.5, session.iso_zoom * factor))
                    elif screen_mode == "compare" and cmp_session is not None:
                        if any(r.collidepoint(mouse_pos) for r in last_cmp_rects):
                            factor = 1.1 if event.y > 0 else 0.9
                            cmp_session.iso_zoom = max(0.45, min(2.5, cmp_session.iso_zoom * factor))
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        if not hits.handle_click(event.pos):
                            if screen_mode == "sim" and session is not None and last_map_rect.collidepoint(event.pos):
                                if last_hovered_sku is not None:
                                    session.selected_sku = last_hovered_sku
                                    session.set_toast(
                                        f"Selected SKU-{last_hovered_sku:03d}", ACCENT_CYAN, 1.5
                                    )
                                else:
                                    dragging_iso = True
                                    drag_last = event.pos
                            elif screen_mode == "compare" and cmp_session is not None:
                                if any(r.collidepoint(event.pos) for r in last_cmp_rects):
                                    dragging_iso = True
                                    drag_last = event.pos
                    elif event.button in (2, 3):
                        if screen_mode == "sim" and session is not None and last_map_rect.collidepoint(event.pos):
                            dragging_iso = True
                            drag_last = event.pos
                        elif screen_mode == "compare" and cmp_session is not None and any(r.collidepoint(event.pos) for r in last_cmp_rects):
                            dragging_iso = True
                            drag_last = event.pos
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button in (1, 2, 3):
                        dragging_iso = False
                elif event.type == pygame.MOUSEMOTION and dragging_iso:
                    dx = event.pos[0] - drag_last[0]
                    dy = event.pos[1] - drag_last[1]
                    drag_last = event.pos
                    if screen_mode == "sim" and session is not None:
                        session.iso_pan[0] += dx
                        session.iso_pan[1] += dy
                    elif screen_mode == "compare" and cmp_session is not None:
                        cmp_session.iso_pan[0] += dx
                        cmp_session.iso_pan[1] += dy

            hits.clear()
            if screen_mode == "setup":
                setup_screen.draw(screen, hits, fonts, mouse_pos, start_simulation, open_compare_setup)
            elif screen_mode == "compare_setup":
                compare_setup_screen.draw(screen, hits, fonts, mouse_pos, back_to_setup, start_comparison)
            elif screen_mode == "compare" and cmp_session is not None:
                cmp_session.update(dt)
                last_cmp_rects = render_compare_view(
                    screen,
                    cmp_session,
                    hits,
                    fonts,
                    mouse_pos,
                    back_to_setup,
                    open_compare_setup,
                    start_comparison,
                )
            elif session is not None:
                session.update(dt)
                last_map_rect, last_hovered_sku = render_simulation_view(
                    screen,
                    session,
                    cpu_mon,
                    hits,
                    fonts,
                    mouse_pos,
                    back_to_setup,
                    reset_simulation,
                )

            pygame.display.flip()
    finally:
        if session is not None:
            session.close()
        if cmp_session is not None:
            cmp_session.close()
        setup_screen.stop_embedded_worker()
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
