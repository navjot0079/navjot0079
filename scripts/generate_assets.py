"""Generate the teal HUD animated profile GIF, Tech Stack, Technical Skills, Landmarks, Featured Projects, and Visit SVGs."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
STATS_PATH = DATA_DIR / "stats.json"
HASH_PATH = DATA_DIR / ".asset_state.json"

CARD_W = 900
CARD_H = 480
CORNER_RADIUS = 22
NUM_FRAMES = 78
FRAME_DURATION_MS = 77

PALETTE = {
    "bg": (11, 15, 18),          # #0B0F12
    "card_dark": (16, 26, 25),   # #101A19
    "primary": (0, 255, 194),    # #00FFC2
    "emerald": (0, 214, 163),    # #00D6A3
}

_ICON_INSTANCE_COUNTER = 0


def _find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    search_dirs = [
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/truetype/noto"),
        Path("/usr/share/fonts"),
        ROOT_DIR / "assets" / "fonts",
    ]
    for name in candidates:
        for directory in search_dirs:
            path = directory / name
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    mono_reg = ["consola.ttf", "lucon.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"]
    mono_bold = ["consolab.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "consola.ttf"]
    sans_bold = ["segoeuib.ttf", "bahnschrift.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]

    return {
        "top": _find_font(mono_reg, 13),
        "eyebrow": _find_font(mono_bold, 13),
        "name": _find_font(mono_bold, 48),
        "role": _find_font(mono_bold, 16),
        "tech": _find_font(mono_reg, 14),
        "location": _find_font(mono_reg, 13),
        "stat_label": _find_font(mono_reg, 11),
        "stat_value": _find_font(sans_bold, 28),
        "footer": _find_font(mono_reg, 10),
    }


def _find_avatar() -> Path:
    for ext in ("jpg", "jpeg", "png", "webp"):
        candidate = ASSETS_DIR / f"avatar.{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No avatar image found in {ASSETS_DIR} (expected avatar.jpg / avatar.png).")


def _build_base_background(hud_cx: int, hud_cy: int) -> np.ndarray:
    y, x = np.mgrid[0:CARD_H, 0:CARD_W].astype(np.float32)

    nx = x / CARD_W
    ny = y / CARD_H
    r = 9.0 + 4.0 * (1.0 - nx) * 0.5
    g = 15.0 + 18.0 * (1.0 - ny) * 0.6 + 12.0 * nx * 0.3
    b = 18.0 + 16.0 * (1.0 - ny) * 0.5 + 12.0 * nx * 0.3

    d_left = ((x - 220.0) / 310.0) ** 2 + ((y - 190.0) / 185.0) ** 2
    glow_left = np.exp(-d_left * 1.45)
    r += 4.0 * glow_left
    g += 38.0 * glow_left
    b += 33.0 * glow_left

    d_top = ((x - 440.0) / 280.0) ** 2 + ((y - 40.0) / 120.0) ** 2
    glow_top = np.exp(-d_top * 1.8)
    r += 4.0 * glow_top
    g += 34.0 * glow_top
    b += 28.0 * glow_top

    d_hud = ((x - hud_cx) ** 2 + (y - hud_cy) ** 2) / (150.0 ** 2)
    glow_hud = np.exp(-d_hud * 1.4)
    r += 4.0 * glow_hud
    g += 46.0 * glow_hud
    b += 38.0 * glow_hud

    grid_mask = np.exp(-((x - hud_cx) ** 2 + (y - hud_cy) ** 2) / (158.0 ** 2))
    grid_lines = ((np.mod(x - hud_cx, 22.0) < 1.0) | (np.mod(y - hud_cy, 22.0) < 1.0)).astype(np.float32)
    r += 4.0 * grid_lines * grid_mask
    g += 30.0 * grid_lines * grid_mask
    b += 25.0 * grid_lines * grid_mask

    scanline = np.where((np.arange(CARD_H) % 3) == 0, 0.93, 1.0).astype(np.float32)[:, None]
    r *= scanline
    g *= scanline
    b *= scanline

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _rounded_rect_mask(w: int, h: int, radius: int) -> np.ndarray:
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((1, 1, w - 2, h - 2), radius=radius, fill=255)
    return np.array(mask, dtype=np.uint8)


def _prepare_avatar_grid(avatar_path: Path, grid_size: int = 64) -> np.ndarray:
    img = Image.open(avatar_path).convert("RGB")
    w, h = img.size
    if h > w:
        side = w
        top = int((h - side) * 0.35)
        img = img.crop((0, top, side, top + side))
    elif w > h:
        side = h
        left = (w - side) // 2
        img = img.crop((left, 0, left + side, side))

    img = ImageEnhance.Brightness(img).enhance(0.92)
    img = ImageEnhance.Contrast(img).enhance(1.10)
    img = ImageEnhance.Color(img).enhance(1.06)
    img = img.resize((grid_size, grid_size), Image.Resampling.BILINEAR)
    return np.array(img, dtype=np.uint8)


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    tracking: int = 1,
) -> None:
    x, y = pos
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), ch, font=font)
        ch_w = max(1, bbox[2] - bbox[0]) if ch != " " else max(4, int(font.size * 0.45) if hasattr(font, "size") else 6)
        x += ch_w + tracking


def _draw_arc_deg(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    radius: float,
    start_deg: float,
    end_deg: float,
    fill: tuple[int, int, int, int],
    width: int = 2,
) -> None:
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
    draw.arc(bbox, start=start_deg, end=end_deg, fill=fill, width=width)


def _build_static_chrome(stats: dict[str, Any], fonts: dict[str, Any], hud_cx: int, hud_cy: int) -> Image.Image:
    base_rgb = _build_base_background(hud_cx, hud_cy)
    img = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle((1, 1, CARD_W - 2, CARD_H - 2), radius=CORNER_RADIUS, outline=(0, 165, 132, 220), width=2)
    draw.line([(80, 2), (CARD_W - 80, 2)], fill=(0, 255, 194, 150), width=1)

    username = stats.get("username", "navjot0079")
    _draw_tracked_text(draw, (46, 26), f"{username.upper()} / LIVING IDENTITY", fonts["top"], (131, 189, 181, 255), tracking=2)

    handle_text = f"@{username}"
    hb = draw.textbbox((0, 0), handle_text, font=fonts["top"])
    draw.text((CARD_W - 46 - (hb[2] - hb[0]), 26), handle_text, font=fonts["top"], fill=(131, 189, 181, 255))

    draw.line([(46, 372), (CARD_W - 46, 372)], fill=(18, 92, 82, 255), width=1)

    contribs = stats.get("contributions")
    contrib_str = f"{contribs:,}" if isinstance(contribs, int) else "N/A"
    items = [
        ("REPOSITORIES", str(stats.get("repositories", 0))),
        ("STARS", str(stats.get("stars", 0))),
        ("CONTRIBUTIONS", contrib_str),
        ("FOLLOWERS", str(stats.get("followers", 0))),
    ]
    col_xs = [76, 268, 456, 658]
    dot_xs = [226, 408, 612, 814]

    for (label, value), cx in zip(items, col_xs):
        _draw_tracked_text(draw, (cx, 398), label, fonts["stat_label"], (131, 189, 181, 255), tracking=1)
        draw.text((cx, 417), value, font=fonts["stat_value"], fill=(216, 245, 240, 255))

    glow_layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)
    for dx in dot_xs:
        dy = 403
        gdraw.ellipse((dx - 6, dy - 6, dx + 6, dy + 6), fill=(0, 255, 194, 120))
        draw.ellipse((dx - 2, dy - 2, dx + 2, dy + 2), fill=(0, 255, 194, 255))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(3))
    img = Image.alpha_composite(img, glow_layer)

    draw = ImageDraw.Draw(img)
    tag = "GITHUB TELEMETRY // LIVE"
    tb = draw.textbbox((0, 0), tag, font=fonts["footer"])
    draw.text((CARD_W - 46 - (tb[2] - tb[0]), 452), tag, font=fonts["footer"], fill=(82, 138, 132, 225))

    return img


def _render_identity_text_layer(fonts: dict[str, Any], typing_ratio: float = 1.0) -> Image.Image:
    layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    eyebrow = "HELLO, WORLD. I'M"
    line1 = "Navjot Singh"
    line2 = "Saini"
    role = "Full Stack Developer"
    tech = "JS / Java / React / Node.js / Express / MongoDB / SQL"
    loc = "Ambala Cantt, India"

    if typing_ratio < 1.0:
        eyebrow_n = max(0, int(len(eyebrow) * min(1.0, typing_ratio * 2.2)))
        eyebrow_vis = eyebrow[:eyebrow_n]

        name_total = len(line1) + len(line2)
        name_n = int(name_total * max(0.0, min(1.0, (typing_ratio - 0.10) / 0.65)))
        l1_vis = line1[: min(len(line1), name_n)]
        l2_vis = line2[: max(0, name_n - len(line1))]

        sub_p = max(0.0, min(1.0, (typing_ratio - 0.45) / 0.55))
        role_vis = role[: int(len(role) * sub_p)]
        tech_vis = tech[: int(len(tech) * sub_p)]
        loc_vis = loc[: int(len(loc) * sub_p)]
    else:
        eyebrow_vis, l1_vis, l2_vis, role_vis, tech_vis, loc_vis = eyebrow, line1, line2, role, tech, loc

    if eyebrow_vis:
        _draw_tracked_text(draw, (46, 96), eyebrow_vis, fonts["eyebrow"], (0, 255, 194, 255), tracking=2)

    if l1_vis or l2_vis:
        glow = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow)
        if l1_vis:
            glow_draw.text((46, 128), l1_vis, font=fonts["name"], fill=(0, 255, 194, 75))
        if l2_vis:
            glow_draw.text((46, 184), l2_vis, font=fonts["name"], fill=(0, 255, 194, 75))
        glow = glow.filter(ImageFilter.GaussianBlur(5))
        layer = Image.alpha_composite(layer, glow)

        draw = ImageDraw.Draw(layer)
        if l1_vis:
            draw.text((46, 128), l1_vis, font=fonts["name"], fill=(216, 245, 240, 255))
        if l2_vis:
            draw.text((46, 184), l2_vis, font=fonts["name"], fill=(216, 245, 240, 255))

    if role_vis:
        draw.text((46, 258), role_vis, font=fonts["role"], fill=(216, 245, 240, 255))
    if tech_vis:
        draw.text((46, 282), tech_vis, font=fonts["tech"], fill=(0, 214, 163, 245))
    if loc_vis:
        draw.text((46, 306), loc_vis, font=fonts["location"], fill=(131, 189, 181, 235))

    return layer


def _build_dot_matrix_mask() -> np.ndarray:
    y, x = np.mgrid[0:CARD_H, 0:CARD_W]
    return (((x % 4) < 3) & ((y % 4) < 3)).astype(np.float32)


def generate_gif(stats: dict[str, Any], avatar_path: Path, out_path: Path) -> None:
    fonts = _load_fonts()
    hud_cx, hud_cy = 684, 210
    grid_n = 64
    pitch = 4
    cell = 3
    grid_px = grid_n * pitch
    gx0 = hud_cx - grid_px // 2
    gy0 = hud_cy - grid_px // 2

    static_bg = _build_static_chrome(stats, fonts, hud_cx, hud_cy)
    text_full = _render_identity_text_layer(fonts, typing_ratio=1.0)
    text_full_arr = np.array(text_full, dtype=np.uint8)
    dot_mask = _build_dot_matrix_mask()
    card_mask = _rounded_rect_mask(CARD_W, CARD_H, CORNER_RADIUS)

    avatar_grid = _prepare_avatar_grid(avatar_path, grid_n)

    rng = random.Random(42)
    cell_info: list[tuple[int, int, tuple[int, int, int], float, float]] = []
    for row in range(grid_n):
        for col in range(grid_n):
            px = gx0 + col * pitch
            py = gy0 + row * pitch
            cx = px + cell * 0.5 - hud_cx
            cy = py + cell * 0.5 - hud_cy
            dist = math.hypot(cx, cy)
            keep_prob = 1.0 if dist < 136.0 else max(0.22, 1.0 - (dist - 136.0) / 46.0)
            if rng.random() > keep_prob:
                continue
            rgb = tuple(int(v) for v in avatar_grid[row, col])
            phase = rng.uniform(0.0, 2.0 * math.pi)
            jitter = rng.uniform(-0.10, 0.10)
            cell_info.append((px, py, rgb, phase, jitter))

    particles = []
    for i in range(14):
        ang0 = (2 * math.pi * i) / 14.0
        rad = rng.uniform(136, 176)
        size = 2 if i % 3 else 3
        color = (0, 255, 194) if i % 2 == 0 else (0, 214, 163)
        particles.append((ang0, rad, size, color, rng.uniform(4.0, 9.0)))

    frames_rgba: list[Image.Image] = []

    for f in range(NUM_FRAMES):
        t = f / NUM_FRAMES
        frame = static_bg.copy()

        if f <= 29:
            avatar_vis = 1.0
            text_vis = 1.0
            typing_ratio = 1.0
            matrix_blend = 0.0
            scan_progress = None
            glitch_strength = 0.25 if f in (14, 15) else 0.0
        elif f <= 37:
            p = (f - 30) / 7.0
            avatar_vis = max(0.0, 1.0 - p * 1.15)
            text_vis = max(0.0, 1.0 - p * 1.15)
            typing_ratio = 1.0
            matrix_blend = min(1.0, p * 1.4)
            scan_progress = None
            glitch_strength = 1.0 if f in (31, 32, 34) else 0.35
        elif f <= 40:
            avatar_vis = 0.0
            text_vis = 0.0
            typing_ratio = 0.0
            matrix_blend = 1.0
            scan_progress = (f - 39) / 21.0 if f >= 39 else None
            glitch_strength = 0.0
        elif f <= 60:
            scan_progress = (f - 39) / 21.0
            avatar_vis = 1.0
            text_p = max(0.0, min(1.0, (f - 46) / 15.0))
            typing_ratio = text_p
            text_vis = min(1.0, text_p * 1.15)
            matrix_blend = max(0.0, 1.0 - max(0.0, (f - 54) / 8.0))
            glitch_strength = 0.45 if f in (48, 53) else 0.0
        else:
            avatar_vis = 1.0
            text_vis = 1.0
            typing_ratio = 1.0
            matrix_blend = max(0.0, 1.0 - (f - 54) / 8.0) if f < 63 else 0.0
            scan_progress = None
            glitch_strength = 0.0

        hud_layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(hud_layer)

        rot_outer = t * 120.0
        rot_inner = -t * 120.0

        for k in range(3):
            base_a = rot_outer + k * 120.0
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 158, base_a + 6, base_a + 78, (0, 255, 194, 185), width=2)
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 158, base_a + 88, base_a + 110, (0, 214, 163, 140), width=1)

            base_b = rot_inner + k * 120.0
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 146, base_b + 12, base_b + 58, (22, 143, 133, 155), width=1)
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 146, base_b + 72, base_b + 106, (0, 255, 194, 110), width=1)

        for tick_i in range(24):
            ang = math.radians(tick_i * 15.0 + rot_inner)
            r_in = 138.0
            r_out = 143.0 if tick_i % 2 == 0 else 141.0
            alpha = 155 if tick_i % 3 == 0 else 70
            hdraw.line(
                [
                    (hud_cx + r_in * math.cos(ang), hud_cy + r_in * math.sin(ang)),
                    (hud_cx + r_out * math.cos(ang), hud_cy + r_out * math.sin(ang)),
                ],
                fill=(131, 189, 181, alpha),
                width=1,
            )

        for ang0, rad, psize, pcol, amp in particles:
            ang = ang0 + 2 * math.pi * t
            dr = amp * math.sin(4 * math.pi * t + ang0)
            px = int(hud_cx + (rad + dr) * math.cos(ang))
            py = int(hud_cy + (rad + dr) * math.sin(ang))
            p_alpha = int(120 + 105 * (0.5 + 0.5 * math.sin(2 * math.pi * t + ang0 * 2)))
            hdraw.rectangle((px, py, px + psize, py + psize), fill=(pcol[0], pcol[1], pcol[2], p_alpha))

        if avatar_vis > 0.01:
            scan_y = (gy0 - 12) + (scan_progress * (grid_px + 26)) if scan_progress is not None else 9999.0
            for px, py, rgb, phase, jitter in cell_info:
                if scan_progress is not None:
                    threshold_y = scan_y + jitter * 70.0
                    if py > threshold_y:
                        continue
                    dist_to_beam = abs(py - scan_y)
                    flash = max(0.0, 1.0 - dist_to_beam / 22.0)
                else:
                    flash = 0.0

                shimmer = 1.0 + 0.04 * math.sin(2 * math.pi * t * 2 + phase)
                if matrix_blend > 0.0 and avatar_vis < 0.99:
                    cutoff = (math.sin(phase * 7.3) * 0.5 + 0.5) * 0.85
                    if avatar_vis < cutoff:
                        continue

                alpha = int(255 * min(1.0, avatar_vis * 1.15))
                cr = min(255, int(rgb[0] * shimmer + flash * 40))
                cg = min(255, int(rgb[1] * shimmer + flash * 195))
                cb = min(255, int(rgb[2] * shimmer + flash * 155))
                hdraw.rectangle((px, py, px + cell - 1, py + cell - 1), fill=(cr, cg, cb, alpha))

        if scan_progress is not None:
            beam_y = int((gy0 - 12) + scan_progress * (grid_px + 26))
            dy = beam_y - hud_cy
            if abs(dy) < 156:
                half_w = int(math.sqrt(max(0.0, 156.0 ** 2 - dy ** 2)))
                bx1, bx2 = hud_cx - half_w, hud_cx + half_w
                beam_layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
                bdraw = ImageDraw.Draw(beam_layer)
                bdraw.line([(bx1, beam_y), (bx2, beam_y)], fill=(0, 255, 194, 175), width=9)
                beam_layer = beam_layer.filter(ImageFilter.GaussianBlur(4))
                bdraw2 = ImageDraw.Draw(beam_layer)
                bdraw2.line([(bx1, beam_y), (bx2, beam_y)], fill=(216, 245, 240, 255), width=2)
                hud_layer = Image.alpha_composite(hud_layer, beam_layer)

        frame = Image.alpha_composite(frame, hud_layer)

        if text_vis > 0.01:
            if typing_ratio < 0.99:
                t_arr = np.array(_render_identity_text_layer(fonts, typing_ratio=typing_ratio), dtype=np.uint8)
            else:
                t_arr = text_full_arr.copy()

            if matrix_blend > 0.01:
                effective_mask = (1.0 - matrix_blend) + matrix_blend * dot_mask
                t_arr[..., 3] = (t_arr[..., 3].astype(np.float32) * effective_mask).astype(np.uint8)

            if text_vis < 1.0:
                t_arr[..., 3] = (t_arr[..., 3].astype(np.float32) * text_vis).astype(np.uint8)

            if glitch_strength > 0.0:
                shift = int(round(4 * glitch_strength))
                if shift > 0:
                    t_arr[140:162, shift:, :] = t_arr[140:162, :-shift, :]
                    t_arr[192:212, :-shift, :] = t_arr[192:212, shift:, :]
                    t_arr[140:162, :, 0] = np.clip(t_arr[140:162, :, 0].astype(np.int16) - 45, 0, 255).astype(np.uint8)

            frame = Image.alpha_composite(frame, Image.fromarray(t_arr, mode="RGBA"))

        f_arr = np.array(frame, dtype=np.uint8)
        f_arr[..., 3] = np.minimum(f_arr[..., 3], card_mask)
        frames_rgba.append(Image.fromarray(f_arr, mode="RGBA"))

    sample_indices = [0, 20, 34, 42, 50, 56, 65]
    sample_strip = Image.new("RGB", (CARD_W, CARD_H * len(sample_indices)), PALETTE["bg"])
    for idx, fi in enumerate(sample_indices):
        rgb_frame = Image.new("RGB", (CARD_W, CARD_H), PALETTE["bg"])
        rgb_frame.paste(frames_rgba[fi], (0, 0), frames_rgba[fi])
        sample_strip.paste(rgb_frame, (0, idx * CARD_H))

    palette_img = sample_strip.quantize(colors=127, method=Image.Quantize.MEDIANCUT)
    raw_palette = palette_img.getpalette()[: 127 * 3]
    full_palette = raw_palette + [0, 0, 0] + [0, 0, 0] * (256 - 128)

    paletted_frames: list[Image.Image] = []
    for fr in frames_rgba:
        alpha = np.array(fr.getchannel("A"))
        rgb = Image.new("RGB", (CARD_W, CARD_H), PALETTE["bg"])
        rgb.paste(fr, (0, 0), fr)
        q = rgb.quantize(palette=palette_img, dither=Image.Dither.NONE)
        q_arr = np.array(q, dtype=np.uint8)
        q_arr[alpha < 128] = 127
        out_fr = Image.fromarray(q_arr, mode="P")
        out_fr.putpalette(full_palette)
        out_fr.info["transparency"] = 127
        paletted_frames.append(out_fr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    paletted_frames[0].save(
        out_path,
        save_all=True,
        append_images=paletted_frames[1:],
        duration=FRAME_DURATION_MS,
        loop=0,
        optimize=True,
        disposal=1,
        transparency=127,
    )


def _embed_icon_svg(icon_key: str, x: float, y: float, size: float) -> str:
    """Load cached original vector icon and namespace internal IDs to prevent SVG collisions."""
    global _ICON_INSTANCE_COUNTER
    _ICON_INSTANCE_COUNTER += 1
    prefix = f"ico_{_ICON_INSTANCE_COUNTER}_"
    icon_file = ICONS_DIR / f"{icon_key}.svg"
    if not icon_file.exists():
        return (
            f'<rect x="{x}" y="{y}" width="{size}" height="{size}" rx="12" fill="#101A19" '
            f'stroke="#00FFC2" stroke-opacity="0.25" stroke-width="1.2"/>'
        )
    raw = icon_file.read_text(encoding="utf-8")
    # Namespace any id="..." and url(#...)
    ids = set(re.findall(r'id="([^"]+)"', raw))
    for old_id in ids:
        new_id = prefix + old_id
        raw = raw.replace(f'id="{old_id}"', f'id="{new_id}"')
        raw = raw.replace(f'url(#{old_id})', f'url(#{new_id})')
    # Replace outer <svg ...> attributes with target position & size
    raw = re.sub(
        r'<svg[^>]*>',
        f'<svg x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" viewBox="0 0 256 256">',
        raw,
        count=1,
    )
    return raw


def generate_tech_stack_svg(out_path: Path) -> None:
    """Generate the upgraded Tech Stack SVG preserving original logos with #00FFC2 glow."""
    categories = [
        ("Programming Languages", [
            ("java", "Java"), ("cpp", "C++"), ("js", "JavaScript"),
            ("ts", "TypeScript"), ("python", "Python"), ("mysql", "MySQL"),
        ]),
        ("Frontend Development", [
            ("react", "React"), ("nextjs", "Next.js"), ("html", "HTML5"),
            ("css", "CSS3"), ("tailwind", "Tailwind"), ("vite", "Vite"),
        ]),
        ("Backend Development", [
            ("nodejs", "Node.js"), ("express", "Express.js"),
        ]),
        ("Databases & Caching", [
            ("mongodb", "MongoDB"), ("mysql", "MySQL"), ("postgres", "PostgreSQL"), ("redis", "Redis"),
        ]),
        ("Cloud, DevOps & Developer Tools", [
            ("aws", "AWS"), ("docker", "Docker"), ("git", "Git"),
            ("github", "GitHub"), ("postman", "Postman"), ("vscode", "VS Code"),
        ]),
    ]

    total_icons = sum(len(items) for _, items in categories)
    card_h = 684
    blocks_svg = []
    cur_y = 84

    for idx, (cat_title, items) in enumerate(categories):
        # Category row background card
        row_h = 108
        blocks_svg.append(
            f'<rect x="28" y="{cur_y}" width="844" height="{row_h}" rx="14" fill="#101A19" '
            f'stroke="#00FFC2" stroke-opacity="0.22" stroke-width="1"/>'
        )
        blocks_svg.append(
            f'<circle cx="46" cy="{cur_y + 22}" r="3" fill="#00FFC2"/>'
            f'<text x="58" y="{cur_y + 26}" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" '
            f'font-size="12" font-weight="700" letter-spacing="1.2">{html.escape(cat_title.upper())}</text>'
        )

        # Center or left-align icons neatly with generous breathing room
        slot_w = 128
        start_x = 50
        for i, (key, label) in enumerate(items):
            ix = start_x + i * slot_w
            iy = cur_y + 38
            delay = (idx * 0.25 + i * 0.18) % 2.4
            blocks_svg.append(
                f'<g class="tech-tile" style="animation-delay: {delay:.2f}s" filter="url(#tealGlow)">'
                f'{_embed_icon_svg(key, ix + 18, iy, 46)}'
                f'<text x="{ix + 41}" y="{iy + 61}" text-anchor="middle" fill="#83BDB5" '
                f'font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10.5">{html.escape(label)}</text>'
                f'</g>'
            )
        cur_y += row_h + 12

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{card_h}" viewBox="0 0 900 {card_h}" role="img" aria-label="Tech Stack">
  <defs>
    <linearGradient id="tsBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0E1E1D"/>
      <stop offset="50%" stop-color="#0B0F12"/>
      <stop offset="100%" stop-color="#0D2421"/>
    </linearGradient>
    <linearGradient id="tsBorder" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00D6A3" stop-opacity="0.45"/>
      <stop offset="50%" stop-color="#00FFC2" stop-opacity="0.65"/>
      <stop offset="100%" stop-color="#00D6A3" stop-opacity="0.45"/>
    </linearGradient>
    <filter id="tealGlow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="0" stdDeviation="4.5" flood-color="#00FFC2" flood-opacity="0.32"/>
    </filter>
    <style>
      .tech-tile {{ animation: floatSoft 4.2s ease-in-out infinite; }}
      @keyframes floatSoft {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-2.5px); }}
      }}
      @media (prefers-reduced-motion: reduce) {{
        .tech-tile {{ animation: none; }}
      }}
    </style>
  </defs>

  <rect x="1" y="1" width="898" height="{card_h - 2}" rx="18" fill="url(#tsBg)" stroke="url(#tsBorder)" stroke-width="1.4"/>
  <line x1="60" y1="2" x2="840" y2="2" stroke="#00FFC2" stroke-opacity="0.35" stroke-width="1"/>

  <circle cx="34" cy="34" r="4" fill="#00FFC2"/>
  <text x="48" y="38" fill="#00FFC2" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" letter-spacing="2">TECH.STACK</text>
  <text x="180" y="38" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">./stack.sh --categories</text>
  <text x="868" y="38" text-anchor="end" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{total_icons} modules</text>
  <line x1="28" y1="60" x2="872" y2="60" stroke="#00FFC2" stroke-opacity="0.18" stroke-width="1"/>

  {''.join(blocks_svg)}
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")


def generate_technical_skills_svg(out_path: Path) -> None:
    """Generate the Technical Skills categorized matrix SVG with glowing badges & proficiency bars."""
    skill_groups = [
        ("Programming Languages", [
            ("java", "Java", 0.90),
            ("js", "JavaScript", 0.94),
            ("ts", "TypeScript", 0.82),
            ("python", "Python", 0.80),
            ("cpp", "C++", 0.82),
        ]),
        ("Frontend Development", [
            ("react", "React", 0.92),
            ("nextjs", "Next.js", 0.84),
            ("tailwind", "Tailwind CSS", 0.90),
            ("html", "HTML5", 0.95),
            ("css", "CSS3", 0.90),
            ("vite", "Vite", 0.86),
        ]),
        ("Backend Development", [
            ("nodejs", "Node.js", 0.90),
            ("express", "Express.js", 0.90),
        ]),
        ("Database Management", [
            ("mongodb", "MongoDB", 0.88),
            ("postgres", "PostgreSQL", 0.84),
            ("mysql", "MySQL", 0.85),
            ("redis", "Redis", 0.80),
        ]),
        ("Cloud Computing & DevOps", [
            ("aws", "AWS", 0.74),
            ("docker", "Docker", 0.78),
        ]),
        ("Developer Tools", [
            ("git", "Git", 0.92),
            ("github", "GitHub", 0.92),
            ("postman", "Postman", 0.90),
            ("vscode", "VS Code", 0.94),
        ]),
    ]

    # 2-column grid of 3 rows (paired row heights)
    col_w = 414
    row_pairs = [(0, 1), (2, 3), (4, 5)]
    row_heights = [204, 152, 152]
    total_h = 84 + sum(row_heights) + 3 * 14 + 14

    cards_svg = []
    cur_y = 82
    for (left_idx, right_idx), rh in zip(row_pairs, row_heights):
        for col_pos, g_idx in enumerate((left_idx, right_idx)):
            title, skills = skill_groups[g_idx]
            cx = 28 + col_pos * (col_w + 16)
            cards_svg.append(
                f'<rect x="{cx}" y="{cur_y}" width="{col_w}" height="{rh}" rx="14" fill="#101A19" '
                f'stroke="#00FFC2" stroke-opacity="0.25" stroke-width="1"/>'
            )
            cards_svg.append(
                f'<circle cx="{cx + 18}" cy="{cur_y + 22}" r="3" fill="#00D6A3"/>'
                f'<text x="{cx + 28}" y="{cur_y + 26}" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" '
                f'font-size="11.5" font-weight="700" letter-spacing="1">{html.escape(title.upper())}</text>'
                f'<line x1="{cx + 14}" y1="{cur_y + 38}" x2="{cx + col_w - 14}" y2="{cur_y + 38}" stroke="#00FFC2" stroke-opacity="0.14" stroke-width="1"/>'
            )

            # 2-col mini skill badges inside each category card
            for s_i, (icon_key, s_name, level) in enumerate(skills):
                scol = s_i % 2
                srow = s_i // 2
                bx = cx + 14 + scol * 196
                by = cur_y + 50 + srow * 48
                bw = 188
                bh = 40
                bar_w = int(68 * level)
                cards_svg.append(
                    f'<g filter="url(#skillGlow)">'
                    f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#0B1314" stroke="#00FFC2" stroke-opacity="0.25" stroke-width="1"/>'
                    f'{_embed_icon_svg(icon_key, bx + 8, by + 7, 26)}'
                    f'<text x="{bx + 42}" y="{by + 20}" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11">{html.escape(s_name)}</text>'
                    f'<rect x="{bx + 42}" y="{by + 27}" width="68" height="4" rx="2" fill="#132927"/>'
                    f'<rect x="{bx + 42}" y="{by + 27}" width="{bar_w}" height="4" rx="2" fill="url(#skillBarGrad)"/>'
                    f'</g>'
                )
        cur_y += rh + 14

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{total_h}" viewBox="0 0 900 {total_h}" role="img" aria-label="Technical Skills">
  <defs>
    <linearGradient id="skBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0E1E1D"/>
      <stop offset="50%" stop-color="#0B0F12"/>
      <stop offset="100%" stop-color="#0D2421"/>
    </linearGradient>
    <linearGradient id="skBorder" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00D6A3" stop-opacity="0.45"/>
      <stop offset="50%" stop-color="#00FFC2" stop-opacity="0.65"/>
      <stop offset="100%" stop-color="#00D6A3" stop-opacity="0.45"/>
    </linearGradient>
    <linearGradient id="skillBarGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00D6A3"/>
      <stop offset="100%" stop-color="#00FFC2"/>
    </linearGradient>
    <filter id="skillGlow" x="-10%" y="-15%" width="120%" height="130%">
      <feDropShadow dx="0" dy="0" stdDeviation="2.5" flood-color="#00FFC2" flood-opacity="0.18"/>
    </filter>
  </defs>

  <rect x="1" y="1" width="898" height="{total_h - 2}" rx="18" fill="url(#skBg)" stroke="url(#skBorder)" stroke-width="1.4"/>
  <line x1="60" y1="2" x2="840" y2="2" stroke="#00FFC2" stroke-opacity="0.35" stroke-width="1"/>

  <circle cx="34" cy="34" r="4" fill="#00D6A3"/>
  <text x="48" y="38" fill="#00FFC2" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" letter-spacing="2">TECHNICAL.SKILLS</text>
  <text x="218" y="38" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">./skills.sh --matrix</text>
  <text x="868" y="38" text-anchor="end" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">6 domains</text>
  <line x1="28" y1="60" x2="872" y2="60" stroke="#00FFC2" stroke-opacity="0.18" stroke-width="1"/>

  {''.join(cards_svg)}
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")


def _wrap_description(text: str, max_chars: int = 36, max_lines: int = 2) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) == max_lines:
                    break
            cur = w
    if len(lines) < max_lines and cur:
        lines.append(cur)

    if len(lines) == max_lines:
        consumed = sum(len(l.split()) for l in lines)
        if consumed < len(words):
            last = lines[-1]
            if len(last) > max_chars - 3:
                last = last[: max_chars - 3].rstrip()
            lines[-1] = last + "..."
    return lines


def generate_terminal_header_svg(title: str, command: str, count_label: str, out_path: Path) -> None:
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="58" viewBox="0 0 900 58" role="img" aria-label="{html.escape(title)}">
  <defs>
    <linearGradient id="hdrGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#101A19"/>
      <stop offset="38%" stop-color="#0D3B33"/>
      <stop offset="100%" stop-color="#0B0F12"/>
    </linearGradient>
    <linearGradient id="hdrBorder" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00D6A3" stop-opacity="0.5"/>
      <stop offset="50%" stop-color="#00FFC2" stop-opacity="0.7"/>
      <stop offset="100%" stop-color="#00D6A3" stop-opacity="0.5"/>
    </linearGradient>
  </defs>
  <rect x="1" y="1" width="898" height="56" rx="14" fill="url(#hdrGrad)" stroke="url(#hdrBorder)" stroke-width="1.4"/>
  <circle cx="24" cy="29" r="4" fill="#00FFC2"/>
  <text x="38" y="33" fill="#00FFC2" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" letter-spacing="2">{html.escape(title)}</text>
  <text x="225" y="33" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{html.escape(command)}</text>
  <text x="874" y="33" text-anchor="end" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{html.escape(count_label)}</text>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")


def generate_project_card_svg(project: dict[str, Any], out_path: Path, cta_label: str = "View Project ↗") -> None:
    """Generate a full-length 900x216 teal HUD project card with embedded tech skill badges."""
    name = project["name"]
    language = project.get("language") or "Code"
    desc_lines = _wrap_description(project.get("description") or "Full-stack developer project.", max_chars=84, max_lines=2)
    tech_stack: list[dict[str, Any]] = list(project.get("tech_stack") or [])
    if not tech_stack:
        tech_stack = [{"icon": None, "name": t} for t in (project.get("topics") or [])[:5]]
    stars = int(project.get("stars", 0))
    updated_label = project.get("updated_label", "updated recently")
    has_demo = bool(project.get("homepage"))

    title_x = 26
    cursor_x = title_x + len(name) * 12.6 + 6

    desc_svg = ""
    for idx, line in enumerate(desc_lines):
        dy = 100 + idx * 18
        desc_svg += (
            f'<text x="26" y="{dy}" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" '
            f'font-size="12.5">{html.escape(line)}</text>'
        )

    # Render tech skill badges with mini original icons where available
    pills_svg = ""
    px = 26.0
    for item in tech_stack:
        t_name = item["name"]
        ico_key = item.get("icon")
        has_ico = bool(ico_key and (ICONS_DIR / f"{ico_key}.svg").exists())
        text_w = len(t_name) * 6.8
        pill_w = (26.0 if has_ico else 14.0) + text_w + 14.0
        if px + pill_w > 756.0:
            break
        pills_svg += (
            f'<rect x="{px:.1f}" y="132" width="{pill_w:.1f}" height="26" rx="13" '
            f'fill="#0B1314" stroke="#00FFC2" stroke-opacity="0.32" stroke-width="1"/>'
        )
        if has_ico:
            pills_svg += _embed_icon_svg(ico_key, px + 7.0, 137.0, 16.0)
            tx = px + 28.0
        else:
            pills_svg += f'<circle cx="{px + 11.0:.1f}" cy="145" r="2.5" fill="#00FFC2"/>'
            tx = px + 20.0
        pills_svg += (
            f'<text x="{tx:.1f}" y="149" fill="#D8F5F0" '
            f'font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11">{html.escape(t_name)}</text>'
        )
        px += pill_w + 8.0

    ring_cx, ring_cy = 824, 102
    ring_status = "LIVE" if has_demo else "CODE"
    ring_sub = "DEPLOYED" if has_demo else "GITHUB"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="218" viewBox="0 0 900 218" role="img" aria-label="{html.escape(name)} — {html.escape(cta_label)}">
  <defs>
    <linearGradient id="cardBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#101A19"/>
      <stop offset="55%" stop-color="#0D1918"/>
      <stop offset="100%" stop-color="#0B0F12"/>
    </linearGradient>
    <linearGradient id="cardStroke" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#00FFC2" stop-opacity="0.55"/>
      <stop offset="55%" stop-color="#00D6A3" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="#00FFC2" stop-opacity="0.25"/>
    </linearGradient>
    <style>
      .cursor {{ animation: blink 1.1s steps(1, end) infinite; }}
      .hud-spin {{ transform-origin: {ring_cx}px {ring_cy}px; animation: spin 14s linear infinite; }}
      .hud-pulse {{ animation: pulse 3s ease-in-out infinite; }}
      @keyframes blink {{ 0%, 50% {{ opacity: 1; }} 51%, 100% {{ opacity: 0.15; }} }}
      @keyframes spin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
      @keyframes pulse {{ 0%, 100% {{ opacity: 0.65; }} 50% {{ opacity: 1; }} }}
      @media (prefers-reduced-motion: reduce) {{
        .cursor, .hud-spin, .hud-pulse {{ animation: none; }}
      }}
    </style>
  </defs>

  <rect x="1" y="1" width="898" height="216" rx="16" fill="url(#cardBg)" stroke="url(#cardStroke)" stroke-width="1.3"/>
  <line x1="36" y1="2" x2="864" y2="2" stroke="#00FFC2" stroke-opacity="0.35" stroke-width="1"/>

  <circle cx="24" cy="19" r="3" fill="#00FFC2"/>
  <text x="35" y="23" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11.5">{html.escape(name)}</text>
  <text x="165" y="23" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11">// {html.escape(language)}</text>
  <circle cx="874" cy="19" r="3.5" fill="#00D6A3" class="hud-pulse"/>
  <line x1="1" y1="35" x2="899" y2="35" stroke="#00FFC2" stroke-opacity="0.18" stroke-width="1"/>

  <text x="{title_x}" y="74" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="22" font-weight="700">{html.escape(name)}</text>
  <rect x="{cursor_x:.1f}" y="71" width="11" height="2.5" rx="1" fill="#00FFC2" class="cursor"/>

  {desc_svg}
  {pills_svg}

  <circle cx="{ring_cx}" cy="{ring_cy}" r="38" fill="#0B1314" stroke="#00D6A3" stroke-opacity="0.25" stroke-width="2"/>
  <circle cx="{ring_cx}" cy="{ring_cy}" r="38" fill="none" stroke="#00FFC2" stroke-width="4" stroke-dasharray="72 28 38 100" stroke-linecap="round" class="hud-spin"/>
  <circle cx="{ring_cx}" cy="{ring_cy}" r="29" fill="none" stroke="#00D6A3" stroke-opacity="0.40" stroke-width="1" stroke-dasharray="4 6"/>
  <text x="{ring_cx}" y="{ring_cy + 1}" text-anchor="middle" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12" font-weight="700" letter-spacing="1.2">{ring_status}</text>
  <text x="{ring_cx}" y="{ring_cy + 15}" text-anchor="middle" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="8.5" letter-spacing="1">{ring_sub}</text>

  <line x1="22" y1="170" x2="878" y2="170" stroke="#00FFC2" stroke-opacity="0.16" stroke-width="1"/>
  <text x="26" y="196" fill="#00FFC2" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">★ {stars}</text>
  <text x="72" y="196" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{html.escape(updated_label)}</text>

  <rect x="748" y="180" width="128" height="26" rx="13" fill="#0D2624" stroke="#00FFC2" stroke-opacity="0.65" stroke-width="1.2"/>
  <text x="812" y="197" text-anchor="middle" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11" font-weight="700">{html.escape(cta_label)}</text>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")


def generate_visit_assets(username: str, out_dir: Path) -> None:
    generate_terminal_header_svg("CONNECT.SYS", "./visit.sh --channels", f"@{username}", out_dir / "visit-header.svg")

    buttons = [
        ("visit-github.svg", "G", "GitHub", f"@{username}", "0.45"),
        ("visit-linkedin.svg", "in", "LinkedIn", "navjotsinghsaini", "0.28"),
        ("visit-email.svg", "@", "Email", "navjotsinghsaini718", "0.28"),
    ]

    for filename, badge, platform, handle, glow_opacity in buttons:
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="286" height="72" viewBox="0 0 286 72" role="img" aria-label="{platform} {handle}">
  <defs>
    <linearGradient id="outerPanel" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#101A19"/>
      <stop offset="50%" stop-color="#0D3B33"/>
      <stop offset="100%" stop-color="#0B0F12"/>
    </linearGradient>
    <linearGradient id="pillBorder" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#00FFC2"/>
      <stop offset="50%" stop-color="#00D6A3"/>
      <stop offset="100%" stop-color="#00FFC2"/>
    </linearGradient>
    <filter id="softGlow" x="-10%" y="-20%" width="120%" height="140%">
      <feGaussianBlur stdDeviation="3" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <rect x="1" y="1" width="284" height="70" rx="18" fill="url(#outerPanel)" stroke="#00FFC2" stroke-opacity="0.25" stroke-width="1.2"/>
  <rect x="14" y="11" width="258" height="50" rx="25" fill="#0B1314" stroke="url(#pillBorder)" stroke-width="1.6" filter="url(#softGlow)" stroke-opacity="{glow_opacity}"/>
  <rect x="14" y="11" width="258" height="50" rx="25" fill="#0B1314" fill-opacity="0.88" stroke="url(#pillBorder)" stroke-width="1.4"/>

  <circle cx="46" cy="36" r="14" fill="#102926" stroke="#00FFC2" stroke-opacity="0.50" stroke-width="1"/>
  <text x="46" y="40.5" text-anchor="middle" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" font-weight="700">{html.escape(badge)}</text>

  <text x="72" y="30" fill="#00FFC2" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11.5" font-weight="700">{html.escape(platform)}</text>
  <text x="72" y="47" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14.5" font-weight="700">{html.escape(handle)}</text>
  <text x="254" y="40" text-anchor="end" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13">↗</text>
</svg>
'''
        (out_dir / filename).write_text(svg, encoding="utf-8")


def _compute_input_hash(stats: dict[str, Any], avatar_path: Path) -> str:
    h = hashlib.sha256()
    relevant = {
        k: stats.get(k)
        for k in (
            "username",
            "repositories",
            "stars",
            "forks",
            "contributions",
            "followers",
            "top_languages",
            "featured_projects",
        )
    }
    h.update(json.dumps(relevant, sort_keys=True).encode("utf-8"))
    h.update(avatar_path.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate GitHub profile README animation and HUD SVG assets.")
    parser.add_argument("--force", action="store_true", help="Regenerate assets even if inputs are unchanged.")
    args = parser.parse_args()

    if not STATS_PATH.exists():
        print(f"[error] Missing {STATS_PATH}. Run scripts/fetch_stats.py first.", file=sys.stderr)
        return 1

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    avatar_path = _find_avatar()
    gif_path = ASSETS_DIR / "profile-card.gif"

    state_hash = _compute_input_hash(stats, avatar_path)
    if not args.force and HASH_PATH.exists() and gif_path.exists() and (ASSETS_DIR / "tech-stack.svg").exists():
        try:
            prev_hash = json.loads(HASH_PATH.read_text(encoding="utf-8")).get("hash")
            if prev_hash == state_hash:
                print("Assets already up-to-date; skipping regeneration.")
                return 0
        except Exception:
            pass

    print("Generating teal HUD animated profile card GIF...")
    generate_gif(stats, avatar_path, gif_path)
    print(f"Generated {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")

    generate_tech_stack_svg(ASSETS_DIR / "tech-stack.svg")
    generate_technical_skills_svg(ASSETS_DIR / "technical-skills.svg")

    landmarks = stats.get("featured_projects", [])
    generate_terminal_header_svg("PROJECTS.LIST", "./projects.sh --all", f"{len(landmarks)} projects", ASSETS_DIR / "landmarks-header.svg")
    for proj in landmarks:
        generate_project_card_svg(proj, ASSETS_DIR / f"project-{proj['slug']}.svg", cta_label="View Project ↗")

    generate_visit_assets(stats.get("username", "navjot0079"), ASSETS_DIR)
    print("Generated all Tech Stack, Technical Skills, Landmarks, and Visit SVGs.")

    HASH_PATH.parent.mkdir(parents=True, exist_ok=True)
    HASH_PATH.write_text(json.dumps({"hash": state_hash}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
