"""Generate the teal HUD animated profile GIF, stats SVG, Landmarks cards, and Visit buttons."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "assets"
STATS_PATH = DATA_DIR / "stats.json"
HASH_PATH = DATA_DIR / ".asset_state.json"

CARD_W = 900
CARD_H = 480
CORNER_RADIUS = 22
NUM_FRAMES = 78
FRAME_DURATION_MS = 77  # ~13 fps -> 6.0s seamless loop

# Unified Teal/Green Futuristic Palette
PALETTE = {
    "bg": (11, 17, 19),          # #0B1113
    "card_dark": (9, 43, 43),    # #092B2B
    "teal_grad": (13, 107, 94),  # #0D6B5E
    "primary": (33, 199, 181),   # #21C7B5
    "border": (22, 143, 133),    # #168F85
    "cyan": (112, 229, 213),     # #70E5D5
    "text": (216, 245, 240),     # #D8F5F0
    "muted": (131, 189, 181),    # #83BDB5
}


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
    """Create dark teal/obsidian gradient card with cyber grid and CRT scanlines."""
    y, x = np.mgrid[0:CARD_H, 0:CARD_W].astype(np.float32)

    nx = x / CARD_W
    ny = y / CARD_H
    # Base #0B1113 with subtle teal-green atmospheric wash
    r = 9.0 + 4.0 * (1.0 - nx) * 0.5
    g = 17.0 + 18.0 * (1.0 - ny) * 0.6 + 12.0 * nx * 0.3
    b = 19.0 + 16.0 * (1.0 - ny) * 0.5 + 12.0 * nx * 0.3

    # Soft teal glow behind left identity block (#092B2B -> #0D6B5E)
    d_left = ((x - 220.0) / 310.0) ** 2 + ((y - 190.0) / 185.0) ** 2
    glow_left = np.exp(-d_left * 1.45)
    r += 4.0 * glow_left
    g += 38.0 * glow_left
    b += 35.0 * glow_left

    # Subtle teal highlight top-center
    d_top = ((x - 440.0) / 280.0) ** 2 + ((y - 40.0) / 120.0) ** 2
    glow_top = np.exp(-d_top * 1.8)
    r += 4.0 * glow_top
    g += 34.0 * glow_top
    b += 30.0 * glow_top

    # Ambient teal glow inside HUD circle
    d_hud = ((x - hud_cx) ** 2 + (y - hud_cy) ** 2) / (150.0 ** 2)
    glow_hud = np.exp(-d_hud * 1.4)
    r += 6.0 * glow_hud
    g += 44.0 * glow_hud
    b += 40.0 * glow_hud

    # Faint cyber grid inside HUD region
    grid_mask = np.exp(-((x - hud_cx) ** 2 + (y - hud_cy) ** 2) / (158.0 ** 2))
    grid_lines = ((np.mod(x - hud_cx, 22.0) < 1.0) | (np.mod(y - hud_cy, 22.0) < 1.0)).astype(np.float32)
    r += 6.0 * grid_lines * grid_mask
    g += 28.0 * grid_lines * grid_mask
    b += 26.0 * grid_lines * grid_mask

    # Subtle horizontal CRT scanlines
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
    """Crop square region of avatar and convert to a crisp pixel-art color grid."""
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
    """Render static teal card border, top bar, and bottom telemetry statistics."""
    base_rgb = _build_base_background(hud_cx, hud_cy)
    img = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(img)

    # Outer rounded card border (#168F85) + top highlight (#70E5D5)
    draw.rounded_rectangle((1, 1, CARD_W - 2, CARD_H - 2), radius=CORNER_RADIUS, outline=(22, 143, 133, 255), width=2)
    draw.line([(80, 2), (CARD_W - 80, 2)], fill=(112, 229, 213, 145), width=1)

    username = stats.get("username", "navjot0079")
    _draw_tracked_text(draw, (46, 26), f"{username.upper()} / LIVING IDENTITY", fonts["top"], (131, 189, 181, 255), tracking=2)

    handle_text = f"@{username}"
    hb = draw.textbbox((0, 0), handle_text, font=fonts["top"])
    draw.text((CARD_W - 46 - (hb[2] - hb[0]), 26), handle_text, font=fonts["top"], fill=(131, 189, 181, 255))

    # Divider above bottom telemetry
    draw.line([(46, 372), (CARD_W - 46, 372)], fill=(22, 110, 104, 255), width=1)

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
        gdraw.ellipse((dx - 6, dy - 6, dx + 6, dy + 6), fill=(33, 199, 181, 115))
        draw.ellipse((dx - 2, dy - 2, dx + 2, dy + 2), fill=(112, 229, 213, 255))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(3))
    img = Image.alpha_composite(img, glow_layer)

    draw = ImageDraw.Draw(img)
    tag = "GITHUB TELEMETRY // LIVE"
    tb = draw.textbbox((0, 0), tag, font=fonts["footer"])
    draw.text((CARD_W - 46 - (tb[2] - tb[0]), 452), tag, font=fonts["footer"], fill=(82, 138, 132, 225))

    return img


def _render_identity_text_layer(fonts: dict[str, Any], typing_ratio: float = 1.0) -> Image.Image:
    """Render identity text layer cleanly in the teal/mint palette."""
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
        _draw_tracked_text(draw, (46, 96), eyebrow_vis, fonts["eyebrow"], (33, 199, 181, 255), tracking=2)

    if l1_vis or l2_vis:
        glow = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow)
        if l1_vis:
            glow_draw.text((46, 128), l1_vis, font=fonts["name"], fill=(33, 199, 181, 80))
        if l2_vis:
            glow_draw.text((46, 184), l2_vis, font=fonts["name"], fill=(33, 199, 181, 80))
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
        draw.text((46, 282), tech_vis, font=fonts["tech"], fill=(112, 229, 213, 240))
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
        color = (112, 229, 213) if i % 2 == 0 else (33, 199, 181)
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
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 158, base_a + 6, base_a + 78, (112, 229, 213, 195), width=2)
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 158, base_a + 88, base_a + 110, (33, 199, 181, 140), width=1)

            base_b = rot_inner + k * 120.0
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 146, base_b + 12, base_b + 58, (22, 143, 133, 150), width=1)
            _draw_arc_deg(hdraw, hud_cx, hud_cy, 146, base_b + 72, base_b + 106, (112, 229, 213, 110), width=1)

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
                cr = min(255, int(rgb[0] * shimmer + flash * 85))
                cg = min(255, int(rgb[1] * shimmer + flash * 175))
                cb = min(255, int(rgb[2] * shimmer + flash * 160))
                hdraw.rectangle((px, py, px + cell - 1, py + cell - 1), fill=(cr, cg, cb, alpha))

        if scan_progress is not None:
            beam_y = int((gy0 - 12) + scan_progress * (grid_px + 26))
            dy = beam_y - hud_cy
            if abs(dy) < 156:
                half_w = int(math.sqrt(max(0.0, 156.0 ** 2 - dy ** 2)))
                bx1, bx2 = hud_cx - half_w, hud_cx + half_w
                beam_layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
                bdraw = ImageDraw.Draw(beam_layer)
                bdraw.line([(bx1, beam_y), (bx2, beam_y)], fill=(33, 199, 181, 175), width=9)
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


def generate_stats_svg(stats: dict[str, Any], out_path: Path) -> None:
    """Generate a cohesive teal-green HUD GitHub Telemetry & Top Languages SVG."""
    username = stats.get("username", "navjot0079")
    repos = stats.get("repositories", 0)
    stars = stats.get("stars", 0)
    contribs = stats.get("contributions")
    contrib_str = f"{contribs:,}" if isinstance(contribs, int) else "N/A"
    followers = stats.get("followers", 0)
    updated_date = stats.get("updated_date", "")
    langs: list[dict[str, Any]] = stats.get("top_languages", [])[:6]

    # Cohesive teal/emerald/mint spectrum (no purple/pink/red/blue)
    teal_shades = ["#21C7B5", "#70E5D5", "#168F85", "#0D6B5E", "#83BDB5", "#34D399"]

    bar_x = 468
    bar_y = 100
    bar_w = 386
    bar_h = 10
    total_pct = sum(float(l.get("percent", 0)) for l in langs) or 100.0
    cur_x = float(bar_x)
    bar_rects = []
    legend_items = []
    for i, lang in enumerate(langs):
        name = html.escape(lang["name"])
        pct = float(lang["percent"])
        seg_w = (pct / total_pct) * bar_w
        color = teal_shades[i % len(teal_shades)]
        bar_rects.append(
            f'<rect x="{cur_x:.1f}" y="{bar_y}" width="{max(seg_w, 2):.1f}" height="{bar_h}" fill="{color}" />'
        )
        cur_x += seg_w

        col = i % 2
        row = i // 2
        lx = 468 + col * 195
        ly = 132 + row * 26
        legend_items.append(
            f'<circle cx="{lx + 5}" cy="{ly - 4}" r="4" fill="{color}" />'
            f'<text x="{lx + 16}" y="{ly}" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{name}</text>'
            f'<text x="{lx + 165}" y="{ly}" text-anchor="end" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{pct:.1f}%</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="220" viewBox="0 0 900 220" role="img" aria-label="GitHub Telemetry for {html.escape(username)}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#092B2B"/>
      <stop offset="55%" stop-color="#0B1113"/>
      <stop offset="100%" stop-color="#082425"/>
    </linearGradient>
    <linearGradient id="borderGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#168F85"/>
      <stop offset="50%" stop-color="#21C7B5"/>
      <stop offset="100%" stop-color="#168F85"/>
    </linearGradient>
    <clipPath id="barClip">
      <rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="5"/>
    </clipPath>
  </defs>

  <rect x="1" y="1" width="898" height="218" rx="18" fill="url(#bgGrad)" stroke="url(#borderGrad)" stroke-width="1.5"/>

  <circle cx="40" cy="33" r="3.5" fill="#21C7B5"/>
  <text x="52" y="37" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12" letter-spacing="2">TELEMETRY // REPOSITORY MATRIX</text>
  <text x="858" y="37" text-anchor="end" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11">UPDATED {html.escape(updated_date)}</text>
  <line x1="36" y1="54" x2="864" y2="54" stroke="#134E4A" stroke-width="1"/>

  <rect x="36" y="72" width="186" height="58" rx="10" fill="#071B1C" stroke="#168F85" stroke-width="1"/>
  <circle cx="52" cy="91" r="3" fill="#21C7B5"/>
  <text x="62" y="95" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10" letter-spacing="1.2">REPOSITORIES</text>
  <text x="52" y="119" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="22" font-weight="700">{repos}</text>

  <rect x="236" y="72" width="186" height="58" rx="10" fill="#071B1C" stroke="#168F85" stroke-width="1"/>
  <circle cx="252" cy="91" r="3" fill="#70E5D5"/>
  <text x="262" y="95" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10" letter-spacing="1.2">TOTAL STARS</text>
  <text x="252" y="119" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="22" font-weight="700">{stars}</text>

  <rect x="36" y="142" width="186" height="58" rx="10" fill="#071B1C" stroke="#168F85" stroke-width="1"/>
  <circle cx="52" cy="161" r="3" fill="#21C7B5"/>
  <text x="62" y="165" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10" letter-spacing="1.2">CONTRIBUTIONS (1Y)</text>
  <text x="52" y="189" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="22" font-weight="700">{contrib_str}</text>

  <rect x="236" y="142" width="186" height="58" rx="10" fill="#071B1C" stroke="#168F85" stroke-width="1"/>
  <circle cx="252" cy="161" r="3" fill="#70E5D5"/>
  <text x="262" y="165" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10" letter-spacing="1.2">FOLLOWERS</text>
  <text x="252" y="189" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="22" font-weight="700">{followers}</text>

  <line x1="444" y1="72" x2="444" y2="200" stroke="#134E4A" stroke-width="1"/>

  <text x="468" y="86" fill="#70E5D5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11" letter-spacing="1.5">LANGUAGE DISTRIBUTION</text>
  <rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="5" fill="#071B1C"/>
  <g clip-path="url(#barClip)">
    {''.join(bar_rects)}
  </g>
  {''.join(legend_items)}
</svg>
'''
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def _wrap_description(text: str, max_chars: int = 38, max_lines: int = 2) -> list[str]:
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


def generate_landmarks_header_svg(project_count: int, out_path: Path) -> None:
    """Generate the Landmarks terminal header banner matching Reference 1."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="58" viewBox="0 0 900 58" role="img" aria-label="Landmarks Projects Terminal Header">
  <defs>
    <linearGradient id="hdrGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#092B2B"/>
      <stop offset="35%" stop-color="#0D6B5E"/>
      <stop offset="100%" stop-color="#072223"/>
    </linearGradient>
    <linearGradient id="hdrBorder" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#168F85"/>
      <stop offset="50%" stop-color="#21C7B5"/>
      <stop offset="100%" stop-color="#168F85"/>
    </linearGradient>
  </defs>
  <rect x="1" y="1" width="898" height="56" rx="14" fill="url(#hdrGrad)" stroke="url(#hdrBorder)" stroke-width="1.4"/>
  <circle cx="24" cy="29" r="4" fill="#21C7B5"/>
  <text x="38" y="33" fill="#70E5D5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" letter-spacing="2">PROJECTS.LIST</text>
  <text x="195" y="33" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">./projects.sh --all</text>
  <text x="874" y="33" text-anchor="end" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">{project_count} projects</text>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")


def generate_project_card_svg(project: dict[str, Any], out_path: Path) -> None:
    """Generate an individual clickable teal HUD project card matching Reference 1."""
    name = project["name"]
    desc_lines = _wrap_description(project.get("description") or "Full-stack developer project.", max_chars=36, max_lines=2)
    topics: list[str] = list(project.get("topics") or [])[:3]
    stars = int(project.get("stars", 0))
    updated_label = project.get("updated_label", "updated recently")
    has_demo = bool(project.get("homepage"))

    # Position title & animated cursor cleanly
    title_x = 22
    cursor_x = title_x + len(name) * 11.4 + 6

    # Build description tspans
    desc_svg = ""
    for idx, line in enumerate(desc_lines):
        dy = 104 + idx * 18
        desc_svg += (
            f'<text x="22" y="{dy}" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" '
            f'font-size="12">{html.escape(line)}</text>'
        )

    # Fit up to 3 topic pills inside x=22..298 without overflow
    pills_svg = ""
    px = 22
    for tag in topics:
        label = tag if len(tag) <= 16 else tag[:14] + ".."
        pill_w = max(56, len(label) * 7.2 + 20)
        if px + pill_w > 304:
            break
        pills_svg += (
            f'<rect x="{px:.1f}" y="136" width="{pill_w:.1f}" height="22" rx="11" fill="#0B2F2F" stroke="#168F85" stroke-width="1"/>'
            f'<text x="{px + pill_w / 2:.1f}" y="151" text-anchor="middle" fill="#70E5D5" '
            f'font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="10.5">{html.escape(label)}</text>'
        )
        px += pill_w + 8

    ring_cx, ring_cy = 368, 108
    ring_status = "LIVE" if has_demo else "CODE"
    ring_sub = "DEPLOYED" if has_demo else "GITHUB"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="440" height="224" viewBox="0 0 440 224" role="img" aria-label="{html.escape(name)} — View Project on GitHub">
  <defs>
    <linearGradient id="cardBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#092B2B"/>
      <stop offset="50%" stop-color="#071C1D"/>
      <stop offset="100%" stop-color="#0B1113"/>
    </linearGradient>
    <linearGradient id="cardStroke" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#21C7B5"/>
      <stop offset="55%" stop-color="#168F85"/>
      <stop offset="100%" stop-color="#0D6B5E"/>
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

  <rect x="1" y="1" width="438" height="222" rx="16" fill="url(#cardBg)" stroke="url(#cardStroke)" stroke-width="1.4"/>
  <line x1="28" y1="2" x2="412" y2="2" stroke="#70E5D5" stroke-opacity="0.35" stroke-width="1"/>

  <!-- Card Terminal Top Bar -->
  <circle cx="22" cy="19" r="3" fill="#21C7B5"/>
  <text x="32" y="23" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11">{html.escape(name)}</text>
  <circle cx="418" cy="19" r="3.5" fill="#21C7B5" class="hud-pulse"/>
  <line x1="1" y1="35" x2="439" y2="35" stroke="#134E4A" stroke-width="1"/>

  <!-- Title + Cursor -->
  <text x="{title_x}" y="76" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="20" font-weight="700">{html.escape(name)}</text>
  <rect x="{cursor_x:.1f}" y="73" width="10" height="2.5" rx="1" fill="#21C7B5" class="cursor"/>

  <!-- Description & Tags -->
  {desc_svg}
  {pills_svg}

  <!-- Decorative Animated HUD Ring (No Fake Percentages) -->
  <circle cx="{ring_cx}" cy="{ring_cy}" r="36" fill="#07191A" stroke="#134E4A" stroke-width="2"/>
  <circle cx="{ring_cx}" cy="{ring_cy}" r="36" fill="none" stroke="#21C7B5" stroke-width="4" stroke-dasharray="68 28 36 94" stroke-linecap="round" class="hud-spin"/>
  <circle cx="{ring_cx}" cy="{ring_cy}" r="27" fill="none" stroke="#70E5D5" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="4 6"/>
  <text x="{ring_cx}" y="{ring_cy + 1}" text-anchor="middle" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12" font-weight="700" letter-spacing="1.2">{ring_status}</text>
  <text x="{ring_cx}" y="{ring_cy + 14}" text-anchor="middle" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="8" letter-spacing="1">{ring_sub}</text>

  <!-- Bottom Metadata + View Project CTA -->
  <line x1="18" y1="176" x2="422" y2="176" stroke="#134E4A" stroke-opacity="0.7" stroke-width="1"/>
  <text x="22" y="201" fill="#70E5D5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11.5">★ {stars}</text>
  <text x="64" y="201" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11.5">{html.escape(updated_label)}</text>

  <rect x="306" y="185" width="116" height="26" rx="13" fill="#0B2F2F" stroke="#21C7B5" stroke-width="1.2"/>
  <text x="364" y="202" text-anchor="middle" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11" font-weight="700">View Project ↗</text>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")


def generate_visit_assets(username: str, out_dir: Path) -> None:
    """Generate the Visit terminal banner and 3 glowing teal social pill buttons."""
    # Banner header matching Reference 2's teal outer frame aesthetic
    banner_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="58" viewBox="0 0 900 58" role="img" aria-label="Visit Social Channels">
  <defs>
    <linearGradient id="vGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#092B2B"/>
      <stop offset="40%" stop-color="#0D6B5E"/>
      <stop offset="100%" stop-color="#072223"/>
    </linearGradient>
    <linearGradient id="vBorder" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#168F85"/>
      <stop offset="50%" stop-color="#21C7B5"/>
      <stop offset="100%" stop-color="#168F85"/>
    </linearGradient>
  </defs>
  <rect x="1" y="1" width="898" height="56" rx="16" fill="url(#vGrad)" stroke="url(#vBorder)" stroke-width="1.4"/>
  <circle cx="24" cy="29" r="4" fill="#21C7B5"/>
  <text x="38" y="33" fill="#70E5D5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" letter-spacing="2">CONNECT.SYS</text>
  <text x="180" y="33" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">./visit.sh --channels</text>
  <text x="874" y="33" text-anchor="end" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="12">@{html.escape(username)}</text>
</svg>
'''
    (out_dir / "visit-header.svg").write_text(banner_svg, encoding="utf-8")

    buttons = [
        {
            "filename": "visit-github.svg",
            "badge": "G",
            "platform": "GitHub",
            "handle": f"@{username}",
            "primary": True,
        },
        {
            "filename": "visit-linkedin.svg",
            "badge": "in",
            "platform": "LinkedIn",
            "handle": "navjotsinghsaini",
            "primary": False,
        },
        {
            "filename": "visit-email.svg",
            "badge": "@",
            "platform": "Email",
            "handle": "navjotsinghsaini718",
            "primary": False,
        },
    ]

    for btn in buttons:
        glow_opacity = "0.45" if btn["primary"] else "0.28"
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="286" height="72" viewBox="0 0 286 72" role="img" aria-label="{btn['platform']} {btn['handle']}">
  <defs>
    <linearGradient id="outerPanel" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#092B2B"/>
      <stop offset="50%" stop-color="#0D6B5E"/>
      <stop offset="100%" stop-color="#072223"/>
    </linearGradient>
    <linearGradient id="pillBorder" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#70E5D5"/>
      <stop offset="50%" stop-color="#168F85"/>
      <stop offset="100%" stop-color="#21C7B5"/>
    </linearGradient>
    <filter id="softGlow" x="-10%" y="-20%" width="120%" height="140%">
      <feGaussianBlur stdDeviation="3" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <!-- Outer Teal Container Slice -->
  <rect x="1" y="1" width="284" height="70" rx="18" fill="url(#outerPanel)" stroke="#168F85" stroke-width="1.2"/>

  <!-- Dark Inner Pill matching Reference 2 -->
  <rect x="14" y="11" width="258" height="50" rx="25" fill="#071B1C" stroke="url(#pillBorder)" stroke-width="1.6" filter="url(#softGlow)" stroke-opacity="{glow_opacity}"/>
  <rect x="14" y="11" width="258" height="50" rx="25" fill="#071B1C" fill-opacity="0.88" stroke="url(#pillBorder)" stroke-width="1.4"/>

  <!-- Icon Circle -->
  <circle cx="46" cy="36" r="14" fill="#123A3A" stroke="#21C7B5" stroke-opacity="0.55" stroke-width="1"/>
  <text x="46" y="40.5" text-anchor="middle" fill="#D8F5F0" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13" font-weight="700">{html.escape(btn['badge'])}</text>

  <!-- Platform & Handle -->
  <text x="72" y="30" fill="#70E5D5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="11.5" font-weight="700">{html.escape(btn['platform'])}</text>
  <text x="72" y="47" fill="#D8F5F0" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14.5" font-weight="700">{html.escape(btn['handle'])}</text>

  <text x="254" y="40" text-anchor="end" fill="#83BDB5" font-family="ui-monospace, SFMono-Regular, Consolas, monospace" font-size="13">↗</text>
</svg>
'''
        (out_dir / btn["filename"]).write_text(svg, encoding="utf-8")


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
    svg_path = ASSETS_DIR / "github-stats.svg"

    state_hash = _compute_input_hash(stats, avatar_path)
    if not args.force and HASH_PATH.exists() and gif_path.exists() and svg_path.exists():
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

    print("Generating teal GitHub telemetry SVG...")
    generate_stats_svg(stats, svg_path)
    print(f"Generated {svg_path} ({svg_path.stat().st_size / 1024:.1f} KB)")

    projects = stats.get("featured_projects", [])
    generate_landmarks_header_svg(len(projects), ASSETS_DIR / "landmarks-header.svg")
    for proj in projects:
        card_out = ASSETS_DIR / f"project-{proj['slug']}.svg"
        generate_project_card_svg(proj, card_out)
        print(f"Generated {card_out}")

    generate_visit_assets(stats.get("username", "navjot0079"), ASSETS_DIR)
    print("Generated Visit header and social pill SVGs.")

    HASH_PATH.parent.mkdir(parents=True, exist_ok=True)
    HASH_PATH.write_text(json.dumps({"hash": state_hash}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
