#!/usr/bin/env python3
"""
ACNH Design Colorizer + QR Export

Generates a scannable ACNL-format QR code from a 32x32 PNG.
The QR is compatible with NookLink / Animal Crossing: New Horizons.

Usage:
    python script.py
    python script.py --preview

Dependencies:
    pip install pillow numpy qrcode[pil] imageio
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import imageio.v3 as iio
    import numpy as np
    import qrcode
    from PIL import Image
except ModuleNotFoundError as exc:
    missing = exc.name or "a required package"
    print(
        f"Missing dependency: {missing}.\n"
        "Install required packages with:\n"
        "  pip install pillow numpy qrcode[pil] imageio"
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SOURCE_DIR = Path("source")
OUTPUT_DIR = Path("output")
PREVIEW_NAME = "preview_remapped.png"
PREVIEW_LARGE_NAME = "preview_remapped_large.png"
QR_NAME = "qr_code.png"

RGB = Tuple[int, int, int]


class ScriptError(Exception):
    """User-facing error for friendly exits."""


# ---------------------------------------------------------------------------
# Official ACNL 159-color palette
# Extracted from ACNHDesignPatternEditor  ACNLFileFormat.Colors[]
# 16 hue groups x 9 shades + 15 greys.  Index 0xFF is unused/null.
# ---------------------------------------------------------------------------

# fmt: off
ACNL_PALETTE: Dict[int, RGB] = {
    # Pinks (0x00-0x08)
    0x00: (0xFF, 0xEE, 0xFF), 0x01: (0xFF, 0x99, 0xAA), 0x02: (0xEE, 0x55, 0x99),
    0x03: (0xFF, 0x66, 0xAA), 0x04: (0xFF, 0x00, 0x66), 0x05: (0xBB, 0x44, 0x77),
    0x06: (0xCC, 0x00, 0x55), 0x07: (0x99, 0x00, 0x33), 0x08: (0x55, 0x22, 0x33),
    0x0F: (0xFF, 0xFF, 0xFF),  # Grey 1 (white)

    # Reds (0x10-0x18)
    0x10: (0xFF, 0xBB, 0xCC), 0x11: (0xFF, 0x77, 0x77), 0x12: (0xDD, 0x32, 0x10),
    0x13: (0xFF, 0x55, 0x44), 0x14: (0xFF, 0x00, 0x00), 0x15: (0xCC, 0x66, 0x66),
    0x16: (0xBB, 0x44, 0x44), 0x17: (0xBB, 0x00, 0x00), 0x18: (0x88, 0x22, 0x22),
    0x1F: (0xEE, 0xEE, 0xEE),  # Grey 2

    # Oranges (0x20-0x28)
    0x20: (0xDD, 0xCD, 0xBB), 0x21: (0xFF, 0xCD, 0x66), 0x22: (0xDD, 0x66, 0x22),
    0x23: (0xFF, 0xAA, 0x22), 0x24: (0xFF, 0x66, 0x00), 0x25: (0xBB, 0x88, 0x55),
    0x26: (0xDD, 0x44, 0x00), 0x27: (0xBB, 0x44, 0x00), 0x28: (0x66, 0x32, 0x10),
    0x2F: (0xDD, 0xDD, 0xDD),  # Grey 3

    # Pastels / Peach (0x30-0x38)
    0x30: (0xFF, 0xEE, 0xDD), 0x31: (0xFF, 0xDD, 0xCC), 0x32: (0xFF, 0xCD, 0xAA),
    0x33: (0xFF, 0xBB, 0x88), 0x34: (0xFF, 0xAA, 0x88), 0x35: (0xDD, 0x88, 0x66),
    0x36: (0xBB, 0x66, 0x44), 0x37: (0x99, 0x55, 0x33), 0x38: (0x88, 0x44, 0x22),
    0x3F: (0xCC, 0xCD, 0xCC),  # Grey 4

    # Purple (0x40-0x48)
    0x40: (0xFF, 0xCD, 0xFF), 0x41: (0xEE, 0x88, 0xFF), 0x42: (0xCC, 0x66, 0xDD),
    0x43: (0xBB, 0x88, 0xCC), 0x44: (0xCC, 0x00, 0xFF), 0x45: (0x99, 0x66, 0x99),
    0x46: (0x88, 0x00, 0xAA), 0x47: (0x55, 0x00, 0x77), 0x48: (0x33, 0x00, 0x44),
    0x4F: (0xBB, 0xBB, 0xBB),  # Grey 5

    # Magenta / Pink (0x50-0x58)
    0x50: (0xFF, 0xBB, 0xFF), 0x51: (0xFF, 0x99, 0xFF), 0x52: (0xDD, 0x22, 0xBB),
    0x53: (0xFF, 0x55, 0xEE), 0x54: (0xFF, 0x00, 0xCC), 0x55: (0x88, 0x55, 0x77),
    0x56: (0xBB, 0x00, 0x99), 0x57: (0x88, 0x00, 0x66), 0x58: (0x55, 0x00, 0x44),
    0x5F: (0xAA, 0xAA, 0xAA),  # Grey 6

    # Brown (0x60-0x68)
    0x60: (0xDD, 0xBB, 0x99), 0x61: (0xCC, 0xAA, 0x77), 0x62: (0x77, 0x44, 0x33),
    0x63: (0xAA, 0x77, 0x44), 0x64: (0x99, 0x32, 0x00), 0x65: (0x77, 0x32, 0x22),
    0x66: (0x55, 0x22, 0x00), 0x67: (0x33, 0x10, 0x00), 0x68: (0x22, 0x10, 0x00),
    0x6F: (0x99, 0x99, 0x99),  # Grey 7

    # Yellow (0x70-0x78)
    0x70: (0xFF, 0xFF, 0xCC), 0x71: (0xFF, 0xFF, 0x77), 0x72: (0xDD, 0xDD, 0x22),
    0x73: (0xFF, 0xFF, 0x00), 0x74: (0xFF, 0xDD, 0x00), 0x75: (0xCC, 0xAA, 0x00),
    0x76: (0x99, 0x99, 0x00), 0x77: (0x88, 0x77, 0x00), 0x78: (0x55, 0x55, 0x00),
    0x7F: (0x88, 0x88, 0x88),  # Grey 8

    # Blue-purple (0x80-0x88)
    0x80: (0xDD, 0xBB, 0xFF), 0x81: (0xBB, 0x99, 0xEE), 0x82: (0x66, 0x32, 0xCC),
    0x83: (0x99, 0x55, 0xFF), 0x84: (0x66, 0x00, 0xFF), 0x85: (0x55, 0x44, 0x88),
    0x86: (0x44, 0x00, 0x99), 0x87: (0x22, 0x00, 0x66), 0x88: (0x22, 0x10, 0x33),
    0x8F: (0x77, 0x77, 0x77),  # Grey 9

    # Blue (0x90-0x98)
    0x90: (0xBB, 0xBB, 0xFF), 0x91: (0x88, 0x99, 0xFF), 0x92: (0x33, 0x32, 0xAA),
    0x93: (0x33, 0x55, 0xEE), 0x94: (0x00, 0x00, 0xFF), 0x95: (0x33, 0x32, 0x88),
    0x96: (0x00, 0x00, 0xAA), 0x97: (0x10, 0x10, 0x66), 0x98: (0x00, 0x00, 0x22),
    0x9F: (0x66, 0x66, 0x66),  # Grey 10

    # Green (0xA0-0xA8)
    0xA0: (0x99, 0xEE, 0xBB), 0xA1: (0x66, 0xCD, 0x77), 0xA2: (0x22, 0x66, 0x10),
    0xA3: (0x44, 0xAA, 0x33), 0xA4: (0x00, 0x88, 0x33), 0xA5: (0x55, 0x77, 0x55),
    0xA6: (0x22, 0x55, 0x00), 0xA7: (0x10, 0x32, 0x22), 0xA8: (0x00, 0x22, 0x10),
    0xAF: (0x55, 0x55, 0x55),  # Grey 11

    # Yellow-green (0xB0-0xB8)
    0xB0: (0xDD, 0xFF, 0xBB), 0xB1: (0xCC, 0xFF, 0x88), 0xB2: (0x88, 0xAA, 0x55),
    0xB3: (0xAA, 0xDD, 0x88), 0xB4: (0x88, 0xFF, 0x00), 0xB5: (0xAA, 0xBB, 0x99),
    0xB6: (0x66, 0xBB, 0x00), 0xB7: (0x55, 0x99, 0x00), 0xB8: (0x33, 0x66, 0x00),
    0xBF: (0x44, 0x44, 0x44),  # Grey 12

    # Light blue (0xC0-0xC8)
    0xC0: (0xBB, 0xDD, 0xFF), 0xC1: (0x77, 0xCD, 0xFF), 0xC2: (0x33, 0x55, 0x99),
    0xC3: (0x66, 0x99, 0xFF), 0xC4: (0x10, 0x77, 0xFF), 0xC5: (0x44, 0x77, 0xAA),
    0xC6: (0x22, 0x44, 0x77), 0xC7: (0x00, 0x22, 0x77), 0xC8: (0x00, 0x10, 0x44),
    0xCF: (0x33, 0x32, 0x33),  # Grey 13

    # Cyan (0xD0-0xD8)
    0xD0: (0xAA, 0xFF, 0xFF), 0xD1: (0x55, 0xFF, 0xFF), 0xD2: (0x00, 0x88, 0xBB),
    0xD3: (0x55, 0xBB, 0xCC), 0xD4: (0x00, 0xCD, 0xFF), 0xD5: (0x44, 0x99, 0xAA),
    0xD6: (0x00, 0x66, 0x88), 0xD7: (0x00, 0x44, 0x55), 0xD8: (0x00, 0x22, 0x33),
    0xDF: (0x22, 0x22, 0x22),  # Grey 14

    # Teal (0xE0-0xE8)
    0xE0: (0xCC, 0xFF, 0xEE), 0xE1: (0xAA, 0xEE, 0xDD), 0xE2: (0x33, 0xCD, 0xAA),
    0xE3: (0x55, 0xEE, 0xBB), 0xE4: (0x00, 0xFF, 0xCC), 0xE5: (0x77, 0xAA, 0xAA),
    0xE6: (0x00, 0xAA, 0x99), 0xE7: (0x00, 0x88, 0x77), 0xE8: (0x00, 0x44, 0x33),
    0xEF: (0x00, 0x00, 0x00),  # Grey 15 (black)

    # Bright green (0xF0-0xF8)
    0xF0: (0xAA, 0xFF, 0xAA), 0xF1: (0x77, 0xFF, 0x77), 0xF2: (0x66, 0xDD, 0x44),
    0xF3: (0x00, 0xFF, 0x00), 0xF4: (0x22, 0xDD, 0x22), 0xF5: (0x55, 0xBB, 0x55),
    0xF6: (0x00, 0xBB, 0x00), 0xF7: (0x00, 0x88, 0x00), 0xF8: (0x22, 0x44, 0x22),
}
# fmt: on

# Pre-compute sorted lists for fast vectorised lookup.
_PAL_INDICES = sorted(ACNL_PALETTE.keys())
_PAL_RGB_ARRAY = np.array([ACNL_PALETTE[i] for i in _PAL_INDICES], dtype=np.int32)  # (159, 3)


# ---------------------------------------------------------------------------
# Perceptual colour distance  (RGB -> CIELAB -> Delta-E)
# ---------------------------------------------------------------------------

def _rgb_to_lab(rgb_array: np.ndarray) -> np.ndarray:
    """
    Convert an (N, 3) array of sRGB uint8 values to CIELAB float64.

    Steps: sRGB 0-255 -> linear RGB -> XYZ (D65) -> CIELAB.
    """
    # 1. Linearise sRGB
    srgb = rgb_array.astype(np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # 2. Linear RGB -> XYZ  (sRGB matrix, D65 illuminant)
    #    Rows: X, Y, Z
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = linear @ M.T  # (N, 3)

    # 3. XYZ -> CIELAB  (D65 white point: 0.95047, 1.0, 1.08883)
    ref = np.array([0.95047, 1.0, 1.08883])
    xyz_n = xyz / ref
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > epsilon, np.cbrt(xyz_n), (kappa * xyz_n + 16.0) / 116.0)

    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=1)  # (N, 3)


# Pre-compute ACNL palette in CIELAB for perceptual matching.
_PAL_LAB_ARRAY = _rgb_to_lab(_PAL_RGB_ARRAY.astype(np.uint8))
# Pre-compute palette chroma (distance from neutral axis in a*b* plane).
_PAL_CHROMA = np.sqrt(_PAL_LAB_ARRAY[:, 1] ** 2 + _PAL_LAB_ARRAY[:, 2] ** 2)


# ---------------------------------------------------------------------------
# Folder & file helpers
# ---------------------------------------------------------------------------

def ensure_folders() -> None:
    """Create source/ and output/ folders if they don't exist."""
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_pngs(source_dir: Path) -> List[Path]:
    """Return all PNG files in source/, otherwise raise a nice error."""
    png_files = sorted(
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".png"
    )
    if len(png_files) == 0:
        raise ScriptError(
            "No PNG found in source/. Please put one or more 32x32 PNG files in source/ and run again."
        )
    return png_files


def load_rgba_image(path: Path) -> Image.Image:
    """Load an image with Pillow and convert to RGBA."""
    try:
        img = Image.open(path).convert("RGBA")
    except Exception as exc:
        raise ScriptError(f"Could not load PNG '{path}': {exc}") from exc
    if img.size != (32, 32):
        raise ScriptError(
            f"Image must be exactly 32x32 pixels. Got {img.size[0]}x{img.size[1]} from '{path.name}'."
        )
    return img


# ---------------------------------------------------------------------------
# ACNL palette colour matching
# ---------------------------------------------------------------------------

def closest_acnl_index(rgb: RGB) -> int:
    """Return the ACNL palette *index byte* closest to the given RGB.

    Uses CIELAB Delta-E with three perceptual corrections:
      1. Chroma-loss penalty  – prevents warm/coloured pixels mapping to grey.
      2. Chroma-gain penalty  – prevents muted tones mapping to overly vivid entries.
      3. Hue-shift penalty    – penalises large hue rotations so pinks stay pink.
    """
    c_lab = _rgb_to_lab(np.array([rgb], dtype=np.uint8))  # (1, 3)
    delta = _PAL_LAB_ARRAY - c_lab  # (159, 3)
    de_sq = np.sum(delta ** 2, axis=1)  # (159,)

    # Source chroma & hue
    a_src = float(c_lab[0, 1])
    b_src = float(c_lab[0, 2])
    C_src = float(np.sqrt(a_src ** 2 + b_src ** 2))

    if C_src > 4.0:
        # --- Chroma-loss penalty (muted source -> grey is bad) ---
        chroma_loss = np.maximum(0.0, C_src - _PAL_CHROMA)
        de_sq = de_sq + (chroma_loss * 3.0) ** 2

        # --- Chroma-gain penalty (muted source -> vivid is bad) ---
        # Lighter weight than loss so we still prefer colour over grey,
        # but push away from overly saturated matches.
        chroma_gain = np.maximum(0.0, _PAL_CHROMA - C_src)
        de_sq = de_sq + (chroma_gain * 1.8) ** 2

        # --- Hue-shift penalty ---
        # Penalise palette entries whose hue angle differs significantly
        # from the source.  Only applied to palette entries that themselves
        # have visible chroma (greys have undefined hue).
        h_src = np.arctan2(b_src, a_src)  # radians
        h_pal = np.arctan2(_PAL_LAB_ARRAY[:, 2], _PAL_LAB_ARRAY[:, 1])
        # Shortest angular difference
        dh = np.abs(h_pal - h_src)
        dh = np.minimum(dh, 2.0 * np.pi - dh)
        # Scale by minimum of source/palette chroma so it only matters
        # when both colours are chromatic.
        C_min = np.minimum(C_src, _PAL_CHROMA)
        hue_penalty = dh * C_min * 0.6
        de_sq = de_sq + hue_penalty ** 2

    best = int(np.argmin(de_sq))
    return _PAL_INDICES[best]


def extract_unique_nontransparent_colors(rgba: np.ndarray) -> List[RGB]:
    """Return unique RGB colours where alpha > 0."""
    opaque = rgba[:, :, 3] > 0
    if not np.any(opaque):
        raise ScriptError("Image contains only transparent pixels; nothing to convert.")
    rgb_opaque = rgba[:, :, :3][opaque]
    unique = np.unique(rgb_opaque, axis=0)
    return [tuple(int(v) for v in row) for row in unique]


def build_palette_and_remap(
    rgba: np.ndarray,
    unique_colors: List[RGB],
) -> Tuple[np.ndarray, List[int], Dict[RGB, int]]:
    """
    Map every source colour -> nearest ACNL palette colour.

    Returns:
        remapped_rgba  - copy of image with opaque pixels recoloured to ACNL colours.
        palette_indices - list of up to 15 ACNL palette index bytes used.
        color_map       - source RGB -> ACNL palette index byte.
    """
    # 1. Map each unique source colour -> ACNL global palette index.
    color_map: Dict[RGB, int] = {}
    for c in unique_colors:
        color_map[c] = closest_acnl_index(c)

    # 2. Collect unique ACNL indices (deduplicate when >1 source maps to same).
    used_indices = list(dict.fromkeys(color_map.values()))  # preserves order
    if len(used_indices) > 15:
        raise ScriptError(
            f"After mapping, {len(used_indices)} distinct ACNL colours needed but max is 15."
        )

    # 3. Remap pixels.
    remapped = rgba.copy()
    opaque = rgba[:, :, 3] > 0
    src_rgb = rgba[:, :, :3]
    dst_rgb = remapped[:, :, :3]

    for source_color, pal_idx in color_map.items():
        target = np.array(ACNL_PALETTE[pal_idx], dtype=np.uint8)
        mask = (
            (src_rgb[:, :, 0] == source_color[0])
            & (src_rgb[:, :, 1] == source_color[1])
            & (src_rgb[:, :, 2] == source_color[2])
            & opaque
        )
        dst_rgb[mask] = target

    return remapped, used_indices, color_map


# ---------------------------------------------------------------------------
# ACNL binary payload (620 bytes, simple 32x32 pattern)
# ---------------------------------------------------------------------------

ACNL_SIMPLE_SIZE = 0x26C  # 620 bytes
PATTERN_TYPE_SIMPLE = 0x09


def _encode_utf16le(text: str, length: int) -> bytes:
    """Encode text as UTF-16LE, padded/truncated to exactly *length* bytes."""
    raw = text.encode("utf-16-le")
    if len(raw) > length:
        raw = raw[:length]
    return raw.ljust(length, b"\x00")


def build_acnl_payload(
    palette_indices: List[int],
    rgba: np.ndarray,
    color_map: Dict[RGB, int],
    title: str = "Custom Design",
    creator: str = "Player",
    town: str = "Town",
) -> bytes:
    """
    Build an ACNL-compatible 620-byte binary payload for a simple 32x32 pattern.

    Layout (offsets from ACNHDesignPatternEditor ACNLFileFormat):
      0x00-0x29  pattern name (UTF-16LE, 42 bytes)
      0x2A-0x2B  creator ID part 1 (2 bytes)
      0x2C-0x3F  creator name (UTF-16LE, 20 bytes)
      0x40-0x41  creator ID part 2 (2 bytes)
      0x42-0x55  town name (UTF-16LE, 20 bytes)
      0x56-0x57  unknown constant (2 bytes)
      0x58-0x66  palette: 15 ACNL colour-table indices
      0x67       0x67 (padding / marker)
      0x68       0x00
      0x69       pattern type (0x09 = simple)
      0x6A-0x6B  0x00 0x00
      0x6C-0x26B pixel data (512 bytes for 32x32)
    """
    buf = bytearray(ACNL_SIMPLE_SIZE)

    # --- Header fields ---
    buf[0x00:0x2A] = _encode_utf16le(title, 42)
    buf[0x2A] = 0x4C; buf[0x2B] = 0xD0              # creator ID part 1
    buf[0x2C:0x40] = _encode_utf16le(creator, 20)
    buf[0x40] = 0xC5; buf[0x41] = 0xF0              # creator ID part 2
    buf[0x42:0x56] = _encode_utf16le(town, 20)
    buf[0x56] = 0x31; buf[0x57] = 0x0B              # unknown constant

    # --- Palette (15 slots) ---
    # Pad unused slots with 0x0F (white) so they aren't garbage.
    for i in range(15):
        if i < len(palette_indices):
            buf[0x58 + i] = palette_indices[i]
        else:
            buf[0x58 + i] = 0x0F

    buf[0x67] = 0x67  # padding / marker byte
    buf[0x68] = 0x00
    buf[0x69] = PATTERN_TYPE_SIMPLE
    buf[0x6A] = 0x00; buf[0x6B] = 0x00

    # --- Build local-palette index lookup ---
    # palette_indices[0..N-1] -> local slot 0..N-1.  Slot 0xF = transparent.
    acnl_to_local: Dict[int, int] = {}
    for local_slot, acnl_idx in enumerate(palette_indices):
        acnl_to_local[acnl_idx] = local_slot

    # --- Pixel data ---
    opaque = rgba[:, :, 3] > 0
    src_rgb = rgba[:, :, :3]

    # Pre-compute per-pixel local slot (default 0xF = transparent).
    grid = np.full((32, 32), 0x0F, dtype=np.uint8)
    for y in range(32):
        for x in range(32):
            if not opaque[y, x]:
                continue
            c = (int(src_rgb[y, x, 0]), int(src_rgb[y, x, 1]), int(src_rgb[y, x, 2]))
            acnl_idx = color_map.get(c)
            if acnl_idx is not None:
                grid[y, x] = acnl_to_local.get(acnl_idx, 0x0F)

    # Pack two pixels per byte.
    # Even x -> low nibble, odd x -> high nibble  (per ACNLFileFormat.GetImage).
    offset = 0x6C
    for y in range(32):
        for x in range(0, 32, 2):
            lo = int(grid[y, x]) & 0x0F      # even pixel -> low nibble
            hi = int(grid[y, x + 1]) & 0x0F  # odd pixel  -> high nibble
            buf[offset] = lo | (hi << 4)
            offset += 1

    return bytes(buf)


# ---------------------------------------------------------------------------
# QR code generation
# ---------------------------------------------------------------------------

def save_acnl_qr(payload: bytes, out_path: Path) -> None:
    """
    Generate a single QR code from the 620-byte ACNL payload.

    Parameters match ACNHDesignPatternEditor:
      - Error correction: M
      - Mode: Byte (binary)
      - Version: auto (will be ~17 for 620 bytes)
    """
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    # Passing raw bytes forces byte-mode encoding.
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(out_path)


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def print_mapping(color_map: Dict[RGB, int]) -> None:
    """Print source colour -> ACNL palette entry."""
    print("\nColour mapping (source RGB -> ACNL palette index -> ACNL RGB):")
    for src, acnl_idx in sorted(color_map.items()):
        acnl_rgb = ACNL_PALETTE[acnl_idx]
        print(f"  {src} -> 0x{acnl_idx:02X} {acnl_rgb}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remap a 32x32 ACNH design PNG to the ACNL palette and generate a scannable QR code."
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Open before/after image windows after processing.",
    )
    args = parser.parse_args()

    ensure_folders()

    png_paths = find_pngs(SOURCE_DIR)
    scale = 1024 // 32  # 32x = 1024px

    for idx, png_path in enumerate(png_paths, start=1):
        print(f"\n=== [{idx}/{len(png_paths)}] Processing {png_path.name} ===")

        original_img = load_rgba_image(png_path)
        rgba = np.array(original_img, dtype=np.uint8)

        # --- Colour mapping & remap ---
        unique_colors = extract_unique_nontransparent_colors(rgba)
        remapped_rgba, palette_indices, color_map = build_palette_and_remap(rgba, unique_colors)

        # --- Per-image output subfolder ---
        image_output_dir = OUTPUT_DIR / png_path.stem
        image_output_dir.mkdir(parents=True, exist_ok=True)

        # --- Write previews (32x32 + scaled-up ~1024px) ---
        preview_out = image_output_dir / PREVIEW_NAME
        iio.imwrite(preview_out, remapped_rgba)

        preview_large_out = image_output_dir / PREVIEW_LARGE_NAME
        large_img = Image.fromarray(remapped_rgba, mode="RGBA").resize(
            (32 * scale, 32 * scale), Image.NEAREST
        )
        large_img.save(preview_large_out)

        # --- Build real ACNL binary & QR ---
        payload = build_acnl_payload(palette_indices, rgba, color_map,
                                      title=png_path.stem[:20])
        qr_out = image_output_dir / QR_NAME
        save_acnl_qr(payload, qr_out)

        # --- Report ---
        print_mapping(color_map)
        print(f"\nACNL palette slots used: {len(palette_indices)}/15")
        print(f"ACNL payload size: {len(payload)} bytes")
        print(f"\nWrote:\n  - {preview_out}\n  - {preview_large_out} ({32*scale}x{32*scale}px)\n  - {qr_out}")

        if args.preview:
            Image.fromarray(rgba, mode="RGBA").show(title=f"Before - {png_path.name}")
            Image.fromarray(remapped_rgba, mode="RGBA").show(title=f"After - {png_path.name}")

    print(
        "\nPut one or more 32x32 PNG files in source/, then run the script.\n"
        "Check output/<image-name>/ for preview_remapped.png and qr_code.png to scan with NookLink."
    )


if __name__ == "__main__":
    try:
        main()
    except ScriptError as exc:
        print(f"Error: {exc}")
        print(
            "\nPut one or more 32x32 PNG files in source/, then run the script.\n"
            "Check output/<image-name>/ for preview_remapped.png and qr_code.png to scan with NookLink."
        )
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        sys.exit(130)
