"""Generate multi-resolution VoiceClean ICO, 64x64 RGBA window icon, and README PNG."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _smoothstep(edge0: np.ndarray | float, edge1: np.ndarray | float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sd_rounded_box(px: np.ndarray, py: np.ndarray, bx: float, by: float, r: float) -> np.ndarray:
    qx = np.abs(px) - (bx - r)
    qy = np.abs(py) - (by - r)
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _sd_vertical_pill(px: np.ndarray, py: np.ndarray, cx: float, half_w: float, half_h: float) -> np.ndarray:
    dy = np.maximum(np.abs(py) - (half_h - half_w), 0.0)
    dx = np.abs(px - cx)
    return np.sqrt(dx * dx + dy * dy) - half_w


def render_icon_rgba(size: int) -> np.ndarray:
    """Render a crisp 4x-supersampled RGBA icon at ``size x size``."""
    ss = 4
    hi = size * ss
    coords = (np.arange(hi, dtype=np.float32) + 0.5) / float(hi) * 2.0 - 1.0
    gx, gy = np.meshgrid(coords, coords)

    # Squircle body
    d_box = _sd_rounded_box(gx, gy, 0.88, 0.88, 0.28)
    aa = 2.0 / float(hi) * 1.3
    alpha_bg = 1.0 - _smoothstep(-aa, aa, d_box)

    # Background vertical gradient + subtle center radial glow
    t_v = np.clip((gy + 0.88) / 1.76, 0.0, 1.0)
    r_bg = 12.0 + 14.0 * t_v
    g_bg = 22.0 + 18.0 * t_v
    b_bg = 40.0 + 28.0 * t_v

    glow_r = np.sqrt(gx * gx + (gy + 0.12) ** 2)
    glow = np.exp(-glow_r * glow_r * 3.0)
    r_bg += 14.0 * glow
    g_bg += 36.0 * glow
    b_bg += 56.0 * glow

    # Crisp subtle border along squircle rim
    border_mask = _smoothstep(-0.045, -0.025, d_box) * (1.0 - _smoothstep(-0.005, 0.01, d_box))
    border_top = np.clip(1.0 - (gy + 0.88) / 1.2, 0.0, 1.0)
    r_bg = r_bg * (1.0 - border_mask * 0.65) + (45.0 + 25.0 * border_top) * (border_mask * 0.65)
    g_bg = g_bg * (1.0 - border_mask * 0.65) + (125.0 + 80.0 * border_top) * (border_mask * 0.65)
    b_bg = b_bg * (1.0 - border_mask * 0.65) + (185.0 + 60.0 * border_top) * (border_mask * 0.65)

    # 5-bar symmetric acoustic waveform
    bars = [
        (-0.44, 0.068, 0.23),
        (-0.22, 0.068, 0.43),
        (0.00, 0.072, 0.58),
        (0.22, 0.068, 0.43),
        (0.44, 0.068, 0.23),
    ]
    d_bars = np.full_like(gx, 10.0)
    for cx, hw, hh in bars:
        d_bars = np.minimum(d_bars, _sd_vertical_pill(gx, gy, cx, hw, hh))

    # Soft cyan halo around bars
    halo = np.exp(-np.maximum(d_bars, 0.0) * 14.0) * 0.28 * alpha_bg
    r_bg = np.clip(r_bg + 20.0 * halo, 0.0, 255.0)
    g_bg = np.clip(g_bg + 185.0 * halo, 0.0, 255.0)
    b_bg = np.clip(b_bg + 240.0 * halo, 0.0, 255.0)

    bar_alpha = (1.0 - _smoothstep(-aa, aa, d_bars)) * alpha_bg
    t_bar = np.clip((gy + 0.58) / 1.16, 0.0, 1.0)
    r_bar = 110.0 - 90.0 * t_bar
    g_bar = 240.0 - 55.0 * t_bar
    b_bar = 252.0 - 10.0 * t_bar

    r = r_bg * (1.0 - bar_alpha) + r_bar * bar_alpha
    g = g_bg * (1.0 - bar_alpha) + g_bar * bar_alpha
    b = b_bg * (1.0 - bar_alpha) + b_bar * bar_alpha
    a = alpha_bg * 255.0

    hi_rgba = np.stack([r, g, b, a], axis=-1).astype(np.float32)
    # 4x4 box downsample with premultiplied-alpha accuracy
    hi_rgba[..., :3] *= hi_rgba[..., 3:4] / 255.0
    down = hi_rgba.reshape(size, ss, size, ss, 4).mean(axis=(1, 3))
    alpha_out = np.clip(down[..., 3:4], 0.0, 255.0)
    safe_a = np.where(alpha_out > 1e-3, alpha_out / 255.0, 1.0)
    down[..., :3] = np.where(alpha_out > 1e-3, down[..., :3] / safe_a, 0.0)
    down[..., 3:4] = alpha_out
    return np.clip(np.round(down), 0, 255).astype(np.uint8)


def _encode_png(rgba: np.ndarray) -> bytes:
    h, w, _ = rgba.shape
    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=9)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _encode_ico_dib(rgba: np.ndarray) -> bytes:
    """Encode RGBA image as 32-bit BGRA BMP/DIB + 1-bpp AND mask for standard ICO entries."""
    h, w, _ = rgba.shape
    flipped = rgba[::-1]
    bgra = flipped[:, :, [2, 1, 0, 3]].astype(np.uint8).tobytes()

    and_row_bytes = ((w + 31) // 32) * 4
    and_mask = bytearray(and_row_bytes * h)
    alpha = flipped[:, :, 3]
    for y in range(h):
        row_off = y * and_row_bytes
        for x in range(w):
            if alpha[y, x] == 0:
                and_mask[row_off + (x // 8)] |= 0x80 >> (x % 8)

    bih = struct.pack(
        "<IiiHHIIiiII",
        40,
        w,
        h * 2,
        1,
        32,
        0,
        len(bgra) + len(and_mask),
        0,
        0,
        0,
        0,
    )
    return bih + bgra + bytes(and_mask)


def _write_ico(path: Path, sizes: list[int]) -> None:
    frames = []
    for s in sizes:
        rgba = render_icon_rgba(s)
        frames.append(_encode_png(rgba) if s >= 256 else _encode_ico_dib(rgba))

    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = []
    for s, data in zip(sizes, frames):
        w_byte = 0 if s >= 256 else s
        h_byte = 0 if s >= 256 else s
        entries.append(struct.pack("<BBBBHHII", w_byte, h_byte, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    path.write_bytes(header + b"".join(entries) + b"".join(frames))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    assets_dir = root / "app" / "assets"
    docs_dir = root / "docs"
    assets_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    ico_path = assets_dir / "voiceclean.ico"
    _write_ico(ico_path, [16, 24, 32, 48, 64, 128, 256])

    rgba64 = render_icon_rgba(64)
    raw_path = assets_dir / "icon_64.rgba"
    raw_path.write_bytes(rgba64.tobytes())

    png256 = _encode_png(render_icon_rgba(256))
    docs_png = docs_dir / "icon.png"
    docs_png.write_bytes(png256)

    print(f"Generated: {ico_path} ({ico_path.stat().st_size} B)")
    print(f"Generated: {raw_path} ({raw_path.stat().st_size} B)")
    print(f"Generated: {docs_png} ({docs_png.stat().st_size} B)")


if __name__ == "__main__":
    main()
