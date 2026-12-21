# -*- coding: utf-8 -*-
"""Официальный бренд JB INVEST → ресурсы JB MegaInvest.

Из assets/jb_invest_source.jpg (официальный логотип JB INVEST) собираются:
  assets/jb_invest_logo.png       — официальный логотип на прозрачном фоне (1024 px, для светлых фонов/отчётов);
  assets/jb_invest_logo_512.png   — официальная версия 512 px (для отчётов и встраивания);
  assets/jb_invest_logo_dark.png  — версия для тёмного интерфейса: слово INVEST перекрашено в яркое золото;
  assets/jb_invest_logo_glow.png  — тёмная версия с мягким свечением для анимации построения прогноза;
  assets/mega_logo.png            — фирменная плитка-значок с монограммой JB (512 px);
  assets/mega_logo_64.png         — плитка 64 px для шапки приложения;
  assets/mega.ico                 — многоразмерная иконка Windows (16…256 px) для EXE, ярлыков и установщика.

Использование:  .venv\\Scripts\\python.exe tools\\make_official_brand.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "jb_invest_source.jpg"


def _alpha_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Удаляет белый фон и нейтральные серые тени, сохраняя золото/синий/тёмно-синий текст."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    lum = (mx + mn) / 2.0
    sat = mx - mn
    alpha_sat = np.clip((sat - 10.0) / 16.0, 0.0, 1.0)
    alpha_dark = np.clip((205.0 - lum) / 40.0, 0.0, 1.0)
    alpha = np.maximum(alpha_sat, alpha_dark)
    # нейтральные светлые пиксели (белый фон, серые тени, блики) — прозрачные
    alpha[(sat < 16.0) & (lum > 140.0)] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)
    # удаляем мелкие отсоединённые «искры»/мусор вокруг букв, сохраняя крупные компоненты
    try:
        from scipy import ndimage

        labeled, n = ndimage.label(alpha > 0.22, structure=np.ones((3, 3), dtype=int))
        if n > 0:
            areas = ndimage.sum(np.ones_like(labeled, dtype=np.float32), labeled, index=np.arange(1, n + 1))
            keep = np.zeros(n + 1, dtype=bool)
            keep[1:] = np.asarray(areas) >= 36.0
            alpha = np.where(keep[labeled], alpha, 0.0)
    except Exception:
        pass
    return alpha


def _segments(mask: np.ndarray, min_pixels: int = 6) -> list[tuple[int, int]]:
    rows = (mask.sum(axis=1) > min_pixels).astype(int)
    segs: list[tuple[int, int]] = []
    start: int | None = None
    for i, v in enumerate(rows):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(rows) - 1))
    return segs


def _recolor_word_for_dark(rgb: np.ndarray, alpha: np.ndarray, solid: np.ndarray,
                           mono_seg: tuple[int, int], word_seg: tuple[int, int]) -> np.ndarray:
    """Тёмная тема: перекрашивает слово INVEST из тёмно-синего в яркое металлическое золото.

    Монограмма JB остаётся официальной (золото + синий). Это нужно, чтобы надпись
    не сливалась с тёмным фоном графика, справки и анимации.
    """
    h, w = alpha.shape
    split = (mono_seg[1] + word_seg[0]) // 2
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    word_mask = (yy > split) & (alpha > 0.02)
    ys, xs = np.where(solid & (yy > split))
    if len(xs) == 0:
        return rgb.copy()
    wx0, wx1, wy0, wy1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    ty = np.clip((yy - wy0) / max(1, wy1 - wy0), 0.0, 1.0) * np.ones((1, w), dtype=np.float32)
    tx = np.clip((xx - wx0) / max(1, wx1 - wx0), 0.0, 1.0) * np.ones((h, 1), dtype=np.float32)
    c_top = np.array([255, 244, 198], dtype=np.float32)
    c_mid = np.array([248, 205, 105], dtype=np.float32)
    c_bot = np.array([222, 163, 52], dtype=np.float32)
    t = ty[..., None]
    upper = c_top[None, None, :] * (1.0 - np.clip(t * 2.0, 0, 1)) + c_mid[None, None, :] * np.clip(t * 2.0, 0, 1)
    lower = c_mid[None, None, :] * (1.0 - np.clip(t * 2.0 - 1.0, 0, 1)) + c_bot[None, None, :] * np.clip(t * 2.0 - 1.0, 0, 1)
    grad = np.where(t < 0.5, upper, lower)
    # лёгкий горизонтальный металлический отблеск
    sheen = 1.0 + 0.07 * np.sin(tx * math.pi * 3.0)[..., None]
    grad = np.clip(grad * sheen, 0.0, 255.0)
    out = rgb.copy()
    out[word_mask] = grad[word_mask]
    return out


def build_cutout() -> tuple[Image.Image, Image.Image, Image.Image]:
    """Возвращает (официальный логотип RGBA, монограмма JB RGBA, тёмная версия RGBA)."""
    src = Image.open(SOURCE).convert("RGB")
    rgb = np.asarray(src).astype(np.float32)
    alpha = _alpha_from_rgb(rgb)
    a8 = (alpha * 255).astype(np.uint8)
    solid = a8 > 110
    ys, xs = np.where(solid)
    pad = 10
    x0, x1 = max(0, int(xs.min()) - pad), min(src.width, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(src.height, int(ys.max()) + pad + 1)
    segs = _segments(solid)
    mono_seg = max(segs, key=lambda s: s[1] - s[0])
    word_seg = max(segs, key=lambda s: s[0])
    dark_rgb = _recolor_word_for_dark(rgb, alpha, solid, mono_seg, word_seg)

    def _to_rgba(rgb_arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.dstack([np.clip(rgb_arr, 0, 255), alpha[..., None] * 255.0]).astype(np.uint8), "RGBA")

    full = _to_rgba(rgb)
    dark = _to_rgba(dark_rgb)
    full_crop = full.crop((x0, y0, x1, y1))
    dark_crop = dark.crop((x0, y0, x1, y1))
    my0, my1 = max(0, mono_seg[0] - 8), min(src.height, mono_seg[1] + 9)
    mono_raw = full.crop((x0, my0, x1, my1))
    bbox = mono_raw.getbbox()
    mono = mono_raw.crop(bbox) if bbox else mono_raw
    fb = full_crop.getbbox()
    if fb:
        full_crop = full_crop.crop(fb)
        dark_crop = dark_crop.crop(fb)
    return full_crop, mono, dark_crop


def _make_square_logo(img: Image.Image, size: int, *, upscale_sharpen: bool = False) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ratio = min((size * 0.94) / img.width, (size * 0.94) / img.height)
    w, h = int(round(img.width * ratio)), int(round(img.height * ratio))
    logo = img.resize((w, h), Image.LANCZOS)
    if upscale_sharpen and size > img.height:
        logo = logo.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    canvas.alpha_composite(logo, ((size - w) // 2, (size - h) // 2))
    return canvas


def make_logo_variants(full: Image.Image, mono: Image.Image, dark_full: Image.Image) -> None:
    # Официальный логотип для светлых фонов/отчётов
    _make_square_logo(full, 1024, upscale_sharpen=True).save(ASSETS / "jb_invest_logo.png")
    _make_square_logo(full, 512).save(ASSETS / "jb_invest_logo_512.png")
    # Версия для тёмного интерфейса: INVEST — яркое золото (не сливается с тёмным фоном)
    dark_512 = _make_square_logo(dark_full, 512)
    dark_512.save(ASSETS / "jb_invest_logo_dark.png")

    # Версия со свечением (для анимации): тёмный логотип 512 + мягкое цветное свечение вокруг
    base = dark_512
    pad = 56
    glow = Image.new("RGBA", (512 + 2 * pad, 512 + 2 * pad), (0, 0, 0, 0))
    blurred_gold = base.filter(ImageFilter.GaussianBlur(18))
    blurred_blue = base.filter(ImageFilter.GaussianBlur(34))
    arr = np.asarray(blurred_gold).astype(np.float32)
    arr[..., 0] = np.minimum(255, arr[..., 0] * 1.15 + 30)
    arr[..., 1] = np.minimum(255, arr[..., 1] * 0.95 + 10)
    arr[..., 2] = arr[..., 2] * 0.55
    arr[..., 3] = arr[..., 3] * 0.55
    gold_img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    arr2 = np.asarray(blurred_blue).astype(np.float32)
    arr2[..., 0] = arr2[..., 0] * 0.35
    arr2[..., 1] = np.minimum(255, arr2[..., 1] * 0.85 + 20)
    arr2[..., 2] = np.minimum(255, arr2[..., 2] * 1.2 + 35)
    arr2[..., 3] = arr2[..., 3] * 0.5
    blue_img = Image.fromarray(arr2.astype(np.uint8), "RGBA")
    glow.alpha_composite(gold_img, (pad, pad))
    glow.alpha_composite(blue_img, (pad, pad))
    glow.alpha_composite(base, (pad, pad))
    glow.save(ASSETS / "jb_invest_logo_glow.png")


def make_tile(mono: Image.Image) -> Image.Image:
    S = 1024
    # Фон: светлый градиент + мягкие золотое и синее свечения
    top = np.array([252, 253, 255], dtype=np.float32)
    bottom = np.array([214, 228, 245], dtype=np.float32)
    t = np.linspace(0.0, 1.0, S)[:, None, None]
    bg = np.broadcast_to(top * (1 - t) + bottom * t, (S, S, 3)).copy()
    tile = Image.fromarray(bg.astype(np.uint8), "RGB").convert("RGBA")
    # свечения
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([int(S * 0.55), -int(S * 0.25), int(S * 1.3), int(S * 0.5)], fill=(246, 196, 83, 54))
    gd.ellipse([-int(S * 0.3), int(S * 0.55), int(S * 0.45), int(S * 1.3)], fill=(56, 140, 235, 62))
    glow = glow.filter(ImageFilter.GaussianBlur(int(S * 0.10)))
    # скруглённая маска
    mask = Image.new("L", (S * 2, S * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S * 2 - 1, S * 2 - 1], radius=int(S * 2 * 0.22), fill=255)
    mask = mask.resize((S, S), Image.LANCZOS)
    tile.alpha_composite(Image.composite(glow, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))
    # монограмма с мягкой тенью
    target_w = int(S * 0.74)
    ratio = target_w / mono.width
    target_h = int(round(mono.height * ratio))
    if target_h > int(S * 0.72):
        ratio = (S * 0.72) / mono.height
        target_w, target_h = int(round(mono.width * ratio)), int(round(mono.height * ratio))
    m = mono.resize((target_w, target_h), Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=1.0, percent=70, threshold=2))
    mx, my = (S - target_w) // 2, (S - target_h) // 2 + int(S * 0.005)
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    alpha = m.split()[3]
    sh_col = Image.new("RGBA", m.size, (15, 35, 70, 110))
    sh_col.putalpha(alpha.point(lambda v: int(v * 0.42)))
    shadow.alpha_composite(sh_col, (mx, my + int(S * 0.025)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(int(S * 0.022)))
    tile.alpha_composite(Image.composite(shadow, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))
    tile.alpha_composite(m, (mx, my))
    # рамка: золото + тонкая синяя внутренняя линия
    border = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    inset = int(S * 0.012)
    bd.rounded_rectangle([inset, inset, S - 1 - inset, S - 1 - inset], radius=int(S * 0.21), outline=(201, 162, 62, 255), width=int(S * 0.026))
    bd.rounded_rectangle([int(S * 0.05), int(S * 0.05), S - 1 - int(S * 0.05), S - 1 - int(S * 0.05)], radius=int(S * 0.178), outline=(44, 82, 140, 150), width=int(S * 0.008))
    tile.alpha_composite(border)
    # применяем скруглённую маску
    tile.putalpha(mask)
    return tile


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    full, mono, dark_full = build_cutout()
    make_logo_variants(full, mono, dark_full)
    tile = make_tile(mono)
    tile.resize((512, 512), Image.LANCZOS).save(ASSETS / "mega_logo.png")
    tile.resize((64, 64), Image.LANCZOS).save(ASSETS / "mega_logo_64.png")
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    frames = []
    for w, h in sizes:
        f = tile.resize((w, h), Image.LANCZOS)
        # для маленьких размеров слегка усиливаем контраст/насыщенность, чтобы логотип читался
        frames.append(f)
    frames[-1].save(ASSETS / "mega.ico", format="ICO", append_images=frames[:-1], sizes=sizes)

    # Превью для визуальной проверки (не коммитится)
    prev = Image.new("RGB", (980, 520), (8, 13, 23))
    glow = Image.open(ASSETS / "jb_invest_logo_glow.png").convert("RGBA")
    glow_s = glow.resize((400, 400), Image.LANCZOS)
    prev.paste(glow_s, (20, 40), glow_s)
    t256 = tile.resize((256, 256), Image.LANCZOS)
    prev.paste(t256, (460, 60), t256)
    for i, sz in enumerate((128, 64, 48, 32, 16)):
        im = tile.resize((sz, sz), Image.LANCZOS)
        prev.paste(im, ([740, 740, 740, 740, 740][i], [40, 180, 320, 400, 470][i]), im)
    # на светлом фоне — официальная тёмно-синяя версия
    prev2 = Image.new("RGB", (420, 420), (250, 251, 253))
    official = Image.open(ASSETS / "jb_invest_logo_512.png").resize((360, 360), Image.LANCZOS)
    prev2.paste(official, (30, 30), official)
    prev2.save(ASSETS / "_brand_preview_light.png")
    prev.save(ASSETS / "_brand_preview.png")
    print("brand assets:", [(p.name, p.stat().st_size) for p in sorted(ASSETS.glob("*")) if p.is_file()])


if __name__ == "__main__":
    main()
