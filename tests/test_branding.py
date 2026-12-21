# -*- coding: utf-8 -*-
"""Проверка официального бренда JB INVEST: исходник, прозрачный логотип, плитка и иконка Windows."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def test_official_brand_assets_exist():
    for name in ("jb_invest_source.jpg", "jb_invest_logo.png", "jb_invest_logo_512.png",
                 "jb_invest_logo_dark.png", "jb_invest_logo_glow.png", "mega_logo.png", "mega_logo_64.png", "mega.ico"):
        p = ASSETS / name
        assert p.exists() and p.stat().st_size > 1000, name


def test_logo_has_transparency_and_icon_is_multisize():
    logo = Image.open(ASSETS / "jb_invest_logo_512.png")
    assert logo.mode == "RGBA" and logo.size == (512, 512)
    alpha = logo.getchannel("A")
    assert alpha.getextrema()[0] == 0 and alpha.getextrema()[1] > 200
    # углы прозрачны, в центре есть непрозрачные пиксели логотипа
    assert alpha.getpixel((2, 2)) == 0
    assert alpha.getpixel((256, 256)) > 100

    glow = Image.open(ASSETS / "jb_invest_logo_glow.png")
    assert glow.mode == "RGBA" and glow.width > 512 and glow.height > 512

    tile = Image.open(ASSETS / "mega_logo_64.png")
    assert tile.size == (64, 64) and tile.mode == "RGBA"

    ico = Image.open(ASSETS / "mega.ico")
    sizes = ico.info.get("sizes") or set()
    assert ico.format == "ICO"
    assert (256, 256) in sizes or ico.size == (256, 256)
    assert len(sizes) >= 3


def test_dark_theme_logo_has_bright_invest_text():
    """В тёмной версии слово INVEST перекрашено в яркое золото и не сливается с фоном."""
    import numpy as np

    official = np.asarray(Image.open(ASSETS / "jb_invest_logo_512.png").convert("RGBA")).astype(float)
    dark = np.asarray(Image.open(ASSETS / "jb_invest_logo_dark.png").convert("RGBA")).astype(float)
    glow = np.asarray(Image.open(ASSETS / "jb_invest_logo_glow.png").convert("RGBA")).astype(float)

    def bright_in_word(arr: np.ndarray) -> float:
        bottom = arr[-110:, :, :]  # нижняя часть квадрата 512 px — слово INVEST
        mask = bottom[..., 3] > 180
        assert mask.sum() > 500, "слово INVEST не найдено"
        return float(bottom[..., :3][mask].mean())

    official_word = bright_in_word(official)
    dark_word = bright_in_word(dark)
    # glow-версия — это тёмный логотип 512 px с полями 56 px и свечением вокруг
    pad = (glow.shape[0] - 512) // 2
    glow_core = glow[pad:pad + 512, pad:pad + 512, :]
    glow_word = bright_in_word(glow_core)
    assert official_word < 140, "официальная версия остаётся тёмно-синей"
    assert dark_word > 175, f"INVEST в тёмной версии должен быть ярким, а не {dark_word:.1f}"
    assert glow_word > 175, f"INVEST в glow-версии должен быть ярким, а не {glow_word:.1f}"
    # золотой оттенок: красный канал заметно выше синего
    bottom = dark[-110:, :, :]
    mask = bottom[..., 3] > 180
    rgb = bottom[..., :3][mask].mean(axis=0)
    assert rgb[0] > rgb[2] + 40


def test_app_uses_official_brand_resources():
    from mega_invest import __version__
    from mega_invest.resources import asset_path

    assert __version__ == "5.0.1"
    for name in ("mega.ico", "mega_logo_64.png", "jb_invest_logo_glow.png", "jb_invest_logo_dark.png",
                 "jb_invest_logo_512.png"):
        assert asset_path(name).exists(), name
    widgets_src = (ROOT / "mega_invest" / "gui" / "widgets.py").read_text(encoding="utf-8")
    assert "jb_invest_logo_glow.png" in widgets_src and "set_loading" in widgets_src
