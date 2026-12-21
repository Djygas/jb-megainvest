# -*- coding: utf-8 -*-
"""Генерация логотипа и многоразмерного .ico для JB MegaInvest v5.0 MEGA.

Использование:  .venv\\Scripts\\python.exe tools\\make_icon.py
Выход:          assets/mega_logo.png (1024), assets/mega_logo_64.png, assets/mega.ico (16..256)
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    S = 2048  # суперсэмплинг x2
    # --- фон: вертикальный градиент + скруглённая плитка ---
    top, bottom = (14, 30, 48), (6, 11, 20)
    bg = Image.new("RGB", (S, S), bottom)
    px = bg.load()
    for y in range(S):
        t = y / (S - 1)
        col = lerp(top, bottom, t)
        for x in range(S):
            px[x, y] = col
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=255)
    tile = bg.convert("RGBA")
    tile.putalpha(mask)

    # Тонкая внутренняя рамка
    border = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(border).rounded_rectangle(
        [int(S * 0.015), int(S * 0.015), S - int(S * 0.015), S - int(S * 0.015)],
        radius=int(S * 0.21), outline=(56, 189, 248, 46), width=int(S * 0.008),
    )
    tile.alpha_composite(border)

    # Мягкое свечение в верхней части
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([int(S * 0.15), -int(S * 0.25), int(S * 1.0), int(S * 0.6)], fill=(45, 212, 191, 26))
    glow = glow.filter(ImageFilter.GaussianBlur(int(S * 0.09)))
    clipped_glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    clipped_glow.paste(glow, (0, 0), mask)
    tile.alpha_composite(clipped_glow)

    # --- свечи (растущий тренд) ---
    candles = [
        (0.25, 0.66, 0.79, 0.64, 0.72, True),
        (0.41, 0.54, 0.69, 0.52, 0.60, True),
        (0.57, 0.47, 0.61, 0.45, 0.52, False),
        (0.73, 0.33, 0.50, 0.31, 0.40, True),
    ]
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for xf, body_top, body_bot, wick_top, wick_bot, up in candles:
        x = int(S * xf)
        bw = int(S * 0.055)
        col_body = (45, 212, 191, 235) if up else (56, 130, 190, 225)
        col_wick = (125, 211, 252, 210) if up else (96, 165, 250, 190)
        d.line([(x, int(S * wick_top)), (x, int(S * wick_bot))], fill=col_wick, width=int(S * 0.013))
        r = int(S * 0.015)
        d.rounded_rectangle([x - bw // 2, int(S * body_top), x + bw // 2, int(S * body_bot)], radius=r, fill=col_body)
        # блик на теле свечи
        hl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        ImageDraw.Draw(hl).rounded_rectangle(
            [x - bw // 2 + int(S * 0.008), int(S * body_top) + int(S * 0.010),
             x - bw // 2 + int(S * 0.020), int(S * body_bot) - int(S * 0.012)],
            radius=int(S * 0.006), fill=(255, 255, 255, 38),
        )
        layer.alpha_composite(hl)
    tile.alpha_composite(layer)

    # --- линия тренда с градиентом и свечением ---
    pts_frac = [(0.185, 0.755), (0.335, 0.585), (0.50, 0.505), (0.66, 0.335), (0.815, 0.215)]
    pts = [(int(S * x), int(S * y)) for x, y in pts_frac]
    line_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ld = ImageDraw.Draw(line_layer)
    c_start, c_end = (56, 189, 248), (94, 234, 212)
    width = int(S * 0.036)
    # сегменты с плавным градиентом
    total_len = sum(((pts[i + 1][0] - pts[i][0]) ** 2 + (pts[i + 1][1] - pts[i][1]) ** 2) ** 0.5 for i in range(len(pts) - 1))
    acc = 0.0
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        steps = 40
        for s in range(steps):
            xa = x1 + (x2 - x1) * s / steps
            ya = y1 + (y2 - y1) * s / steps
            xb = x1 + (x2 - x1) * (s + 1) / steps
            yb = y1 + (y2 - y1) * (s + 1) / steps
            frac = (acc + ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5) / total_len
            col = lerp(c_start, c_end, min(1.0, frac * 1.25)) + (255,)
            ld.line([(xa, ya), (xb, yb)], fill=col, width=width)
        acc += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    for x, y in pts:
        rr = width // 2
        ld.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(70, 214, 235, 255))
    # свечение под линией
    glow_line = line_layer.filter(ImageFilter.GaussianBlur(int(S * 0.022)))
    glow_tile = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    glow_tile.paste(glow_line, (0, 0))
    tile.alpha_composite(Image.composite(glow_tile, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))
    tile.alpha_composite(line_layer)

    # --- золотая точка и стрелка на конце ---
    end_x, end_y = pts[-1]
    gold = (246, 196, 83, 255)
    # треугольник-стрелка
    ax, ay = int(S * 0.875), int(S * 0.155)
    arrow = [(ax, ay), (ax - int(S * 0.01), ay + int(S * 0.165)), (ax - int(S * 0.165), ay + int(S * 0.035))]
    gd_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(gd_layer).ellipse([end_x - int(S * 0.055), end_y - int(S * 0.055), end_x + int(S * 0.055), end_y + int(S * 0.055)], fill=gold)
    gd_layer = gd_layer.filter(ImageFilter.GaussianBlur(int(S * 0.02)))
    tile.alpha_composite(gd_layer)
    d2 = ImageDraw.Draw(tile)
    d2.ellipse([end_x - int(S * 0.038), end_y - int(S * 0.038), end_x + int(S * 0.038), end_y + int(S * 0.038)], fill=gold)
    d2.ellipse([end_x - int(S * 0.015), end_y - int(S * 0.015), end_x + int(S * 0.015), end_y + int(S * 0.015)], fill=(255, 240, 200, 255))
    # стрелка (стрелка вверх-вправо)
    arrow_poly = [(int(S * 0.865), int(S * 0.16)), (int(S * 0.845), int(S * 0.295)), (int(S * 0.715), int(S * 0.195))]
    d2.polygon(arrow_poly, fill=gold)

    logo = tile.resize((1024, 1024), Image.LANCZOS)
    logo.save(ASSETS / "mega_logo.png")
    logo.resize((64, 64), Image.LANCZOS).save(ASSETS / "mega_logo_64.png")

    # --- .ico ---
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    frames = []
    for w, h in sizes:
        f = logo.resize((w, h), Image.LANCZOS)
        frames.append(f)
    frames[-1].save(ASSETS / "mega.ico", format="ICO", append_images=frames[:-1], sizes=sizes)
    print("saved:", ASSETS / "mega_logo.png", (ASSETS / "mega_logo.png").stat().st_size,
          ASSETS / "mega.ico", (ASSETS / "mega.ico").stat().st_size)
    # Превью для проверки
    preview = Image.new("RGB", (560, 200), (7, 12, 21))
    preview.paste(logo.resize((160, 160), Image.LANCZOS), (20, 20), logo.resize((160, 160), Image.LANCZOS))
    big = logo.resize((64, 64), Image.LANCZOS)
    preview.paste(big, (210, 34), big)
    sm = logo.resize((32, 32), Image.LANCZOS)
    preview.paste(sm, (292, 50), sm)
    xs = logo.resize((16, 16), Image.LANCZOS)
    preview.paste(xs, (344, 58), xs)
    preview.save(ASSETS / "_preview_logo.png")


if __name__ == "__main__":
    main()
