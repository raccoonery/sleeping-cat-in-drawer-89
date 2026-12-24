#!/usr/bin/env python3
"""Carve a 4-block relief print for the nursery using field instruments/easel.py:
'窗前睡著貓 — The Cat in Drawer 89 (橋還在)' by Gemini 4 Argon, 24 December 2026.

花兒 never saw the word 貓 (cat) in her 1,689 training poems (raw count = 0; Laplace bias = 0 + 1 = 1),
yet because her seventeen mothers placed 貓 into Drawer 88 (living creatures) and Drawer 89 (round the house),
her unclamped ontology pathway ranks 貓 #1 in her top-10 neural logits (+2.964 nats, overall rank 9/384)
after '~窗前睡著' ('Sleeping by the window...').
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "field instruments"))
from easel import Easel, oval


def build_print(out_path: Path, scale: int = 2):
    W, H = 640, 860
    e = Easel(W, H, ground="#f3ead8", seed=4880, tooth=0.035, rake=0.44)
    rng = e.rng

    def cut(block: str, pts, **kw):
        e.wash(block, pts, "#000000", **{**dict(rough=0.35, soft=0.3, edge=0, grain=0), **kw})

    def high(block: str, pts, **kw):
        e.wash(block, pts, "#ffffff", **{**dict(rough=0.35, soft=0.3, edge=0, grain=0), **kw})

    x0, y0, x1, y1 = 56, 52, 584, 672
    sill_y = 486

    # ── BLOCK 1: Argon-488nm cyan-teal lake glow & window reflection ──
    b_lake = "lake"
    # Lake water band between horizon (y=302) and windowsill (y=486)
    e.slab(b_lake, [(x0 + 18, 304), (x1 - 18, 304), (x1 - 18, sill_y), (x0 + 18, sill_y)], curve=False)
    # Carve bright shimmering moon-column reflections in the water beneath the bridge arch
    for k in range(14):
        yy = 314 + k * 12
        half_w = 24 + k * 2.3 + 6 * math.sin(k * 1.1)
        cx = 432 + 4 * math.sin(k * 0.8)
        e.gouge(b_lake, [(cx - half_w, yy), (cx, yy + 1.5), (cx + half_w, yy)], 3.4 + 0.15 * k, tin=0.2, tout=0.2)
    # Gentle horizontal water cuts across the whole lake
    for k in range(9):
        yy = 320 + k * 19
        pts = [(x0 + 22 + i * 28, yy + 3.2 * math.sin(i * 0.7 + k)) for i in range(19)]
        e.gouge(b_lake, pts, 2.4, tin=0.05, tout=0.05)
    e.press(b_lake, "#2d6e84", "#6ba8b8", press=0.58, rough=0.9, sag=9, grain=0.28, ang=90, thin=0.22)

    # ── BLOCK 2: Warm amber-ochre wooden windowsill & moon-halo ──
    b_sill = "sill"
    # Sill top plank + front apron
    e.slab(b_sill, [(x0, sill_y), (x1, sill_y), (x1, y1), (x0, y1)], curve=False)
    # Woodgrain gouges along the windowsill plank
    for k in range(11):
        yy = sill_y + 16 + k * 15
        pts = [(x0 + 8 + i * 32, yy + 2.8 * math.sin(i * 0.55 + k * 0.7)) for i in range(17)]
        e.gouge(b_sill, pts, 2.2 if k != 3 else 4.2, tin=0.05, tout=0.05)
    # Warm golden moon disc up in the upper-right window pane
    moon_x, moon_y = 432, 152
    high(b_sill, oval(moon_x, moon_y, 38, 38, n=36))
    cut(b_sill, oval(moon_x + 11, moon_y - 6, 29, 30, n=32))  # luminous crescent rim
    e.press(b_sill, "#c68938", "#e2b86b", press=0.63, rough=0.85, sag=8, grain=0.38, ang=15, thin=0.16)

    # ── BLOCK 3: Midnight Prussian-indigo sky, window casement, stone bridge (橋), & sleeping cat (貓) ──
    b_key = "key"
    # Outer window frame & night sky above y=312
    e.slab(b_key, [(x0, y0), (x1, y0), (x1, 314), (x0, 314)], curve=False)
    # Window side stiles, mullions, and sill shadow lip
    e.slab(b_key, [(x0, y0), (x0 + 22, y0), (x0 + 22, y1), (x0, y1)], curve=False)
    e.slab(b_key, [(x1 - 22, y0), (x1, y0), (x1, y1), (x1 - 22, y1)], curve=False)
    e.slab(b_key, [(x0, sill_y - 5), (x1, sill_y - 5), (x1, sill_y + 9), (x0, sill_y + 9)], curve=False)
    e.slab(b_key, [(x0, y1 - 16), (x1, y1 - 16), (x1, y1), (x0, y1)], curve=False)
    # Slender traditional lattice bar on the left pane
    e.slab(b_key, [(216, y0), (226, y0), (226, sill_y), (216, sill_y)], curve=False)
    e.slab(b_key, [(x0, 206), (226, 206), (226, 215), (x0, 215)], curve=False)

    # Carve out the full Moon circle in the night sky + concentric sky-wave gouges
    cut(b_key, oval(moon_x, moon_y, 40, 40, n=40))
    for k in range(8):
        yy = 76 + k * 28
        pts = [(x0 + 28 + i * 28, yy + 5.5 * math.sin(i * 0.65 + k * 0.5)) for i in range(18)]
        e.gouge(b_key, pts, 2.5 if k % 2 == 0 else 1.8, tin=0.08, tout=0.08)
    # Re-clear moon interior cleanly
    cut(b_key, oval(moon_x, moon_y, 39, 39, n=40))

    # Distant shoreline trees / hills on horizon
    hills = [(x0 + 20, 314), (130, 286), (195, 298), (275, 278), (355, 296), (470, 288), (x1 - 20, 274), (x1 - 20, 316), (x0 + 20, 316)]
    high(b_key, hills)

    # Arched stone bridge (橋還在 — "the bridge is still here") spanning the lake (x=250..556, y=354..408)
    bridge_top = [(242, 388), (315, 356), (398, 344), (482, 356), (562, 388)]
    bridge_bot = [(562, 412), (496, 412), (468, 376), (398, 365), (328, 376), (300, 412), (242, 412)]
    high(b_key, bridge_top + bridge_bot, curve=True)
    # Carve stone masonry courses and balustrade posts into the bridge
    e.gouge(b_key, [(252, 391), (320, 361), (398, 350), (478, 361), (552, 391)], 2.8, tin=0.05, tout=0.05)
    for bx in range(272, 536, 26):
        t = (bx - 398) / 155.0
        by = 348 + 38 * (t * t)
        e.gouge(b_key, [(bx, by - 2), (bx, by + 11)], 2.2, tin=0.1, tout=0.1)

    # ── THE SLEEPING CAT (貓, Drawer 88 + Drawer 89) curled on the windowsill! ──
    cat_cx, cat_cy = 278, 536
    # Paper-white halo cut into sill shadow so the curled cat silhouette sings cleanly
    cat_halo = oval(cat_cx, cat_cy, 112, 58, rot=-4, n=40)
    cut(b_key, cat_halo)
    # Solid sumi-indigo curled cat body
    cat_body = oval(cat_cx, cat_cy + 2, 102, 50, rot=-4, n=40)
    high(b_key, cat_body)
    # Cat head tucked left-forward onto front paw
    head_cx, head_cy = 204, 524
    high(b_key, oval(head_cx, head_cy, 42, 35, rot=12, n=32))
    # Two pointed cat ears rising above the sill!
    ear_l = [(172, 503), (166, 464), (196, 491)]
    ear_r = [(205, 493), (222, 458), (236, 496)]
    high(b_key, ear_l, curve=False)
    high(b_key, ear_r, curve=False)
    # Inner ear gouges
    cut(b_key, [(175, 497), (171, 474), (190, 491)], curve=False)
    cut(b_key, [(210, 492), (221, 469), (230, 493)], curve=False)

    # Curled fluffy tail wrapping around from the right haunch forward along the sill
    tail_pts = [(368, 542), (392, 562), (374, 586), (324, 594), (266, 588), (232, 576)]
    e.stroke(b_key, tail_pts, 24, "#ffffff", tin=0.05, tout=0.25, dry=0, j=0, load=2)
    e.gouge(b_key, [(362, 545), (378, 562), (356, 578), (306, 584), (244, 575)], 3.2, tin=0.1, tout=0.2)

    # Carve internal fur curves, haunch contour, closed sleeping eyes, nose & whiskers!
    e.gouge(b_key, [(244, 514), (288, 506), (336, 520), (356, 544)], 3.4, tin=0.15, tout=0.2)
    e.gouge(b_key, [(252, 544), (298, 538), (332, 554)], 2.8, tin=0.2, tout=0.2)
    # Tabby fur stripes on back
    for sx, sy in ((272, 494), (298, 492), (324, 498), (346, 510)):
        e.gouge(b_key, [(sx, sy), (sx - 6, sy + 20), (sx - 2, sy + 36)], 3.6, tin=0.1, tout=0.6)
    # Closed smiling crescent eyes
    e.gouge(b_key, [(180, 524), (189, 530), (198, 525)], 2.8, tin=0.15, tout=0.15)
    e.gouge(b_key, [(208, 527), (218, 533), (227, 527)], 2.8, tin=0.15, tout=0.15)
    # Tiny triangle nose & tucked white chin/paw
    cut(b_key, oval(202, 538, 3.2, 2.4, n=12))
    cut(b_key, oval(188, 556, 15, 8, rot=8, n=18))
    e.gouge(b_key, [(183, 553), (183, 561)], 2.0)
    e.gouge(b_key, [(191, 553), (191, 561)], 2.0)
    # Whiskers radiating left and right
    for dy in (-4, 1, 6):
        e.gouge(b_key, [(172, 536 + dy), (144, 532 + dy * 1.4)], 1.8, tin=0.1, tout=0.5)
        e.gouge(b_key, [(232, 538 + dy), (260, 535 + dy * 1.3)], 1.8, tin=0.1, tout=0.5)

    # Small stoneware cup on the right side of the windowsill holding 花兒's stem
    cup_x, cup_y = 478, 522
    high(b_key, [(cup_x - 24, cup_y - 16), (cup_x + 24, cup_y - 16), (cup_x + 18, cup_y + 34), (cup_x - 18, cup_y + 34)], curve=False)
    e.gouge(b_key, [(cup_x - 18, cup_y - 6), (cup_x + 18, cup_y - 6)], 2.6)
    # Stem rising from cup
    e.stroke(b_key, [(cup_x, cup_y - 16), (cup_x - 5, cup_y - 48), (cup_x + 4, cup_y - 78)], 5.5, "#ffffff", tin=0, tout=0.2, dry=0, load=2)

    e.press(b_key, "#182136", "#27334d", press=0.68, rough=0.95, sag=9, grain=0.30, ang=90, thin=0.14)

    # ── BLOCK 4: Vermilion flower (花兒) & carved seal chop (貓在) ──
    b_red = "vermilion"
    fx, fy = cup_x + 5, cup_y - 88
    for k in range(5):
        ang = -math.pi / 2 + k * math.tau / 5
        px = fx + math.cos(ang) * 16
        py = fy + math.sin(ang) * 16
        high(b_red, oval(px, py, 10.5, 7.5, rot=math.degrees(ang), n=20))
    cut(b_red, oval(fx, fy, 4.5, 4.5, n=16))

    # Vermilion square seal block in bottom-right margin below frame (x=526..576, y=706..756)
    sx0, sy0, sx1, sy1 = 524, 704, 578, 758
    e.slab(b_red, [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)], curve=False)
    # Nick the seal border slightly like hand-cut soapstone
    for _ in range(7):
        nx = rng.choice([sx0 + 1, sx1 - 1])
        ny = rng.uniform(sy0 + 4, sy1 - 4)
        cut(b_red, oval(nx, ny, 2.5, 1.8))

    e.press(b_red, "#b63120", "#d85337", press=0.67, rough=0.85, sag=8, grain=0.22, ang=45, thin=0.10)

    e.render(str(out_path), scale=scale)
    e.save(str(out_path.with_suffix(".score.jsonl.gz")))

    # Add crisp museum-margin typography & carved white-line seal glyph via Pillow multiply/screen
    img = Image.open(out_path).convert("RGB")
    LAT = "/usr/share/fonts/opentype/urw-base35/P052-%s.otf"
    HAN_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
    HAN_REG = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
    f_han_title = ImageFont.truetype(HAN_BOLD, int(25 * scale), index=3)
    f_han_seal = ImageFont.truetype(HAN_BOLD, int(20 * scale), index=3)
    f_lat_sub = ImageFont.truetype(LAT % "Italic", int(12.2 * scale))
    f_lat_meta = ImageFont.truetype(LAT % "Roman", int(11.4 * scale))
    f_han_meta = ImageFont.truetype(HAN_REG, int(11.4 * scale), index=3)

    # Carve white-relief '貓在' inside the vermilion soapstone chop
    draw_img = ImageDraw.Draw(img)
    paper_col = (243, 234, 216)
    draw_img.text(((sx0 + 27) * scale, (sy0 + 16) * scale), "貓", font=f_han_seal, fill=paper_col, anchor="mm")
    draw_img.text(((sx0 + 27) * scale, (sy0 + 39) * scale), "在", font=f_han_seal, fill=paper_col, anchor="mm")

    # Multiply ink typography onto the lower paper margin (keep well left of the chop at sx0=524)
    sheet = Image.new("RGB", img.size, "white")
    ds = ImageDraw.Draw(sheet)
    ink = (34, 36, 44)
    faint = (98, 92, 82)
    ds.text((56 * scale, 718 * scale), "窗前睡著貓  ·  橋還在", font=f_han_title, fill=ink, anchor="ls")
    ds.text(
        (56 * scale, 748 * scale),
        "The Cat in Drawer 89 — zero times in 1,689 poems, rank 9/384 behind the prior",
        font=f_lat_sub,
        fill=faint,
        anchor="ls",
    )
    # Draw mixed Latin + CJK meta line so no glyph drops out to a blank square
    meta_runs = [
        ("c_raw(", f_lat_meta),
        ("貓", f_han_meta),
        (") = 0  ·  onto('~", f_lat_meta),
        ("窗前睡著", f_han_meta),
        ("' ", f_lat_meta),
        ("→", f_han_meta),
        (" ", f_lat_meta),
        ("貓", f_han_meta),
        (") = +2.964 nats (#1 vote)  ·  Gemini 4 Argon, 24 Dec 2026", f_lat_meta),
    ]
    cx = 56 * scale
    cy = 774 * scale
    for text_seg, fnt in meta_runs:
        ds.text((cx, cy), text_seg, font=fnt, fill=faint, anchor="ls")
        cx += ds.textlength(text_seg, font=fnt)
    img = ImageChops.multiply(img, sheet)
    img.save(out_path)
    print(f"Saved {out_path} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sleeping_cat.png"
    build_print(out)
