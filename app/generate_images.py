"""Generate four illustrated childhood scenes for the web page.

The illustrations are original flat-style scenes drawn with Pillow. They are
rendered at twice the output size and downsampled for smooth edges.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

W, H = 1920, 1080
SS = 2
OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(parents=True, exist_ok=True)


def rgb(color: str) -> tuple[int, int, int]:
    return ImageColor.getrgb(color)


def rgba(color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    return (*rgb(color), alpha)


def vertical_gradient(top: str, bottom: str) -> Image.Image:
    t = np.linspace(0, 1, H * SS, dtype=np.float32)[:, None, None]
    c1 = np.array(rgb(top), dtype=np.float32)
    c2 = np.array(rgb(bottom), dtype=np.float32)
    rows = (c1 * (1 - t) + c2 * t).astype(np.uint8)
    arr = np.repeat(rows, W * SS, axis=1)
    return Image.fromarray(arr, "RGB").convert("RGBA")


class Painter:
    def __init__(self, img: Image.Image):
        self.img = img
        self.d = ImageDraw.Draw(img, "RGBA")

    @staticmethod
    def box(values):
        return tuple(int(round(v * SS)) for v in values)

    @staticmethod
    def pts(values):
        return [(int(round(x * SS)), int(round(y * SS))) for x, y in values]

    def ellipse(self, box, fill=None, outline=None, width=0):
        self.d.ellipse(self.box(box), fill=fill, outline=outline, width=int(round(width * SS)))

    def rect(self, box, fill=None, outline=None, width=0):
        self.d.rectangle(self.box(box), fill=fill, outline=outline, width=int(round(width * SS)))

    def rounded(self, box, radius, fill=None, outline=None, width=0):
        self.d.rounded_rectangle(
            self.box(box), radius=int(round(radius * SS)), fill=fill,
            outline=outline, width=int(round(width * SS))
        )

    def polygon(self, points, fill):
        self.d.polygon(self.pts(points), fill=fill)

    def line(self, points, fill, width=1, joint="curve"):
        self.d.line(self.pts(points), fill=fill, width=max(1, int(round(width * SS))), joint=joint)

    def arc(self, box, start, end, fill, width=1):
        self.d.arc(self.box(box), start=start, end=end, fill=fill, width=max(1, int(round(width * SS))))

    def pie(self, box, start, end, fill):
        self.d.pieslice(self.box(box), start=start, end=end, fill=fill)


def add_glow(img: Image.Image, cx: float, cy: float, radius: float, color: str,
             blur: float = 80, alpha: int = 130) -> None:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rr = radius * SS
    d.ellipse((cx * SS - rr, cy * SS - rr, cx * SS + rr, cy * SS + rr), fill=rgba(color, alpha))
    layer = layer.filter(ImageFilter.GaussianBlur(blur * SS))
    img.alpha_composite(layer)


def cloud(p: Painter, x: float, y: float, s: float = 1.0, alpha: int = 235) -> None:
    c = rgba("#ffffff", alpha)
    p.ellipse((x - 100 * s, y - 35 * s, x + 20 * s, y + 40 * s), fill=c)
    p.ellipse((x - 35 * s, y - 65 * s, x + 90 * s, y + 35 * s), fill=c)
    p.ellipse((x + 25 * s, y - 25 * s, x + 130 * s, y + 45 * s), fill=c)
    p.rounded((x - 105 * s, y - 5 * s, x + 120 * s, y + 52 * s), 25 * s, fill=c)


def rotated_ellipse_points(cx: float, cy: float, rx: float, ry: float,
                           angle: float, n: int = 36) -> list[tuple[float, float]]:
    pts = []
    co, si = math.cos(angle), math.sin(angle)
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * co - y * si, cy + x * si + y * co))
    return pts


def leaf(p: Painter, cx: float, cy: float, r: float, angle: float, color: str) -> None:
    p.polygon(rotated_ellipse_points(cx, cy, r, r * 0.44, angle), fill=color)
    # small central vein
    co, si = math.cos(angle), math.sin(angle)
    p.line([(cx - r * .65 * co, cy - r * .65 * si),
            (cx + r * .65 * co, cy + r * .65 * si)], rgba("#fff3d2", 110), 1.4)


def quadratic(p0, p1, p2, n=48):
    pts = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
        pts.append((x, y))
    return pts


def tree_summer(p: Painter, x: float, base_y: float, scale: float = 1.0,
                blossom: bool = False) -> None:
    # shadow
    p.ellipse((x - 210 * scale, base_y - 28 * scale, x + 210 * scale, base_y + 50 * scale),
              fill=rgba("#4f6d46", 75))
    # trunk
    trunk = "#6d4a31"
    p.polygon([(x - 34 * scale, base_y), (x - 20 * scale, base_y - 270 * scale),
               (x + 15 * scale, base_y - 270 * scale), (x + 42 * scale, base_y)],
              fill=trunk)
    p.line([(x - 8 * scale, base_y - 190 * scale), (x - 112 * scale, base_y - 330 * scale)],
           trunk, 20 * scale)
    p.line([(x + 12 * scale, base_y - 220 * scale), (x + 95 * scale, base_y - 365 * scale)],
           trunk, 16 * scale)
    # canopy
    clusters = [
        (-118, -360, 118, "#3e7a49"), (10, -430, 145, "#4d8f52"),
        (130, -350, 118, "#5ca75b"), (-20, -310, 146, "#529a57"),
        (-185, -300, 82, "#5aa35c"), (175, -285, 90, "#69b265"),
    ]
    for dx, dy, r, color in clusters:
        p.ellipse((x + dx * scale - r * scale, base_y + dy * scale - r * scale,
                   x + dx * scale + r * scale, base_y + dy * scale + r * scale), fill=color)
    # highlights
    for dx, dy, r in [(-40, -500, 62), (106, -430, 52), (-140, -400, 48), (40, -355, 46)]:
        p.ellipse((x + dx * scale - r * scale, base_y + dy * scale - r * scale,
                   x + dx * scale + r * scale, base_y + dy * scale + r * scale),
                  fill=rgba("#9bd17c", 125))
    if blossom:
        random.seed(22)
        for _ in range(32):
            dx = random.uniform(-220, 220) * scale
            dy = random.uniform(-500, -260) * scale
            r = random.uniform(6, 13) * scale
            p.ellipse((x + dx - r, base_y + dy - r, x + dx + r, base_y + dy + r),
                      fill=rgba(random.choice(["#ffd1dd", "#ffe4ec", "#f7a9bc"]), 220))


def pine_snow(p: Painter, x: float, base_y: float, height: float, scale: float = 1.0) -> None:
    # shadow
    p.ellipse((x - 120 * scale, base_y - 15, x + 130 * scale, base_y + 35 * scale),
              fill=rgba("#7894b6", 70))
    trunk_w = 26 * scale
    p.rect((x - trunk_w, base_y - height * .25, x + trunk_w, base_y), "#58434a")
    layers = 4
    for layer in range(layers):
        frac = layer / layers
        top = base_y - height + frac * height * .57
        bottom = base_y - height * .12 - layer * height * .12
        half = (0.22 + layer * 0.17) * height * .62
        fill = ["#204a51", "#265c5f", "#2d6d6b", "#377b76"][layer]
        p.polygon([(x, top), (x - half, bottom), (x + half, bottom)], fill)
        # snow on left/right boughs
        snow_top = top + height * .10
        snow_bottom = bottom - height * .04
        p.polygon([(x - 2, snow_top),
                   (x - half * .76, snow_bottom),
                   (x - half * .20, snow_bottom - height * .025),
                   (x + half * .10, snow_bottom + height * .005)],
                  rgba("#edf6ff", 245))
        p.ellipse((x - half * .91, bottom - height * .085,
                   x - half * .22, bottom + height * .022), fill=rgba("#f7fbff", 235))


def flower(p: Painter, cx: float, cy: float, size: float, color: str,
           center: str = "#f8cf45", stem_to: float | None = None) -> None:
    if stem_to is not None:
        p.line([(cx, cy), (cx + size * .18, stem_to)], "#3d7551", max(2, size * .22))
        p.polygon(rotated_ellipse_points(cx + size * .9, (cy + stem_to) / 2 + 10,
                                         size * .85, size * .28, -0.5),
                  fill=rgba("#4f8a5c", 230))
    for i in range(5):
        a = -math.pi / 2 + i * 2 * math.pi / 5
        px, py = cx + math.cos(a) * size * .62, cy + math.sin(a) * size * .62
        p.polygon(rotated_ellipse_points(px, py, size * .5, size * .32, a), fill=color)
    p.ellipse((cx - size * .27, cy - size * .27, cx + size * .27, cy + size * .27), fill=center)


def leaf_pile(p: Painter, cx: float, cy: float, width: float) -> None:
    p.ellipse((cx - width * .5, cy - width * .09, cx + width * .5, cy + width * .10),
              fill=rgba("#33382f", 80))
    random.seed(7)
    for i in range(20):
        t = (i / 19) * 2 - 1
        r = random.uniform(14, 24)
        a = random.uniform(-1.0, 1.0)
        leaf(p, cx + t * width * .42, cy - 12 + random.uniform(-16, 14), r, a,
             random.choice(["#b65431", "#d47a35", "#e0a64b", "#8e3b2e", "#f0bd5a"]))


def star(p: Painter, x: float, y: float, r: float, color: str = "#fff4cf", alpha: int = 210) -> None:
    p.ellipse((x - r, y - r, x + r, y + r), fill=rgba(color, alpha))
    if r >= 3.0:
        p.line([(x - r * 2.1, y), (x + r * 2.1, y)], rgba(color, alpha // 2), max(1, r * .35))
        p.line([(x, y - r * 2.1), (x, y + r * 2.1)], rgba(color, alpha // 2), max(1, r * .35))


def scene_summer() -> Image.Image:
    img = vertical_gradient("#84c7ef", "#ffe6b5")
    add_glow(img, 1510, 205, 190, "#fff0aa", blur=95, alpha=155)
    p = Painter(img)
    # sun
    p.ellipse((1428, 115, 1592, 279), fill="#ffdf83")
    p.ellipse((1458, 145, 1562, 249), fill="#fff0b8")

    cloud(p, 390, 195, 1.18, 235)
    cloud(p, 1040, 155, .72, 225)
    cloud(p, 1770, 205, .62, 205)

    # distant hills and grass
    p.polygon([(0, 650), (250, 600), (520, 640), (780, 600), (1050, 650),
               (1320, 605), (1630, 645), (1920, 595), (1920, 790), (0, 790)], "#a9cd91")
    p.polygon([(0, 700), (260, 666), (520, 694), (820, 654), (1110, 700),
               (1440, 670), (1750, 696), (1920, 662), (1920, 800), (0, 800)], "#8ebc7e")
    p.rect((0, 690, W, H), "#dfbd86")
    # warm courtyard shading
    p.polygon([(0, 900), (520, 810), (1130, 855), (1670, 800), (1920, 915),
               (1920, 1080), (0, 1080)], rgba("#c89962", 78))
    p.ellipse((1030, 880, 1670, 1035), rgba("#8d6b4e", 55))

    # old house
    p.polygon([(825, 405), (1765, 405), (1595, 268), (980, 268)], "#8d5547")
    p.polygon([(980, 268), (1595, 268), (1565, 310), (1014, 310)], "#a96752")
    # roof tiles
    for i in range(12):
        x = 1015 + i * 47
        p.line([(x, 315), (x - (i - 5) * 8, 402)], rgba("#5e342f", 115), 3)
    for y in (348, 384):
        p.line([(865 + (405 - y) * .35, y), (1720 - (405 - y) * .35, y)],
               rgba("#f2b49a", 75), 4)
    p.line([(806, 412), (1776, 412)], "#58352e", 15)
    # wall and patched plaster
    p.rect((870, 418, 1730, 810), "#ead5ae")
    p.rect((870, 418, 1730, 465), rgba("#7b4f3a", 55))
    for box, col in [((920, 700, 1020, 770), "#d4b985"), ((1550, 675, 1660, 752), "#d9bd8c"),
                     ((1610, 455, 1700, 505), "#d8bd90"), ((1320, 445, 1390, 520), "#d7b985")]:
        p.polygon([(box[0], box[3]), (box[0] + 25, box[1]), (box[2], box[1]),
                   (box[2] - 28, box[3])], rgba(col, 150))
    p.line([(1115, 550), (1138, 584), (1128, 606), (1150, 640)], rgba("#876b50", 110), 2.5)
    # windows
    for wx, wy in ((920, 500), (1450, 500)):
        p.rect((wx - 15, wy - 15, wx + 175, wy + 175), "#6a4631")
        p.rect((wx, wy, wx + 160, wy + 160), "#93c7dc")
        p.polygon([(wx + 8, wy + 145), (wx + 125, wy + 8), (wx + 155, wy + 8),
                   (wx + 35, wy + 152)], rgba("#e1f5fc", 120))
        p.line([(wx + 80, wy), (wx + 80, wy + 160)], "#6a4631", 8)
        p.line([(wx, wy + 80), (wx + 160, wy + 80)], "#6a4631", 8)
        p.rect((wx - 25, wy + 160, wx + 187, wy + 182), "#7c543b")
    # door
    p.polygon([(1152, 805), (1152, 585), (1175, 545), (1315, 545),
               (1338, 585), (1338, 805)], "#5f3d2d")
    p.rect((1169, 590, 1321, 805), "#7a4e36")
    p.rect((1188, 608, 1230, 730), rgba("#4e3025", 140))
    p.rect((1260, 608, 1302, 730), rgba("#4e3025", 140))
    p.line([(1245, 580), (1245, 805)], rgba("#41271f", 130), 4)
    p.ellipse((1250, 692, 1264, 706), "#c49a56")
    p.rect((1138, 798, 1352, 828), "#9b7755")

    # old tree on the left
    tree_summer(p, 265, 825, 1.22)
    # house-side tree
    tree_summer(p, 1820, 800, .84)

    # vintage standing fan
    fx, fy = 585, 885
    p.ellipse((fx - 115, fy - 35, fx + 115, fy + 40), fill=rgba("#a58d6c", 95))
    p.ellipse((fx - 88, fy - 31, fx + 88, fy + 29), fill="#657d83")
    p.ellipse((fx - 64, fy - 22, fx + 64, fy + 20), fill="#80999e")
    p.rect((fx - 10, fy - 380, fx + 10, fy - 20), "#62777d")
    p.ellipse((fx - 34, fy - 405, fx + 34, fy - 350), fill="#5c7277")
    head_x, head_y, head_r = fx, 560, 125
    p.ellipse((head_x - head_r - 10, head_y - head_r - 10,
               head_x + head_r + 10, head_y + head_r + 10), fill="#526b72")
    p.ellipse((head_x - head_r, head_y - head_r, head_x + head_r, head_y + head_r), fill="#d7e4e6")
    for i in range(4):
        a = -math.pi / 2 + i * math.pi / 2 + 0.28
        bx = head_x + math.cos(a) * 51
        by = head_y + math.sin(a) * 51
        p.polygon(rotated_ellipse_points(bx, by, 36, 79, a + math.pi / 2),
                  fill=["#55a7b9", "#7ac5d2", "#55a7b9", "#7ac5d2"][i])
    p.ellipse((head_x - 24, head_y - 24, head_x + 24, head_y + 24), fill="#42626a")
    p.ellipse((head_x - 13, head_y - 13, head_x + 13, head_y + 13), fill="#e5bd70")
    for r in (132, 96, 56):
        p.ellipse((head_x - r, head_y - r, head_x + r, head_y + r),
                  outline=rgba("#f4fbff", 190), width=3)
    for a in (0, 60, 120):
        rad = math.radians(a)
        p.line([(head_x - math.cos(rad) * 125, head_y - math.sin(rad) * 125),
                (head_x + math.cos(rad) * 125, head_y + math.sin(rad) * 125)],
               rgba("#f4fbff", 120), 2)
    # breeze arcs
    for box in [(690, 445, 970, 725), (740, 500, 1040, 760), (690, 570, 910, 790)]:
        p.arc(box, 285, 65, rgba("#ffffff", 145), 6)

    # wooden table
    p.polygon([(820, 850), (1500, 840), (1455, 918), (865, 922)], "#835d44")
    p.polygon([(820, 850), (1500, 840), (1500, 862), (820, 874)], "#a07758")
    for lx in (900, 1400):
        p.rect((lx, 900, lx + 35, 1080), "#694532")
    p.line([(945, 1010), (1395, 1010)], "#694532", 22)
    # plate
    p.ellipse((965, 787, 1420, 888), fill=rgba("#9f7d5d", 95))
    p.ellipse((950, 770, 1405, 870), fill="#f6ead2")
    p.ellipse((990, 783, 1365, 850), fill="#ead8b9")
    # watermelon slices
    seeds = [(-30, 10), (22, 0), (-5, 30), (38, 26)]
    for cx, cy, sc, tilt in [(1055, 765, 1.0, -0.08), (1155, 738, 1.12, 0.03),
                             (1270, 754, 1.02, 0.12)]:
        pts = [(-102, 63), (0, -103), (102, 63)]
        # tilt points around center
        rotated = [(cx + (x * math.cos(tilt) - y * math.sin(tilt)) * sc,
                    cy + (x * math.sin(tilt) + y * math.cos(tilt)) * sc) for x, y in pts]
        p.polygon(rotated, "#f05757")
        # green rind arc using a thick line
        p.line([(rotated[0][0] - 2 * sc, rotated[0][1] - 3 * sc),
                (rotated[2][0] + 2 * sc, rotated[2][1] - 3 * sc)], "#2e7d45", 18 * sc)
        p.line([(rotated[0][0], rotated[0][1] - 13 * sc),
                (rotated[2][0], rotated[2][1] - 13 * sc)], "#d8f0c3", 5 * sc)
        for sx, sy in seeds:
            x = cx + (sx * math.cos(tilt) - sy * math.sin(tilt)) * sc
            y = cy + (sx * math.sin(tilt) + sy * math.cos(tilt)) * sc
            p.ellipse((x - 3.5 * sc, y - 5.5 * sc, x + 3.5 * sc, y + 5.5 * sc), "#3f2924")

    # foreground grass tufts
    random.seed(14)
    for _ in range(32):
        x = random.uniform(0, W)
        y = random.uniform(1010, 1070)
        p.line([(x, y), (x + random.uniform(-15, 15), y - random.uniform(15, 44))],
               rgba("#74966b", 130), 3)

    return img


def scene_flowers_kite() -> Image.Image:
    img = vertical_gradient("#69bdf1", "#f9efc7")
    add_glow(img, 1630, 185, 150, "#fff3a6", blur=90, alpha=145)
    p = Painter(img)
    p.ellipse((1570, 125, 1690, 245), fill="#fff0a2")
    cloud(p, 360, 190, 1.05, 235)
    cloud(p, 1050, 160, .72, 220)
    cloud(p, 1780, 265, .58, 190)
    # distant hills
    p.polygon([(0, 635), (340, 550), (650, 620), (980, 530), (1390, 610),
               (1660, 550), (1920, 615), (1920, 760), (0, 760)], "#a8d2a1")
    p.polygon([(0, 680), (420, 605), (800, 680), (1180, 595), (1560, 660),
               (1920, 610), (1920, 780), (0, 780)], "#8fc38d")
    # lake
    p.polygon([(900, 665), (1100, 635), (1410, 650), (1710, 618), (1920, 650),
               (1920, 730), (1450, 738), (1070, 725)], "#8fd3e4")
    for i in range(7):
        x = 1090 + i * 105
        p.line([(x, 675 + (i % 3) * 10), (x + 75, 675 + (i % 3) * 10)],
               rgba("#d8f4fb", 150), 4)
    # park lawn
    p.polygon([(0, 735), (300, 700), (650, 735), (960, 690), (1320, 735),
               (1640, 690), (1920, 730), (1920, 1080), (0, 1080)], "#89c26d")
    p.polygon([(0, 855), (400, 790), (800, 845), (1160, 800), (1500, 850),
               (1920, 790), (1920, 1080), (0, 1080)], "#76ad5f")
    # winding footpath
    left = quadratic((560, 1080), (850, 890), (1050, 725), 32)
    right = quadratic((1000, 1080), (1125, 880), (1170, 725), 32)
    p.polygon(left + list(reversed(right)), "#e8d6a6")
    p.line(quadratic((640, 1060), (920, 880), (1072, 725), 30), rgba("#f8edcd", 155), 28)
    # trees
    tree_summer(p, 180, 760, .93, blossom=True)
    tree_summer(p, 1765, 760, .82, blossom=True)
    # kite string
    p.line(quadratic((865, 705), (1020, 535), (1280, 385), 44), rgba("#f4f1df", 230), 3.5)
    # child from behind
    cx, top = 760, 690
    p.ellipse((700, 912, 818, 945), fill=rgba("#35583c", 80))
    # legs
    p.rect((733, 885, 760, 978), "#45446d")
    p.rect((776, 885, 803, 978), "#45446d")
    p.rounded((722, 966, 768, 990), 11, fill="#f0c8a8")
    p.rounded((776, 966, 824, 990), 11, fill="#f0c8a8")
    # shorts
    p.rounded((718, 850, 820, 905), 20, fill="#4c6897")
    p.rect((757, 880, 768, 910), "#3d5680")
    # shirt
    p.rounded((716, 770, 825, 865), 32, fill="#e86a57")
    p.line([(720, 810), (822, 810)], rgba("#f2917c", 150), 5)
    # arms raised
    p.line([(725, 795), (673, 741), (642, 708)], "#f0c8a8", 19)
    p.line([(818, 792), (855, 745), (872, 706)], "#f0c8a8", 19)
    p.ellipse((626, 695, 658, 724), fill="#f3cfb0")
    p.ellipse((857, 692, 889, 722), fill="#f3cfb0")
    # neck and head
    p.rect((749, 750, 787, 784), "#efc4a4")
    p.ellipse((709, 675, 811, 766), fill="#efc4a4")
    p.pie((705, 669, 815, 766), 180, 360, "#322c38")
    p.ellipse((702, 710, 721, 735), fill="#efc4a4")
    p.ellipse((798, 710, 817, 735), fill="#efc4a4")
    # kite
    kx, ky = 1285, 255
    p.polygon([(kx, ky - 135), (kx - 115, ky - 5), (kx, ky),], "#f26f65")
    p.polygon([(kx, ky - 135), (kx + 115, ky - 5), (kx, ky),], "#f7c14f")
    p.polygon([(kx - 115, ky - 5), (kx, ky), (kx, ky + 135)], "#58a8c9")
    p.polygon([(kx + 115, ky - 5), (kx, ky), (kx, ky + 135)], "#80c6bd")
    p.line([(kx, ky - 135), (kx, ky + 135)], "#fff6dc", 4)
    p.line([(kx - 115, ky - 5), (kx + 115, ky - 5)], "#fff6dc", 4)
    # kite tail
    tail = quadratic((kx, ky + 135), (1110, 490), (1040, 410), 28)
    p.line(tail, "#f6ead1", 3)
    for i in (7, 14, 21):
        x, y = tail[i]
        p.polygon([(x - 18, y - 9), (x, y - 2), (x + 17, y - 12),
                   (x + 8, y + 9), (x, y + 3)], ["#f2757a", "#f6ca54", "#77c5ba"][i // 7 % 3])
    # flowers and grass in the foreground
    random.seed(35)
    flower_positions = [
        (140, 930, 27, "#f5a1bf"), (270, 1010, 34, "#f6d75e"), (420, 950, 23, "#f8f3e5"),
        (560, 1020, 30, "#cb9de1"), (1130, 975, 31, "#f19cb9"), (1300, 1020, 27, "#f7e36a"),
        (1480, 940, 34, "#f8f5e9"), (1620, 1010, 26, "#ef91ae"), (1790, 970, 31, "#cda1e8"),
        (880, 1040, 23, "#f6dc65"), (194, 1050, 24, "#cc9fe1"), (1410, 1050, 23, "#c79de4"),
    ]
    for x, y, s, color in flower_positions:
        flower(p, x, y, s, color, stem_to=1058)
    # grass blades
    for _ in range(95):
        x = random.uniform(0, W)
        y = random.uniform(945, 1080)
        p.line([(x, y), (x + random.uniform(-18, 18), y - random.uniform(18, 53))],
               rgba(random.choice(["#4d8c4c", "#5c9a56", "#3f7c49"]), 185), 3)
    # butterflies
    for bx, by, color in [(980, 840, "#f6d368"), (340, 850, "#f5a0b9")]:
        p.line([(bx, by - 16), (bx, by + 16)], "#4c4a4a", 2)
        for side in (-1, 1):
            p.polygon(rotated_ellipse_points(bx + side * 13, by - 6, 16, 9, side * .55),
                      color)
            p.polygon(rotated_ellipse_points(bx + side * 10, by + 9, 12, 7, -side * .45),
                      rgba(color, 230))
    return img


def scene_autumn_moon() -> Image.Image:
    img = vertical_gradient("#0b1739", "#4b4368")
    add_glow(img, 1440, 265, 260, "#ffecad", blur=120, alpha=120)
    p = Painter(img)
    # stars
    random.seed(17)
    for _ in range(95):
        x, y = random.uniform(0, W), random.uniform(0, 760)
        if (x - 1440) ** 2 + (y - 265) ** 2 > 210 ** 2:
            star(p, x, y, random.uniform(1.2, 3.4), "#fff1c9", random.randint(120, 230))
    # moon
    p.ellipse((1285, 110, 1595, 420), fill="#fce7a7")
    p.ellipse((1308, 132, 1565, 392), fill="#ffedb9")
    for bx, by, r in [(1380, 230, 25), (1495, 190, 18), (1460, 330, 26),
                      (1360, 330, 13), (1520, 300, 11), (1420, 160, 11)]:
        p.ellipse((bx - r, by - r * .82, bx + r, by + r * .82), fill=rgba("#e7ce8f", 105))
    # thin night clouds
    for x, y, w in [(250, 270, 330), (1020, 460, 390), (1640, 380, 270)]:
        p.ellipse((x, y, x + w, y + 55), fill=rgba("#b1a9c9", 36))
        p.ellipse((x + w * .2, y - 25, x + w * .85, y + 42), fill=rgba("#b1a9c9", 28))
    # mountains and ground
    p.polygon([(0, 685), (230, 585), (450, 665), (730, 560), (1015, 660),
               (1300, 590), (1540, 680), (1770, 595), (1920, 665),
               (1920, 820), (0, 820)], "#1c2845")
    p.polygon([(0, 730), (300, 665), (560, 720), (850, 650), (1160, 725),
               (1450, 675), (1730, 722), (1920, 685), (1920, 870), (0, 870)], "#263344")
    p.rect((0, 815, W, H), "#343c41")
    p.ellipse((0, 920, 1220, 1260), rgba("#212a32", 115))
    # autumn tree on the left
    trunk = "#2d2527"
    p.polygon([(150, 905), (210, 905), (270, 555), (224, 555)], trunk)
    for a, b, c, w in [((245, 650), (110, 480), (90, 390), 26),
                       ((250, 615), (390, 450), (440, 350), 25),
                       ((235, 530), (310, 365), (345, 260), 21),
                       ((190, 720), (80, 630), (25, 625), 17)]:
        p.line([a, b, c], trunk, w)
    clusters = [
        (85, 345, 170, "#8f3a2c"), (255, 260, 190, "#b6502f"),
        (420, 340, 145, "#d07a35"), (175, 160, 145, "#c66a31"),
        (330, 150, 125, "#97502d"), (510, 405, 115, "#e0a043"),
        (35, 470, 105, "#a4482f"),
    ]
    for x, y, r, color in clusters:
        p.ellipse((x - r, y - r, x + r, y + r), fill=color)
    for x, y, r, color in [(290, 220, 95, "#de8b3e"), (100, 300, 82, "#c45d31"),
                           (435, 315, 78, "#e5aa4e"), (215, 110, 66, "#d98b3f")]:
        p.ellipse((x - r, y - r, x + r, y + r), fill=rgba(color, 175))
    # lantern hanging from a branch
    lx, ly = 520, 468
    add_glow(img, lx, ly + 28, 115, "#ffbd65", blur=50, alpha=90)
    p = Painter(img)
    p.line([(lx, 350), (lx, 425)], "#2d2527", 6)
    p.rounded((lx - 45, ly - 35, lx + 45, ly + 67), 27, fill="#e96945")
    p.ellipse((lx - 31, ly - 28, lx + 31, ly + 60), fill=rgba("#ffb05b", 155))
    for dx in (-24, 0, 24):
        p.arc((lx + dx - 32, ly - 28, lx + dx + 32, ly + 60), 0, 180,
              rgba("#bd422e", 150), 4)
    p.rect((lx - 22, ly - 46, lx + 22, ly - 31), "#6b3b2d")
    p.rect((lx - 22, ly + 62, lx + 22, ly + 74), "#6b3b2d")
    p.line([(lx, ly + 74), (lx, ly + 112)], "#df8e43", 7)
    p.line([(lx - 5, ly + 95), (lx - 9, ly + 120)], "#df8e43", 4)
    p.line([(lx + 5, ly + 95), (lx + 9, ly + 120)], "#df8e43", 4)

    # bench with two people
    bx1, bx2 = 760, 1370
    p.rect((bx1 + 30, 865, bx1 + 68, 1002), "#3d2d2d")
    p.rect((bx2 - 68, 865, bx2 - 30, 1002), "#3d2d2d")
    # people: backs, facing the moon
    p.ellipse((825, 870, 1010, 920), rgba("#171c24", 80))
    p.rounded((870, 735, 995, 890), 45, fill="#39546a")
    p.rounded((1040, 725, 1170, 890), 43, fill="#744354")
    p.ellipse((880, 665, 974, 760), fill="#e2b893")
    p.ellipse((1050, 655, 1140, 750), fill="#e6bd99")
    p.pie((870, 650, 984, 760), 175, 365, "#27212a")
    p.pie((1040, 640, 1150, 752), 175, 365, "#2b2227")
    p.ellipse((968, 690, 1008, 730), fill="#27212a")
    p.ellipse((1025, 681, 1065, 721), fill="#2b2227")
    # arms / shoulders hints
    p.line([(888, 760), (850, 830)], "#e2b893", 22)
    p.line([(977, 756), (1014, 815)], "#e2b893", 22)
    # bench back slats and seat
    p.rounded((730, 800, 1400, 836), 10, fill="#65483e")
    p.rounded((730, 850, 1400, 884), 10, fill="#745247")
    p.rounded((710, 900, 1420, 942), 14, fill="#594038")
    p.line([(753, 940), (753, 1010)], "#49352f", 22)
    p.line([(1377, 940), (1377, 1010)], "#49352f", 22)
    p.line([(820, 780), (1310, 780)], rgba("#d19468", 70), 4)

    # low table with mooncakes and tea in the foreground
    p.ellipse((270, 952, 720, 1021), rgba("#181d22", 90))
    p.polygon([(300, 884), (692, 876), (718, 942), (275, 952)], "#6b4938")
    p.polygon([(300, 884), (692, 876), (695, 895), (285, 908)], "#9b6d4e")
    p.line([(345, 944), (332, 1060)], "#513829", 22)
    p.line([(648, 937), (664, 1050)], "#513829", 22)
    p.ellipse((352, 829, 634, 908), fill="#92704f")
    p.ellipse((339, 814, 621, 895), fill="#f2e0bd")
    p.ellipse((365, 832, 589, 880), fill="#d4bc92")
    for cx, cy in [(420, 850), (515, 852), (468, 825)]:
        p.ellipse((cx - 42, cy - 35, cx + 42, cy + 35), fill="#b67a3f")
        p.ellipse((cx - 36, cy - 32, cx + 36, cy + 25), fill="#d69a54")
        p.line([(cx - 22, cy - 15), (cx, cy - 24), (cx + 22, cy - 15)], rgba("#9a632e", 150), 5)
        p.line([(cx - 19, cy + 3), (cx, cy - 4), (cx + 19, cy + 3)], rgba("#9a632e", 150), 5)
        p.line([(cx - 13, cy - 32), (cx + 13, cy + 25)], rgba("#9a632e", 100), 4)
        p.line([(cx + 13, cy - 32), (cx - 13, cy + 25)], rgba("#9a632e", 100), 4)
    # teapot and cups
    p.ellipse((212, 868, 315, 943), fill="#cc7343")
    p.ellipse((226, 878, 303, 929), fill="#e18d5a")
    p.arc((180, 866, 250, 936), 90, 270, "#cc7343", 12)
    p.line([(305, 906), (350, 884)], "#b9623a", 20)
    p.ellipse((333, 869, 372, 892), fill="#cc7343")
    p.ellipse((274, 852, 317, 883), fill="#a75435")
    for cx, cy in [(660, 901), (716, 922)]:
        p.rounded((cx - 26, cy - 22, cx + 26, cy + 22), 9, fill="#f2dfbd")
        p.ellipse((cx - 21, cy - 23, cx + 21, cy - 11), fill="#8f5f3f")

    # falling leaves
    random.seed(44)
    for _ in range(45):
        x = random.uniform(40, 1180)
        y = random.uniform(200, 1010)
        r = random.uniform(9, 22)
        leaf(p, x, y, r, random.uniform(0, math.pi),
             random.choice(["#d37a38", "#e2a347", "#b54e31", "#f0b95c", "#8e3b2e"]))
    for _ in range(14):
        leaf(p, random.uniform(700, 1850), random.uniform(880, 1070), random.uniform(10, 18),
             random.uniform(0, math.pi), random.choice(["#b95a36", "#d89843", "#8f3d2c"]))
    leaf_pile(p, 1130, 1015, 480)

    return img


def snowflake(p: Painter, x: float, y: float, r: float, alpha: int = 210, width: float = 2.5) -> None:
    color = rgba("#ffffff", alpha)
    for a in (0, math.pi / 3, 2 * math.pi / 3):
        dx, dy = math.cos(a) * r, math.sin(a) * r
        p.line([(x - dx, y - dy), (x + dx, y + dy)], color, width)
    for a in (math.pi / 6, math.pi / 2, 5 * math.pi / 6):
        dx, dy = math.cos(a) * r * .58, math.sin(a) * r * .58
        for sgn in (-1, 1):
            p.line([(x + sgn * dx * .5, y + sgn * dy * .5),
                    (x + sgn * dx, y + sgn * dy)], color, width * .8)


def scene_snow_friends() -> Image.Image:
    img = vertical_gradient("#13264b", "#718dad")
    add_glow(img, 1650, 160, 135, "#e7efff", blur=85, alpha=90)
    p = Painter(img)
    # faint stars and far moon
    random.seed(52)
    for _ in range(45):
        star(p, random.uniform(0, W), random.uniform(0, 470), random.uniform(1, 2.5),
             "#dfe9ff", random.randint(110, 200))
    p.ellipse((1615, 115, 1745, 245), fill="#eef4ff")
    p.ellipse((1660, 125, 1750, 215), fill="#d8e4f7")
    # distant snowy ridges
    p.polygon([(0, 690), (260, 560), (510, 635), (800, 520), (1100, 650),
               (1420, 555), (1660, 625), (1920, 520), (1920, 820), (0, 820)], "#b5cae1")
    p.polygon([(0, 720), (350, 655), (620, 705), (920, 630), (1200, 700),
               (1500, 650), (1710, 710), (1920, 650), (1920, 850), (0, 850)], "#d1e1f0")
    # snow ground
    p.rect((0, 760, W, H), "#dfeaf6")
    p.polygon([(0, 900), (420, 830), (820, 900), (1260, 825), (1600, 895),
               (1920, 815), (1920, 1080), (0, 1080)], "#eaf3fb")
    for x, y in [(0, 980), (520, 940), (1080, 978), (1530, 940), (1920, 990)]:
        p.ellipse((x - 300, y - 80, x + 310, y + 130), rgba("#f9fcff", 180))
    # pines
    pine_snow(p, 255, 820, 560, 1.08)
    pine_snow(p, 470, 785, 400, .80)
    pine_snow(p, 1830, 815, 520, 1.00)
    pine_snow(p, 1640, 790, 360, .72)
    # house in the right-middle distance
    hx1, hx2 = 1420, 1690
    p.rect((hx1, 575, hx2, 770), "#9b7255")
    p.polygon([(1378, 580), (1555, 450), (1735, 580)], "#704b3d")
    p.polygon([(1394, 575), (1555, 455), (1718, 575)], "#f4f8ff")
    p.rect((1480, 640, 1560, 716), "#ffd06a")
    p.line([(1520, 640), (1520, 716)], "#805c3e", 7)
    p.line([(1480, 678), (1560, 678)], "#805c3e", 7)
    p.rect((1595, 648, 1652, 770), "#684532")
    p.rect((1530, 465, 1572, 535), "#72504a")
    p.rect((1530, 456, 1572, 472), "#f1f7ff")
    for cx, cy, r, a in [(1560, 430, 34, 35), (1590, 390, 48, 27), (1625, 350, 55, 19)]:
        p.ellipse((cx - r, cy - r * .65, cx + r, cy + r * .65), fill=rgba("#dce7f4", a))
    # warm window glow
    add_glow(img, 1520, 678, 95, "#ffca65", blur=48, alpha=70)
    p = Painter(img)

    # snowman, on the right of the two children
    sx, base = 1350, 900
    p.ellipse((1120, 878, 1520, 962), rgba("#8aa5c4", 90))
    p.ellipse((sx - 130, 735, sx + 130, base + 20), fill="#e7f1fb")
    p.ellipse((sx - 96, 620, sx + 96, 810), fill="#f3f8fe")
    p.ellipse((sx - 72, 525, sx + 72, 672), fill="#fbfdff")
    p.arc((sx - 126, 738, sx + 126, base + 15), 25, 165, rgba("#a8c0db", 100), 9)
    # scarf
    p.rounded((sx - 79, 634, sx + 79, 678), 18, fill="#c84b58")
    p.polygon([(sx + 45, 668), (sx + 94, 675), (sx + 84, 772), (sx + 42, 752)], "#d45a66")
    for k in range(4):
        p.line([(sx + 50 + k * 10, 754 + k * 2), (sx + 51 + k * 10, 780 + k * 2)],
               "#bb3f4d", 4)
    # face
    p.ellipse((sx - 43, 576, sx - 25, 596), fill="#272b36")
    p.ellipse((sx + 15, 576, sx + 33, 596), fill="#272b36")
    p.polygon([(sx - 3, 600), (sx + 60, 616), (sx - 4, 628)], "#ef9c38")
    for dx, dy in [(-32, 640), (-16, 648), (0, 652), (16, 648), (32, 640)]:
        p.ellipse((sx + dx - 3, dy - 3, sx + dx + 3, dy + 3), fill="#5c6a7c")
    p.ellipse((sx - 66, 580, sx - 42, 606), fill=rgba("#f5afb0", 125))
    p.ellipse((sx + 42, 580, sx + 66, 606), fill=rgba("#f5afb0", 125))
    # coal buttons
    for cy in (726, 778, 832):
        p.ellipse((sx - 10, cy - 10, sx + 10, cy + 10), fill="#354153")
    # twig arms
    p.line([(sx - 87, 692), (sx - 175, 646), (sx - 206, 612)], "#593e36", 10)
    p.line([(sx - 154, 656), (sx - 177, 620)], "#593e36", 7)
    p.line([(sx + 87, 692), (sx + 170, 648), (sx + 208, 620)], "#593e36", 10)
    p.line([(sx + 151, 657), (sx + 178, 630)], "#593e36", 7)
    # hat
    p.ellipse((sx - 78, 520, sx + 78, 550), fill="#2b536a")
    p.rounded((sx - 53, 462, sx + 53, 533), 16, fill="#326780")
    p.ellipse((sx - 20, 444, sx + 20, 482), fill="#f2f7ff")
    p.line([(sx - 53, 514), (sx + 53, 514)], "#e5eefa", 8)

    # two children holding hands on the left
    def child(cx: float, top: float, coat: str, pants: str, hat: str,
              left_arm: callable, right_arm: callable) -> None:
        # boots and pants
        p.ellipse((cx - 65, 935, cx + 65, 974), fill=rgba("#819ab8", 90))
        p.rounded((cx - 47, 815, cx - 5, 950), 16, fill=pants)
        p.rounded((cx + 5, 815, cx + 47, 950), 16, fill=pants)
        p.rounded((cx - 56, 934, cx - 2, 966), 11, fill="#3c465d")
        p.rounded((cx + 2, 934, cx + 56, 966), 11, fill="#3c465d")
        # coat
        p.rounded((cx - 62, 715, cx + 62, 850), 34, fill=coat)
        p.line([(cx, 721), (cx, 847)], rgba("#ffffff", 55), 4)
        for by in (760, 792, 824):
            p.ellipse((cx + 22, by - 5, cx + 32, by + 5), "#f1e8dd")
        # arms (hands are passed in)
        left_arm(p, cx)
        right_arm(p, cx)
        # head, hair, hat
        p.ellipse((cx - 50, top - 45, cx + 50, top + 48), fill="#f1c7a3")
        p.pie((cx - 52, top - 51, cx + 52, top + 42), 180, 360, "#3c2d2d")
        p.ellipse((cx - 52, top - 2, cx - 40, top + 24), fill="#f1c7a3")
        p.ellipse((cx + 40, top - 2, cx + 52, top + 24), fill="#f1c7a3")
        p.ellipse((cx - 26, top + 4, cx - 14, top + 16), fill="#3b2e2b")
        p.ellipse((cx + 14, top + 4, cx + 26, top + 16), fill="#3b2e2b")
        p.arc((cx - 16, top + 20, cx + 16, top + 44), 25, 155, "#9e554f", 4)
        p.ellipse((cx - 37, top + 19, cx - 22, top + 33), fill=rgba("#e68d91", 130))
        p.ellipse((cx + 22, top + 19, cx + 37, top + 33), fill=rgba("#e68d91", 130))
        p.rounded((cx - 56, top - 73, cx + 56, top - 33), 20, fill=hat)
        p.ellipse((cx - 58, top - 51, cx + 58, top - 27), fill=hat)
        p.ellipse((cx - 21, top - 92, cx + 21, top - 52), fill="#f4f8ff")
        for xx in range(int(cx - 38), int(cx + 39), 19):
            p.line([(xx, top - 66), (xx, top - 37)], rgba("#ffffff", 70), 4)
        # scarf
        p.rounded((cx - 46, top + 38, cx + 46, top + 61), 10, fill="#f2cb82")
        p.polygon([(cx + 24, top + 53), (cx + 44, top + 52),
                   (cx + 48, top + 111), (cx + 25, top + 105)], "#e9b76c")
        for k in range(3):
            p.line([(cx + 29 + k * 6, top + 104), (cx + 29 + k * 6, top + 118)],
                   "#e3ab60", 3)

    # child 1: red coat, arms: left down, right reaches to friend
    def arm1_left(p, cx):
        p.line([(cx - 58, 761), (cx - 96, 839)], "#b53845", 29)
        p.ellipse((cx - 107, 832, cx - 80, 861), fill="#f1c7a3")

    def arm1_right(p, cx):
        p.line([(cx + 57, 756), (cx + 119, 794), (cx + 166, 797)], "#b53845", 29)
        p.ellipse((cx + 153, 781, cx + 187, 815), fill="#4a6b82")

    # child 2: teal coat, left arm reaches child 1, right arm down
    def arm2_left(p, cx):
        p.line([(cx - 57, 757), (cx - 119, 795), (cx - 164, 796)], "#317783", 29)
        p.ellipse((cx - 186, 781, cx - 152, 815), fill="#4a6b82")

    def arm2_right(p, cx):
        p.line([(cx + 58, 761), (cx + 97, 840)], "#317783", 29)
        p.ellipse((cx + 79, 833, cx + 106, 862), fill="#f1c7a3")

    child(610, 645, "#bf4350", "#46506c", "#b94a56", arm1_left, arm1_right)
    child(855, 678, "#388693", "#4a526c", "#4b8d98", arm2_left, arm2_right)

    # snowflakes: backdrop, midground and foreground
    random.seed(81)
    for _ in range(125):
        x = random.uniform(0, W)
        y = random.uniform(0, H)
        r = random.uniform(2.5, 8.0)
        alpha = random.randint(125, 235)
        if random.random() < .23 and r > 5:
            snowflake(p, x, y, r * 1.5, alpha, 2)
        else:
            p.ellipse((x - r, y - r, x + r, y + r), fill=rgba("#ffffff", alpha))
    for x, y, r, alpha in [(120, 220, 26, 180), (1100, 180, 33, 150),
                           (1840, 330, 22, 160), (730, 300, 18, 150)]:
        snowflake(p, x, y, r, alpha, 4)

    # foreground snow bank and tiny twigs
    p.ellipse((0, 1010, 760, 1240), fill=rgba("#f9fcff", 220))
    p.ellipse((1280, 1035, 2080, 1280), fill=rgba("#f9fcff", 190))
    for x, y in [(105, 1030), (305, 995), (1540, 1040), (1790, 1000)]:
        p.line([(x, y), (x - 8, y - 35)], "#7a6d71", 4)
        p.line([(x, y), (x + 14, y - 27)], "#7a6d71", 4)

    return img


def save_scene(img: Image.Image, name: str) -> None:
    final = img.resize((W, H), Image.Resampling.LANCZOS).convert("RGB")
    final.save(OUT / name, format="PNG", optimize=True)
    print(f"wrote {OUT / name} ({final.width}x{final.height})")


def main() -> None:
    save_scene(scene_summer(), "watermelon-summer.png")
    save_scene(scene_flowers_kite(), "flowers-kite.png")
    save_scene(scene_autumn_moon(), "autumn-moon.png")
    save_scene(scene_snow_friends(), "snow-friends.png")


if __name__ == "__main__":
    main()
