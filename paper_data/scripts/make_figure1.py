"""Figure 1 (INT8 digit representation, inline Ozaki summation chain, and GPU vs Disk-backed delivery).

Generates:
  - <out_dir>/Figure_1.png (600 dpi)
  - <out_dir>/Figure_1.pdf (vector)
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Wedge, FancyArrowPatch

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]
matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["pdf.fonttype"] = 42

PAPER_DATA = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PAPER_DATA / "figures"

STROKE = "#18222E"
BLUE_DARK = "#156098"
BLUE_MID = "#3886BE"
BLUE_PALE = "#D6E8F6"
GRAY_CELL = "#E4EAF1"
CARD_BG = "#F2F6FB"
CARD_EDGE = "#8294A8"
ZERO_EDGE = "#94A3B8"
ZERO_FILL = "#FAFBFD"
CPU_BG = "#F7F5F0"
CPU_EDGE = "#9C8F7A"
GPU_ZONE_EDGE = "#9BB1C8"
GPU_ZONE_FILL = "#FAFCFF"
INK = "#111111"
SUB = "#2D3748"
EQ_COL = "#475569"

SUM = "\u2211"


def draw_nvme_ssd(ax, X, Y, cx: float, cy: float, bg_fill: str = CPU_BG):
    """Draw clean flat M.2 NVMe SSD glyph with multi-block compressed NAND payload."""
    PCB_BG = "#DFE8F1"
    PIN_GOLD = "#C8A45D"
    PIN_EDGE = "#8C6F32"
    CTRL_BG = "#475569"

    w, h = 86.0, 38.0
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    conn_w = 10.0

    ax.add_patch(FancyBboxPatch(
        (X(x0 + conn_w - 1.5), Y(y0)), w - conn_w + 1.5, h,
        boxstyle="round,pad=0,rounding_size=3.0",
        facecolor=PCB_BG, edgecolor=STROKE, linewidth=0.55, zorder=4.0,
    ))
    ax.add_patch(Rectangle((X(x0), Y(y0 + 3.0)), conn_w, h * 0.48,
                           facecolor="#E9DEC4", edgecolor=STROKE, linewidth=0.55, zorder=3.8))
    ax.add_patch(Rectangle((X(x0), Y(y0 + h * 0.65)), conn_w, h * 0.25,
                           facecolor="#E9DEC4", edgecolor=STROKE, linewidth=0.55, zorder=3.8))
    for py in [y0 + 5.0, y0 + 8.4, y0 + 11.8, y0 + 15.2, y0 + h * 0.70, y0 + h * 0.80]:
        ax.add_patch(Rectangle((X(x0 + 1.2), Y(py)), conn_w - 2.4, 1.7,
                               facecolor=PIN_GOLD, edgecolor=PIN_EDGE, linewidth=0.55, zorder=4.2))
    ax.add_patch(Rectangle((X(x0 + conn_w + 4.5), Y(cy - 8.5)), 13.0, 17.0,
                           facecolor=CTRL_BG, edgecolor=STROKE, linewidth=0.55, zorder=4.3))
    nand_x = x0 + conn_w + 21.5
    nand_w = w - conn_w - 28.0
    ax.add_patch(Rectangle((X(nand_x - 2.0), Y(cy - h * 0.34)), nand_w + 4.0, h * 0.68,
                           facecolor="#F4F8FC", edgecolor="#8FA3B8", linewidth=0.55, zorder=4.1))
    rows = [cy - 10.5, cy + 1.5]
    bw = (nand_w - 3 * 2.0) / 4.0
    for r_idx, ry in enumerate(rows):
        for c_idx in range(4):
            col = BLUE_DARK if (r_idx + c_idx) % 2 == 0 else BLUE_MID
            if r_idx == 1 and c_idx == 3:
                col = BLUE_PALE
            ax.add_patch(Rectangle((X(nand_x + c_idx * (bw + 2.0)), Y(ry)), bw, 9.0,
                                   facecolor=col, edgecolor=STROKE, linewidth=0.55, zorder=4.5))
    ax.add_patch(Wedge((X(x0 + w + 0.2), Y(cy)), 4.4, 90, 270,
                       facecolor=bg_fill, edgecolor=STROKE, linewidth=0.55, zorder=5))
    ax.plot([X(x0 + w), X(x0 + w)], [Y(cy - 3.9), Y(cy + 3.9)], color=bg_fill, lw=0.85, zorder=5.2)


def draw_ozaki_grid_minimal(ax, X, Y, gx0: float, gy0: float, gsz: float):
    """Draw 5x5 Ozaki digit-pair triangle with B_t^P (rows 0..4) x C_u (cols 0..4)."""
    cw = gsz / 5.0
    for r in range(5):
        for c in range(5):
            rx0, ry0 = gx0 + c * cw, gy0 + r * cw
            s = r + c
            fill = (BLUE_DARK if s < 4 else BLUE_MID) if s <= 4 else GRAY_CELL
            ax.add_patch(Rectangle(
                (X(rx0), Y(ry0)), cw, cw,
                facecolor=fill, edgecolor=STROKE, linewidth=0.55, zorder=4
            ))
    for k in range(1, 5):
        ax.plot([X(gx0 + k * cw), X(gx0)], [Y(gy0), Y(gy0 + k * cw)],
                color="#DCEEFB", lw=0.6, alpha=0.88, zorder=4.5)
    ax.add_patch(Rectangle((X(gx0), Y(gy0)), gsz, gsz,
                           facecolor="none", edgecolor=STROKE, linewidth=0.7, zorder=5))

    for c in range(5):
        ax.text(X(gx0 + (c + 0.5) * cw), Y(gy0 - 9.5), str(c),
                fontsize=5.5, color="#334155", ha="center", va="center", zorder=10)
    ax.text(X(gx0 + gsz / 2), Y(gy0 - 29.0), r"$\mathbf{C}_u$",
            fontsize=6.1, color=INK, ha="center", va="center", zorder=10)

    for r in range(5):
        ax.text(X(gx0 - 10.5), Y(gy0 + (r + 0.5) * cw), str(r),
                fontsize=5.5, color="#334155", ha="center", va="center", zorder=10)
    ax.text(X(gx0 - 35.5), Y(gy0 + gsz / 2), r"$\mathbf{B}_t^P$",
            fontsize=6.1, color=INK, ha="center", va="center", zorder=10)


def draw_small_tile(ax, X, Y, x0, y0, size, nz_cells):
    cs = size / 3.0
    for r in range(3):
        for c in range(3):
            cx0, cy0 = x0 + c * cs, y0 + r * cs
            fc = nz_cells[(r, c)] if (r, c) in nz_cells else "#FFFFFF"
            ax.add_patch(Rectangle((X(cx0), Y(cy0)), cs, cs,
                                   facecolor=fc, edgecolor="#64748B", linewidth=0.55, zorder=4))
    ax.add_patch(Rectangle((X(x0), Y(y0)), size, size,
                           facecolor="none", edgecolor=STROKE, linewidth=0.55, zorder=5))


def build_core_pipeline() -> Image.Image:
    """Build 3x-supersampled true-RGBA planar pipeline geometry with uniform wire widths."""
    W, H = 1996, 790
    S = 3
    im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    BG_CARD_R = (242, 246, 251, 255)
    BORDER_CARD_R = (130, 148, 168, 255)
    STROKE_R = (24, 34, 46, 255)
    BLUE_DARK_R = (21, 96, 152, 255)
    BLUE_MID_R = (56, 134, 190, 255)
    BLUE_PALE_R = (214, 232, 246, 255)

    def rrect(x0, y0, x1, y1, r, fill, outline, width=1.8):
        d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=r * S, fill=fill,
                            outline=outline, width=int(round(width * S)))

    def line(pts, color=STROKE_R, width=2.4):
        d.line([(x * S, y * S) for x, y in pts], fill=color, width=int(round(width * S)), joint="curve")

    def arrow_h(x0, x1, y, color=STROKE_R, width=2.4, head=9.0):
        line([(x0, y), (x1, y)], color, width)
        sgn = 1 if x1 > x0 else -1
        line([(x1 - sgn * head, y - 5.4), (x1, y), (x1 - sgn * head, y + 5.4)], color, width)

    def arrow_v(x, y0, y1, color=STROKE_R, width=2.4, head=9.0):
        line([(x, y0), (x, y1)], color, width)
        sgn = 1 if y1 > y0 else -1
        line([(x - 5.4, y1 - sgn * head), (x, y1), (x + 5.4, y1 - sgn * head)], color, width)

    def draw_iso_stack(cx, top_y, n_planes=5, dy=28.5, rx=62, ry=26.5, ngrid=5, densities=None):
        rng = np.random.RandomState(42)
        masks = []
        for p in range(n_planes):
            m = np.zeros((ngrid, ngrid), dtype=bool)
            k_fill = int(round(densities[p] * ngrid * ngrid))
            for ii in rng.choice(ngrid * ngrid, size=k_fill, replace=False):
                m[ii // ngrid, ii % ngrid] = True
            masks.append(m)
        for p in range(n_planes - 1, -1, -1):
            cy = top_y + p * dy + ry
            thick = 3.1
            p_left, p_bot, p_right = (cx - rx, cy), (cx, cy + ry), (cx + rx, cy)
            d.polygon([
                (p_left[0] * S, p_left[1] * S), (p_bot[0] * S, p_bot[1] * S), (p_right[0] * S, p_right[1] * S),
                (p_right[0] * S, (p_right[1] + thick) * S), (p_bot[0] * S, (p_bot[1] + thick) * S),
                (p_left[0] * S, (p_left[1] + thick) * S),
            ], fill=(160, 182, 202, 255))
            T = np.array([cx, cy - ry], dtype=float)
            U = np.array([rx, ry], dtype=float)
            V = np.array([-rx, ry], dtype=float)
            for i in range(ngrid):
                for j in range(ngrid):
                    u0, u1 = i / ngrid, (i + 1) / ngrid
                    v0, v1 = j / ngrid, (j + 1) / ngrid
                    pts = [T + u0 * U + v0 * V, T + u1 * U + v0 * V, T + u1 * U + v1 * V, T + u0 * U + v1 * V]
                    fill = (BLUE_DARK_R if (i + j) % 2 == 0 else BLUE_MID_R) if masks[p][i, j] else (248, 251, 254, 255)
                    d.polygon([(px * S, py * S) for px, py in pts], fill=fill,
                              outline=(95, 118, 142, 255), width=int(round(0.95 * S)))
            outer = [T, T + U, T + U + V, T + V]
            d.polygon([(px * S, py * S) for px, py in outer], outline=STROKE_R, width=int(round(1.6 * S)))

    def draw_sym_matrix(x0, y0, size=120, n=6):
        cs = size / n
        vals = np.array([
            [0.92, 0.55, 0.30, 0.18, 0.10, 0.06],
            [0.55, 0.88, 0.52, 0.26, 0.14, 0.08],
            [0.30, 0.52, 0.85, 0.48, 0.22, 0.12],
            [0.18, 0.26, 0.48, 0.86, 0.50, 0.20],
            [0.10, 0.14, 0.22, 0.50, 0.89, 0.46],
            [0.06, 0.08, 0.12, 0.20, 0.46, 0.91],
        ])
        c_hi, c_lo = np.array([46, 74, 102], dtype=float), np.array([232, 240, 248], dtype=float)
        for r in range(n):
            for c in range(n):
                t = vals[r, c]
                rgb = tuple(int(round(x)) for x in (c_lo * (1 - t) + c_hi * t)) + (255,)
                d.rectangle([(x0 + c * cs) * S, (y0 + r * cs) * S, (x0 + (c + 1) * cs) * S, (y0 + (r + 1) * cs) * S],
                            fill=rgb, outline=(110, 128, 148, 255), width=int(round(0.95 * S)))
        d.rectangle([x0 * S, y0 * S, (x0 + size) * S, (y0 + size) * S], outline=STROKE_R, width=int(round(1.7 * S)))

    Y_MAIN = 330
    Y_MID_G = 368

    # FP64 B^P fragments
    for idx, (fx, fy) in enumerate([(56, 268), (80, 290), (104, 312)]):
        sz = 72
        d.rectangle([(fx + 3) * S, (fy + 3) * S, (fx + sz + 3) * S, (fy + sz + 3) * S], fill=(205, 214, 224, 120))
        cs = sz / 4.0
        for r in range(4):
            for c in range(4):
                tone = 226 - ((r + c + idx) % 3) * 10
                d.rectangle([(fx + c * cs) * S, (fy + r * cs) * S, (fx + (c + 1) * cs) * S, (fy + (r + 1) * cs) * S],
                            fill=(tone, tone + 5, tone + 11, 255), outline=(145, 158, 174, 255), width=int(round(0.9 * S)))
        d.rectangle([fx * S, fy * S, (fx + sz) * S, (fy + sz) * S], outline=STROKE_R, width=int(round(1.5 * S)))

    # B^P digit planes
    arrow_h(184, 248, Y_MAIN)
    draw_iso_stack(cx=320, top_y=248, n_planes=5, dy=28.5, rx=62, ry=26.5, ngrid=5, densities=[0.08, 0.24, 0.44, 0.68, 0.92])
    line([(392, Y_MAIN), (640, Y_MAIN)], STROKE_R, 2.4)
    arrow_v(320, 418, 456)

    # Uniform-stroke Restore -> merge line
    line([(624, 520), (640, 520), (640, Y_MAIN)], STROKE_R, 2.4)

    # Merge junction & branch to Coulomb
    jr = int(round(5.0 * S))
    d.ellipse([640 * S - jr, Y_MAIN * S - jr, 640 * S + jr, Y_MAIN * S + jr], fill=BLUE_DARK_R, outline=STROKE_R, width=int(round(1.5 * S)))
    arrow_h(646, 682, Y_MAIN)

    jr2 = int(round(3.4 * S))
    d.ellipse([658 * S - jr2, Y_MAIN * S - jr2, 658 * S + jr2, Y_MAIN * S + jr2], fill=STROKE_R)
    line([(658, Y_MAIN), (658, 645), (1248, 645)], STROKE_R, 2.3)
    arrow_h(1226, 1252, 645)

    # G1 + Fused epilogue unified card
    rrect(684, 174, 1250, 482, r=14, fill=BG_CARD_R, outline=BORDER_CARD_R, width=1.8)
    for yy in range(192, 466, 12):
        line([(1006, yy), (1006, min(yy + 6, 466))], (148, 163, 184, 255), 1.5)

    arrow_h(954, 1026, Y_MID_G, width=2.3, head=8.0)
    rrect(1042, Y_MID_G - 46, 1084, Y_MID_G + 46, r=4, fill=(82, 102, 124, 255), outline=STROKE_R, width=1.4)
    prism = [(1098, Y_MID_G - 62), (1128, Y_MID_G - 78), (1128, Y_MID_G + 62), (1098, Y_MID_G + 78)]
    d.polygon([(px * S, py * S) for px, py in prism], fill=(190, 224, 246, 185), outline=BLUE_DARK_R, width=int(round(1.5 * S)))
    for p in range(5):
        sy = (Y_MID_G - 54.0) + p * 23.5
        d.rectangle([1142 * S, sy * S, 1214 * S, (sy + 13.5) * S],
                    fill=BLUE_DARK_R if p >= 2 else BLUE_MID_R, outline=STROKE_R, width=int(round(1.1 * S)))

    # INT8 M stack
    arrow_h(1250, 1292, Y_MAIN)
    draw_iso_stack(cx=1352, top_y=252, n_planes=5, dy=26.5, rx=52, ry=24.5, ngrid=5, densities=[0.16, 0.36, 0.56, 0.76, 0.92])
    arrow_h(1410, 1435, Y_MAIN)

    # G2 card
    rrect(1437, 174, 1779, 482, r=14, fill=BG_CARD_R, outline=BORDER_CARD_R, width=1.8)
    tx0, ty0, tsz = 1536.0, float(Y_MID_G - 72), 144.0
    tcw = tsz / 4.0
    active_tiles = {(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3), (0, 2), (2, 0)}
    for r in range(4):
        for c in range(4):
            bx, by, bw = tx0 + c * tcw + 2.8, ty0 + r * tcw + 2.8, tcw - 5.6
            if (r, c) in active_tiles:
                d.rectangle([bx * S, by * S, (bx + bw) * S, (by + bw) * S], fill=BLUE_DARK_R, outline=STROKE_R, width=int(round(1.2 * S)))
            else:
                d.rectangle([bx * S, by * S, (bx + bw) * S, (by + bw) * S], fill=(246, 250, 254, 255))
                for seg in range(0, int(bw), 6):
                    s2 = min(seg + 3.5, bw)
                    line([(bx + seg, by), (bx + s2, by)], (140, 156, 174, 255), 1.15)
                    line([(bx + seg, by + bw), (bx + s2, by + bw)], (140, 156, 174, 255), 1.15)
                    line([(bx, by + seg), (bx, by + s2)], (140, 156, 174, 255), 1.15)
                    line([(bx + bw, by + seg), (bx + bw, by + s2)], (140, 156, 174, 255), 1.15)

    arrow_h(1779, 1808, Y_MAIN)
    draw_sym_matrix(1814, Y_MAIN - 60, size=120, n=6)

    # Straight vertical drop from INT8 M directly into Coulomb path
    arrow_v(1352, 414, 526, width=2.3, head=8.8)

    # Balanced horizontal Coulomb path card
    rrect(1254, 528, 1779, 710, r=14, fill=BG_CARD_R, outline=BORDER_CARD_R, width=1.8)
    for k in range(4):
        d.rectangle([(1354 + k * 16) * S, 637 * S, (1354 + (k + 1) * 16) * S, 653 * S],
                    fill=BLUE_MID_R if k % 2 == 0 else BLUE_DARK_R, outline=STROKE_R, width=int(round(1.0 * S)))
    for r in range(3):
        for c in range(3):
            d.rectangle([(1468 + c * 16) * S, (621 + r * 16) * S, (1468 + (c + 1) * 16) * S, (621 + (r + 1) * 16) * S],
                        fill=BLUE_DARK_R if (r + c) % 2 == 0 else BLUE_PALE_R, outline=STROKE_R, width=int(round(0.95 * S)))
    arrow_h(1534, 1596, 645, width=2.0, head=7.2)
    for r in range(3):
        for c in range(3):
            t = 0.85 if r == c else (0.45 if abs(r - c) == 1 else 0.15)
            rgb = tuple(int(round(x)) for x in (np.array([232, 240, 248]) * (1 - t) + np.array([46, 74, 102]) * t)) + (255,)
            d.rectangle([(1614 + c * 16) * S, (621 + r * 16) * S, (1614 + (c + 1) * 16) * S, (621 + (r + 1) * 16) * S],
                        fill=rgb, outline=STROKE_R, width=int(round(0.95 * S)))

    arrow_h(1779, 1808, 624)
    draw_sym_matrix(1814, 624 - 60, size=120, n=6)

    return im.resize((W, H), Image.Resampling.BOX)


def render_figure1(out_png: Path, out_pdf: Path):
    """Compose vector zones, icons, Arial/Liberation Sans labels, and STIX inline Ozaki math."""
    im_raw = build_core_pipeline()
    arr = np.array(im_raw.convert("RGBA"))
    IX0, IY0, IX1, IY1 = 20, 64, 1972, 774
    rgba = arr[IY0:IY1, IX0:IX1]
    Hc, Wc = rgba.shape[:2]

    fig_w = 6.9
    fig_h = fig_w * (Hc / Wc)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.imshow(rgba, interpolation="bilinear", zorder=3)
    ax.set_xlim(0, Wc)
    ax.set_ylim(Hc, 0)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def X(gx): return gx - IX0
    def Y(gy): return gy - IY0

    def T(gx, gy, s, size=5.6, color=INK, weight="normal", ha="center", va="center"):
        return ax.text(X(gx), Y(gy), s, fontsize=size, color=color, fontweight=weight,
                       ha=ha, va=va, zorder=12)

    def T_pair(cx, gy_base, left_txt, right_txt, size_l=5.35, size_r=4.95,
               col_l=INK, col_r=EQ_COL, weight_l="bold", weight_r="normal",
               gap_px=5.5, va="baseline", dy_r=0.0):
        t1 = ax.text(X(cx), Y(gy_base), left_txt, fontsize=size_l, color=col_l,
                     fontweight=weight_l, ha="left", va=va, zorder=12)
        t2 = ax.text(X(cx), Y(gy_base + dy_r), right_txt, fontsize=size_r, color=col_r,
                     fontweight=weight_r, ha="left", va=va, zorder=12)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        b1 = inv.transform_bbox(t1.get_window_extent(renderer=rend))
        b2 = inv.transform_bbox(t2.get_window_extent(renderer=rend))
        w1, w2 = b1.width, b2.width
        x_start = X(cx) - (w1 + gap_px + w2) / 2.0
        t1.set_position((x_start, Y(gy_base)))
        t2.set_position((x_start + w1 + gap_px, Y(gy_base + dy_r)))
        return t1, t2

    nz_cells = {(0, 0): BLUE_DARK, (1, 1): BLUE_MID, (2, 2): BLUE_DARK}
    pack_colors = [BLUE_DARK, BLUE_MID, BLUE_DARK]

    # --- L-shaped GPU zone ---
    pts_gpu = [
        (X(40), Y(130)), (X(1954), Y(130)), (X(1954), Y(744)),
        (X(646), Y(744)), (X(646), Y(584)), (X(40), Y(584)),
    ]
    ax.add_patch(Polygon(pts_gpu, closed=True, facecolor=GPU_ZONE_FILL, edgecolor=GPU_ZONE_EDGE,
                         linewidth=0.75, linestyle=(0, (4.0, 2.5)), zorder=0.5))
    ax.add_patch(FancyBboxPatch((X(54), Y(142)), 64, 26, boxstyle="round,pad=0,rounding_size=5",
                                facecolor="#DCE9F6", edgecolor="#7B9AB8", linewidth=0.55, zorder=2.5))
    T(86, 155, "GPU", size=6.0, weight="bold", color="#15436B")

    # Top phase brackets: Setup | Per SCF iteration
    T(252, 95, "Setup", size=6.6, weight="bold", color=SUB)
    T(1214, 95, "Per SCF iteration", size=6.6, weight="bold", color=SUB)
    for (bx0, bx1) in [(46, 460), (482, 1946)]:
        by = 115
        ax.plot([X(bx0), X(bx1)], [Y(by), Y(by)], color="#94A3B8", lw=0.7, zorder=2)
        ax.plot([X(bx0), X(bx0)], [Y(by), Y(by + 6)], color="#94A3B8", lw=0.7, zorder=2)
        ax.plot([X(bx1), X(bx1)], [Y(by), Y(by + 6)], color="#94A3B8", lw=0.7, zorder=2)

    # --- ZC32 compress card ---
    ax.add_patch(FancyBboxPatch((X(172), Y(458)), 282, 108, boxstyle="round,pad=0,rounding_size=12",
                                facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=0.55, zorder=2))
    T_pair(313, 479, "ZC32 compress", "(Eq. 8)", size_l=5.6, size_r=5.1, gap_px=4.5)
    T(313, 497, "Lossless zero-block skip", size=5.2, color=SUB)
    yc_pack = 535.0
    gx0, gy0, gsz = 236.0, yc_pack - 21.0, 42.0
    cs = gsz / 3.0
    for r in range(3):
        for c in range(3):
            cx0, cy0 = gx0 + c * cs, gy0 + r * cs
            if (r, c) in nz_cells:
                ax.add_patch(Rectangle((X(cx0 + 0.9), Y(cy0 + 0.9)), cs - 1.8, cs - 1.8,
                                       facecolor=nz_cells[(r, c)], edgecolor=STROKE, linewidth=0.55, zorder=4))
            else:
                ax.add_patch(Rectangle((X(cx0 + 1.2), Y(cy0 + 1.2)), cs - 2.4, cs - 2.4,
                                       facecolor=ZERO_FILL, edgecolor=ZERO_EDGE, linewidth=0.55,
                                       linestyle=(0, (2.0, 1.6)), zorder=3))
    ax.add_patch(Polygon([(X(292), Y(yc_pack - 19)), (X(318), Y(yc_pack - 8.0)),
                          (X(318), Y(yc_pack + 8.0)), (X(292), Y(yc_pack + 19))],
                         closed=True, facecolor="#C8E1F4", edgecolor=BLUE_DARK, alpha=0.82, linewidth=0.55, zorder=3))
    for k, col in enumerate(pack_colors):
        ax.add_patch(Rectangle((X(330.0 + k * 17.5), Y(yc_pack - 8.0)), 16.5, 16.0,
                               facecolor=col, edgecolor=STROKE, linewidth=0.55, zorder=4))

    # --- Restore card ---
    ax.add_patch(FancyBboxPatch((X(470), Y(458)), 154, 108, boxstyle="round,pad=0,rounding_size=12",
                                facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=0.55, zorder=2))
    T(547, 479, "Restore", size=5.7, weight="bold")
    draw_small_tile(ax, X, Y, 527.0, 495.0, 40.0, nz_cells)
    T(547, 551, r"Exact INT8 $\mathbf{B}$", size=5.2, color=SUB)

    # --- CPU / Disk box ---
    ax.add_patch(FancyBboxPatch((X(172), Y(624)), 452, 120, boxstyle="round,pad=0,rounding_size=12",
                                facecolor=CPU_BG, edgecolor=CPU_EDGE, linewidth=0.75,
                                linestyle=(0, (4.0, 2.5)), zorder=2))
    ax.add_patch(FancyBboxPatch((X(184), Y(635)), 112, 24, boxstyle="round,pad=0,rounding_size=5",
                                facecolor="#E9DFCE", edgecolor="#A39278", linewidth=0.55, zorder=2.8))
    T(240, 647.5, "CPU / Disk", size=5.7, weight="bold", color="#4A3820")

    yc_off = 687.0
    draw_nvme_ssd(ax, X, Y, cx=313.0, cy=yc_off, bg_fill=CPU_BG)
    T(313, 726, r"Local disk (compressed $\mathbf{B}$)", size=5.2, color=SUB)

    ax.add_patch(FancyBboxPatch((X(484), Y(yc_off - 16)), 126, 32, boxstyle="round,pad=0,rounding_size=6",
                                facecolor="#EDE8DF", edgecolor="#7D6E59", linewidth=0.55, zorder=3.5))
    T(547, yc_off + 0.5, "Host buffer", size=5.5, weight="bold", color="#2B2114")

    ax.add_patch(FancyArrowPatch((X(361), Y(yc_off)), (X(478), Y(yc_off)),
                                 arrowstyle="->,head_length=3.4,head_width=2.2",
                                 color=STROKE, linewidth=0.7, mutation_scale=1.0, zorder=5))
    T(420, yc_off - 15, "Read", size=5.3, color=SUB)

    ax.add_patch(FancyArrowPatch((X(313), Y(566)), (X(313), Y(662)),
                                 arrowstyle="->,head_length=3.5,head_width=2.3",
                                 color=STROKE, linewidth=0.7, mutation_scale=1.0, zorder=6))
    ax.text(X(313), Y(603), "Write", fontsize=5.35, fontweight="bold", color="#1E293B",
            ha="center", va="center", zorder=11,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none", alpha=1.0))

    ax.add_patch(FancyArrowPatch((X(547), Y(665)), (X(547), Y(568)),
                                 arrowstyle="->,head_length=3.5,head_width=2.3",
                                 color=STROKE, linewidth=0.7, mutation_scale=1.0, zorder=6))
    ax.text(X(547), Y(603), "Stream", fontsize=5.35, fontweight="bold", color="#1E293B",
            ha="center", va="center", zorder=11,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none", alpha=1.0))

    # --- Capacity contrast: GPU-resident (B <= GPU memory) vs Disk-backed (B > GPU memory) ---
    T(514, 293, "GPU-resident", size=5.8, weight="bold")
    T(514, 313, r"($\mathbf{B} \leq$ GPU memory)", size=5.2, color=SUB)

    T(336, 419, "Disk-backed", size=5.65, weight="bold", ha="left")
    T(336, 439, r"($\mathbf{B} >$ GPU memory)", size=5.2, color=SUB, ha="left")

    # --- 144x144 Ozaki triangle inside G1 ---
    draw_ozaki_grid_minimal(ax, X, Y, gx0=791.0, gy0=296.0, gsz=144.0)

    # --- External labels ---
    T(116, 418, r"FP64 $\mathbf{B}^P$", size=6.8, weight="bold")
    T(1874, 238, r"FP64 $\mathbf{K}$", size=6.8, weight="bold")
    T(1874, 532, r"FP64 $\mathbf{J}$", size=6.8, weight="bold")

    # --- Unified 2-line headers & inline Ozaki summation chain (2^-8, D_P, Eqs. 3-8) ---
    Y_L1_BASE, Y_L2_MID, Y_BOT = 205.0, 231.0, 463.0
    SZ_HDR, SZ_EQ, SZ_TAG = 5.35, 5.45, 4.95

    eq_g1 = f"${SUM}_{{t+u=s}}\\;\\mathbf{{B}}_t^P\\,\\mathbf{{C}}_u \\rightarrow \\mathbf{{A}}_s^P$"
    eq_epi = f"${SUM}_s\\;2^{{-8s}}\\,\\mathbf{{A}}_s^P \\rightarrow \\mathbf{{M}}_r$"
    eq_g2 = f"${SUM}_{{r+q\\leq\\tau_2}}\\;2^{{-8(r+q)}}\\,\\mathbf{{M}}_r\\;\\mathbf{{M}}_q^{{\\mathrm{{T}}}} \\rightarrow \\mathbf{{K}}$"
    eq_coul = (
        f"${SUM}_{{\\lambda i}}\\;\\tilde{{C}}_{{\\lambda i}}\\;M_{{\\lambda i}}^P \\rightarrow D_P,"
        f"\\qquad {SUM}_P\\;D_P\\;\\mathbf{{B}}^P \\rightarrow \\mathbf{{J}}$"
    )

    T_pair(320, Y_L1_BASE, "Quantization", "(Eq. 4)", size_l=SZ_HDR, size_r=SZ_TAG, gap_px=5.5)
    T(320, Y_L2_MID, r"$\mathbf{B}^P \rightarrow [\mathbf{B}_0^P, \ldots, \mathbf{B}_4^P]$", size=SZ_EQ)

    T_pair(845, Y_L1_BASE, "G1: Half transformation", "(Eq. 5)", size_l=SZ_HDR, size_r=SZ_TAG, gap_px=5.5)
    T(845, Y_L2_MID, eq_g1, size=SZ_EQ)
    T(845, Y_BOT, "INT32 accumulation", size=5.4, color=SUB)

    T_pair(1128, Y_L1_BASE, "Fused epilogue", "(Eq. 6)", size_l=SZ_HDR, size_r=SZ_TAG, gap_px=5.5)
    T(1128, Y_L2_MID, eq_epi, size=SZ_EQ)
    T(1063, Y_BOT, "INT64", size=5.4, color=SUB)
    T(1178, Y_BOT, "INT8", size=5.4, color=SUB)

    T(1352, Y_L1_BASE + 2.4, r"INT8 $\mathbf{M}$", size=SZ_HDR, weight="bold", va="baseline")
    T(1352, Y_L2_MID, r"$[\mathbf{M}_0, \ldots, \mathbf{M}_4]$", size=SZ_EQ)

    T_pair(1608, Y_L1_BASE, "G2: Gram matrix product", "(Eq. 7)", size_l=SZ_HDR, size_r=SZ_TAG, gap_px=5.5)
    T(1608, Y_L2_MID, eq_g2, size=SZ_EQ)
    T(1608, Y_BOT, "Zero-tile skip", size=5.4, color=SUB)

    T_pair(1516, 558, "Coulomb path", "(Eq. 3)", size_l=SZ_HDR, size_r=SZ_TAG, gap_px=5.5)
    T(1516, 587, eq_coul, size=SZ_EQ)

    T(1443, 645, r"$\times$", size=6.4, color=SUB)
    T(1386, 692, r"$D_P$", size=5.5, color=SUB, va="baseline")
    T(1492, 692, r"$\mathbf{B}^P$", size=5.5, color=SUB, va="baseline")
    T(1638, 692, r"$\mathbf{J}$", size=5.5, color=SUB, va="baseline")

    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Generate Figure 1 (INT8-DFK architecture schematic).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "Figure_1.png"
    out_pdf = out_dir / "Figure_1.pdf"
    render_figure1(out_png, out_pdf)
    w, h = Image.open(out_png).size
    print(f"Saved: {out_png} ({w}x{h}), {out_pdf}")


if __name__ == "__main__":
    main()
