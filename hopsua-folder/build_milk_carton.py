"""
build_milk_carton.py
Blender 5.3+ Python (bpy + numpy) pipeline for StylizedMilkCarton_OpenSpout.

Generates:
  - milk_carton_albedo.png      (2048x2048 lossless sRGB seamless 5-band texture)
  - milk_carton_roughness.png   (2048x2048 lossless per-band roughness map)
  - milk_carton.blend           (clean Blender source file with full hierarchy)
  - milk_carton.glb             (glTF 2.0 +Y Up, embedded PNG textures)
  - preview_3_4.png             (1200x1200 hero 3/4 view on pure #FFFFFF)
  - preview_turnaround.png      (2400x1600 2x3 turnaround matching anh1.png)

Usage:
  blender --background --python build_milk_carton.py
  blender --background --python build_milk_carton.py -- --flat
"""

import math
import os
import struct
import sys
import zlib
import numpy as np

import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree


# ============================================================================
# CONFIGURATION & COLOR PALETTE (sRGB HEX — EXACT SPEC)
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUT_ALBEDO = os.path.join(SCRIPT_DIR, "milk_carton_albedo.png")
OUT_ROUGHNESS = os.path.join(SCRIPT_DIR, "milk_carton_roughness.png")
OUT_BLEND = os.path.join(SCRIPT_DIR, "milk_carton.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "milk_carton.glb")
OUT_PREVIEW_3_4 = os.path.join(SCRIPT_DIR, "preview_3_4.png")
OUT_PREVIEW_TURNAROUND = os.path.join(SCRIPT_DIR, "preview_turnaround.png")
OUT_PREVIEW_FLAT = os.path.join(SCRIPT_DIR, "preview_flat_verify.png")

# Exact dimensions (1 unit = 1m, Blender Z-Up, Front = -Y)
W = 0.70            # X: -0.35 .. +0.35
D = 0.64            # Y: -0.32 .. +0.32
H = 1.52            # Z:  0.00 .. +1.52
HX = W * 0.5        # 0.35
HY = D * 0.5        # 0.32

Z_BASE = 0.00
Z_SHOULDER = 1.15
Z_RIDGE = 1.40
Z_TOP = H           # 1.52
FIN_HALF_THICK = 0.0175  # Total thickness = 0.035m (spec: 0.03-0.04m)

# Exact sRGB HEX colors from spec/hop sua.txt & ref/anh2.png
PALETTE_HEX = {
    "sky":          "#87B9DA",  # Light Sky Blue (Roof / Head / Fin)
    "spout_splash": "#EBF3F8",  # Cool Milk White (Spout & Splashes)
    "cavity":       "#73746E",  # Neutral Cavity Grey (Spout inner hollow)
    "wave_upper":   "#3B9AD8",  # Medium Ocean Blue (Upper wave)
    "wave_milk":    "#F3F2EE",  # Off-White Milk (Middle wave)
    "wave_lower":   "#65B7EA",  # Bright Azure Blue (Lower wave — BRIGHTER than upper)
    "navy_base":    "#27599B",  # Deep Navy Base
    "navy_crease":  "#1F4B86",  # Subtle envelope bottom fold seam accent
    "white_bg":     "#FFFFFF",
}

ROUGHNESS_SPEC = {
    "sky":        0.68,
    "spout":      0.40,
    "splash":     0.30,
    "cavity":     0.85,
    "wave_upper": 0.68,
    "wave_milk":  0.65,
    "wave_lower": 0.68,
    "navy_base":  0.72,
}

# UV Atlas layout constants (2048x2048 with >= 16px padding)
TEX_SIZE = 2048
UV_PAD = 24.0 / TEX_SIZE  # 24px > 16px required padding
UV_STRIP_U0 = UV_PAD
UV_STRIP_U1 = 1.0 - UV_PAD
UV_STRIP_V0 = UV_PAD
UV_STRIP_V1 = 0.78

UV_ROOF_U0, UV_ROOF_U1 = 0.02, 0.48
UV_ROOF_V0, UV_ROOF_V1 = 0.81, 0.98

UV_BOT_U0, UV_BOT_U1 = 0.52, 0.98
UV_BOT_V0, UV_BOT_V1 = 0.81, 0.98

FLAT_MODE_ARG = "--flat" in sys.argv


# ============================================================================
# COLOR & PURE-PYTHON PNG UTILITIES (ZERO EXTERNAL DEPENDENCIES)
# ============================================================================
def hex_to_rgb_u8(hex_str):
    s = hex_str.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def srgb_channel_to_linear(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str):
    r, g, b = hex_to_rgb_u8(hex_str)
    return (
        srgb_channel_to_linear(r / 255.0),
        srgb_channel_to_linear(g / 255.0),
        srgb_channel_to_linear(b / 255.0),
        1.0,
    )


def write_png_rgba(filepath, arr_rgba_u8):
    """Write HxWx4 uint8 RGBA numpy array to lossless PNG."""
    h, w, c = arr_rgba_u8.shape
    assert c in (3, 4), f"Expected 3 or 4 channels, got {c}"
    color_type = 6 if c == 4 else 2

    raw_rows = np.empty((h, 1 + w * c), dtype=np.uint8)
    raw_rows[:, 0] = 0  # Filter type 0 (None)
    raw_rows[:, 1:] = arr_rgba_u8.reshape(h, w * c)
    compressed = zlib.compress(raw_rows.tobytes(), level=6)

    def png_chunk(chunk_type, data):
        chunk = chunk_type + data
        return (
            struct.pack(">I", len(data))
            + chunk
            + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    with open(filepath, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(png_chunk(b"IHDR", ihdr))
        f.write(png_chunk(b"IDAT", compressed))
        f.write(png_chunk(b"IEND", b""))


def write_png_gray(filepath, arr_gray_u8):
    """Write HxW uint8 grayscale numpy array to lossless PNG."""
    h, w = arr_gray_u8.shape
    raw_rows = np.empty((h, 1 + w), dtype=np.uint8)
    raw_rows[:, 0] = 0
    raw_rows[:, 1:] = arr_gray_u8
    compressed = zlib.compress(raw_rows.tobytes(), level=6)

    def png_chunk(chunk_type, data):
        chunk = chunk_type + data
        return (
            struct.pack(">I", len(data))
            + chunk
            + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    with open(filepath, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(png_chunk(b"IHDR", ihdr))
        f.write(png_chunk(b"IDAT", compressed))
        f.write(png_chunk(b"IEND", b""))


# ============================================================================
# STEP 1: SEAMLESS 2048x2048 TEXTURE SYNTHESIS (ALBEDO + ROUGHNESS)
# ============================================================================
def periodic_catmull_rom(u_arr, ctrl_u, ctrl_v):
    """
    Evaluate a periodic C1-smooth Catmull-Rom spline over u in [0, 1).
    ctrl_u must be strictly ascending in [0, 1).
    """
    u = np.mod(u_arr, 1.0)
    n = len(ctrl_u)
    cu = np.asarray(ctrl_u, dtype=np.float64)
    cv = np.asarray(ctrl_v, dtype=np.float64)

    # Extend periodically on both ends for clean tangents
    ext_u = np.concatenate([cu[-2:] - 1.0, cu, cu[:2] + 1.0])
    ext_v = np.concatenate([cv[-2:], cv, cv[:2]])

    out = np.zeros_like(u, dtype=np.float64)
    for seg in range(n):
        u0 = ext_u[seg + 1]
        u1 = ext_u[seg + 2]
        u2 = ext_u[seg + 3]
        u3 = ext_u[seg + 4]

        v0 = ext_v[seg + 1]
        v1 = ext_v[seg + 2]
        v2 = ext_v[seg + 3]
        v3 = ext_v[seg + 4]

        if seg < n - 1:
            mask = (u >= u1) & (u < u2)
        else:
            mask = (u >= u1) | (u < cu[0])

        if not np.any(mask):
            continue

        uu = u[mask]
        if seg == n - 1:
            uu = np.where(uu < cu[0], uu + 1.0, uu)

        t = (uu - u1) / (u2 - u1)
        m1 = (v2 - v0) / (u2 - u0) * (u2 - u1)
        m2 = (v3 - v1) / (u3 - u1) * (u2 - u1)

        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        out[mask] = h00 * v1 + h10 * m1 + h01 * v2 + h11 * m2

    return out


def generate_textures():
    """
    Generate seamless 2048x2048 sRGB Albedo PNG and Roughness PNG.
    Perimeter layout around u in [0, 1):
      FRONT (-X -> +X): u in [0.0000, 0.2612]
      RIGHT (-Y -> +Y): u in [0.2612, 0.5000]
      BACK  (+X -> -X): u in [0.5000, 0.7612]  (left-to-right in SAU view)
      LEFT  (+Y -> -Y): u in [0.7612, 1.0000]  (left-to-right in 1/2 SIDE view)
    """
    perim = 2.0 * (W + D)
    u_fr = W / perim                # 0.261194
    u_br = (W + D) / perim          # 0.500000
    u_bl = (2.0 * W + D) / perim    # 0.761194

    # 8 control points around the 360-degree perimeter (corners + face midpoints)
    ctrl_u = [
        0.0,                 # Front-Left  (-X, -Y)
        u_fr * 0.5,          # Front-Mid   ( 0, -Y)
        u_fr,                # Front-Right (+X, -Y)
        (u_fr + u_br) * 0.5, # Right-Mid   (+X,  0)
        u_br,                # Back-Right  (+X, +Y) = LEFT of SAU view
        (u_br + u_bl) * 0.5, # Back-Mid    ( 0, +Y) = MID of SAU view
        u_bl,                # Back-Left   (-X, +Y) = RIGHT of SAU & LEFT of SIDE
        (u_bl + 1.0) * 0.5,  # Left-Mid    (-X,  0) = MID of 1/2 SIDE view
    ]

    # Heights in meters (Z in [0.00, 1.15]), calibrated directly against anh1.png & anh2.png
    # 1) Top boundary: Sky Blue (#87B9DA) above vs Upper Ocean Blue (#3B9AD8) below
    v_sky = [0.875, 0.895, 0.870, 0.885, 0.875, 0.905, 0.885, 0.900]

    # 2) Upper wave / Milk wave boundary: #3B9AD8 above vs #F3F2EE below
    v_milk_top = [0.680, 0.770, 0.860, 0.825, 0.775, 0.680, 0.525, 0.625]

    # 3) Milk wave / Lower bright azure boundary: #F3F2EE above vs #65B7EA below
    v_milk_bot = [0.405, 0.525, 0.610, 0.565, 0.515, 0.420, 0.255, 0.355]

    # 4) Lower bright azure / Deep navy base boundary: #65B7EA above vs #27599B below
    v_navy = [0.385, 0.395, 0.415, 0.410, 0.395, 0.335, 0.240, 0.320]

    S = TEX_SIZE
    # UV coordinates: u_tex in [0, 1] left-to-right; v_tex in [0, 1] bottom-to-top
    # Image row 0 is TOP (v_tex = 1.0), row S-1 is BOTTOM (v_tex = 0.0)
    u_lin = (np.arange(S, dtype=np.float64) + 0.5) / S
    v_lin = 1.0 - (np.arange(S, dtype=np.float64) + 0.5) / S

    # Map texture u to periodic perimeter u_wrap (with seamless wrap in padding margin!)
    u_wrap = (u_lin - UV_STRIP_U0) / (UV_STRIP_U1 - UV_STRIP_U0)

    # Evaluate the 4 wave curves for each column
    z_sky = periodic_catmull_rom(u_wrap, ctrl_u, v_sky)
    z_mtop = periodic_catmull_rom(u_wrap, ctrl_u, v_milk_top)
    z_mbot = periodic_catmull_rom(u_wrap, ctrl_u, v_milk_bot)
    z_navy = periodic_catmull_rom(u_wrap, ctrl_u, v_navy)

    # Ensure strictly monotonic non-crossing bands everywhere
    z_mbot = np.minimum(z_mbot, z_mtop - 0.14)
    z_navy = np.minimum(z_navy, z_mbot - 0.012)

    # Map v_lin to Z height in [0.00, Z_SHOULDER] for the body strip
    z_col = (v_lin - UV_STRIP_V0) / (UV_STRIP_V1 - UV_STRIP_V0) * Z_SHOULDER
    z_grid = z_col[:, None]  # Shape (S, 1)

    # Anti-aliased smoothstep helper (~1.6px transition width)
    aa_dz = 1.6 * (Z_SHOULDER / ((UV_STRIP_V1 - UV_STRIP_V0) * S))

    def smooth_above(z_val, curve_1d):
        t = np.clip((z_val - curve_1d[None, :] + aa_dz) / (2.0 * aa_dz), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    c_navy = np.array(hex_to_rgb_u8(PALETTE_HEX["navy_base"]), dtype=np.float64)
    c_low  = np.array(hex_to_rgb_u8(PALETTE_HEX["wave_lower"]), dtype=np.float64)
    c_milk = np.array(hex_to_rgb_u8(PALETTE_HEX["wave_milk"]), dtype=np.float64)
    c_upp  = np.array(hex_to_rgb_u8(PALETTE_HEX["wave_upper"]), dtype=np.float64)
    c_sky  = np.array(hex_to_rgb_u8(PALETTE_HEX["sky"]), dtype=np.float64)
    c_crs  = np.array(hex_to_rgb_u8(PALETTE_HEX["navy_crease"]), dtype=np.float64)

    r_navy = ROUGHNESS_SPEC["navy_base"] * 255.0
    r_low  = ROUGHNESS_SPEC["wave_lower"] * 255.0
    r_milk = ROUGHNESS_SPEC["wave_milk"] * 255.0
    r_upp  = ROUGHNESS_SPEC["wave_upper"] * 255.0
    r_sky  = ROUGHNESS_SPEC["sky"] * 255.0

    # Composite the 5 bands bottom-to-top
    m_low  = smooth_above(z_grid, z_navy)
    m_milk = smooth_above(z_grid, z_mbot)
    m_upp  = smooth_above(z_grid, z_mtop)
    m_sky  = smooth_above(z_grid, z_sky)

    rgb = np.broadcast_to(c_navy, (S, S, 3)).copy()
    rgb = rgb * (1.0 - m_low[:, :, None])  + c_low  * m_low[:, :, None]
    rgb = rgb * (1.0 - m_milk[:, :, None]) + c_milk * m_milk[:, :, None]
    rgb = rgb * (1.0 - m_upp[:, :, None])  + c_upp  * m_upp[:, :, None]
    rgb = rgb * (1.0 - m_sky[:, :, None])  + c_sky  * m_sky[:, :, None]

    rough = np.full((S, S), r_navy, dtype=np.float64)
    rough = rough * (1.0 - m_low)  + r_low  * m_low
    rough = rough * (1.0 - m_milk) + r_milk * m_milk
    rough = rough * (1.0 - m_upp)  + r_upp  * m_upp
    rough = rough * (1.0 - m_sky)  + r_sky  * m_sky

    # Top atlas half (v_tex >= 0.795): Roof/Fin island (left) & Bottom Envelope island (right)
    row_split = int((1.0 - 0.795) * S)
    col_split = S // 2

    # Roof/Fin island: Light Sky Blue (#87B9DA) + Roughness 0.68
    rgb[:row_split, :col_split, :] = c_sky
    rough[:row_split, :col_split] = r_sky

    # Bottom Envelope island: Deep Navy Base (#27599B) + subtle envelope fold lines
    rgb[:row_split, col_split:, :] = c_navy
    rough[:row_split, col_split:] = r_navy

    # Draw clean crisp milk-carton envelope fold lines on the Bottom UV island
    # Mapping bottom world (x in [-HX, +HX], y in [-HY, +HY]) ->
    #   u = UV_BOT_U0 + (x + HX) / W * (UV_BOT_U1 - UV_BOT_U0)
    #   v = UV_BOT_V0 + (y + HY) / D * (UV_BOT_V1 - UV_BOT_V0)
    bot_rows = np.arange(0, row_split)
    bot_cols = np.arange(col_split, S)
    uu_b = (bot_cols[None, :] + 0.5) / S
    vv_b = 1.0 - (bot_rows[:, None] + 0.5) / S

    bx = ((uu_b - UV_BOT_U0) / (UV_BOT_U1 - UV_BOT_U0) - 0.5) * W
    by = ((vv_b - UV_BOT_V0) / (UV_BOT_V1 - UV_BOT_V0) - 0.5) * D

    # Envelope vertices: corners (±HX, ±HY) to inner seam points (±0.14, 0.0)
    ex = 0.14

    def seg_dist(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = np.clip(((px - x1) * dx + (py - y1) * dy) / l2, 0.0, 1.0)
        return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    d_env = np.minimum.reduce([
        seg_dist(bx, by, -HX, -HY, -ex, 0.0),
        seg_dist(bx, by, -HX,  HY, -ex, 0.0),
        seg_dist(bx, by,  HX, -HY,  ex, 0.0),
        seg_dist(bx, by,  HX,  HY,  ex, 0.0),
        seg_dist(bx, by, -ex, 0.0,  ex, 0.0),
    ])
    line_w = 0.0055
    line_aa = 0.0025
    env_alpha = 1.0 - np.clip((d_env - line_w + line_aa) / (2.0 * line_aa), 0.0, 1.0)
    in_bot = (np.abs(bx) <= HX + 0.01) & (np.abs(by) <= HY + 0.01)
    env_alpha = env_alpha * in_bot.astype(np.float64) * 0.72

    sub_rgb = rgb[:row_split, col_split:, :]
    rgb[:row_split, col_split:, :] = (
        sub_rgb * (1.0 - env_alpha[:, :, None]) + c_crs * env_alpha[:, :, None]
    )

    rgba_u8 = np.empty((S, S, 4), dtype=np.uint8)
    rgba_u8[:, :, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    rgba_u8[:, :, 3] = 255
    write_png_rgba(OUT_ALBEDO, rgba_u8)

    rough_u8 = np.clip(np.rint(rough), 0, 255).astype(np.uint8)
    write_png_gray(OUT_ROUGHNESS, rough_u8)
    print(f"[TEX] Saved {OUT_ALBEDO} & {OUT_ROUGHNESS} ({S}x{S})")


# ============================================================================
# STEP 2: CARTON BODY GEOMETRY (UV-FIRST, PURE QUAD, ENVELOPE BASE, PINCH)
# ============================================================================
def smooth_bell(z, z_center, half_width):
    """C2 smooth bell curve in [0, 1], strictly 0 outside [z_center - hw, z_center + hw]."""
    t = abs(z - z_center) / half_width
    if t >= 1.0:
        return 0.0
    u = 1.0 - t * t
    return u * u * u


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def make_beveled_rect_profile(nx, ny, hx, hy, corner_r=0.012):
    """
    Create a 2*(nx+ny)-point rounded-rectangle perimeter CCW starting at Front-Left (-hx, -hy):
      FRONT: 0 .. nx        (-x -> +x at y = -hy)
      RIGHT: nx .. nx+ny    (-y -> +y at x = +hx)
      BACK:  nx+ny .. 2nx+ny (+x -> -x at y = +hy)
      LEFT:  2nx+ny .. end  (+y -> -y at x = -hx)
    Uses tight bevel spacing near corners for crisp 2-segment cardboard folds.
    Returns list of (x, y, u_perim_norm).
    """
    def axis_coords(n, half_len, r):
        # Place 2-segment micro-bevel stops at ±(half_len - r) and ±(half_len - 0.35*r)
        # Keep remaining interior points smoothly distributed
        inner_n = n - 4
        assert inner_n >= 2
        inner = np.linspace(-(half_len - r), (half_len - r), inner_n + 1)
        pts = np.concatenate([
            [-half_len, -(half_len - 0.30 * r)],
            inner,
            [(half_len - 0.30 * r), half_len],
        ])
        return pts

    xs = axis_coords(nx, hx, corner_r)
    ys = axis_coords(ny, hy, corner_r)

    raw_pts = []
    # Front (y = -hy, x: -hx -> +hx)
    for i in range(nx):
        raw_pts.append((xs[i], -hy))
    # Right (x = +hx, y: -hy -> +hy)
    for j in range(ny):
        raw_pts.append((hx, ys[j]))
    # Back (y = +hy, x: +hx -> -hx)
    for i in range(nx, 0, -1):
        raw_pts.append((xs[i], hy))
    # Left (x = -hx, y: +hy -> -hy)
    for j in range(ny, 0, -1):
        raw_pts.append((-hx, ys[j]))

    # Round the 4 sharp corners cleanly onto a circular arc of radius corner_r
    cx_in = hx - corner_r
    cy_in = hy - corner_r
    rounded = []
    for (x, y) in raw_pts:
        ax, ay = abs(x), abs(y)
        if ax > cx_in and ay > cy_in:
            dx = ax - cx_in
            dy = ay - cy_in
            d = math.hypot(dx, dy)
            if d > 1e-9:
                x = math.copysign(cx_in + dx / d * corner_r, x)
                y = math.copysign(cy_in + dy / d * corner_r, y)
        rounded.append((x, y))

    # Compute exact arc-length parameter u in [0, 1) for seamless texture wrap
    dists = [0.0]
    for k in range(len(rounded)):
        x0, y0 = rounded[k]
        x1, y1 = rounded[(k + 1) % len(rounded)]
        dists.append(dists[-1] + math.hypot(x1 - x0, y1 - y0))
    total_p = dists[-1]
    return [(rounded[k][0], rounded[k][1], dists[k] / total_p) for k in range(len(rounded))]


def build_carton_body():
    """
    Construct Carton_Body as a 100% pure-quad, watertight manifold mesh:
      1. Build undeformed carton (Body + Gable Roof + Side Gusset + Top Seal Fin + Envelope Base).
      2. Assign seamless strip UVs, Roof/Fin UVs, and Bottom Envelope UVs BEFORE waist deformation.
      3. Apply smooth waist pinch + subtle upper ergonomic lean (strictly preserving flat Z=0.000 base).
      4. Merge by distance (0.0001m) & Recalculate Normals Outside.
    """
    nx = 14
    ny = 12
    n_perim = 2 * (nx + ny)  # 52 vertices per ring
    corner_r = 0.011

    base_prof = make_beveled_rect_profile(nx, ny, HX, HY, corner_r=corner_r)

    # Vertical Z rings (with tight micro-bevel support rings at folds)
    # Zone tags: 'body', 'roof', 'fin'
    ring_specs = []

    # Bottom bevel support + 18 body rings (exceeds 12-16 loop cuts spec)
    body_zs = [
        0.000, 0.005, 0.013,
        0.075, 0.155, 0.235, 0.315, 0.380,
        0.445, 0.510, 0.575, 0.640, 0.705, 0.770, 0.835, 0.900, 0.965, 1.030, 1.095,
        1.137, 1.146, 1.150,
    ]
    for z in body_zs:
        ring_specs.append(("body", z, 0.0))

    # Gable roof rings (Z = 1.150 -> 1.400, t in (0, 1])
    roof_ts = [0.025, 0.08, 0.22, 0.40, 0.58, 0.76, 0.91, 0.975, 1.000]
    for t in roof_ts:
        z = Z_SHOULDER + t * (Z_RIDGE - Z_SHOULDER)
        ring_specs.append(("roof", z, t))

    # Top heat-seal fin rings (Z = 1.400 -> 1.520)
    fin_ts = [0.04, 0.14, 0.40, 0.70, 0.90, 0.965, 1.000]
    for t in fin_ts:
        z = Z_RIDGE + t * (Z_TOP - Z_RIDGE)
        ring_specs.append(("fin", z, t))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []          # List of list[BMVert]
    ring_meta = []      # (zone, z, t)

    for (zone, z, t) in ring_specs:
        ring_verts = []
        for idx, (bx, by, u_norm) in enumerate(base_prof):
            x, y, zz = bx, by, z

            if zone == "body":
                # Subtle bottom-edge fillet rounding at Z = 0.000..0.013 (stays flat at Z=0!)
                if z < 0.010:
                    s_inset = (0.010 - z) * 0.42
                    sx = (HX - s_inset) / HX
                    sy = (HY - s_inset) / HY
                    x *= sx
                    y *= sy

            elif zone == "roof":
                # Linear gable slope in Y from HY (0.32) down to FIN_HALF_THICK (0.0175)
                y_scale = (HY * (1.0 - t) + FIN_HALF_THICK * t) / HY
                y = by * y_scale

                # Slight crisp rounding right at shoulder (t ~ 0) & ridge (t ~ 1)
                if t < 0.06:
                    # Gentle shoulder transition
                    pass

                # Authentic milk-carton recessed side triangular gusset pocket
                # Only affects Left (-X) and Right (+X) faces inside the gable triangle
                is_right = (nx < idx < nx + ny)
                is_left = (2 * nx + ny < idx < n_perim)
                if is_right or is_left:
                    # Normalized position along Y in [-1, +1]
                    s_y = abs(by) / HY
                    # Crisp inverted-V diagonal crease from (s_y=1, t=0) to (s_y=0, t=0.92)
                    # Points strictly inside the gusset triangle (below the diagonal) recess cleanly
                    diag_dist = max(0.0, (1.0 - s_y) * 0.92 - t * 0.85)
                    tuck_envelope = math.sin(math.pi * min(1.0, t / 0.98)) ** 0.75
                    # Recessed inner triangle + slight raised outer diagonal lip for authentic carton fold
                    tuck_depth = 0.030 * tuck_envelope * (diag_dist ** 0.85)
                    x = math.copysign(max(0.05, abs(x) - tuck_depth - 0.004 * t), x)
                else:
                    # Front/Back corners taper gently by 0.004m to match side edge
                    x = x * (1.0 - (0.004 * t) / HX)

            elif zone == "fin":
                y_scale = FIN_HALF_THICK / HY
                y = by * y_scale
                # Slight inward taper along X matching roof top
                x_top_scale = (HX - 0.005) / HX
                x = bx * x_top_scale

                # Softly round the top-left and top-right corners of the seal fin (R ~ 0.022m)
                fin_r = 0.024
                dz_from_top = Z_TOP - z
                dx_from_edge = (HX - 0.005) - abs(x)
                if dz_from_top < fin_r and dx_from_edge < fin_r:
                    rx = fin_r - dx_from_edge
                    rz = fin_r - dz_from_top
                    d = math.hypot(rx, rz)
                    if d > fin_r:
                        scale_r = fin_r / d
                        new_abs_x = (HX - 0.005) - (fin_r - rx * scale_r)
                        new_z = Z_TOP - (fin_r - rz * scale_r)
                        x = math.copysign(new_abs_x, x)
                        zz = new_z

                # Slightly crown the very top lip of the fin
                if t >= 0.96:
                    y *= 0.82 if t > 0.99 else 0.93

            v = bm.verts.new((x, y, zz))
            ring_verts.append(v)

        rings.append(ring_verts)
        ring_meta.append((zone, z, t))

    # Connect consecutive rings into clean side quads and assign UVs BEFORE deformation
    # Precompute u_norm along the perimeter
    u_norms = [p[2] for p in base_prof]
    # Also compute exact seam wrap at last edge (idx == n_perim - 1 -> 0 has u_end = 1.0)
    body_faces = []
    roof_faces = []

    for r_i in range(len(rings) - 1):
        z0 = ring_meta[r_i][1]
        z1 = ring_meta[r_i + 1][1]
        zone_face = ring_meta[r_i][0]
        if ring_meta[r_i + 1][0] in ("roof", "fin") and z0 >= Z_SHOULDER - 1e-6:
            zone_face = ring_meta[r_i + 1][0]

        for k in range(n_perim):
            kn = (k + 1) % n_perim
            v00 = rings[r_i][k]
            v10 = rings[r_i][kn]
            v11 = rings[r_i + 1][kn]
            v01 = rings[r_i + 1][k]

            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True

            if zone_face == "body":
                u0 = u_norms[k]
                u1 = 1.0 if kn == 0 else u_norms[kn]
                uu0 = UV_STRIP_U0 + u0 * (UV_STRIP_U1 - UV_STRIP_U0)
                uu1 = UV_STRIP_U0 + u1 * (UV_STRIP_U1 - UV_STRIP_U0)
                vv0 = UV_STRIP_V0 + (z0 / Z_SHOULDER) * (UV_STRIP_V1 - UV_STRIP_V0)
                vv1 = UV_STRIP_V0 + (z1 / Z_SHOULDER) * (UV_STRIP_V1 - UV_STRIP_V0)

                uvs = [(uu0, vv0), (uu1, vv0), (uu1, vv1), (uu0, vv1)]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
                body_faces.append(f)
            else:
                # Map Roof & Fin cleanly inside the Light Sky Blue UV island
                u_c = 0.5 * (UV_ROOF_U0 + UV_ROOF_U1)
                v_c = 0.5 * (UV_ROOF_V0 + UV_ROOF_V1)
                for loop in f.loops:
                    co = loop.vert.co
                    lu = UV_ROOF_U0 + ((co.x + HX) / W) * (UV_ROOF_U1 - UV_ROOF_U0)
                    lv = UV_ROOF_V0 + ((co.z - Z_SHOULDER) / (Z_TOP - Z_SHOULDER)) * (UV_ROOF_V1 - UV_ROOF_V0)
                    loop[uv_layer].uv = (
                        max(UV_ROOF_U0 + 0.01, min(UV_ROOF_U1 - 0.01, lu)),
                        max(UV_ROOF_V0 + 0.01, min(UV_ROOF_V1 - 0.01, lv)),
                    )
                roof_faces.append(f)

    # ------------------------------------------------------------------------
    # BUILD PURE-QUAD TOP FIN CAP (nx x ny grid matching top ring perimeter)
    # ------------------------------------------------------------------------
    top_ring = rings[-1]
    top_grid = [[None] * (ny + 1) for _ in range(nx + 1)]
    for i in range(nx + 1):
        top_grid[i][0] = top_ring[i]
    for j in range(1, ny + 1):
        top_grid[nx][j] = top_ring[nx + j]
    for i in range(nx - 1, -1, -1):
        top_grid[i][ny] = top_ring[nx + ny + (nx - i)]
    for j in range(ny - 1, 0, -1):
        top_grid[0][j] = top_ring[2 * nx + ny + (ny - j)]

    for i in range(1, nx):
        for j in range(1, ny):
            # Coons-like bilinear interpolation of boundary coordinates
            p_b = top_grid[i][0].co
            p_t = top_grid[i][ny].co
            p_l = top_grid[0][j].co
            p_r = top_grid[nx][j].co
            u_g = i / nx
            v_g = j / ny
            # Smoothly interpolate between front/back edges
            co = p_b.lerp(p_t, v_g)
            # Crown very slightly (+0.001m) along center of fin
            co.z = max(p_b.z, p_t.z) + 0.0008 * math.sin(math.pi * v_g)
            top_grid[i][j] = bm.verts.new(co)

    for i in range(nx):
        for j in range(ny):
            f = bm.faces.new((
                top_grid[i][j],
                top_grid[i + 1][j],
                top_grid[i + 1][j + 1],
                top_grid[i][j + 1],
            ))
            f.smooth = True
            for loop in f.loops:
                loop[uv_layer].uv = (
                    0.5 * (UV_ROOF_U0 + UV_ROOF_U1),
                    0.5 * (UV_ROOF_V0 + UV_ROOF_V1),
                )

    # ------------------------------------------------------------------------
    # BUILD PURE-QUAD ENVELOPE FOLD BOTTOM CAP (Z = 0.000m flat floor contact)
    # With nx=14, ny=12: corner diagonals walk 6 steps inward to (6, 6) and (8, 6),
    # with (6,6)-(7,6)-(8,6) forming the exact central horizontal envelope seam!
    # ------------------------------------------------------------------------
    bot_ring = rings[0]
    bot_grid = [[None] * (ny + 1) for _ in range(nx + 1)]
    for i in range(nx + 1):
        bot_grid[i][0] = bot_ring[i]
    for j in range(1, ny + 1):
        bot_grid[nx][j] = bot_ring[nx + j]
    for i in range(nx - 1, -1, -1):
        bot_grid[i][ny] = bot_ring[nx + ny + (nx - i)]
    for j in range(ny - 1, 0, -1):
        bot_grid[0][j] = bot_ring[2 * nx + ny + (ny - j)]

    # Build interior bottom vertices aligned with the envelope crease diagonals
    ex_seam = 0.14  # Half-length of central horizontal fold seam
    half_ny = ny // 2  # 6
    for i in range(1, nx):
        for j in range(1, ny):
            # Bilinear base XY from perimeter
            p_f = bot_grid[i][0].co
            p_b = bot_grid[i][ny].co
            p_l = bot_grid[0][j].co
            p_r = bot_grid[nx][j].co
            u_g = i / nx
            v_g = j / ny

            # Blend X and Y smoothly so (6,6) -> (-ex_seam, 0), (8,6) -> (+ex_seam, 0)
            y_val = (1.0 - u_g) * p_l.y + u_g * p_r.y
            # Map interior X along i = 0..6..8..14 smoothly
            if i <= half_ny:
                t_x = i / half_ny
                x_target = -HX * (1.0 - t_x) + (-ex_seam) * t_x
            elif i >= nx - half_ny:
                t_x = (i - (nx - half_ny)) / half_ny
                x_target = ex_seam * (1.0 - t_x) + HX * t_x
            else:
                t_x = (i - half_ny) / (nx - 2 * half_ny)
                x_target = -ex_seam * (1.0 - t_x) + ex_seam * t_x

            # Blend gently between boundary x at y=±HY and envelope x near y=0
            w_mid = math.sin(math.pi * v_g)
            x_edge = (1.0 - v_g) * p_f.x + v_g * p_b.x
            x_val = x_edge * (1.0 - 0.75 * w_mid) + x_target * (0.75 * w_mid)

            # Check if vertex sits directly on an envelope fold crease line
            on_diag_fl = (i == j and i <= half_ny)
            on_diag_bl = (i == (ny - j) and i <= half_ny)
            on_diag_fr = ((nx - i) == j and (nx - i) <= half_ny)
            on_diag_br = ((nx - i) == (ny - j) and (nx - i) <= half_ny)
            on_center  = (j == half_ny and half_ny <= i <= nx - half_ny)

            # Strictly Z >= 0.0000m! Outer flat flaps rest dead-flat at Z=0.000m;
            # interior fold creases recess upward by +0.0022m for authentic shadow line.
            z_val = 0.0022 if (on_diag_fl or on_diag_bl or on_diag_fr or on_diag_br or on_center) else 0.0000
            bot_grid[i][j] = bm.verts.new((x_val, y_val, z_val))

    for i in range(nx):
        for j in range(ny):
            # Winding oriented downward (-Z normal)
            f = bm.faces.new((
                bot_grid[i][j],
                bot_grid[i][j + 1],
                bot_grid[i + 1][j + 1],
                bot_grid[i + 1][j],
            ))
            f.smooth = False  # Crisp flat envelope flaps on bottom
            for loop in f.loops:
                co = loop.vert.co
                lu = UV_BOT_U0 + ((co.x + HX) / W) * (UV_BOT_U1 - UV_BOT_U0)
                lv = UV_BOT_V0 + ((co.y + HY) / D) * (UV_BOT_V1 - UV_BOT_V0)
                loop[uv_layer].uv = (lu, lv)

    # ------------------------------------------------------------------------
    # STEP 3: APPLY SMOOTH WAIST PINCH & SUBTLE TOP LEAN (AFTER UV MAPPING!)
    # Spec:
    #   - Base (Z = 0.00 .. 0.36): locked flat, sturdy, 0% pinch
    #   - Waist (Z = 0.36 .. 1.02): smooth pinch 12%-15% max (spec 12%-18%)
    #   - Subtle diagonal asymmetry & very gentle rightward lean of upper half
    # ------------------------------------------------------------------------
    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        if z <= 0.34:
            continue

        # Normalized signs in [-1, +1]
        sx = x / HX
        sy = y / HY

        # Asymmetric pinch peak heights matching anh1.png & anh2.png:
        # Right side (+X) pinches slightly higher (Z ~ 0.77) and deeper than Left (-X, Z ~ 0.67)
        z_peak_x = 0.715 + 0.055 * sx
        bell_x = smooth_bell(z, z_peak_x, 0.31)
        # Depth pinch slightly higher on Front (-Y, Z ~ 0.74) than Back (+Y, Z ~ 0.67)
        z_peak_y = 0.705 - 0.040 * sy
        bell_y = smooth_bell(z, z_peak_y, 0.31)

        # Inward X pinch: ~11% on Left (-X), ~14.5% on Right (+X) -> ~12.8% total width pinch
        pinch_x_amp = 0.110 + 0.036 * (0.5 * (sx + 1.0))
        x_scale = 1.0 - pinch_x_amp * bell_x

        # Inward Y pinch: ~11% on Front (-Y), ~6.5% on Back (+Y)
        pinch_y_amp = 0.088 - 0.025 * sy
        y_scale = 1.0 - pinch_y_amp * bell_y

        new_x = x * x_scale
        new_y = y * y_scale

        # Subtle ergonomic rightward & tiny backward lean of the upper half (Z > 0.65)
        # Kept ultra-subtle so bounding box stays faithful to W=0.70m and TOP-DOWN stays clean
        lean_t = smoothstep(0.58, 1.35, z)
        lean_dx = 0.008 * lean_t
        lean_dy = 0.004 * lean_t

        # Very gentle tilt rotation of the top section around Y-axis (~0.6 deg)
        tilt_angle = math.radians(-0.6) * smoothstep(0.75, 1.40, z)
        dz_pivot = z - 0.85
        if dz_pivot > 0.0:
            ca, sa = math.cos(tilt_angle), math.sin(tilt_angle)
            rx = new_x * ca - dz_pivot * sa
            rz = new_x * sa + dz_pivot * ca
            new_x = rx
            z = 0.85 + rz

        v.co.x = new_x + lean_dx
        v.co.y = new_y + lean_dy
        v.co.z = z

    # Normalize exact height to H = 1.520m while keeping Z_min == 0.0000m strictly intact
    zs_all = [v.co.z for v in bm.verts]
    z_min = min(zs_all)
    z_max = max(zs_all)
    if z_min < 0.0:
        for v in bm.verts:
            v.co.z -= z_min
        z_max -= z_min
    z_scale_fix = H / z_max
    for v in bm.verts:
        v.co.z *= z_scale_fix

    # Clean topology: merge by distance & recalculate normals outside
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    # Mark sharp shading only on crisp cardboard fold loops via custom split normals / smooth
    # (keep smooth shading with tight support rings so cardboard creases look crisp & stylized)
    mesh = bpy.data.meshes.new("Carton_Body_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Carton_Body", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


# ============================================================================
# STEP 3: OPEN HELICAL THREADED SPOUT (OUTER + INNER CAVITY)
# ============================================================================
def compute_front_roof_frame(carton_obj):
    """
    Query exact surface center point and outward unit normal on the Front gable roof
    of Carton_Body using BVHTree so the spout sits flush and perpendicular.
    """
    mesh = carton_obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)

    # Probe straight toward the middle of the front roof slope (X=0, Y=-0.16, Z=1.275)
    probe = Vector((0.005, -0.35, 1.38))
    ray_dir = Vector((0.0, 0.76, -0.65)).normalized()
    loc, nrm, face_idx, _ = bvh.ray_cast(probe, ray_dir)
    if loc is None:
        loc, nrm, face_idx, _ = bvh.find_nearest(Vector((0.0, -0.16, 1.275)))

    # Refine to exact center of front gable roof (X = average center of front roof, Z ~ 1.275)
    # Average normal across neighboring front roof faces for rock-steady perpendicularity
    n_sum = Vector((0.0, 0.0, 0.0))
    for f in bm.faces:
        fc = f.calc_center_median()
        if (
            abs(fc.x) < 0.14
            and fc.y < -0.05
            and 1.18 < fc.z < 1.37
            and f.normal.y < -0.45
            and f.normal.z > 0.45
        ):
            n_sum += f.normal * f.calc_area()
    bm.free()

    normal = n_sum.normalized() if n_sum.length > 1e-6 else nrm.normalized()
    # Re-project exact X=0.006 (matching subtle lean of upper roof) onto front roof along -normal
    bvh_obj = BVHTree.FromObject(carton_obj, bpy.context.evaluated_depsgraph_get())
    origin_probe = Vector((0.006, -0.17, 1.275)) + normal * 0.25
    hit_loc, _, _, _ = bvh_obj.ray_cast(origin_probe, -normal)
    if hit_loc is None:
        hit_loc = loc

    # Build right-handed orthonormal frame (tx, ty, normal)
    ref_x = Vector((1.0, 0.0, 0.0))
    ty = normal.cross(ref_x).normalized()
    tx = ty.cross(normal).normalized()
    frame = Matrix((
        (tx.x, ty.x, normal.x, hit_loc.x),
        (tx.y, ty.y, normal.y, hit_loc.y),
        (tx.z, ty.z, normal.z, hit_loc.z),
        (0.0,  0.0,  0.0,      1.0),
    ))
    return frame, hit_loc, normal


def build_open_spout(roof_frame):
    """
    Build two separate watertight manifold quad meshes matching exact spec hierarchy:
      - Carton_Spout_Outer: Open helical threaded collar (2.75 turns, OD ~0.19m, ID ~0.145m,
                            wall ~0.0225m, height ~0.082m, 48 radial segments, NO cap)
      - Carton_Spout_Inner: Watertight dark-grey hollow inner bore & closed bottom floor
                            (depth ~0.084m, offset -0.0015m inside outer bore -> zero Z-fighting)
    """
    N_SEG = 48
    R_OUTER = 0.095        # Diameter = 0.190m
    R_INNER = 0.0725       # Diameter = 0.145m (wall = 0.0225m)
    R_FLANGE = 0.105       # Smooth molded collar flange at carton roof contact
    H_PROTRUDE = 0.088     # Protrusion above roof surface (spec: 0.075-0.09m)
    H_EMBED = -0.014       # Seated cleanly into carton roof so zero floating gap

    # ------------------------------------------------------------------------
    # 1. Carton_Spout_Outer (Closed manifold hollow cylinder with 2.75 helical threads)
    # ------------------------------------------------------------------------
    # Profile loops (r_base, h, is_threaded) tracing a closed loop around the tube cross-section:
    # Bottom buried base -> outer flange -> threaded cylinder -> rounded top lip -> inner wall -> back to base
    profile = []

    # Buried base outer corner -> flange collar on roof
    profile.append((R_FLANGE, H_EMBED, False))
    profile.append((R_FLANGE, 0.004, False))
    profile.append((R_FLANGE - 0.003, 0.010, False))
    profile.append((R_OUTER + 0.002, 0.013, False))

    # Threaded outer cylindrical wall (36 rings for crisp smooth 2.75-turn helix!)
    h_th_start = 0.014
    h_th_end = 0.079
    n_th_rings = 36
    for i in range(n_th_rings + 1):
        h = h_th_start + (h_th_end - h_th_start) * (i / n_th_rings)
        profile.append((R_OUTER, h, True))

    # Smooth rounded top mouth lip (R_OUTER -> R_INNER across H_PROTRUDE)
    lip_r_mid = 0.5 * (R_OUTER + R_INNER)
    lip_half_w = 0.5 * (R_OUTER - R_INNER)
    lip_h_base = H_PROTRUDE - lip_half_w * 0.72
    n_lip = 6
    for i in range(1, n_lip):
        ang = math.pi * (i / n_lip)  # 0 (outer) -> pi (inner)
        r_lip = lip_r_mid + lip_half_w * math.cos(ang)
        h_lip = lip_h_base + lip_half_w * 0.72 * math.sin(ang)
        profile.append((r_lip, h_lip, False))

    # Inner bore wall of outer shell going back down to H_EMBED
    profile.append((R_INNER, 0.072, False))
    profile.append((R_INNER, 0.040, False))
    profile.append((R_INNER, 0.005, False))
    profile.append((R_INNER, H_EMBED, False))

    bm_out = bmesh.new()
    rings_out = []

    turns = 2.75
    pitch = (h_th_end - h_th_start - 0.008) / turns
    thread_amp = 0.0072  # Smooth prominent rounded thread ridge

    for (r_base, h, is_threaded) in profile:
        ring = []
        for s in range(N_SEG):
            theta = 2.0 * math.pi * (s / N_SEG)
            r = r_base
            if is_threaded:
                # Continuous helix parameter in [0, turns]
                u_turn = (h - (h_th_start + 0.004)) / pitch + theta / (2.0 * math.pi)
                # Shift so turns span cleanly inside [0.0, turns]
                phase = 2.0 * math.pi * ((h - (h_th_start + 0.004)) / pitch) - theta
                # Smooth fade-in and fade-out at bottom and top of threaded zone
                t_z = (h - h_th_start) / (h_th_end - h_th_start)
                fade = smoothstep(0.02, 0.14, t_z) * smoothstep(0.98, 0.86, t_z)
                # Rounded crest profile (cos^2 ridge, zero sharp knife edges)
                ridge = 0.5 * (1.0 + math.cos(phase))
                ridge = ridge * ridge * ridge
                r += thread_amp * fade * ridge

            p_local = Vector((r * math.cos(theta), r * math.sin(theta), h))
            p_world = roof_frame @ p_local
            ring.append(bm_out.verts.new(p_world))
        rings_out.append(ring)

    n_prof = len(rings_out)
    for pi in range(n_prof):
        pn = (pi + 1) % n_prof
        for s in range(N_SEG):
            sn = (s + 1) % N_SEG
            f = bm_out.faces.new((
                rings_out[pi][s],
                rings_out[pi][sn],
                rings_out[pn][sn],
                rings_out[pn][s],
            ))
            f.smooth = True

    bmesh.ops.remove_doubles(bm_out, verts=bm_out.verts[:], dist=0.0001)
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces[:])

    mesh_out = bpy.data.meshes.new("Carton_Spout_Outer_Mesh")
    bm_out.to_mesh(mesh_out)
    bm_out.free()
    obj_out = bpy.data.objects.new("Carton_Spout_Outer", mesh_out)
    bpy.context.collection.objects.link(obj_out)

    # ------------------------------------------------------------------------
    # 2. Carton_Spout_Inner (Watertight hollow cavity cup — Neutral Cavity Grey #73746E)
    # Inset radially by 0.0015m inside Carton_Spout_Outer's inner wall so ZERO Z-fighting.
    # Cavity starts just below the rounded white lip (h = 0.072m) down to closed floor (h = -0.012m)
    # -> Visible hollow depth = 0.084m (spec: ~0.08m).
    # ------------------------------------------------------------------------
    R_CAV_IN = R_INNER - 0.0018   # 0.0707m (visible inner wall facing open hole)
    R_CAV_OUT = R_INNER - 0.0005  # 0.0720m (thin watertight back shell hidden inside outer wall)
    H_CAV_TOP = 0.0775
    H_CAV_BOT = -0.0125           # Cavity floor (depth ~ 0.090m)
    H_CAV_BACK = -0.0160          # Watertight closed underside

    bm_in = bmesh.new()

    # Build inner cup profile (from center-bottom -> inner floor -> inner wall -> tiny top rim -> outer back wall -> back bottom)
    # Use concentric rings + pure quad center cap (no N-gons, no fans!)
    cup_profile = [
        (R_CAV_IN * 0.35, H_CAV_BOT),
        (R_CAV_IN * 0.72, H_CAV_BOT),
        (R_CAV_IN * 0.96, H_CAV_BOT + 0.001),
        (R_CAV_IN,        H_CAV_BOT + 0.004),
        (R_CAV_IN,        0.010),
        (R_CAV_IN,        0.032),
        (R_CAV_IN,        0.054),
        (R_CAV_IN,        H_CAV_TOP),
        (R_CAV_OUT,       H_CAV_TOP),
        (R_CAV_OUT,       0.032),
        (R_CAV_OUT,       H_CAV_BACK),
        (R_CAV_IN * 0.35, H_CAV_BACK),
    ]

    rings_in = []
    for (r, h) in cup_profile:
        ring = []
        for s in range(N_SEG):
            theta = 2.0 * math.pi * (s / N_SEG)
            p_world = roof_frame @ Vector((r * math.cos(theta), r * math.sin(theta), h))
            ring.append(bm_in.verts.new(p_world))
        rings_in.append(ring)

    # Connect side & lip rings
    for pi in range(len(rings_in) - 1):
        for s in range(N_SEG):
            sn = (s + 1) % N_SEG
            f = bm_in.faces.new((
                rings_in[pi][s],
                rings_in[pi][sn],
                rings_in[pi + 1][sn],
                rings_in[pi + 1][s],
            ))
            f.smooth = True

    # Cap inner bottom center & outer back center with clean quad-grid-to-ring patches (zero N-gons!)
    def cap_circle_quads(bm_target, outer_ring, h_cap, radius_inner, flip=False):
        """Close a 48-seg ring with concentric quad reduction to a central 12x12? Simpler: 2-ring quad cap."""
        # Reduce 48 -> 24 -> 12? Even cleaner: 48-seg ring matches a 12x12 perimeter grid!
        # Wait: 2*(12 + 12) = 48!! A 12x12 grid has EXACTLY 48 boundary vertices -> 100% pure quads!
        m = N_SEG // 4  # 12
        grid = [[None] * (m + 1) for _ in range(m + 1)]
        # Map 48 ring vertices onto boundary of m x m square
        for i in range(m + 1):
            grid[i][0] = outer_ring[i]
        for j in range(1, m + 1):
            grid[m][j] = outer_ring[m + j]
        for i in range(m - 1, -1, -1):
            grid[i][m] = outer_ring[2 * m + (m - i)]
        for j in range(m - 1, 0, -1):
            grid[0][j] = outer_ring[3 * m + (m - j)]

        for i in range(1, m):
            for j in range(1, m):
                u = (i / m) * 2.0 - 1.0
                v = (j / m) * 2.0 - 1.0
                # Elliptical disc mapping of square [-1, 1]^2 -> unit disc
                dx = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v)) * radius_inner
                dy = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u)) * radius_inner
                # Rotate by +pi/4 so grid corners align cleanly with ring index 0, 12, 24, 36
                ang0 = -math.pi * 0.75
                ca, sa = math.cos(ang0), math.sin(ang0)
                rx = dx * ca - dy * sa
                ry = dx * sa + dy * ca
                # Wait: simpler & exact — Coons patch from exact boundary vertices!
                p_b = grid[i][0].co
                p_t = grid[i][m].co
                p_l = grid[0][j].co
                p_r = grid[m][j].co
                p00 = grid[0][0].co
                p10 = grid[m][0].co
                p01 = grid[0][m].co
                p11 = grid[m][m].co
                su, sv = i / m, j / m
                co = (
                    (1.0 - sv) * p_b + sv * p_t
                    + (1.0 - su) * p_l + su * p_r
                    - (1.0 - su) * (1.0 - sv) * p00
                    - su * (1.0 - sv) * p10
                    - (1.0 - su) * sv * p01
                    - su * sv * p11
                )
                grid[i][j] = bm_target.verts.new(co)

        for i in range(m):
            for j in range(m):
                verts = (grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1])
                if flip:
                    verts = tuple(reversed(verts))
                f = bm_target.faces.new(verts)
                f.smooth = True

    cap_circle_quads(bm_in, rings_in[0], H_CAV_BOT, R_CAV_IN * 0.35, flip=False)
    cap_circle_quads(bm_in, rings_in[-1], H_CAV_BACK, R_CAV_IN * 0.35, flip=True)

    bmesh.ops.remove_doubles(bm_in, verts=bm_in.verts[:], dist=0.0001)
    bmesh.ops.recalc_face_normals(bm_in, faces=bm_in.faces[:])

    mesh_in = bpy.data.meshes.new("Carton_Spout_Inner_Mesh")
    bm_in.to_mesh(mesh_in)
    bm_in.free()
    obj_in = bpy.data.objects.new("Carton_Spout_Inner", mesh_in)
    bpy.context.collection.objects.link(obj_in)

    return obj_out, obj_in


# ============================================================================
# STEP 4: 3D CONFORMING MILK SPLASHES (ZERO FLOATING, ZERO Z-FIGHTING)
# ============================================================================
def add_conforming_droplet_to_bmesh(
    bm,
    bvh,
    center_probe,
    face_hint_normal,
    radius_fn,
    thickness=0.010,
    embed=0.0022,
    n_ang=28,
    n_rad=5,
    rot_deg=0.0,
):
    """
    Construct a pure-quad, watertight, pillowed 3D milk droplet conformed directly
    onto the deformed Carton_Body surface via BVH closest-point projection.
      - Back vertices embedded `embed` (-0.0022m) inside carton -> zero floating!
      - Front dome raised `thickness` (+0.008..+0.011m) along local surface normal -> zero Z-fighting!
      - Pure quads (4*k angular segments capped by k x k Coons grid at center -> 0 N-gons, 0 poles).
    """
    # Ensure n_ang is divisible by 4 for pure-quad center cap
    n_ang = max(12, (n_ang // 4) * 4)
    m = n_ang // 4

    # Find anchor surface point & normal
    loc0, nrm0, _, _ = bvh.find_nearest(center_probe)
    if nrm0.dot(face_hint_normal) < 0:
        nrm0 = -nrm0
    nrm0 = nrm0.normalized()

    # Build tangent frame on the carton wall
    up = Vector((0.0, 0.0, 1.0))
    tx = up.cross(nrm0).normalized()
    ty = nrm0.cross(tx).normalized()
    ang_rot = math.radians(rot_deg)
    ca, sa = math.cos(ang_rot), math.sin(ang_rot)
    tx_r = tx * ca + ty * sa
    ty_r = -tx * sa + ty * ca

    def project_point(u_loc, v_loc, w_offset):
        probe = loc0 + tx_r * u_loc + ty_r * v_loc + nrm0 * 0.03
        hit_loc, hit_nrm, _, _ = bvh.find_nearest(probe)
        if hit_nrm.dot(face_hint_normal) < 0:
            hit_nrm = -hit_nrm
        hit_nrm = hit_nrm.normalized()
        # Blend hit normal slightly with anchor normal to stay ultra-smooth across creases
        n_smooth = (hit_nrm * 0.8 + nrm0 * 0.2).normalized()
        return hit_loc + n_smooth * w_offset

    # Create radial rings from outer rim inward for both Front dome and Back embedded face
    # Rim sits slightly embedded (-embed * 0.5) so the silhouette hugs the carton tightly,
    # then front rings bulge cleanly out to +thickness while back rings sit at -embed.
    # Profile around rim: back_inner -> back_mid -> rim_back -> rim_mid -> front_edge -> front_mid -> front_inner
    radial_profile = [
        # (radial_frac, w_offset)
        (0.30, -embed),
        (0.70, -embed),
        (0.95, -embed * 0.7),
        (1.00,  0.0018),
        (0.96,  thickness * 0.52),
        (0.84,  thickness * 0.80),
        (0.62,  thickness * 0.94),
        (0.32,  thickness * 1.00),
    ]

    rings = []
    for (rf, w_off) in radial_profile:
        ring = []
        for s in range(n_ang):
            theta = 2.0 * math.pi * (s / n_ang)
            rx, ry = radius_fn(theta)
            u_loc = rf * rx * math.cos(theta)
            v_loc = rf * ry * math.sin(theta)
            co = project_point(u_loc, v_loc, w_off)
            ring.append(bm.verts.new(co))
        rings.append(ring)

    # Connect radial rings
    for pi in range(len(rings) - 1):
        for s in range(n_ang):
            sn = (s + 1) % n_ang
            f = bm.faces.new((
                rings[pi][s],
                rings[pi][sn],
                rings[pi + 1][sn],
                rings[pi + 1][s],
            ))
            f.smooth = True

    # Cap back center (rings[0]) and front dome center (rings[-1]) with m x m pure quad grids
    def cap_blob_quads(outer_ring, w_center, flip=False):
        grid = [[None] * (m + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            grid[i][0] = outer_ring[i]
        for j in range(1, m + 1):
            grid[m][j] = outer_ring[m + j]
        for i in range(m - 1, -1, -1):
            grid[i][m] = outer_ring[2 * m + (m - i)]
        for j in range(m - 1, 0, -1):
            grid[0][j] = outer_ring[3 * m + (m - j)]

        for i in range(1, m):
            for j in range(1, m):
                su, sv = i / m, j / m
                p_b = grid[i][0].co
                p_t = grid[i][m].co
                p_l = grid[0][j].co
                p_r = grid[m][j].co
                p00 = grid[0][0].co
                p10 = grid[m][0].co
                p01 = grid[0][m].co
                p11 = grid[m][m].co
                co = (
                    (1.0 - sv) * p_b + sv * p_t
                    + (1.0 - su) * p_l + su * p_r
                    - (1.0 - su) * (1.0 - sv) * p00
                    - su * (1.0 - sv) * p10
                    - (1.0 - su) * sv * p01
                    - su * sv * p11
                )
                # Slight extra dome crown at center of front cap
                if w_center > 0:
                    crown = math.sin(math.pi * su) * math.sin(math.pi * sv)
                    co = co + nrm0 * (0.0012 * crown)
                grid[i][j] = bm.verts.new(co)

        for i in range(m):
            for j in range(m):
                verts = (grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1])
                if flip:
                    verts = tuple(reversed(verts))
                f = bm.faces.new(verts)
                f.smooth = True

    cap_blob_quads(rings[0], -embed, flip=True)
    cap_blob_quads(rings[-1], thickness, flip=False)


def build_splash_object(name, carton_obj, droplets_spec):
    """Build a named 3D splash object containing one or more conforming milk droplets."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(carton_obj, depsgraph)

    bm = bmesh.new()
    for d in droplets_spec:
        add_conforming_droplet_to_bmesh(
            bm=bm,
            bvh=bvh,
            center_probe=Vector(d["pos"]),
            face_hint_normal=Vector(d["hint_nrm"]),
            radius_fn=d["radius_fn"],
            thickness=d.get("thickness", 0.0095),
            embed=d.get("embed", 0.0022),
            n_ang=d.get("n_ang", 24),
            rot_deg=d.get("rot_deg", 0.0),
        )

    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_all_splashes(carton_obj):
    """
    Create all 4 named splash groups matching spec hierarchy & anh1.png / anh2.png:
      - Carton_Splash_FrontMain  (Front lower-right multi-lobed splash + small satellite dot)
      - Carton_Splash_FrontSmall (Front upper-left tilted oval droplet)
      - Carton_Splash_LeftGroup  (Left face 1 larger teardrop/pebble + 1 small dot)
      - Carton_Splash_BackGroup  (Back face right side of SAU: 1 medium oval + 1 small dot)
    """
    # 1. FrontMain: iconic puffy 4-lobed quatrefoil splash straddling #65B7EA / #27599B
    #    + tiny round satellite dot above-right (matching anh1.png & anh2.png)
    def front_main_lobe(theta):
        r = 0.068 * (
            1.0
            + 0.21 * math.cos(4.0 * (theta - 0.22))
            + 0.09 * math.cos(2.0 * (theta + 0.45))
            + 0.06 * math.sin(3.0 * (theta - 0.20))
        )
        return (r * 1.02, r * 1.00)

    splash_front_main = build_splash_object(
        "Carton_Splash_FrontMain",
        carton_obj,
        [
            {
                "pos": (0.165, -0.32, 0.425),
                "hint_nrm": (0.0, -1.0, 0.0),
                "radius_fn": front_main_lobe,
                "thickness": 0.0102,
                "n_ang": 32,
                "rot_deg": 8.0,
            },
            {
                "pos": (0.242, -0.32, 0.515),
                "hint_nrm": (0.0, -1.0, 0.0),
                "radius_fn": lambda t: (0.018, 0.016),
                "thickness": 0.0082,
                "n_ang": 16,
                "rot_deg": 0.0,
            },
        ],
    )

    # 2. FrontSmall: tilted oval droplet upper-left on Front (#3B9AD8 upper blue wave)
    splash_front_small = build_splash_object(
        "Carton_Splash_FrontSmall",
        carton_obj,
        [
            {
                "pos": (-0.215, -0.32, 0.815),
                "hint_nrm": (0.0, -1.0, 0.0),
                "radius_fn": lambda t: (
                    0.036 * (1.0 + 0.08 * math.cos(t)),
                    0.022 * (1.0 - 0.06 * math.sin(t)),
                ),
                "thickness": 0.0085,
                "n_ang": 20,
                "rot_deg": 24.0,
            },
        ],
    )

    # 3. LeftGroup: Left face (-X) inside #3B9AD8 upper blue wave (1 pebble/teardrop + 1 small dot)
    def left_pebble(theta):
        r = 0.044 * (1.0 + 0.16 * math.cos(2.0 * theta - 0.5) + 0.10 * math.sin(3.0 * theta))
        return (r * 1.05, r * 0.88)

    splash_left = build_splash_object(
        "Carton_Splash_LeftGroup",
        carton_obj,
        [
            {
                "pos": (-0.35, 0.075, 0.725),
                "hint_nrm": (-1.0, 0.0, 0.0),
                "radius_fn": left_pebble,
                "thickness": 0.0092,
                "n_ang": 24,
                "rot_deg": -12.0,
            },
            {
                "pos": (-0.35, -0.028, 0.690),
                "hint_nrm": (-1.0, 0.0, 0.0),
                "radius_fn": lambda t: (0.018, 0.015),
                "thickness": 0.0078,
                "n_ang": 16,
                "rot_deg": 10.0,
            },
        ],
    )

    # 4. BackGroup: Back face (+Y), right side of SAU view (-X side) inside #3B9AD8 upper wave
    splash_back = build_splash_object(
        "Carton_Splash_BackGroup",
        carton_obj,
        [
            {
                "pos": (-0.185, 0.32, 0.675),
                "hint_nrm": (0.0, 1.0, 0.0),
                "radius_fn": lambda t: (
                    0.042 * (1.0 + 0.10 * math.cos(t - 0.3)),
                    0.025 * (1.0 + 0.08 * math.sin(2.0 * t)),
                ),
                "thickness": 0.0088,
                "n_ang": 20,
                "rot_deg": 18.0,
            },
            {
                "pos": (-0.095, 0.32, 0.705),
                "hint_nrm": (0.0, 1.0, 0.0),
                "radius_fn": lambda t: (0.015, 0.013),
                "thickness": 0.0072,
                "n_ang": 16,
                "rot_deg": 0.0,
            },
        ],
    )

    return [splash_front_main, splash_front_small, splash_left, splash_back]


# ============================================================================
# STEP 5: PBR MATERIALS + FLAT VERIFICATION TOGGLE
# ============================================================================
def set_bsdf_input(bsdf, name, value):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def build_materials(flat_mode=False):
    """Create PBR materials matching exact sRGB HEX & roughness/clearcoat specs."""
    mats = {}

    # 1. Carton Body Material (2048x2048 sRGB Albedo + Roughness PNG)
    mat_body = bpy.data.materials.new("Mat_Carton_Body")
    nt = mat_body.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (500, 0)

    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.location = (-350, 180)
    img_albedo = bpy.data.images.load(OUT_ALBEDO, check_existing=True)
    img_albedo.colorspace_settings.name = "sRGB"
    img_albedo.pack()
    tex_albedo.image = img_albedo

    tex_rough = nt.nodes.new("ShaderNodeTexImage")
    tex_rough.location = (-350, -140)
    img_rough = bpy.data.images.load(OUT_ROUGHNESS, check_existing=True)
    img_rough.colorspace_settings.name = "Non-Color"
    img_rough.pack()
    tex_rough.image = img_rough

    if flat_mode:
        em = nt.nodes.new("ShaderNodeEmission")
        em.location = (200, 0)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(tex_albedo.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out_node.inputs["Surface"])
    else:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (120, 0)
        set_bsdf_input(bsdf, "Metallic", 0.0)
        set_bsdf_input(bsdf, "Coat Weight", 0.05)
        set_bsdf_input(bsdf, "Coat Roughness", 0.35)
        set_bsdf_input(bsdf, "Specular IOR Level", 0.32)
        nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tex_rough.outputs["Color"], bsdf.inputs["Roughness"])
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    mats["body"] = mat_body

    # Helper for solid sRGB PBR materials
    def make_solid_mat(mat_name, hex_color, roughness, coat_weight=0.0):
        mat = bpy.data.materials.new(mat_name)
        nt_s = mat.node_tree
        nt_s.nodes.clear()
        out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
        out_s.location = (400, 0)
        lin_col = hex_to_linear_rgba(hex_color)
        if flat_mode:
            em = nt_s.nodes.new("ShaderNodeEmission")
            em.location = (150, 0)
            em.inputs["Color"].default_value = lin_col
            em.inputs["Strength"].default_value = 1.0
            nt_s.links.new(em.outputs["Emission"], out_s.inputs["Surface"])
        else:
            bsdf = nt_s.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (100, 0)
            set_bsdf_input(bsdf, "Base Color", lin_col)
            set_bsdf_input(bsdf, "Metallic", 0.0)
            set_bsdf_input(bsdf, "Roughness", roughness)
            set_bsdf_input(bsdf, "Coat Weight", coat_weight)
            set_bsdf_input(bsdf, "Coat Roughness", 0.25)
            set_bsdf_input(bsdf, "Specular IOR Level", 0.35)
            nt_s.links.new(bsdf.outputs["BSDF"], out_s.inputs["Surface"])
        return mat

    mats["spout_outer"] = make_solid_mat(
        "Mat_Spout_Outer",
        PALETTE_HEX["spout_splash"],
        ROUGHNESS_SPEC["spout"],
        coat_weight=0.15,
    )
    mats["spout_inner"] = make_solid_mat(
        "Mat_Spout_Inner",
        PALETTE_HEX["cavity"],
        ROUGHNESS_SPEC["cavity"],
        coat_weight=0.0,
    )
    mats["splash"] = make_solid_mat(
        "Mat_MilkSplash",
        PALETTE_HEX["spout_splash"],
        ROUGHNESS_SPEC["splash"],
        coat_weight=0.45,
    )
    return mats


def set_flat_verification_mode(objects_map, enable=True):
    """Toggle between PBR Studio materials and Flat/Unlit HEX verification mode."""
    mats = build_materials(flat_mode=enable)
    objects_map["Carton_Body"].data.materials.clear()
    objects_map["Carton_Body"].data.materials.append(mats["body"])

    objects_map["Carton_Spout_Outer"].data.materials.clear()
    objects_map["Carton_Spout_Outer"].data.materials.append(mats["spout_outer"])

    objects_map["Carton_Spout_Inner"].data.materials.clear()
    objects_map["Carton_Spout_Inner"].data.materials.append(mats["spout_inner"])

    for k in (
        "Carton_Splash_FrontMain",
        "Carton_Splash_FrontSmall",
        "Carton_Splash_LeftGroup",
        "Carton_Splash_BackGroup",
    ):
        objects_map[k].data.materials.clear()
        objects_map[k].data.materials.append(mats["splash"])


# ============================================================================
# STEP 6: HIERARCHY, APPLY TRANSFORMS & AUTOMATED QA AUDIT
# ============================================================================
def assemble_hierarchy(carton_body, spout_outer, spout_inner, splashes):
    """Parent all 7 meshes cleanly under MilkCarton_Root at (0, 0, 0) with applied transforms."""
    root = bpy.data.objects.new("MilkCarton_Root", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.collection.objects.link(root)

    children = [carton_body, spout_outer, spout_inner] + splashes
    for obj in children:
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)
        obj.parent = root

    bpy.context.view_layer.update()
    return root, children


def run_qa_audit(root, children):
    """Run comprehensive automated QA checks matching spec Section 7."""
    print("\n" + "=" * 68)
    print("AUTOMATED QA AUDIT — StylizedMilkCarton_OpenSpout")
    print("=" * 68)

    expected_names = [
        "Carton_Body",
        "Carton_Spout_Outer",
        "Carton_Spout_Inner",
        "Carton_Splash_FrontMain",
        "Carton_Splash_FrontSmall",
        "Carton_Splash_LeftGroup",
        "Carton_Splash_BackGroup",
    ]
    actual_names = [c.name for c in root.children]
    assert set(actual_names) == set(expected_names), f"Hierarchy mismatch: {actual_names}"
    print(f"[PASS] Hierarchy: MilkCarton_Root -> {actual_names}")

    # Check transforms
    for o in [root] + children:
        assert o.location.length < 1e-6, f"{o.name} location not zero: {o.location}"
        assert Vector(o.rotation_euler).length < 1e-6, f"{o.name} rotation not zero"
        assert (o.scale - Vector((1, 1, 1))).length < 1e-6, f"{o.name} scale not 1"
    print("[PASS] Transforms: All objects Location=(0,0,0), Rotation=(0,0,0), Scale=(1,1,1)")

    # Check overall bounding box & floor contact
    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))
    body_obj = bpy.data.objects["Carton_Body"]
    for v in body_obj.data.vertices:
        p = body_obj.matrix_world @ v.co
        min_co.x = min(min_co.x, p.x)
        min_co.y = min(min_co.y, p.y)
        min_co.z = min(min_co.z, p.z)
        max_co.x = max(max_co.x, p.x)
        max_co.y = max(max_co.y, p.y)
        max_co.z = max(max_co.z, p.z)

    bw = max_co.x - min_co.x
    bd = max_co.y - min_co.y
    bh = max_co.z - min_co.z
    print(f"[INFO] Carton_Body Bounds: W(X)={bw:.4f}m, D(Y)={bd:.4f}m, H(Z)={bh:.4f}m")
    print(f"[INFO] Floor Contact: min_Z={min_co.z:.6f}m, max_Z={max_co.z:.4f}m")
    assert abs(min_co.z) < 1e-5, f"Bottom not touching Z=0.000: {min_co.z}"
    assert abs(bh - H) < 0.005, f"Height mismatch: {bh}"
    assert abs(bw - W) < 0.04, f"Width out of range: {bw}"
    assert abs(bd - D) < 0.04, f"Depth out of range: {bd}"
    print("[PASS] Floor Contact & Proportions: Flat at Z=0.0000m, dims within tolerance")

    # Mesh topology checks
    total_tris = 0
    total_ngons = 0
    total_non_manifold = 0
    total_zero_area = 0

    for obj in children:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        non_mf = sum(1 for e in bm.edges if not e.is_manifold)
        zero_a = sum(1 for f in bm.faces if f.calc_area() < 1e-9)
        total_tris += tris
        total_ngons += ngons
        total_non_manifold += non_mf
        total_zero_area += zero_a
        print(
            f"  - {obj.name:26s}: {tris:5d} tris | ngons={ngons} | non_manifold={non_mf} | zero_area={zero_a}"
        )
        bm.free()

    print(f"[INFO] Total Scene Polycount: {total_tris} triangles (Target: 8,000 - 16,000)")
    assert total_ngons == 0, f"Found {total_ngons} N-gons!"
    assert total_non_manifold == 0, f"Found {total_non_manifold} non-manifold edges!"
    assert total_zero_area == 0, f"Found {total_zero_area} zero-area faces!"
    assert 8000 <= total_tris <= 16000, f"Polycount {total_tris} outside 8,000-16,000 target!"
    print("[PASS] Topology: 0 N-gons, 0 non-manifold edges, 0 zero-area faces, polycount in budget")

    # Splash anti-Z-fighting & anti-floating BVH verification
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh_body = BVHTree.FromObject(body_obj, depsgraph)
    for name in (
        "Carton_Splash_FrontMain",
        "Carton_Splash_FrontSmall",
        "Carton_Splash_LeftGroup",
        "Carton_Splash_BackGroup",
    ):
        sp = bpy.data.objects[name]
        signed_dists = []
        for v in sp.data.vertices:
            p = sp.matrix_world @ v.co
            hit_loc, hit_nrm, _, dist = bvh_body.find_nearest(p)
            sign = 1.0 if (p - hit_loc).dot(hit_nrm) >= 0.0 else -1.0
            signed_dists.append(sign * dist)
        min_d = min(signed_dists)
        max_d = max(signed_dists)
        print(f"  - {name:26s}: embed={min_d*1000:+.2f}mm, raised={max_d*1000:+.2f}mm")
        assert min_d < -0.0005, f"{name} is floating (not embedded)!"
        assert 0.0055 <= max_d <= 0.0135, f"{name} protrusion {max_d:.4f}m out of spec!"
    print("[PASS] Splashes: All droplets embedded (~-2mm) and raised (+6..12mm), zero Z-fighting")
    print("=" * 68 + "\n")

    return {
        "total_tris": total_tris,
        "bounds": (bw, bd, bh),
        "min_z": min_co.z,
        "ngons": total_ngons,
        "non_manifold": total_non_manifold,
    }


# ============================================================================
# STEP 7: STUDIO LIGHTING, CAMERAS & PURE-WHITE PREVIEW RENDERING
# ============================================================================
def setup_studio_scene(flat_mode=False):
    """Configure neutral bright Studio lighting (Cycles CPU) with transparent pure-white background."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24 if not flat_mode else 8
    scene.cycles.use_denoising = not flat_mode
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3

    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    # Color management: Standard sRGB preserves exact HEX colors cleanly without filmic desaturation
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Clean neutral white world light (calibrated so PBR colors match sRGB HEX without blow-out)
    world = bpy.data.worlds.new("Studio_World")
    scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    w_bg = wnt.nodes.new("ShaderNodeBackground")
    w_bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    w_bg.inputs["Strength"].default_value = 0.56 if not flat_mode else 1.0
    wnt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    if not flat_mode:
        # Balanced neutral Studio Lights: clear 3D shading on gable creases & threads, zero harsh shadows
        def add_area_light(name, loc, target, energy, size):
            ld = bpy.data.lights.new(name, type="AREA")
            ld.energy = energy
            ld.color = (1.0, 1.0, 1.0)
            ld.size = size
            ld.shape = "DISK"
            lo = bpy.data.objects.new(name, ld)
            lo.location = loc
            direction = Vector(target) - Vector(loc)
            lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)
            return lo

        center = (0.0, 0.0, 0.76)
        add_area_light("Studio_Key",  ( 2.4, -2.5, 2.7), center, energy=52.0, size=3.4)
        add_area_light("Studio_Fill", (-2.8, -1.6, 1.5), center, energy=24.0, size=4.0)
        add_area_light("Studio_Back", (-0.6,  2.8, 2.2), center, energy=36.0, size=3.8)
        add_area_light("Studio_Bot",  ( 0.0, -1.0, -2.4), center, energy=20.0, size=4.0)


def create_camera(name, loc, target, fov_deg=35.0, ortho=False, ortho_scale=1.95):
    cam_data = bpy.data.cameras.new(name)
    if ortho:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens_unit = "FOV"
        cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0

    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = loc
    direction = Vector(target) - Vector(loc)
    # Handle near-vertical look directions (Bottom-Up / Top-Down) cleanly
    if abs(direction.normalized().z) > 0.99:
        up_axis = "Y" if direction.z < 0 else "-Y"
    else:
        up_axis = "Y"
    cam_obj.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler()
    bpy.context.collection.objects.link(cam_obj)
    return cam_obj


def render_to_rgb_on_white(cam_obj, res_x, res_y, tmp_path):
    """Render RGBA with transparent film and composite cleanly onto pure #FFFFFF."""
    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    # Load rendered PNG via Blender image API -> numpy RGBA -> composite on #FFFFFF
    img = bpy.data.images.load(tmp_path)
    px = np.empty(res_x * res_y * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)

    # Flip vertically (Blender pixels are bottom-to-top; PNG rows are top-to-bottom)
    arr = px.reshape((res_y, res_x, 4))[::-1, :, :]
    alpha = arr[:, :, 3:4]
    rgb_f = arr[:, :, :3] * alpha + 1.0 * (1.0 - alpha)
    # Blender stores image pixels in linear or sRGB depending on image colorspace;
    # loaded PNG in sRGB returns sRGB-encoded floats directly via foreach_get? Let's verify:
    # Actually Blender Image.pixels returns raw stored byte values / 255.0 (sRGB for 8-bit PNG)!
    rgb_u8 = np.clip(np.rint(rgb_f * 255.0), 0, 255).astype(np.uint8)
    rgba_u8 = np.empty((res_y, res_x, 4), dtype=np.uint8)
    rgba_u8[:, :, :3] = rgb_u8
    rgba_u8[:, :, 3] = 255
    return rgba_u8


# Minimal crisp 5x7 pixel bitmap font for clean turnaround labels (ASCII)
FONT_5X7 = {
    "A": ["01110","10001","10001","11111","10001","10001","10001"],
    "B": ["11110","10001","10001","11110","10001","10001","11110"],
    "C": ["01110","10001","10000","10000","10000","10001","01110"],
    "D": ["11100","10010","10001","10001","10001","10010","11100"],
    "E": ["11111","10000","10000","11110","10000","10000","11111"],
    "F": ["11111","10000","10000","11110","10000","10000","10000"],
    "G": ["01110","10001","10000","10111","10001","10001","01110"],
    "H": ["10001","10001","10001","11111","10001","10001","10001"],
    "I": ["01110","00100","00100","00100","00100","00100","01110"],
    "K": ["10001","10010","10100","11000","10100","10010","10001"],
    "L": ["10000","10000","10000","10000","10000","10000","11111"],
    "M": ["10001","11011","10101","10101","10001","10001","10001"],
    "N": ["10001","11001","10101","10011","10001","10001","10001"],
    "O": ["01110","10001","10001","10001","10001","10001","01110"],
    "P": ["11110","10001","10001","11110","10000","10000","10000"],
    "Q": ["01110","10001","10001","10001","10101","10010","01101"],
    "R": ["11110","10001","10001","11110","10100","10010","10001"],
    "S": ["01111","10000","10000","01110","00001","00001","11110"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    "U": ["10001","10001","10001","10001","10001","10001","01110"],
    "W": ["10001","10001","10001","10101","10101","11011","10001"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "2": ["01110","10001","00001","00110","01000","10000","11111"],
    "3": ["11110","00001","00001","01110","00001","00001","11110"],
    "4": ["00010","00110","01010","10010","11111","00010","00010"],
    "/": ["00001","00010","00010","00100","01000","01000","10000"],
    "-": ["00000","00000","00000","11111","00000","00000","00000"],
    "(": ["00010","00100","01000","01000","01000","00100","00010"],
    ")": ["01000","00100","00010","00010","00010","00100","01000"],
    " ": ["00000","00000","00000","00000","00000","00000","00000"],
}


def draw_label_centered(canvas, text, cx, cy, scale=4, color=(30, 35, 42)):
    ch_w = 5 * scale
    gap = 2 * scale
    total_w = len(text) * ch_w + max(0, len(text) - 1) * gap
    x0 = int(cx - total_w // 2)
    y0 = int(cy - (7 * scale) // 2)
    h_img, w_img = canvas.shape[:2]

    for idx, ch in enumerate(text.upper()):
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        gx = x0 + idx * (ch_w + gap)
        for r in range(7):
            for c in range(5):
                if glyph[r][c] == "1":
                    py0 = max(0, y0 + r * scale)
                    py1 = min(h_img, y0 + (r + 1) * scale)
                    px0 = max(0, gx + c * scale)
                    px1 = min(w_img, gx + (c + 1) * scale)
                    canvas[py0:py1, px0:px1, :3] = color


def render_previews():
    """Render preview_3_4.png (1200x1200) and preview_turnaround.png (2400x1600 2x3 grid)."""
    center = (0.0, 0.0, 0.76)
    tmp_path = os.path.join(SCRIPT_DIR, "_tmp_render.png")

    # Hero 3/4 camera matching anh1.png 3/4 & anh2.png (looking at Front + Left side with 2 splashes!)
    # In Blender Z-Up: Front = -Y, Left = -X -> camera at (-X, -Y, +Z) shows Front + Left!
    cam_3_4_hero = create_camera(
        "Cam_3_4",
        loc=(-1.85, -2.42, 1.42),
        target=(0.0, 0.0, 0.74),
        fov_deg=35.0,
    )

    # 6 Turnaround cameras matching anh1.png layout with generous margin above labels:
    # Row 0: FRONT, BACK, 1/2 (SIDE = Left -X so spout is on right!)
    # Row 1: 3/4 (THREE-QUARTER), BOTTOM-UP, TOP-DOWN
    cam_front = create_camera("Cam_Front", loc=(0.0, -3.75, 0.70), target=(0.0, 0.0, 0.68), fov_deg=32.0)
    cam_back  = create_camera("Cam_Back",  loc=(0.0,  3.75, 0.70), target=(0.0, 0.0, 0.68), fov_deg=32.0)
    cam_side  = create_camera("Cam_Side",  loc=(-3.75, 0.0, 0.70), target=(0.0, 0.0, 0.68), fov_deg=32.0)
    cam_3_4_t = create_camera("Cam_3_4_Grid", loc=(-2.05, -2.70, 1.46), target=(0.0, 0.0, 0.68), fov_deg=34.0)
    cam_bot   = create_camera("Cam_BottomUp", loc=(0.0, -2.35, -1.75), target=(0.0, 0.0, 0.50), fov_deg=34.0)
    cam_top   = create_camera("Cam_TopDown",  loc=(0.0, -0.68,  3.60), target=(0.0, -0.02, 0.76), fov_deg=32.0)

    # 1. Render preview_3_4.png (1200x1200 >= 1024x1024)
    print("[RENDER] Rendering preview_3_4.png (1200x1200)...")
    hero_rgba = render_to_rgb_on_white(cam_3_4_hero, 1200, 1200, tmp_path)
    write_png_rgba(OUT_PREVIEW_3_4, hero_rgba)

    # 2. Render 6 panels (800x800 each) -> composite into 2400x1600 2x3 grid
    panels = [
        ("FRONT",          cam_front),
        ("BACK",           cam_back),
        ("1/2 (SIDE)",     cam_side),
        ("3/4",            cam_3_4_t),
        ("BOTTOM-UP",      cam_bot),
        ("TOP-DOWN",       cam_top),
    ]
    pw, ph = 800, 800
    grid = np.full((ph * 2, pw * 3, 4), 255, dtype=np.uint8)

    for idx, (label, cam) in enumerate(panels):
        print(f"[RENDER] Turnaround panel {idx+1}/6: {label}...")
        tile = render_to_rgb_on_white(cam, pw, ph, tmp_path)
        r = idx // 3
        c = idx % 3
        grid[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw, :] = tile
        draw_label_centered(grid, label, c * pw + pw // 2, (r + 1) * ph - 38, scale=4)

    write_png_rgba(OUT_PREVIEW_TURNAROUND, grid)

    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    print(f"[RENDER] Saved {OUT_PREVIEW_3_4} & {OUT_PREVIEW_TURNAROUND}")

    # Set default active camera to Cam_3_4 for .blend convenience
    bpy.context.scene.camera = cam_3_4_hero
    return cam_3_4_hero


# ============================================================================
# STEP 8: EXPORT .BLEND & .GLB (glTF 2.0 +Y UP, EMBEDDED PNG)
# ============================================================================
def export_assets(root, children):
    """Save clean .blend and export glTF 2.0 .glb (+Y Up, embedded PNG textures)."""
    # Pack all external textures into .blend
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[SAVE] Saved {OUT_BLEND}")

    # Select only MilkCarton_Root and its 7 children for clean .glb export (exclude cameras/lights)
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    for c in children:
        c.select_set(True)
    bpy.context.view_layer.objects.active = root

    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    print(f"[EXPORT] Exported {OUT_GLB} (glTF 2.0, +Y Up, embedded PNG)")


# ============================================================================
# MAIN PIPELINE ENTRYPOINT
# ============================================================================
def main():
    # Start from a completely clean Blender scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Synthesize seamless 2048x2048 Albedo + Roughness PNGs
    generate_textures()

    # 2. Build Carton_Body (UV-first, then smooth waist pinch, pure quad, flat Z=0.000 base)
    carton_body = build_carton_body()

    # 3. Build Open Helical Threaded Spout (Outer + Inner Cavity) flush on Front roof
    roof_frame, hit_loc, normal = compute_front_roof_frame(carton_body)
    print(f"[SPOUT] Roof anchor=({hit_loc.x:.3f}, {hit_loc.y:.3f}, {hit_loc.z:.3f}), normal=({normal.x:.3f}, {normal.y:.3f}, {normal.z:.3f})")
    spout_outer, spout_inner = build_open_spout(roof_frame)

    # 4. Build 4 Conforming 3D Milk Splash Groups
    splashes = build_all_splashes(carton_body)

    # 5. Assemble Hierarchy & Apply Transforms
    root, children = assemble_hierarchy(carton_body, spout_outer, spout_inner, splashes)
    objects_map = {c.name: c for c in children}

    # 6. Assign PBR Materials (or Flat mode if --flat requested)
    set_flat_verification_mode(objects_map, enable=FLAT_MODE_ARG)

    # 7. Run Automated QA Audit
    run_qa_audit(root, children)

    # 8. Setup Studio Lighting & Cameras
    setup_studio_scene(flat_mode=FLAT_MODE_ARG)

    # 9. Render Previews (preview_3_4.png & preview_turnaround.png)
    cam_3_4 = render_previews()

    # 10. If not already in --flat mode, save .blend & export .glb with PBR materials,
    #     and also render a quick flat HEX verification image for color QA!
    if not FLAT_MODE_ARG:
        export_assets(root, children)

        # Quick flat HEX verification pass (does not overwrite .blend/.glb!)
        print("[QA] Rendering flat HEX verification pass...")
        set_flat_verification_mode(objects_map, enable=True)
        bpy.context.scene.cycles.samples = 8
        bpy.context.scene.cycles.use_denoising = False
        tmp_flat = os.path.join(SCRIPT_DIR, "_tmp_flat.png")
        flat_rgba = render_to_rgb_on_white(cam_3_4, 1024, 1024, tmp_flat)
        write_png_rgba(OUT_PREVIEW_FLAT, flat_rgba)
        if os.path.exists(tmp_flat):
            os.remove(tmp_flat)
        print(f"[QA] Saved {OUT_PREVIEW_FLAT}")


if __name__ == "__main__":
    main()
