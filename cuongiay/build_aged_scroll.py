"""
build_aged_scroll.py
====================
Blender 5.3+ Python (bpy) procedural pipeline to generate:
  PROP_SCROLL_AGED_TIED_01 — "Cuộn Giấy Cũ Rách Thẳng Có Dây Cột"

Outputs (in the same directory as this script):
  - scroll_outer_paper_2048.png   (Lossless 2048x2048 sRGB UV texture, 32px padding)
  - aged_scroll.blend             (Clean Blender file with hierarchy & packed texture)
  - aged_scroll.glb               (glTF 2.0 +Y Up, KHR_materials_unlit, lossless PNG)
  - preview_3_4.png               (1200x1200 crisp 3/4 hero render, #FFFFFF bg)
  - preview_turnaround.png        (2400x1600 2x3 turnaround sheet with Vietnamese labels)

Run headless:
  blender --background --python build_aged_scroll.py
"""

import math
import os
import struct
import zlib
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree


# ==============================================================================
# 1. CONSTANTS & SPECIFICATION PARAMETERS
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUT_TEX_PNG = os.path.join(SCRIPT_DIR, "scroll_outer_paper_2048.png")
OUT_BLEND = os.path.join(SCRIPT_DIR, "aged_scroll.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "aged_scroll.glb")
OUT_PREVIEW_3_4 = os.path.join(SCRIPT_DIR, "preview_3_4.png")
OUT_PREVIEW_TURNAROUND = os.path.join(SCRIPT_DIR, "preview_turnaround.png")

# Official Flat Unlit Palette (sRGB HEX)
HEX_OUTER_PAPER = "#EEDBA6"   # (238, 219, 166)
HEX_AGE_STAINS = "#D7BD83"    # (215, 189, 131)
HEX_INNER_EDGES = "#AE8D5A"   # (174, 141, 90)
HEX_TWINE_CORD = "#68482B"    # (104, 72, 43)

# Physical dimensions (1 unit = 1m)
SCROLL_LENGTH = 1.30          # X in [-0.65, +0.65]
HALF_LENGTH = SCROLL_LENGTH * 0.5
R_OUTER_MAX = 0.250           # Outer diameter = 0.50m
R_INNER_START = 0.095         # Innermost outer-surface radius -> hollow void dia ~0.166m (~33%)
R_MID_TURN = 0.222            # Radius 1 full turn inside outer lip (snug circular wrap + open core)
SHELL_THICKNESS = 0.012       # 12mm solid manifold paper thickness
SPIRAL_TURNS = 1.85           # ~1.85 loose turns
WAIST_PINCH = 0.042           # ~4.2% gentle waist pinch around X = 0
SEGS_PER_TURN = 48            # 48 segments/turn

# Twine Cord parameters (1 thick cord ~0.032m, >= +0.003m clearance)
TWINE_CLEARANCE = 0.004       # +4mm strict gap above paper outer surface
TWINE_HALF_WIDTH_X = 0.016    # 0.032m total width along X
TWINE_HALF_THICK_R = 0.011    # 0.022m radial thickness
TWINE_LOOP_SEGS = 32
TWINE_RADIAL_SEGS = 12

# UV texture resolution & padding
TEX_SIZE = 2048
UV_PAD_PX = 32                # >= 16px UV padding on all 4 sides
UV_MIN = UV_PAD_PX / TEX_SIZE
UV_MAX = 1.0 - UV_MIN

# Straight V-tears specification (angle_deg on outer wrap, depth_m, half_angle_deg)
# Angle 0 deg = Front (-Y in Blender / +Z in glTF), CCW when viewed from -X (+Z = +90 deg)
TEARS_NEG_X = [
    (-32.0, 0.140, 2.7),   # Lower-front: visible in 1/2, 3/4, CHÍNH DIỆN
    (36.0,  0.115, 2.4),   # Upper-front: visible in 3/4, TRÊN XUỐNG, 1/2
    (142.0, 0.095, 2.5),   # Upper-back:  visible in TRÊN XUỐNG, CHÍNH DIỆN
    (-118.0, 0.125, 2.7),  # Bottom:      visible in DƯỚI LÊN, 3/4, CHÍNH DIỆN
]

TEARS_POS_X = [
    (26.0,   0.130, 2.5),  # Upper-front: visible in 1/2, 3/4, SAU
    (-44.0,  0.105, 2.4),  # Lower-front: visible in 1/2, 3/4, DƯỚI LÊN
    (132.0,  0.095, 2.5),  # Upper-back:  visible in TRÊN XUỐNG, SAU
    (-132.0, 0.130, 2.7),  # Bottom-back: visible in DƯỚI LÊN, SAU
]


# ==============================================================================
# 2. COLOR CONVERSION & LOSSLESS PNG UTILITIES
# ==============================================================================
def hex_to_srgb_tuple(hex_str: str):
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def srgb_channel_to_linear(c: float) -> float:
    """Exact IEC 61966-2-1 sRGB (0..1) -> Linear RGB (0..1)."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str):
    r, g, b = hex_to_srgb_tuple(hex_str)
    return (
        srgb_channel_to_linear(r / 255.0),
        srgb_channel_to_linear(g / 255.0),
        srgb_channel_to_linear(b / 255.0),
        1.0,
    )


def write_png_rgb_lossless(filepath: str, img_rgb_u8: np.ndarray):
    """Write an 8-bit lossless sRGB PNG from a (H, W, 3) uint8 numpy array (top-to-bottom)."""
    h, w, c = img_rgb_u8.shape
    assert c == 3 and img_rgb_u8.dtype == np.uint8

    def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    # Filter byte 0 (None) prepended to each scanline
    raw = np.zeros((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 1:] = img_rgb_u8.reshape(h, w * 3)
    compressed = zlib.compress(raw.tobytes(), level=6)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit Truecolor RGB
    # sRGB chunk (intent 0 = Perceptual) so readers interpret exact sRGB
    srgb_chunk = png_chunk(b"sRGB", b"\x00")

    with open(filepath, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(png_chunk(b"IHDR", ihdr))
        f.write(srgb_chunk)
        f.write(png_chunk(b"IDAT", compressed))
        f.write(png_chunk(b"IEND", b""))


# ==============================================================================
# 3. SPIRAL & SCROLL PROFILE MATH
# ==============================================================================
def waist_scale(x: float) -> float:
    """Smooth ~4.2% waist pinch at x=0, returning cleanly to 1.0 at x=±HALF_LENGTH."""
    t = max(-1.0, min(1.0, x / HALF_LENGTH))
    pinch_bell = (0.5 * (1.0 + math.cos(math.pi * t))) ** 1.15
    return 1.0 - WAIST_PINCH * pinch_bell


def spiral_theta(u: float) -> float:
    """
    u in [0, 1]: 0 = innermost tip, 1 = outermost overlap lip at theta = 0 (-Y front).
    Positive theta rotates CCW when viewed from -X (0 = -Y right, +90 = +Z top).
    """
    return (u - 1.0) * (2.0 * math.pi * SPIRAL_TURNS)


def spiral_u_from_outer_angle_deg(angle_deg: float) -> float:
    """
    Map an angle on the outermost 360-deg wrap (angle_deg in (-360, 0] or (-180, 180])
    to parameter u in [1 - 1/SPIRAL_TURNS, 1].
    """
    # Wrap to (-360, 0] so 0 deg is u=1.0 and -360 deg is 1 turn inward
    a = angle_deg % 360.0
    if a > 0.0:
        a -= 360.0
    return 1.0 + (a / 360.0) / SPIRAL_TURNS


def spiral_r_outer(u: float) -> float:
    """
    Smooth C1 cubic-blended outer surface radius at end (x = ±HALF_LENGTH):
      - u = 0.0 (innermost tip): R_INNER_START (0.095m -> void dia ~0.166m)
      - u = 1 - 1/1.85 (~0.4595, 1 turn under outer lip): R_MID_TURN (0.214m)
      - u = 1.0 (outermost overlap lip): R_OUTER_MAX (0.250m)
    Keeps the outer perimeter round for a snug twine fit while opening crisp spiral rings inside.
    """
    # Fit smooth power/quadratic blend passing through (0, R_in), (u_m, R_mid), (1, R_out)
    u_m = 1.0 - 1.0 / SPIRAL_TURNS
    # Solve r(u) = R_out - (R_out - R_in) * (1 - u)^p  at u = u_m
    ratio = (R_OUTER_MAX - R_MID_TURN) / (R_OUTER_MAX - R_INNER_START)
    p = math.log(ratio) / math.log(1.0 - u_m)
    return R_OUTER_MAX - (R_OUTER_MAX - R_INNER_START) * ((1.0 - u) ** p)


def spiral_dr_du(u: float) -> float:
    u_m = 1.0 - 1.0 / SPIRAL_TURNS
    ratio = (R_OUTER_MAX - R_MID_TURN) / (R_OUTER_MAX - R_INNER_START)
    p = math.log(ratio) / math.log(1.0 - u_m)
    return (R_OUTER_MAX - R_INNER_START) * p * ((1.0 - u) ** (p - 1.0))


def spiral_point_and_normal(u: float, scale_r: float = 1.0):
    """
    Return ((y, z), (ny, nz)) in Blender cross-section plane for outer surface.
    Outward normal points away from scroll axis, perpendicular to spiral tangent.
    """
    th = spiral_theta(u)
    r = spiral_r_outer(u) * scale_r
    dr = spiral_dr_du(u) * scale_r
    dth = 2.0 * math.pi * SPIRAL_TURNS

    ct = math.cos(th)
    st = math.sin(th)
    y = -r * ct
    z = r * st

    # Tangent dP/du
    ty = -(dr * ct - r * st * dth)
    tz = dr * st + r * ct * dth
    tlen = math.hypot(ty, tz)
    ty /= tlen
    tz /= tlen

    # Outward normal: since curve winds CCW in (right=-Y, up=+Z),
    # in standard (y, z) where right is -y, outward radial is (-ct, st).
    # Rotate tangent by 90 deg and align with (-ct, st).
    ny, nz = tz, -ty
    if ny * (-ct) + nz * st < 0.0:
        ny, nz = -ny, -nz
    return (y, z), (ny, nz)


def precompute_spiral_arclength(samples: int = 2000):
    """Return (u_table, s_norm_table) for distortion-free UV mapping along spiral arc length."""
    us = np.linspace(0.0, 1.0, samples)
    pts = np.zeros((samples, 2), dtype=np.float64)
    for i, u in enumerate(us):
        (y, z), _ = spiral_point_and_normal(float(u), 1.0)
        pts[i, 0] = y
        pts[i, 1] = z
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    cum /= cum[-1]
    return us, cum


# ==============================================================================
# 4. PROCEDURAL 2048x2048 UV TEXTURE GENERATOR (HARD-EDGED AGE STAINS)
# ==============================================================================
def generate_age_stain_texture(filepath: str, u_table, s_table):
    """
    Generate a crisp 2048x2048 lossless sRGB PNG with flat #EEDBA6 paper base
    and sharp curved flat #D7BD83 age-stain patches (no gradients, no noise).
    UV island sits in [UV_MIN, UV_MAX]^2 with 32px bleed padding all around.
    """
    print(f"[Texture] Generating {TEX_SIZE}x{TEX_SIZE} lossless PNG with {UV_PAD_PX}px padding...")

    # Map pixel grid directly to logical scroll coordinates (xn, vn)
    # where xn in [0, 1] maps to x in [-HALF_LENGTH, +HALF_LENGTH] inside the UV island,
    # and extends naturally into the 32px padding zone outside [0, 1]!
    lin_u = np.linspace(0.0, 1.0, TEX_SIZE, dtype=np.float32)
    # Note: PNG row 0 is top (V = 1.0 in Blender UV), row H-1 is bottom (V = 0.0)
    lin_v = np.linspace(1.0, 0.0, TEX_SIZE, dtype=np.float32)

    uv_span = UV_MAX - UV_MIN
    xn_1d = (lin_u - UV_MIN) / uv_span   # 0 at -X rim, 1 at +X rim
    sn_1d = (lin_v - UV_MIN) / uv_span   # 0 at inner tip u=0, 1 at outer lip u=1

    XN, SN = np.meshgrid(xn_1d, sn_1d)

    # Convert spiral arc-length coordinate SN back to approximate angle (radians)
    # on the outer wrap for natural continuous staining across views
    u_outer_start = 1.0 - 1.0 / SPIRAL_TURNS
    s_outer_start = float(np.interp(u_outer_start, u_table, s_table))
    # Phase along outer wrap: 0 at u=u_outer_start (-360 deg), 2*pi at u=1.0 (0 deg)
    phi = ((SN - s_outer_start) / max(1e-6, (1.0 - s_outer_start))) * (2.0 * math.pi)

    # Signed Distance Field (negative = inside age stain #D7BD83, positive = base #EEDBA6)
    # Measured in normalized UV units; 1 pixel = 1 / TEX_SIZE
    sdf = np.full((TEX_SIZE, TEX_SIZE), 10.0, dtype=np.float32)

    def union_sdf(a, b):
        return np.minimum(a, b)

    def smooth_union(a, b, k=0.015):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
        return b * (1.0 - h) + a * h - k * h * (1.0 - h)

    # --- A. Left (-X) end scalloped organic stain bands (refined to match anh1.png & anh 2.png) ---
    # Stronger organic lobes near corners/tears; lighter & cleaner in the mid-underside (-90 deg)
    left_depth = (
        0.070
        + 0.042 * np.sin(phi * 1.0 - 0.55)
        + 0.038 * np.cos(phi * 2.0 + 0.45)
        + 0.024 * np.sin(phi * 3.0 - 1.05)
        + 0.014 * np.cos(phi * 5.0 + 0.35)
    )
    left_depth = np.clip(left_depth, 0.015, 0.165)
    left_gate = 0.028 * np.sin(phi * 2.0 + 1.9) + 0.018 * np.cos(phi * 4.0 - 0.3)
    d_left = XN - (left_depth + left_gate)
    sdf = union_sdf(sdf, d_left)

    # --- B. Right (+X) end scalloped organic stain bands ---
    right_depth = (
        0.075
        + 0.045 * np.cos(phi * 1.0 + 0.40)
        + 0.036 * np.sin(phi * 2.0 - 0.75)
        + 0.022 * np.cos(phi * 3.0 + 1.20)
        + 0.014 * np.sin(phi * 5.0 - 0.65)
    )
    right_depth = np.clip(right_depth, 0.015, 0.175)
    right_gate = 0.028 * np.cos(phi * 2.0 - 1.5) + 0.016 * np.sin(phi * 4.0 + 0.5)
    d_right = (1.0 - XN) - (right_depth + right_gate)
    sdf = union_sdf(sdf, d_right)

    # --- C. Tear-hugging curved stain halos around every V-tear ---
    def add_ellipse_blob(cx, cs, rx, rs, rot=0.0, wobble_amp=0.0, wobble_freq=3.0, smooth_k=0.015):
        nonlocal sdf
        dx = XN - cx
        ds = SN - cs
        cr = math.cos(rot)
        sr = math.sin(rot)
        lx = dx * cr + ds * sr
        ls = -dx * sr + ds * cr
        ang = np.arctan2(ls, lx + 1e-8)
        r_mod = 1.0 + wobble_amp * np.sin(wobble_freq * ang + 0.7)
        q = np.hypot(lx / (rx * r_mod), ls / (rs * r_mod))
        d_blob = (q - 1.0) * min(rx, rs)
        sdf = smooth_union(sdf, d_blob, k=smooth_k)

    for angle_deg, depth_m, _ in TEARS_NEG_X:
        u_t = spiral_u_from_outer_angle_deg(angle_deg)
        s_t = float(np.interp(u_t, u_table, s_table))
        d_norm = depth_m / SCROLL_LENGTH
        add_ellipse_blob(
            cx=d_norm * 0.58,
            cs=s_t + 0.010,
            rx=d_norm * 0.85,
            rs=0.032,
            rot=0.20,
            wobble_amp=0.14,
            wobble_freq=3.0,
            smooth_k=0.012,
        )

    for angle_deg, depth_m, _ in TEARS_POS_X:
        u_t = spiral_u_from_outer_angle_deg(angle_deg)
        s_t = float(np.interp(u_t, u_table, s_table))
        d_norm = depth_m / SCROLL_LENGTH
        add_ellipse_blob(
            cx=1.0 - d_norm * 0.58,
            cs=s_t - 0.008,
            rx=d_norm * 0.85,
            rs=0.034,
            rot=-0.18,
            wobble_amp=0.14,
            wobble_freq=3.0,
            smooth_k=0.012,
        )

    # --- D. Lower-front edge organic stain accents & small spots (like anh1.png & anh 2.png) ---
    u_low_front = spiral_u_from_outer_angle_deg(-62.0)
    s_low_front = float(np.interp(u_low_front, u_table, s_table))
    add_ellipse_blob(0.20, s_low_front, 0.11, 0.032, rot=0.08, wobble_amp=0.18, wobble_freq=3.0, smooth_k=0.014)
    add_ellipse_blob(0.80, s_low_front + 0.012, 0.11, 0.032, rot=-0.10, wobble_amp=0.16, wobble_freq=3.0, smooth_k=0.014)

    # Upper-front subtle corner stains (visible in 3/4 & TRÊN XUỐNG)
    u_top_front = spiral_u_from_outer_angle_deg(45.0)
    s_top_front = float(np.interp(u_top_front, u_table, s_table))
    add_ellipse_blob(0.17, s_top_front, 0.080, 0.026, rot=-0.10, wobble_amp=0.16, wobble_freq=3.0, smooth_k=0.010)
    add_ellipse_blob(0.84, s_top_front - 0.014, 0.085, 0.028, rot=0.12, wobble_amp=0.16, wobble_freq=4.0, smooth_k=0.010)

    # Delicate small isolated organic spots on outer front body (matching anh 2.png mid-body)
    u_spot1 = spiral_u_from_outer_angle_deg(-34.0)
    s_spot1 = float(np.interp(u_spot1, u_table, s_table))
    add_ellipse_blob(0.35, s_spot1, 0.018, 0.012, rot=0.35, wobble_amp=0.14, wobble_freq=3.0, smooth_k=0.004)
    add_ellipse_blob(0.65, s_spot1 - 0.018, 0.015, 0.010, rot=-0.25, wobble_amp=0.12, wobble_freq=3.0, smooth_k=0.004)
    u_spot2 = spiral_u_from_outer_angle_deg(22.0)
    s_spot2 = float(np.interp(u_spot2, u_table, s_table))
    add_ellipse_blob(0.41, s_spot2, 0.014, 0.009, rot=0.20, wobble_amp=0.12, wobble_freq=3.0, smooth_k=0.004)

    # Subtle stain near the outer overlap lip (u -> 1.0) at both ends
    add_ellipse_blob(0.11, 0.985, 0.085, 0.022, rot=0.05, wobble_amp=0.14, wobble_freq=3.0, smooth_k=0.010)
    add_ellipse_blob(0.89, 0.985, 0.090, 0.024, rot=-0.05, wobble_amp=0.14, wobble_freq=3.0, smooth_k=0.010)

    # --- E. Crisp Anti-Aliased Coverage (1.5 px edge, 100% flat interiors) ---
    px_size = 1.0 / TEX_SIZE
    aa_width = 1.5 * px_size
    mask = np.clip(0.5 - sdf / aa_width, 0.0, 1.0)

    c_base = np.array(hex_to_srgb_tuple(HEX_OUTER_PAPER), dtype=np.float32)
    c_stain = np.array(hex_to_srgb_tuple(HEX_AGE_STAINS), dtype=np.float32)

    img_f = c_base[None, None, :] * (1.0 - mask[:, :, None]) + c_stain[None, None, :] * mask[:, :, None]
    img_u8 = np.clip(np.rint(img_f), 0, 255).astype(np.uint8)

    write_png_rgb_lossless(filepath, img_u8)
    stain_pct = float(np.mean(mask > 0.5) * 100.0)
    print(f"[Texture] Saved {filepath} (stain coverage: {stain_pct:.1f}%)")


# ==============================================================================
# 5. SCROLL PAPER MESH BUILDER (WATERTIGHT -> VERIFIED -> SPLIT BY MATERIAL)
# ==============================================================================
def build_u_samples():
    """
    Build monotonically increasing u values in [0, 1] combining ~48 segs/turn
    with exact tear rim & tear tip columns so V-tears are razor-sharp straight cuts.
    """
    n_base = int(round(SPIRAL_TURNS * SEGS_PER_TURN))
    base_us = list(np.linspace(0.0, 1.0, n_base + 1))

    # Collect tear specs in u-space
    neg_tears_u = []
    for angle_deg, depth_m, half_deg in TEARS_NEG_X:
        uc = spiral_u_from_outer_angle_deg(angle_deg)
        du = (half_deg / 360.0) / SPIRAL_TURNS
        neg_tears_u.append((uc, du, depth_m))

    pos_tears_u = []
    for angle_deg, depth_m, half_deg in TEARS_POS_X:
        uc = spiral_u_from_outer_angle_deg(angle_deg)
        du = (half_deg / 360.0) / SPIRAL_TURNS
        pos_tears_u.append((uc, du, depth_m))

    all_tears = neg_tears_u + pos_tears_u

    # Remove base samples too close to any tear triad to keep triangle count tight and clean
    filtered = []
    for u in base_us:
        keep = True
        for uc, du, _ in all_tears:
            if abs(u - uc) < du * 1.35 and u not in (0.0, 1.0):
                keep = False
                break
        if keep:
            filtered.append(u)

    # Insert exact tear triads (left rim, tip, right rim)
    for uc, du, _ in all_tears:
        filtered.extend([max(0.002, uc - du), uc, min(0.998, uc + du)])

    filtered.sort()
    # Deduplicate any nearly identical u values
    u_list = [filtered[0]]
    for u in filtered[1:]:
        if u - u_list[-1] > 1e-4:
            u_list.append(u)
    if u_list[-1] < 1.0:
        u_list[-1] = 1.0

    # Evaluate exact tear inset depth at each u sample for -X and +X ends
    def tear_depth_at(u_val, tears_u):
        d = 0.0
        for uc, du, depth_m in tears_u:
            dist = abs(u_val - uc)
            if dist < du:
                d = max(d, depth_m * (1.0 - dist / du))
        return d

    neg_depths = [tear_depth_at(u, neg_tears_u) for u in u_list]
    pos_depths = [tear_depth_at(u, pos_tears_u) for u in u_list]
    return u_list, neg_depths, pos_depths


def build_paper_meshes(u_table, s_table, mat_outer, mat_inner):
    """
    Construct a 100% closed watertight manifold 2-layer spiral scroll shell with
    real geometric V-tears at both ends, verify watertightness & positive volume,
    then cleanly separate into Scroll_OuterPaper and Scroll_InnerAndEdges with
    exact shared boundary vertices and crisp hard cut edges.
    """
    u_list, neg_depths, pos_depths = build_u_samples()
    nu = len(u_list)

    # 6 segments along X (7 longitudinal rings): keeps X=0 planar & smooth 4% waist
    # Normalized base stations in [-1, 1]
    x_stations = [-1.0, -0.66, -0.32, 0.0, 0.32, 0.66, 1.0]
    nx = len(x_stations)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    outer_verts = [[None] * nx for _ in range(nu)]
    inner_verts = [[None] * nx for _ in range(nu)]
    x_coords = [[0.0] * nx for _ in range(nu)]
    s_coords = [float(np.interp(u, u_table, s_table)) for u in u_list]

    for i, u in enumerate(u_list):
        d_neg = neg_depths[i]
        d_pos = pos_depths[i]

        for j, st in enumerate(x_stations):
            # Pull -X rim inward by d_neg, smoothly fading out before X=0
            # Pull +X rim inward by d_pos, smoothly fading out before X=0
            x_base = st * HALF_LENGTH
            if j == 0:
                x = -HALF_LENGTH + d_neg
            elif j == 1:
                x = x_base + 0.32 * d_neg
            elif j == nx - 2:
                x = x_base - 0.32 * d_pos
            elif j == nx - 1:
                x = HALF_LENGTH - d_pos
            else:
                x = x_base

            x_coords[i][j] = x
            sc = waist_scale(x)
            (oy, oz), (ny, nz) = spiral_point_and_normal(u, sc)

            # Inner wall offset strictly inward along normal by SHELL_THICKNESS
            iy = oy - ny * SHELL_THICKNESS
            iz = oz - nz * SHELL_THICKNESS

            outer_verts[i][j] = bm.verts.new((x, oy, oz))
            inner_verts[i][j] = bm.verts.new((x, iy, iz))

    bm.verts.ensure_lookup_table()

    # Face tags: 0 = OuterPaper, 1 = InnerWall, 2 = CutRims (End rims & seam edges)
    face_group = bm.faces.layers.int.new("face_group")

    def add_quad(v0, v1, v2, v3, group_id, mat_idx):
        f = bm.faces.new((v0, v1, v2, v3))
        f[face_group] = group_id
        f.material_index = mat_idx
        f.smooth = True
        return f

    # 1. Outer Surface (group 0, mat 0) & Inner Surface (group 1, mat 1)
    for i in range(nu - 1):
        for j in range(nx - 1):
            # Winding oriented outward (verified by recalc_face_normals + volume check)
            f_out = add_quad(
                outer_verts[i][j],
                outer_verts[i][j + 1],
                outer_verts[i + 1][j + 1],
                outer_verts[i + 1][j],
                group_id=0,
                mat_idx=0,
            )
            # Assign exact distortion-free UVs based on real world X and arc-length S
            uv_pts = [
                (x_coords[i][j], s_coords[i]),
                (x_coords[i][j + 1], s_coords[i]),
                (x_coords[i + 1][j + 1], s_coords[i + 1]),
                (x_coords[i + 1][j], s_coords[i + 1]),
            ]
            for loop, (xv, sv) in zip(f_out.loops, uv_pts):
                xn = (xv + HALF_LENGTH) / SCROLL_LENGTH
                loop[uv_layer].uv = (
                    UV_MIN + xn * (UV_MAX - UV_MIN),
                    UV_MIN + sv * (UV_MAX - UV_MIN),
                )

            # Inner surface (opposite winding so normal points inward into hollow core)
            add_quad(
                inner_verts[i][j],
                inner_verts[i + 1][j],
                inner_verts[i + 1][j + 1],
                inner_verts[i][j + 1],
                group_id=1,
                mat_idx=1,
            )

    # 2. -X Rim Wall (including V-tear cut faces, group 2, mat 1)
    for i in range(nu - 1):
        add_quad(
            outer_verts[i][0],
            outer_verts[i + 1][0],
            inner_verts[i + 1][0],
            inner_verts[i][0],
            group_id=2,
            mat_idx=1,
        )

    # 3. +X Rim Wall (including V-tear cut faces, group 2, mat 1)
    for i in range(nu - 1):
        add_quad(
            outer_verts[i][nx - 1],
            inner_verts[i][nx - 1],
            inner_verts[i + 1][nx - 1],
            outer_verts[i + 1][nx - 1],
            group_id=2,
            mat_idx=1,
        )

    # 4. Inner spiral lip (u = 0) & Outer overlap lip (u = 1) (group 2, mat 1)
    for j in range(nx - 1):
        add_quad(
            outer_verts[0][j],
            inner_verts[0][j],
            inner_verts[0][j + 1],
            outer_verts[0][j + 1],
            group_id=2,
            mat_idx=1,
        )
        add_quad(
            outer_verts[nu - 1][j],
            outer_verts[nu - 1][j + 1],
            inner_verts[nu - 1][j + 1],
            inner_verts[nu - 1][j],
            group_id=2,
            mat_idx=1,
        )

    # Merge by Distance (0.0001m) & Recalculate Normals Outside
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    # --- Strict Watertight / Manifold Audit BEFORE splitting ---
    boundary_edges = [e for e in bm.edges if len(e.link_faces) != 2]
    non_manifold_verts = [v for v in bm.verts if not v.is_manifold]
    zero_area_faces = [f for f in bm.faces if f.calc_area() < 1e-9]
    vol = bm.calc_volume(signed=True)
    print(
        f"[Audit] Unified Paper Shell: verts={len(bm.verts)}, faces={len(bm.faces)}, "
        f"boundary_edges={len(boundary_edges)}, non_manifold_verts={len(non_manifold_verts)}, "
        f"zero_area={len(zero_area_faces)}, signed_vol={vol:.6f} m^3"
    )
    assert len(boundary_edges) == 0, f"Paper shell not watertight! {len(boundary_edges)} boundary edges"
    assert len(non_manifold_verts) == 0, f"Paper shell has {len(non_manifold_verts)} non-manifold verts"
    assert len(zero_area_faces) == 0, f"Paper shell has {len(zero_area_faces)} zero-area faces"
    assert vol > 0.0, f"Paper shell normals inverted! signed volume = {vol}"

    # --- Build Scroll_OuterPaper (group 0) ---
    bm_outer = bm.copy()
    fg_out = bm_outer.faces.layers.int["face_group"]
    del_faces_out = [f for f in bm_outer.faces if f[fg_out] != 0]
    bmesh.ops.delete(bm_outer, geom=del_faces_out, context="FACES")
    for f in bm_outer.faces:
        f.smooth = True
    bm_outer.normal_update()

    mesh_outer = bpy.data.meshes.new("Scroll_OuterPaper")
    bm_outer.to_mesh(mesh_outer)
    bm_outer.free()
    mesh_outer.materials.append(mat_outer)
    obj_outer = bpy.data.objects.new("Scroll_OuterPaper", mesh_outer)

    # --- Build Scroll_InnerAndEdges (groups 1 & 2) with crisp hard edges at cut rims ---
    bm_inner = bm.copy()
    fg_in = bm_inner.faces.layers.int["face_group"]
    del_faces_in = [f for f in bm_inner.faces if f[fg_in] == 0]
    bmesh.ops.delete(bm_inner, geom=del_faces_in, context="FACES")

    # Split edges between inner curved wall (group 1) and cut rims (group 2),
    # and sharp corners on cut rims (angle > 40 deg, e.g. V-tear tips and corners)
    sharp_edges = []
    for e in bm_inner.edges:
        if len(e.link_faces) == 2:
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if f0[fg_in] != f1[fg_in]:
                sharp_edges.append(e)
            elif f0[fg_in] == 2 and e.calc_face_angle(0.0) > math.radians(38.0):
                sharp_edges.append(e)
    if sharp_edges:
        bmesh.ops.split_edges(bm_inner, edges=sharp_edges)

    for f in bm_inner.faces:
        f.smooth = (f[fg_in] == 1)  # Smooth on inner spiral wall, crisp flat on cut rims
    bm_inner.normal_update()

    mesh_inner = bpy.data.meshes.new("Scroll_InnerAndEdges")
    bm_inner.to_mesh(mesh_inner)
    bm_inner.free()
    mesh_inner.materials.append(mat_inner)
    obj_inner = bpy.data.objects.new("Scroll_InnerAndEdges", mesh_inner)

    bm.free()
    return obj_outer, obj_inner


# ==============================================================================
# 6. TWINE CORD, SINGLE KNOT & 2 CAPPED TAILS (ANTI-CLIPPING / ANTI-Z-FIGHTING)
# ==============================================================================
def paper_outer_envelope_radius_at_waist(phi: float) -> float:
    """
    Compute the exact outer envelope radius of the scroll at X=0 for angle phi
    (phi = 0 is Front -Y, increasing CCW around +X -> +pi/2 is Top +Z).
    Smoothly ramps across the overlap step just before phi = 0 so the twine hugs
    tightly with zero clipping and zero awkward gap.
    """
    sc = waist_scale(0.0)
    # Normalize phi to (-2*pi, 0] matching outer wrap
    a = phi % (2.0 * math.pi)
    if a > 0.0:
        a -= 2.0 * math.pi  # (-2*pi, 0]

    u_outer = 1.0 + (a / (2.0 * math.pi)) / SPIRAL_TURNS
    r_at_a = spiral_r_outer(u_outer) * sc

    # Near the overlap step (a near -2*pi, i.e., just CCW past phi=0 toward +Z),
    # the twine must rise smoothly onto the outer lip at phi=0 (r = R_OUTER_MAX * sc)
    r_lip = R_OUTER_MAX * sc
    # Distance past phi=0 in CCW direction is (a + 2*pi) in [0, 2*pi)
    ccw_past = a + 2.0 * math.pi
    ramp_span = math.radians(52.0)
    if ccw_past < ramp_span:
        t = ccw_past / ramp_span
        blend = t * t * (3.0 - 2.0 * t)
        return r_lip * (1.0 - blend) + r_at_a * blend
    return r_at_a


def eval_cubic_bezier(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (u ** 3) * p0 + 3.0 * (u ** 2) * t * p1 + 3.0 * u * (t ** 2) * p2 + (t ** 3) * p3


def add_capped_tube(bm, points, radii, radial_segs=10):
    """
    Create a closed watertight manifold tube along a 3D polyline with parallel-transport
    frames and rounded-flat capped ends at both tips.
    """
    n = len(points)
    tangents = []
    for i in range(n):
        if i == 0:
            t = (points[1] - points[0]).normalized()
        elif i == n - 1:
            t = (points[-1] - points[-2]).normalized()
        else:
            t = (points[i + 1] - points[i - 1]).normalized()
        tangents.append(t)

    # Initial frame
    ref = Vector((0.0, 0.0, 1.0))
    if abs(tangents[0].dot(ref)) > 0.9:
        ref = Vector((1.0, 0.0, 0.0))
    normal = tangents[0].cross(ref).normalized()
    binormal = tangents[0].cross(normal).normalized()

    rings = []
    for i in range(n):
        if i > 0:
            rot_q = tangents[i - 1].rotation_difference(tangents[i])
            normal = (rot_q @ normal).normalized()
            normal = (normal - tangents[i] * normal.dot(tangents[i])).normalized()
            binormal = tangents[i].cross(normal).normalized()

        ring = []
        r = radii[i]
        for k in range(radial_segs):
            ang = 2.0 * math.pi * k / radial_segs
            offset = (math.cos(ang) * normal + math.sin(ang) * binormal) * r
            ring.append(bm.verts.new(points[i] + offset))
        rings.append(ring)

    # Tube side quads
    for i in range(n - 1):
        for k in range(radial_segs):
            kn = (k + 1) % radial_segs
            f = bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
            f.smooth = True

    # Start cap (domed slightly for clean watertight tip)
    c0 = bm.verts.new(points[0] - tangents[0] * (radii[0] * 0.45))
    for k in range(radial_segs):
        kn = (k + 1) % radial_segs
        f = bm.faces.new((c0, rings[0][kn], rings[0][k]))
        f.smooth = True

    # End cap (domed slightly for clean watertight tip)
    c1 = bm.verts.new(points[-1] + tangents[-1] * (radii[-1] * 0.55))
    for k in range(radial_segs):
        kn = (k + 1) % radial_segs
        f = bm.faces.new((c1, rings[-1][k], rings[-1][kn]))
        f.smooth = True


def build_twine_mesh(mat_twine):
    """
    Build Scroll_TwineCord:
      1. Main closed loop hugging X=0 with >= +0.004m clearance from paper
      2. Compact sculpted single overhand knot at Front (-Y) right over the overlap seam
      3. Two gently curved hanging tails with capped watertight ends
    """
    bm = bmesh.new()

    # --- 1. Main Closed Loop (32 loop segs x 12 radial segs) ---
    loop_rings = []
    for i in range(TWINE_LOOP_SEGS):
        phi = 2.0 * math.pi * i / TWINE_LOOP_SEGS
        r_env = paper_outer_envelope_radius_at_waist(phi)
        r_center = r_env + TWINE_CLEARANCE + TWINE_HALF_THICK_R

        # Cross-section center in (X=0, Y=-r*cos(phi), Z=+r*sin(phi))
        cp = math.cos(phi)
        sp = math.sin(phi)
        center = Vector((0.0, -r_center * cp, r_center * sp))
        rad_dir = Vector((0.0, -cp, sp))      # Outward radial
        ax_dir = Vector((1.0, 0.0, 0.0))      # Axial X

        ring = []
        for k in range(TWINE_RADIAL_SEGS):
            ang = 2.0 * math.pi * k / TWINE_RADIAL_SEGS
            # Slight superellipse / rounded strap profile (width 0.032m, thick 0.022m)
            offset = ax_dir * (math.cos(ang) * TWINE_HALF_WIDTH_X) + rad_dir * (math.sin(ang) * TWINE_HALF_THICK_R)
            ring.append(bm.verts.new(center + offset))
        loop_rings.append(ring)

    for i in range(TWINE_LOOP_SEGS):
        inext = (i + 1) % TWINE_LOOP_SEGS
        for k in range(TWINE_RADIAL_SEGS):
            kn = (k + 1) % TWINE_RADIAL_SEGS
            f = bm.faces.new((loop_rings[i][k], loop_rings[i][kn], loop_rings[inext][kn], loop_rings[inext][k]))
            f.smooth = True

    # --- 2. Compact Single Knot at Front (-Y, Z=0, X=0) ---
    r_front_paper = paper_outer_envelope_radius_at_waist(0.0)
    # Outer surface of main band at front is at y = -(r_front_paper + TWINE_CLEARANCE + 2*TWINE_HALF_THICK_R)
    y_band_center = -(r_front_paper + TWINE_CLEARANCE + TWINE_HALF_THICK_R)
    y_knot_center = y_band_center - TWINE_HALF_THICK_R - 0.006  # Proud of band, zero Z-fighting

    # Sculpted closed knot torus-pillow (slightly tilted for natural single-knot read)
    knot_u = 12
    knot_v = 10
    knot_mat = Matrix.Translation((0.0, y_knot_center, 0.0)) @ Euler((0.0, math.radians(18.0), 0.0), 'XYZ').to_matrix().to_4x4()
    knot_rings = []
    # Closed UV sphere/capsule sculpted into a tight overhand knot lump
    # Using polar rings so it's 100% closed watertight
    v_top = bm.verts.new(knot_mat @ Vector((0.0, 0.0, 0.024)))
    v_bot = bm.verts.new(knot_mat @ Vector((0.0, 0.0, -0.024)))
    for iv in range(1, knot_v - 1):
        lat = -0.5 * math.pi + math.pi * iv / (knot_v - 1)
        cl = math.cos(lat)
        sl = math.sin(lat)
        ring = []
        for iu in range(knot_u):
            lon = 2.0 * math.pi * iu / knot_u
            # Slightly pinched oval knot shape
            px = 0.025 * cl * math.cos(lon)
            py = 0.019 * cl * math.sin(lon)
            pz = 0.024 * sl + 0.003 * math.sin(2.0 * lon) * cl
            ring.append(bm.verts.new(knot_mat @ Vector((px, py, pz))))
        knot_rings.append(ring)

    # Bottom cap of knot
    for iu in range(knot_u):
        iun = (iu + 1) % knot_u
        f = bm.faces.new((v_bot, knot_rings[0][iun], knot_rings[0][iu]))
        f.smooth = True
    # Mid rings of knot
    for ir in range(len(knot_rings) - 1):
        for iu in range(knot_u):
            iun = (iu + 1) % knot_u
            f = bm.faces.new((knot_rings[ir][iu], knot_rings[ir][iun], knot_rings[ir + 1][iun], knot_rings[ir + 1][iu]))
            f.smooth = True
    # Top cap of knot
    for iu in range(knot_u):
        iun = (iu + 1) % knot_u
        f = bm.faces.new((v_top, knot_rings[-1][iu], knot_rings[-1][iun]))
        f.smooth = True

    # --- 3. Two Gently Curved Hanging Tails Draping Naturally Over the Lower-Front Contour ---
    # Each tail hugs the curved scroll surface with a strict >= +0.010m radial air gap so it
    # never clips AND never juts out awkwardly in TRÊN XUỐNG / DƯỚI LÊN views!
    n_tail = 9

    def build_contour_draped_tail(x_end, phi_end_deg, extra_radial_gap, r_start=0.011, r_end=0.008):
        pts = []
        rads = []
        for i in range(n_tail):
            t = i / (n_tail - 1)
            r_tube = r_start * (1.0 - t) + r_end * t
            # Smooth outward-downward arc along the scroll's front surface
            x_val = (0.006 if x_end > 0 else -0.006) * (1.0 - t) + x_end * (t ** 0.85)
            phi_rad = math.radians(phi_end_deg) * (t ** 1.05)  # Negative angle = downward (-Z)
            sc = waist_scale(x_val)
            # Outer surface radius at angle phi_rad on outer wrap
            u_ang = spiral_u_from_outer_angle_deg(math.degrees(phi_rad))
            r_surf = spiral_r_outer(u_ang) * sc
            # Blend from knot front depth at t=0 smoothly to contour-hugging clearance at t=1
            knot_r_center = abs(y_knot_center)
            target_r_center = r_surf + TWINE_CLEARANCE + extra_radial_gap + r_tube
            # Gentle belly arch near t=0.25 so tail exits knot smoothly
            r_center = knot_r_center * ((1.0 - t) ** 1.4) + target_r_center * (1.0 - (1.0 - t) ** 1.4)
            y_val = -r_center * math.cos(phi_rad)
            z_val = r_center * math.sin(phi_rad)
            pts.append(Vector((x_val, y_val, z_val)))
            rads.append(r_tube)
        return pts, rads

    # Tail 1 (-X side): drapes slightly further out radially so both tails separate cleanly in CHÍNH DIỆN / SAU
    pts1, rads1 = build_contour_draped_tail(x_end=-0.105, phi_end_deg=-38.0, extra_radial_gap=0.014)
    add_capped_tube(bm, pts1, rads1, radial_segs=10)

    # Tail 2 (+X side): drapes snugly closer to the scroll curve, slightly longer
    pts2, rads2 = build_contour_draped_tail(x_end=+0.118, phi_end_deg=-42.0, extra_radial_gap=0.005)
    add_capped_tube(bm, pts2, rads2, radial_segs=10)

    # Merge by Distance (0.0001m) & Recalculate Normals Outside
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    # Audit twine mesh
    boundary_edges = [e for e in bm.edges if len(e.link_faces) != 2]
    non_manifold_verts = [v for v in bm.verts if not v.is_manifold]
    vol = bm.calc_volume(signed=True)
    print(
        f"[Audit] Twine Cord: verts={len(bm.verts)}, faces={len(bm.faces)}, "
        f"boundary_edges={len(boundary_edges)}, non_manifold_verts={len(non_manifold_verts)}, "
        f"signed_vol={vol:.6f} m^3"
    )
    assert len(boundary_edges) == 0, f"Twine not watertight! {len(boundary_edges)} boundary edges"
    assert len(non_manifold_verts) == 0, f"Twine has {len(non_manifold_verts)} non-manifold verts"
    assert vol > 0.0, f"Twine normals inverted! signed_vol={vol}"

    mesh_twine = bpy.data.meshes.new("Scroll_TwineCord")
    bm.to_mesh(mesh_twine)
    bm.free()
    mesh_twine.materials.append(mat_twine)
    obj_twine = bpy.data.objects.new("Scroll_TwineCord", mesh_twine)
    return obj_twine


# ==============================================================================
# 7. MATERIALS (TRUE KHR_materials_unlit + EXACT LINEAR RGB)
# ==============================================================================
def create_unlit_solid_material(name: str, hex_color: str):
    """
    Use ShaderNodeBackground (Strength=1.0) -> Material Output:
    - Exports native KHR_materials_unlit in Blender 5.3 glTF 2.0 exporter!
    - Renders pixel-identical Flat Unlit HEX under Standard View Transform!
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = hex_to_linear_rgba(hex_color)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return mat


def create_unlit_textured_material(name: str, png_path: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0

    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(png_path, check_existing=False)
    img.colorspace_settings.name = "sRGB"
    img.pack()
    tex.image = img
    tex.interpolation = "Linear"  # Bilinear filtering (never Closest/Nearest)
    tex.extension = "EXTEND"

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"

    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return mat


# ==============================================================================
# 8. ANTI-CLIPPING, ANTI-Z-FIGHTING & POLYCOUNT VALIDATION
# ==============================================================================
def count_tris(obj) -> int:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    n = len(bm.faces)
    bm.free()
    return n


def validate_scene_meshes(obj_outer, obj_inner, obj_twine):
    tris_outer = count_tris(obj_outer)
    tris_inner = count_tris(obj_inner)
    tris_paper = tris_outer + tris_inner
    tris_twine = count_tris(obj_twine)
    tris_total = tris_paper + tris_twine

    print(
        f"[Polycount] OuterPaper={tris_outer} tris | InnerAndEdges={tris_inner} tris | "
        f"PaperTotal={tris_paper} tris | TwineCord={tris_twine} tris | TOTAL={tris_total} tris"
    )
    assert 2800 <= tris_total <= 4500, f"Total polycount {tris_total} outside target 2,800 - 4,500!"

    # Build BVH trees for exact clearance & intersection checks
    bm_p = bmesh.new()
    bm_p.from_mesh(obj_outer.data)
    bm_p.from_mesh(obj_inner.data)
    bvh_paper = BVHTree.FromBMesh(bm_p)

    bm_t = bmesh.new()
    bm_t.from_mesh(obj_twine.data)
    bvh_twine = BVHTree.FromBMesh(bm_t)

    overlaps = bvh_paper.overlap(bvh_twine)
    min_dist = 1e9
    for v in bm_t.verts:
        loc, norm, idx, dist = bvh_paper.find_nearest(v.co)
        if dist is not None and dist < min_dist:
            min_dist = dist

    bm_p.free()
    bm_t.free()

    print(
        f"[Clearance] Twine-to-Paper min_distance = {min_dist:.5f} m "
        f"(required >= 0.00300 m) | triangle_overlaps = {len(overlaps)}"
    )
    assert len(overlaps) == 0, f"Clipping detected! {len(overlaps)} overlapping triangle pairs!"
    assert min_dist >= 0.003, f"Twine clearance {min_dist:.5f}m < 0.003m (Z-fighting risk)!"

    # Bounding box check (Paper body)
    xs = [v.co.x for obj in (obj_outer, obj_inner) for v in obj.data.vertices]
    ys = [v.co.y for obj in (obj_outer, obj_inner) for v in obj.data.vertices]
    zs = [v.co.z for obj in (obj_outer, obj_inner) for v in obj.data.vertices]
    print(
        f"[Bounds Paper] X: [{min(xs):.4f}, {max(xs):.4f}] (L={max(xs)-min(xs):.4f}m) | "
        f"Y: [{min(ys):.4f}, {max(ys):.4f}] (D={max(ys)-min(ys):.4f}m) | "
        f"Z: [{min(zs):.4f}, {max(zs):.4f}] (D={max(zs)-min(zs):.4f}m)"
    )


# ==============================================================================
# 9. RENDERING PREVIEW_3_4.PNG & PREVIEW_TURNAROUND.PNG (2x3 + LABELS)
# ==============================================================================
def setup_unlit_render_scene(scene):
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Pure #FFFFFF flat background
    if scene.world is None:
        scene.world = bpy.data.worlds.new("WhiteWorld")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15


def make_camera_looking_at(name, cam_pos, target, up_vec, ortho=True, ortho_scale=1.65, lens=85.0):
    cam_data = bpy.data.cameras.new(name)
    if ortho:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0

    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam_obj)

    pos = Vector(cam_pos)
    tgt = Vector(target)
    forward = (tgt - pos).normalized()
    up = Vector(up_vec).normalized()
    right = forward.cross(up).normalized()
    true_up = right.cross(forward).normalized()

    # Blender camera local axes: +X = right, +Y = up, -Z = forward
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x, 0.0),
        (right.y, true_up.y, -forward.y, 0.0),
        (right.z, true_up.z, -forward.z, 0.0),
        (0.0,     0.0,       0.0,        1.0),
    ))
    cam_obj.matrix_world = Matrix.Translation(pos) @ rot_mat
    return cam_obj


def load_rendered_png_as_u8(filepath: str) -> np.ndarray:
    """Load a rendered PNG back as a top-to-bottom (H, W, 3) uint8 numpy array."""
    img = bpy.data.images.load(filepath, check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(img)
    # Flip vertically (Blender bottom-to-top -> PNG top-to-bottom)
    rgb = np.clip(np.rint(px[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)
    return rgb


def render_label_strip(scene, text: str, width: int, height: int, tmp_path: str) -> np.ndarray:
    """Render a razor-sharp Vietnamese label on pure #FFFFFF using Windows Segoe UI font."""
    # Hide scroll objects temporarily
    scroll_objs = [o for o in bpy.data.objects if o.name.startswith("Scroll_") or o.name == "Root_AgedScroll"]
    for o in scroll_objs:
        o.hide_render = True

    font_path = r"C:\Windows\Fonts\segoeuib.ttf"
    if not os.path.exists(font_path):
        font_path = r"C:\Windows\Fonts\segoeui.ttf"
    if not os.path.exists(font_path):
        font_path = r"C:\Windows\Fonts\arial.ttf"
    bfont = bpy.data.fonts.load(font_path, check_existing=True)

    txt_curve = bpy.data.curves.new(name="LabelCurve", type="FONT")
    txt_curve.body = text
    txt_curve.font = bfont
    txt_curve.align_x = "CENTER"
    txt_curve.align_y = "CENTER"
    txt_curve.size = 0.34

    txt_obj = bpy.data.objects.new("LabelObj", txt_curve)
    bpy.context.collection.objects.link(txt_obj)
    mat_txt = create_unlit_solid_material("Mat_LabelText", "#1C1C1C")
    txt_obj.data.materials.append(mat_txt)

    cam = make_camera_looking_at(
        "CamLabel",
        cam_pos=(0.0, 0.0, 5.0),
        target=(0.0, 0.0, 0.0),
        up_vec=(0.0, 1.0, 0.0),
        ortho=True,
        ortho_scale=4.2,
    )
    scene.camera = cam
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    strip = load_rendered_png_as_u8(tmp_path)

    # Clean up label objects
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.objects.remove(txt_obj, do_unlink=True)
    bpy.data.curves.remove(txt_curve)
    bpy.data.materials.remove(mat_txt)
    for o in scroll_objs:
        o.hide_render = False
    return strip


def render_previews():
    scene = bpy.context.scene
    setup_unlit_render_scene(scene)

    # --- 1. Hero 3/4 Preview (1200x1200) matching anh 2.png & anh1.png 3/4 ---
    # Camera looks from (-X, -Y, +Z) with camera-up tilted toward (-X, +Z) so the scroll's
    # +X axis rises diagonally from lower-left (-X open spiral) to upper-right (+X end)!
    # Checking screen projection: forward = normalize((+2.85, +2.35, -0.75))
    # right = forward x up -> we want dot(+X, right) > 0 AND dot(+X, true_up) > 0!
    # That requires dot(+X, up) > 0 -> up has POSITIVE x? Wait:
    # For scroll to go lower-left (-X) to upper-right (+X): +X must project to (+right, +up)!
    # Since forward.x > 0, (forward x up).x > 0 needs up = (+0.50, -0.15, +0.85)!
    # Wait: let's verify: forward=(0.75, 0.62, -0.20), up=(0.50, -0.15, 0.85):
    #   right = forward x up = (0.62*0.85 - (-0.20)*(-0.15), (-0.20)*0.50 - 0.75*0.85, 0.75*(-0.15) - 0.62*0.50)
    #         = (+0.50, -0.74, -0.42) -> right.x = +0.50 > 0!
    #   true_up = right x forward -> dot(+X, true_up) = true_up.x = (-0.74)*(-0.20) - (-0.42)*(0.62) = +0.15 + 0.26 = +0.41 > 0!
    # YES! +X projects to (+0.50 right, +0.41 up) = exact +39° upward diagonal bottom-left to top-right!
    cam_34_pos = Vector((-2.55, -2.75, 0.95))
    cam_34_up = Vector((0.44, -0.18, 0.88)).normalized()
    cam_34 = make_camera_looking_at(
        "Cam_3_4",
        cam_pos=cam_34_pos,
        target=(0.0, -0.02, -0.01),
        up_vec=cam_34_up,
        ortho=False,
        lens=82.0,
    )
    scene.camera = cam_34
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1200
    scene.render.filepath = OUT_PREVIEW_3_4
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved {OUT_PREVIEW_3_4}")
    bpy.data.objects.remove(cam_34, do_unlink=True)

    # --- 2. 6-View Turnaround Grid (2x3, 2400x1600, matching anh1.png) ---
    cell_w = 800
    cell_render_h = 680
    cell_label_h = 120
    cell_h = cell_render_h + cell_label_h  # 800

    views = [
        # Row 0: CHÍNH DIỆN, SAU, 1/2
        ("CHÍNH DIỆN", (-3.5, 0.0, 0.0), (0.0, -0.02, -0.02), (0.0, 0.0, 1.0), True, 0.92),
        ("SAU",        (3.5,  0.0, 0.0), (0.0, -0.02, -0.02), (0.0, 0.0, 1.0), True, 0.92),
        ("1/2",        (0.0, -3.5, 0.0), (0.0,  0.0,  -0.01), (0.0, 0.0, 1.0), True, 1.72),
        # Row 1: 3/4, TRÊN XUỐNG, DƯỚI LÊN
        ("3/4",        cam_34_pos,       (0.0, -0.02, -0.01), cam_34_up,       False, 80.0),
        ("TRÊN XUỐNG", (0.0, 0.0,  3.5), (0.0, -0.01,  0.0),  (0.0, 1.0, 0.0), True, 1.72),
        ("DƯỚI LÊN",   (0.0, 0.0, -3.5), (0.0, -0.01,  0.0),  (0.0, -1.0, 0.0), True, 1.72),
    ]

    grid = np.full((cell_h * 2, cell_w * 3, 3), 255, dtype=np.uint8)
    tmp_cell = os.path.join(SCRIPT_DIR, "_tmp_cell.png")
    tmp_lbl = os.path.join(SCRIPT_DIR, "_tmp_lbl.png")

    for idx, (label, pos, tgt, up, is_ortho, scale_or_lens) in enumerate(views):
        row = idx // 3
        col = idx % 3

        cam = make_camera_looking_at(
            f"Cam_{idx}",
            cam_pos=pos,
            target=tgt,
            up_vec=up,
            ortho=is_ortho,
            ortho_scale=scale_or_lens if is_ortho else 1.65,
            lens=scale_or_lens if not is_ortho else 85.0,
        )
        scene.camera = cam
        scene.render.resolution_x = cell_w
        scene.render.resolution_y = cell_render_h
        scene.render.filepath = tmp_cell
        bpy.ops.render.render(write_still=True)

        img_cell = load_rendered_png_as_u8(tmp_cell)
        bpy.data.objects.remove(cam, do_unlink=True)

        img_lbl = render_label_strip(scene, label, cell_w, cell_label_h, tmp_lbl)

        y0 = row * cell_h
        x0 = col * cell_w
        grid[y0 : y0 + cell_render_h, x0 : x0 + cell_w] = img_cell
        grid[y0 + cell_render_h : y0 + cell_h, x0 : x0 + cell_w] = img_lbl

    write_png_rgb_lossless(OUT_PREVIEW_TURNAROUND, grid)
    print(f"[Render] Saved {OUT_PREVIEW_TURNAROUND} ({grid.shape[1]}x{grid.shape[0]})")

    for tmp in (tmp_cell, tmp_lbl):
        if os.path.exists(tmp):
            os.remove(tmp)


# ==============================================================================
# 10. MAIN PIPELINE ORCHESTRATION
# ==============================================================================
def main():
    print("=" * 70)
    print("BUILDING PROP_SCROLL_AGED_TIED_01 (Aged Rolled Scroll with Twine Cord)")
    print("=" * 70)

    # Reset Blender to a completely clean empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Precompute spiral arc-length parameterization & generate 2048x2048 UV texture
    u_table, s_table = precompute_spiral_arclength(2000)
    generate_age_stain_texture(OUT_TEX_PNG, u_table, s_table)

    # 2. Create Unlit Materials (exact sRGB->Linear + KHR_materials_unlit)
    mat_outer = create_unlit_textured_material("Mat_OuterPaper", OUT_TEX_PNG)
    mat_inner = create_unlit_solid_material("Mat_InnerAndEdges", HEX_INNER_EDGES)
    mat_twine = create_unlit_solid_material("Mat_TwineCord", HEX_TWINE_CORD)

    # 3. Build Hierarchy Root_AgedScroll + 3 child meshes
    root = bpy.data.objects.new("Root_AgedScroll", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.collection.objects.link(root)

    obj_outer, obj_inner = build_paper_meshes(u_table, s_table, mat_outer, mat_inner)
    obj_twine = build_twine_mesh(mat_twine)

    for obj in (obj_outer, obj_inner, obj_twine):
        bpy.context.collection.objects.link(obj)
        obj.parent = root
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)

    # Ensure Apply All Transforms (Location=0, Rotation=0, Scale=1)
    bpy.context.view_layer.update()
    for obj in (root, obj_outer, obj_inner, obj_twine):
        assert tuple(obj.location) == (0.0, 0.0, 0.0)
        assert tuple(obj.rotation_euler) == (0.0, 0.0, 0.0)
        assert tuple(obj.scale) == (1.0, 1.0, 1.0)

    # 4. Run Automated Validation (Polycount, Watertightness, Clearance, Anti-Clipping)
    validate_scene_meshes(obj_outer, obj_inner, obj_twine)

    # Configure clean Standard color management in saved .blend as well
    setup_unlit_render_scene(bpy.context.scene)

    # 5. Save clean aged_scroll.blend (BEFORE adding temporary preview cameras)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[Export] Saved {OUT_BLEND}")

    # 6. Export aged_scroll.glb (glTF 2.0 +Y Up, KHR_materials_unlit, lossless PNG)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",  # Keeps PNG lossless!
        export_image_add_compressed_images=False,
        export_apply=True,
    )
    print(f"[Export] Saved {OUT_GLB}")

    # 7. Render preview_3_4.png & preview_turnaround.png
    render_previews()

    print("=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
