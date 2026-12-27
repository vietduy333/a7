"""
build_dented_can.py
Automated Blender 5.x (bpy + bmesh + numpy) pipeline to build the minimalist
Flat-Unlit 3D asset "Dented_RedSodaCan" (Lon Nước Ngọt Móp Tối Giản).

Outputs in the script directory (d:\\down\\lon nuoc):
  - can_body_albedo.png      (2048x2048 lossless sRGB PNG texture)
  - dented_soda_can.blend    (Clean Blender file with hierarchy & packed texture)
  - dented_soda_can.glb      (glTF 2.0 +Y Up with KHR_materials_unlit)
  - preview_3_4.png          (1024x1024 3/4 hero render, flat unlit, #FFFFFF bg)
  - preview_turnaround.png   (2400x1600 2x3 turnaround: 3/4, Front, Side, Back, Top-Down, Bottom-Up)
"""

import json
import math
import os
import struct
import tempfile
import zlib

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


# ============================================================================
# 1. CONFIGURATION & EXACT COLOR PALETTE (sRGB HEX)
# ============================================================================
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

TEXTURE_PATH = os.path.join(OUT_DIR, "can_body_albedo.png")
BLEND_PATH = os.path.join(OUT_DIR, "dented_soda_can.blend")
GLB_PATH = os.path.join(OUT_DIR, "dented_soda_can.glb")
PREVIEW_3_4_PATH = os.path.join(OUT_DIR, "preview_3_4.png")
PREVIEW_TURNAROUND_PATH = os.path.join(OUT_DIR, "preview_turnaround.png")

HEX_COLORS = {
    "BAND_1": "#F25041",     # Top shoulder (lightest red)
    "BAND_2": "#EC2D25",     # Bright red
    "BAND_3": "#D91A1A",     # Medium red (waist)
    "BAND_4": "#A31215",     # Dark red
    "BAND_5": "#6B0A0D",     # Deep burgundy (bottom)
    "WHITE": "#FFFFFF",      # Double wave motif & render background
    "RIM_GREY": "#D1D5D8",   # Top rim, flat top face, bottom base
    "HOLE_DARK": "#2E3133",  # Recessed drink hole interior
}

# Dimensions (1 unit = 1 meter, Blender Z-Up, bottom center at (0, 0, 0))
SEGMENTS = 40          # Within 36-48 segments
BODY_RINGS = 28        # Within 24-32 rings
TOTAL_HEIGHT = 1.220
Z_BODY_BOTTOM = 0.052
Z_BODY_TOP = 1.174
Z_TOP_FACE = 1.192
HOLE_DEPTH = 0.045     # Within 0.04m-0.05m

R_MAX_TARGET = 0.330   # Diameter ~0.66m
R_BODY_BOTTOM = 0.278
R_BODY_TOP = 0.262
R_TOP_FACE = 0.232

# Drink hole (off-center toward Front -Y in Blender -> +Z in glTF)
HOLE_CENTER_X = 0.0
HOLE_CENTER_Y = -0.108
HOLE_RX = 0.050
HOLE_RY = 0.044


# ============================================================================
# 2. COLOR & LOSSLESS PNG UTILITIES (PURE NUMPY + ZLIB, NO PIL REQUIRED)
# ============================================================================
def hex_to_srgb_u8(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def srgb_channel_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str) -> tuple[float, float, float, float]:
    r, g, b = hex_to_srgb_u8(hex_str)
    return (
        srgb_channel_to_linear(r / 255.0),
        srgb_channel_to_linear(g / 255.0),
        srgb_channel_to_linear(b / 255.0),
        1.0,
    )


def write_png_rgb(filepath: str, img_rgb_u8: np.ndarray) -> None:
    """Write an HxWx3 uint8 numpy array as a lossless 8-bit sRGB PNG."""
    height, width, channels = img_rgb_u8.shape
    assert channels == 3 and img_rgb_u8.dtype == np.uint8

    # Prepend filter byte 0 (None) to each scanline
    raw = np.empty((height, width * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = img_rgb_u8.reshape(height, width * 3)
    compressed = zlib.compress(raw.tobytes(), level=6)

    def make_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    png_sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # Include sRGB chunk (Perceptual intent = 0) so viewers treat bytes strictly as sRGB
    srgb = b"\x00"

    with open(filepath, "wb") as f:
        f.write(png_sig)
        f.write(make_chunk(b"IHDR", ihdr))
        f.write(make_chunk(b"sRGB", srgb))
        f.write(make_chunk(b"IDAT", compressed))
        f.write(make_chunk(b"IEND", b""))


def generate_can_body_texture(filepath: str, size: int = 2048) -> None:
    """
    Generate a crisp 2048x2048 lossless PNG texture with:
      - 5 sharp horizontal red bands (no gradient blur)
      - 2 continuous 360-degree periodic white wave ribbons (thick upper + thin lower)
        with 4x4 supersampled anti-aliasing along the curved wave borders.
    UV convention:
      - u in [0, 1]: 0.0=Back(+Y), 0.25=Left(-X), 0.50=Front(-Y), 0.75=Right(+X), 1.0=Back(+Y)
      - v in [0, 1]: 0.0=Bottom of red body (Z=0.06), 1.0=Top of red body (Z=1.16)
      - Image row 0 is top (v=1.0), row size-1 is bottom (v=0.0).
    """
    # Exact band thresholds in v (bottom -> top)
    # Proportions matched to anh1.png & anh2.png:
    # Band 5: [0.000, 0.175], Band 4: [0.175, 0.355], Band 3: [0.355, 0.555],
    # Band 2: [0.555, 0.745], Band 1: [0.745, 1.000]
    b5_top = 0.175
    b4_top = 0.355
    b3_top = 0.555
    b2_top = 0.745

    c_b1 = np.array(hex_to_srgb_u8(HEX_COLORS["BAND_1"]), dtype=np.float32)
    c_b2 = np.array(hex_to_srgb_u8(HEX_COLORS["BAND_2"]), dtype=np.float32)
    c_b3 = np.array(hex_to_srgb_u8(HEX_COLORS["BAND_3"]), dtype=np.float32)
    c_b4 = np.array(hex_to_srgb_u8(HEX_COLORS["BAND_4"]), dtype=np.float32)
    c_b5 = np.array(hex_to_srgb_u8(HEX_COLORS["BAND_5"]), dtype=np.float32)
    c_white = np.array(hex_to_srgb_u8(HEX_COLORS["WHITE"]), dtype=np.float32)

    # Row v coordinates (top row = v near 1.0, bottom row = v near 0.0)
    rows = np.arange(size, dtype=np.float32)
    v_rows = 1.0 - (rows + 0.5) / size

    # Build base 5-band red background with razor-sharp horizontal steps
    base_col = np.empty((size, 3), dtype=np.float32)
    base_col[v_rows < b5_top] = c_b5
    base_col[(v_rows >= b5_top) & (v_rows < b4_top)] = c_b4
    base_col[(v_rows >= b4_top) & (v_rows < b3_top)] = c_b3
    base_col[(v_rows >= b3_top) & (v_rows < b2_top)] = c_b2
    base_col[v_rows >= b2_top] = c_b1

    img = np.broadcast_to(base_col[:, None, :], (size, size, 3)).copy()

    # Double white wave evaluation with 4x4 supersampling for crisp non-jagged curves
    # Wave sweeps upward from Front-Left (u~0.30) to Front-Right (u~0.80)
    ss = 4
    sub_offsets = (np.arange(ss, dtype=np.float32) + 0.5) / ss
    u_cols = np.arange(size, dtype=np.float32)

    # Compute white coverage in [0, 1] for each pixel
    coverage = np.zeros((size, size), dtype=np.float32)

    for ox in sub_offsets:
        u_sub = (u_cols + ox) / size  # shape (size,)
        phase = 2.0 * math.pi * (u_sub - 0.54)
        s = np.sin(phase)
        c = np.cos(phase)

        # Thick upper white ribbon (sweeps from Band 4/3 on front-left up into Band 2 on front-right)
        v_main_center = 0.500 + 0.132 * s + 0.007 * np.sin(2.0 * phase)
        half_thick = 0.068 - 0.007 * c
        main_bot = v_main_center - half_thick
        main_top = v_main_center + half_thick

        # Thin lower white ribbon with clean red gap below the thick ribbon
        gap = 0.030 - 0.006 * s
        thin_thick = 0.023 + 0.003 * (1.0 - c) * 0.5
        thin_top = main_bot - gap
        thin_bot = thin_top - thin_thick

        for oy in sub_offsets:
            v_sub = 1.0 - (rows + oy) / size  # shape (size,)
            # Broadcast compare: v_sub[:, None] vs bounds[None, :]
            in_main = (v_sub[:, None] >= main_bot[None, :]) & (v_sub[:, None] <= main_top[None, :])
            in_thin = (v_sub[:, None] >= thin_bot[None, :]) & (v_sub[:, None] <= thin_top[None, :])
            coverage += (in_main | in_thin).astype(np.float32)

    coverage /= float(ss * ss)

    # Composite crisp white wave onto the 5 sharp red bands
    img = img * (1.0 - coverage[:, :, None]) + c_white[None, None, :] * coverage[:, :, None]
    img_u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    write_png_rgb(filepath, img_u8)
    print(f"[TEXTURE] Generated {size}x{size} lossless PNG: {filepath}")


# ============================================================================
# 3. PARAMETRIC GEOMETRY FUNCTIONS
# ============================================================================
def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def body_base_radius(t: float) -> float:
    """
    Axisymmetric can body profile before angular dents.
    t in [0, 1] maps Z in [Z_BODY_BOTTOM, Z_BODY_TOP].
    """
    r = R_MAX_TARGET

    # Bottom curve from R_BODY_BOTTOM (0.278) smoothly out to R_MAX_TARGET (0.330)
    if t < 0.10:
        k = smoothstep(0.0, 0.10, t)
        r = R_BODY_BOTTOM + (R_MAX_TARGET - R_BODY_BOTTOM) * (1.0 - (1.0 - k) ** 2.2)

    # Top shoulder curve from R_MAX_TARGET (0.330) smoothly inward to R_BODY_TOP (0.262)
    if t > 0.85:
        k = smoothstep(0.85, 1.0, t)
        r = R_MAX_TARGET - (R_MAX_TARGET - R_BODY_TOP) * (k ** 1.75)

    # Soft hourglass waist pinch centered around t = 0.45 (Z ~ 0.557m)
    # Keeps lower Band 5 and upper Band 1 straight & clean like anh1.png
    if 0.18 < t < 0.78:
        t_peak = 0.45
        if t <= t_peak:
            u = (t - 0.18) / (t_peak - 0.18)
        else:
            u = (0.78 - t) / (0.78 - t_peak)
        bell = 0.5 * (1.0 - math.cos(math.pi * u))
        bell = bell ** 1.30
        r -= 0.064 * bell

    return r


def body_dent_offset(alpha: float, t: float) -> float:
    """
    Organic 4-to-6 lobed soft hand-squeeze dents along the body and midsection.
    Strictly 0.0 at t=0 and t=1 so top rim and bottom base seams remain exact circles.
    """
    # Smooth envelope vanishing cleanly at seams while clearly visible from Top-Down & Bottom-Up
    env_full = smoothstep(0.03, 0.14, t) * (1.0 - smoothstep(0.86, 0.97, t))
    env_waist = smoothstep(0.18, 0.44, t) * (1.0 - smoothstep(0.46, 0.78, t))

    # 4 gentle diagonal lobes + subtle soft wavy indents on the sides (matches anh1.png Top-Down/Bottom-Up)
    lobe_silhouette = (
        -0.0175 * math.cos(4.0 * alpha)
        + 0.0060 * math.cos(8.0 * alpha)
        + 0.0032 * math.sin(5.0 * alpha + 0.30)
    )
    lobe_waist = (
        -0.0140 * math.cos(4.0 * alpha + 0.15)
        - 0.0075 * math.sin(3.0 * alpha - 0.35)
        - 0.0055 * math.cos(6.0 * alpha + 0.20)
    )

    return env_full * lobe_silhouette + env_waist * lobe_waist


def circle_xy(radius: float, alpha: float) -> tuple[float, float]:
    """
    CCW parametrization viewed from +Z:
      alpha=0      -> (0, +R)  Back
      alpha=pi/2   -> (-R, 0)  Left
      alpha=pi     -> (0, -R)  Front
      alpha=3pi/2  -> (+R, 0)  Right
    """
    return (-radius * math.sin(alpha), radius * math.cos(alpha))


# ============================================================================
# 4. MESH BUILDERS (CLEAN QUAD/TRI, ZERO N-GON, EXACT SEAM SHARING)
# ============================================================================
def create_mesh_object(name: str, bm: bmesh.types.BMesh, parent, material) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    if material is not None:
        obj.data.materials.append(material)
    return obj


def set_smooth_with_sharp_edges(obj: bpy.types.Object, sharp_angle_deg: float = 42.0) -> None:
    """Apply smooth shading to polygons and mark crease edges above threshold as sharp."""
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    thresh = math.radians(sharp_angle_deg)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            angle = e.calc_face_angle(0.0)
            e.smooth = angle < thresh
        else:
            e.smooth = False
    bm.to_mesh(mesh)
    bm.free()


def build_can_body_dented(parent, material) -> bpy.types.Object:
    """
    Step 1: Build clean cylinder & assign flat cylindrical UVs FIRST.
    Step 2: Apply waist pinch & 4-6 organic soft dents in place without touching UVs.
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Pass 1: create regular undeformed cylindrical vertices
    rings = []
    for j in range(BODY_RINGS + 1):
        t = j / float(BODY_RINGS)
        z = Z_BODY_BOTTOM + t * (Z_BODY_TOP - Z_BODY_BOTTOM)
        ring_verts = []
        for i in range(SEGMENTS):
            u = i / float(SEGMENTS)
            alpha = 2.0 * math.pi * u
            x, y = circle_xy(R_MAX_TARGET, alpha)
            ring_verts.append(bm.verts.new((x, y, z)))
        rings.append(ring_verts)

    # Create quad faces and assign clean flat cylindrical UV coordinates BEFORE deformation
    for j in range(BODY_RINGS):
        v0 = j / float(BODY_RINGS)
        v1 = (j + 1) / float(BODY_RINGS)
        for i in range(SEGMENTS):
            i_next = (i + 1) % SEGMENTS
            u0 = i / float(SEGMENTS)
            u1 = (i + 1) / float(SEGMENTS)  # Keep u1 = 1.0 at wrap seam!

            verts = [
                rings[j][i],
                rings[j][i_next],
                rings[j + 1][i_next],
                rings[j + 1][i],
            ]
            face = bm.faces.new(verts)
            uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for loop, uv in zip(face.loops, uvs):
                loop[uv_layer].uv = uv

    # Pass 2: compute deformed profile & normalize max horizontal extent to ~0.330m (diameter ~0.66m)
    max_xy = 0.0
    raw_radii = []
    for j in range(BODY_RINGS + 1):
        t = j / float(BODY_RINGS)
        r_base = body_base_radius(t)
        row = []
        for i in range(SEGMENTS):
            alpha = 2.0 * math.pi * (i / float(SEGMENTS))
            r_val = r_base + body_dent_offset(alpha, t)
            row.append(r_val)
            x_tmp, y_tmp = circle_xy(r_val, alpha)
            max_xy = max(max_xy, abs(x_tmp), abs(y_tmp))
        raw_radii.append(row)

    # Gently adjust interior radial offset so bbox width/depth lands right at ~0.660m
    # while preserving exact circular seam radii at j=0 and j=BODY_RINGS!
    delta_norm = R_MAX_TARGET - max_xy
    for j in range(BODY_RINGS + 1):
        t = j / float(BODY_RINGS)
        z = Z_BODY_BOTTOM + t * (Z_BODY_TOP - Z_BODY_BOTTOM)
        seam_blend = smoothstep(0.02, 0.12, t) * (1.0 - smoothstep(0.88, 0.98, t))
        for i in range(SEGMENTS):
            alpha = 2.0 * math.pi * (i / float(SEGMENTS))
            r_val = raw_radii[j][i] + delta_norm * seam_blend
            x, y = circle_xy(r_val, alpha)
            rings[j][i].co = Vector((x, y, z))

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    obj = create_mesh_object("Can_Body_Dented", bm, parent, material)
    set_smooth_with_sharp_edges(obj, sharp_angle_deg=60.0)
    return obj


def build_revolved_profile(name: str, profile_rz: list[tuple[float, float]], parent, material,
                           cap_bottom_center_z: float | None = None,
                           sharp_angle_deg: float = 35.0) -> bpy.types.Object:
    """
    Build a revolved watertight circular shell matching SEGMENTS and alpha convention.
    profile_rz is ordered bottom-to-top along the exterior surface so normals face outward.
    """
    bm = bmesh.new()
    rings = []
    for r, z in profile_rz:
        ring = []
        for i in range(SEGMENTS):
            alpha = 2.0 * math.pi * (i / float(SEGMENTS))
            x, y = circle_xy(r, alpha)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    # Quad strips between consecutive rings
    for j in range(len(profile_rz) - 1):
        for i in range(SEGMENTS):
            i_next = (i + 1) % SEGMENTS
            bm.faces.new([
                rings[j][i],
                rings[j][i_next],
                rings[j + 1][i_next],
                rings[j + 1][i],
            ])

    # Optional bottom cap (triangle fan facing -Z, no N-gon)
    if cap_bottom_center_z is not None:
        v_center = bm.verts.new((0.0, 0.0, cap_bottom_center_z))
        r0 = rings[0]
        for i in range(SEGMENTS):
            i_next = (i + 1) % SEGMENTS
            # Order (r0[i_next], r0[i], v_center) -> normal points DOWN (-Z)
            bm.faces.new([r0[i_next], r0[i], v_center])

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    obj = create_mesh_object(name, bm, parent, material)
    set_smooth_with_sharp_edges(obj, sharp_angle_deg=sharp_angle_deg)
    return obj


def build_can_top_rim(parent, material) -> bpy.types.Object:
    """Rolled circular aluminum rim from body top seam (R=0.262, Z=1.174) to lid edge (R=0.232, Z=1.192)."""
    profile = [
        (R_BODY_TOP, Z_BODY_TOP),   # Seam with Can_Body_Dented
        (0.271, 1.186),             # Outer rolled lip bottom
        (0.272, 1.210),             # Outer lip wall
        (0.262, TOTAL_HEIGHT),      # Crown at exact Z=1.220
        (0.248, 1.217),             # Inner lip crown
        (0.238, 1.202),             # Inner rim wall
        (R_TOP_FACE, Z_TOP_FACE),   # Seam with Can_Top_Face
    ]
    return build_revolved_profile("Can_Top_Rim", profile, parent, material, sharp_angle_deg=45.0)


def build_can_bottom_base(parent, material) -> bpy.types.Object:
    """Circular silver base resting flat on Z=0.000, meeting body bottom seam at (R=0.278, Z=0.052)."""
    profile = [
        (0.205, 0.000),             # Inner flat contact ring on floor Z=0
        (0.228, 0.000),             # Outer flat contact ring on floor Z=0
        (0.246, 0.012),             # Lower rounded bevel
        (0.264, 0.030),             # Sloped base taper
        (R_BODY_BOTTOM, Z_BODY_BOTTOM),  # Seam with Can_Body_Dented
    ]
    return build_revolved_profile(
        "Can_Bottom_Base",
        profile,
        parent,
        material,
        cap_bottom_center_z=0.000,
        sharp_angle_deg=35.0,
    )


def hole_rim_xy(alpha: float) -> tuple[float, float]:
    """Exact elliptical drink hole rim coordinates matching SEGMENTS and alpha convention."""
    x = HOLE_CENTER_X - HOLE_RX * math.sin(alpha)
    y = HOLE_CENTER_Y + HOLE_RY * math.cos(alpha)
    return (x, y)


def build_can_top_face(parent, material) -> bpy.types.Object:
    """
    Flat recessed top lid at Z = Z_TOP_FACE with an off-center elliptical drink hole.
    Pure Quad topology (zero N-gons, zero overlapping faces, exact seam sharing).
    """
    bm = bmesh.new()
    outer_ring = []
    mid_ring = []
    inner_ring = []

    for i in range(SEGMENTS):
        alpha = 2.0 * math.pi * (i / float(SEGMENTS))
        ox, oy = circle_xy(R_TOP_FACE, alpha)
        ix, iy = hole_rim_xy(alpha)
        mx = 0.55 * ix + 0.45 * ox
        my = 0.55 * iy + 0.45 * oy

        outer_ring.append(bm.verts.new((ox, oy, Z_TOP_FACE)))
        mid_ring.append(bm.verts.new((mx, my, Z_TOP_FACE)))
        inner_ring.append(bm.verts.new((ix, iy, Z_TOP_FACE)))

    for i in range(SEGMENTS):
        i_next = (i + 1) % SEGMENTS
        # Winding order -> normal points UP (+Z)
        bm.faces.new([outer_ring[i], outer_ring[i_next], mid_ring[i_next], mid_ring[i]])
        bm.faces.new([mid_ring[i], mid_ring[i_next], inner_ring[i_next], inner_ring[i]])

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    obj = create_mesh_object("Can_Top_Face", bm, parent, material)
    # Flat top face: keep flat normals
    obj.data.polygons.foreach_set("use_smooth", [False] * len(obj.data.polygons))
    return obj


def build_can_drink_hole(parent, material) -> bpy.types.Object:
    """
    Recessed dark drink hole extruded downward by HOLE_DEPTH (0.045m) from Can_Top_Face
    and closed at the bottom with a clean triangle fan (no N-gon, no Z-fighting).
    """
    bm = bmesh.new()
    z_top = Z_TOP_FACE
    z_bot = Z_TOP_FACE - HOLE_DEPTH

    top_ring = []
    bot_ring = []
    for i in range(SEGMENTS):
        alpha = 2.0 * math.pi * (i / float(SEGMENTS))
        ix, iy = hole_rim_xy(alpha)
        top_ring.append(bm.verts.new((ix, iy, z_top)))
        bot_ring.append(bm.verts.new((ix, iy, z_bot)))

    v_center = bm.verts.new((HOLE_CENTER_X, HOLE_CENTER_Y, z_bot))

    for i in range(SEGMENTS):
        i_next = (i + 1) % SEGMENTS
        # Inner vertical wall: normal points INWARD toward hole center
        bm.faces.new([top_ring[i], top_ring[i_next], bot_ring[i_next], bot_ring[i]])
        # Closed bottom cap: normal points UP (+Z)
        bm.faces.new([bot_ring[i], bot_ring[i_next], v_center])

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    obj = create_mesh_object("Can_Drink_Hole", bm, parent, material)
    set_smooth_with_sharp_edges(obj, sharp_angle_deg=45.0)
    return obj


# ============================================================================
# 5. FLAT UNLIT MATERIALS (BLENDER 5.3 + KHR_materials_unlit COMPLIANT)
# ============================================================================
def create_unlit_material(name: str, hex_color: str | None = None,
                          image_path: str | None = None) -> bpy.types.Material:
    """
    Build a Blender 5.3 Flat Unlit material that:
      - Renders 100% pure unlit sRGB color in Eevee/Cycles (no lighting/shadows/specular)
      - Exports cleanly with glTF 2.0 KHR_materials_unlit extension via io_scene_gltf2's
        detect_lightpath_trick(LightPath[Is Camera Ray] -> MixShader(Transparent, Emission)).
    """
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (280, 0)

    light_path = nt.nodes.new("ShaderNodeLightPath")
    light_path.location = (0, 220)

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (40, 40)

    emission = nt.nodes.new("ShaderNodeEmission")
    emission.location = (40, -100)
    emission.inputs["Strength"].default_value = 1.0

    if image_path is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-280, -100)
        img = bpy.data.images.load(image_path, check_existing=True)
        img.colorspace_settings.name = "sRGB"
        img.pack()
        tex.image = img
        tex.extension = "REPEAT"
        tex.interpolation = "Linear"
        nt.links.new(tex.outputs["Color"], emission.inputs["Color"])
    elif hex_color is not None:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.location = (-220, -100)
        rgb.outputs["Color"].default_value = hex_to_linear_rgba(hex_color)
        nt.links.new(rgb.outputs["Color"], emission.inputs["Color"])
    else:
        raise ValueError("Either hex_color or image_path must be provided.")

    nt.links.new(light_path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emission.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    return mat


# ============================================================================
# 6. QA VALIDATION (TOPOLOGY, NORMALS, WATERTIGHTNESS, TRANSFORMS, GLB)
# ============================================================================
def run_mesh_qa(root_obj: bpy.types.Object, child_objs: list[bpy.types.Object]) -> dict:
    total_tris = 0
    total_ngons = 0
    total_loose = 0
    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))

    per_obj = {}
    for obj in child_objs:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        loose = sum(1 for v in bm.verts if len(v.link_faces) == 0)

        for v in bm.verts:
            w = obj.matrix_world @ v.co
            min_co.x = min(min_co.x, w.x)
            min_co.y = min(min_co.y, w.y)
            min_co.z = min(min_co.z, w.z)
            max_co.x = max(max_co.x, w.x)
            max_co.y = max(max_co.y, w.y)
            max_co.z = max(max_co.z, w.z)

        total_tris += tris
        total_ngons += ngons
        total_loose += loose
        per_obj[obj.name] = {
            "verts": len(bm.verts),
            "faces": len(bm.faces),
            "tris": tris,
            "ngons": ngons,
            "loose_verts": loose,
            "loc": tuple(round(c, 5) for c in obj.location),
            "rot": tuple(round(c, 5) for c in obj.rotation_euler),
            "scale": tuple(round(c, 5) for c in obj.scale),
        }
        bm.free()

    # Combined watertight / manifold + outward-normal check on a temporary merged bmesh
    bm_all = bmesh.new()
    for obj in child_objs:
        bm_tmp = bmesh.new()
        bm_tmp.from_mesh(obj.data)
        bm_tmp.transform(obj.matrix_world)
        # Copy into bm_all via temporary mesh
        tmp_mesh = bpy.data.meshes.new("_tmp_qa")
        bm_tmp.to_mesh(tmp_mesh)
        bm_tmp.free()
        bm_all.from_mesh(tmp_mesh)
        bpy.data.meshes.remove(tmp_mesh)

    bmesh.ops.remove_doubles(bm_all, verts=bm_all.verts, dist=0.0001)
    bm_all.edges.ensure_lookup_table()
    bm_all.faces.ensure_lookup_table()

    non_manifold_edges = sum(1 for e in bm_all.edges if not e.is_manifold)
    zero_area_faces = sum(1 for f in bm_all.faces if f.calc_area() < 1e-10)
    signed_volume = bm_all.calc_volume(signed=True)

    # Check if recalc_face_normals flips any faces (should be 0 if all normals already face outside)
    orig_normals = [f.normal.copy() for f in bm_all.faces]
    bmesh.ops.recalc_face_normals(bm_all, faces=bm_all.faces)
    flipped_normals = sum(
        1 for f, n_old in zip(bm_all.faces, orig_normals) if f.normal.dot(n_old) < 0.0
    )
    bm_all.free()

    dims = max_co - min_co
    report = {
        "total_tris": total_tris,
        "total_ngons": total_ngons,
        "total_loose_verts": total_loose,
        "combined_non_manifold_edges": non_manifold_edges,
        "zero_area_faces": zero_area_faces,
        "signed_volume_m3": round(signed_volume, 5),
        "flipped_normals_on_recalc": flipped_normals,
        "bbox_min": tuple(round(c, 5) for c in min_co),
        "bbox_max": tuple(round(c, 5) for c in max_co),
        "dimensions_m": (round(dims.x, 4), round(dims.y, 4), round(dims.z, 4)),
        "root_loc": tuple(round(c, 5) for c in root_obj.location),
        "root_scale": tuple(round(c, 5) for c in root_obj.scale),
        "per_object": per_obj,
    }

    print("[QA] Mesh & Topology Report:")
    print(json.dumps(report, indent=2))

    # Strict assertions
    assert 1800 <= total_tris <= 4000, f"Polycount {total_tris} outside 1800..4000!"
    assert total_ngons == 0, f"Found {total_ngons} N-gons!"
    assert total_loose == 0, f"Found {total_loose} loose vertices!"
    assert non_manifold_edges == 0, f"Combined shell has {non_manifold_edges} non-manifold edges!"
    assert zero_area_faces == 0, f"Found {zero_area_faces} zero-area faces!"
    assert flipped_normals == 0, f"Found {flipped_normals} inverted normals!"
    assert signed_volume > 0.0, f"Signed volume must be positive, got {signed_volume}"
    assert abs(min_co.z) < 1e-5, f"Bottom does not touch Z=0: min_z={min_co.z}"
    return report


def verify_glb_unlit(glb_path: str) -> dict:
    """Parse the GLB JSON chunk directly to verify KHR_materials_unlit & +Y Up bounds."""
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and version == 2
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    ext_used = gltf.get("extensionsUsed", [])
    materials = gltf.get("materials", [])
    unlit_flags = [
        ("KHR_materials_unlit" in m.get("extensions", {})) for m in materials
    ]
    nodes = [n.get("name") for n in gltf.get("nodes", [])]

    # Compute overall Y bounds across POSITION accessors
    y_mins, y_maxs = [], []
    for acc in gltf.get("accessors", []):
        if acc.get("type") == "VEC3" and "min" in acc and "max" in acc:
            # Skip normal accessors (whose min/max are around -1..1) by checking mesh primitives
            pass
    pos_acc_indices = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "POSITION" in prim.get("attributes", {}):
                pos_acc_indices.add(prim["attributes"]["POSITION"])
    x_mins, x_maxs, z_mins, z_maxs = [], [], [], []
    for idx in pos_acc_indices:
        acc = gltf["accessors"][idx]
        x_mins.append(acc["min"][0]); x_maxs.append(acc["max"][0])
        y_mins.append(acc["min"][1]); y_maxs.append(acc["max"][1])
        z_mins.append(acc["min"][2]); z_maxs.append(acc["max"][2])

    glb_report = {
        "file_size_bytes": os.path.getsize(glb_path),
        "extensionsUsed": ext_used,
        "materials_count": len(materials),
        "material_names": [m.get("name") for m in materials],
        "all_materials_unlit": all(unlit_flags) and len(unlit_flags) > 0,
        "nodes": nodes,
        "gltf_bbox_min_xyz": [round(min(x_mins), 4), round(min(y_mins), 4), round(min(z_mins), 4)],
        "gltf_bbox_max_xyz": [round(max(x_maxs), 4), round(max(y_maxs), 4), round(max(z_maxs), 4)],
    }
    print("[QA] GLB Verification Report:")
    print(json.dumps(glb_report, indent=2))

    assert "KHR_materials_unlit" in ext_used, "KHR_materials_unlit missing from extensionsUsed!"
    assert glb_report["all_materials_unlit"], f"Not all GLB materials are unlit: {unlit_flags}"
    assert abs(min(y_mins)) < 1e-4, f"GLB min Y should be 0.0, got {min(y_mins)}"
    assert abs(max(y_maxs) - TOTAL_HEIGHT) < 0.01, f"GLB max Y mismatch: {max(y_maxs)}"
    return glb_report


# ============================================================================
# 7. RENDERING PREVIEW IMAGES (PURE FLAT UNLIT, #FFFFFF BACKGROUND)
# ============================================================================
def configure_flat_unlit_render(scene: bpy.types.Scene) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.dither_intensity = 0.0
    scene.render.film_transparent = False

    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = False

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15

    # Pure #FFFFFF flat background world
    world = bpy.data.worlds.new("FlatWhiteWorld")
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.world = world


def aim_camera(cam_obj: bpy.types.Object, location: Vector, target: Vector,
               up_axis: Vector = Vector((0.0, 0.0, 1.0))) -> None:
    """Place camera at location looking directly at target with deterministic up vector."""
    forward = (target - location).normalized()
    right = forward.cross(up_axis).normalized()
    true_up = right.cross(forward).normalized()
    # Camera local axes: +X=right, +Y=true_up, -Z=forward
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x, 0.0),
        (right.y, true_up.y, -forward.y, 0.0),
        (right.z, true_up.z, -forward.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    cam_obj.matrix_world = Matrix.Translation(location) @ rot_mat


def load_png_as_rgb_u8(filepath: str) -> np.ndarray:
    """Load a rendered PNG via bpy.data.images into an HxWx3 uint8 array (top-to-bottom)."""
    img = bpy.data.images.load(filepath, check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    arr = px.reshape((h, w, 4))[::-1, :, :3]  # Flip bottom-up -> top-down, drop alpha
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def render_previews(scene: bpy.types.Scene) -> None:
    configure_flat_unlit_render(scene)

    cam_data = bpy.data.cameras.new("PreviewCamera")
    cam_obj = bpy.data.objects.new("PreviewCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = Vector((0.0, 0.0, TOTAL_HEIGHT * 0.5))

    # --- 1. Render preview_3_4.png (1024x1024 hero 3/4 view matching anh2.png) ---
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100

    cam_data.type = "PERSP"
    cam_data.lens = 82.0
    cam_data.sensor_width = 36.0
    # Hero 3/4 view matching anh2.png: clean open view of rising double wave, waist dent, top rim & drink hole
    az = math.radians(-5.0)
    el = math.radians(25.0)
    dist = 3.85
    cam_pos_34 = target + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    aim_camera(cam_obj, cam_pos_34, target)
    scene.render.filepath = PREVIEW_3_4_PATH
    bpy.ops.render.render(write_still=True)
    print(f"[RENDER] Saved 3/4 preview: {PREVIEW_3_4_PATH}")

    # --- 2. Render 6 views for preview_turnaround.png (2x3 grid, 2400x1600) ---
    tile_size = 800
    scene.render.resolution_x = tile_size
    scene.render.resolution_y = tile_size

    views = [
        # Row 0: 3/4, Front, Side
        ("3_4", "PERSP", 82.0, None, cam_pos_34, target, Vector((0.0, 0.0, 1.0))),
        ("front", "ORTHO", None, 1.56, Vector((0.0, -4.0, target.z)), target, Vector((0.0, 0.0, 1.0))),
        ("side", "ORTHO", None, 1.56, Vector((4.0, 0.0, target.z)), target, Vector((0.0, 0.0, 1.0))),
        # Row 1: Back, Top-Down, Bottom-Up
        ("back", "ORTHO", None, 1.56, Vector((0.0, 4.0, target.z)), target, Vector((0.0, 0.0, 1.0))),
        ("top", "ORTHO", None, 1.08, Vector((0.0, 0.0, 4.0)), target, Vector((0.0, 1.0, 0.0))),
        ("bottom", "ORTHO", None, 1.08, Vector((0.0, 0.0, -4.0)), target, Vector((0.0, 1.0, 0.0))),
    ]

    grid = np.full((tile_size * 2, tile_size * 3, 3), 255, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (vname, ctype, lens, ortho_scale, loc, tgt, up) in enumerate(views):
            cam_data.type = ctype
            if ctype == "PERSP":
                cam_data.lens = lens
            else:
                cam_data.ortho_scale = ortho_scale
            aim_camera(cam_obj, loc, tgt, up_axis=up)

            tmp_path = os.path.join(tmpdir, f"view_{vname}.png")
            scene.render.filepath = tmp_path
            bpy.ops.render.render(write_still=True)

            tile = load_png_as_rgb_u8(tmp_path)
            r_idx = idx // 3
            c_idx = idx % 3
            grid[
                r_idx * tile_size:(r_idx + 1) * tile_size,
                c_idx * tile_size:(c_idx + 1) * tile_size,
                :,
            ] = tile

    write_png_rgb(PREVIEW_TURNAROUND_PATH, grid)
    print(f"[RENDER] Saved 2x3 turnaround preview: {PREVIEW_TURNAROUND_PATH}")

    # Verify exact sRGB hex palette presence in preview_3_4.png
    img_34 = load_png_as_rgb_u8(PREVIEW_3_4_PATH)
    found_colors = {}
    for cname, hex_val in HEX_COLORS.items():
        rgb = np.array(hex_to_srgb_u8(hex_val), dtype=np.int16)
        diff = np.abs(img_34.astype(np.int16) - rgb[None, None, :]).max(axis=2)
        exact_px = int(np.sum(diff <= 1))
        found_colors[f"{cname} ({hex_val})"] = exact_px
    print("[QA] Rendered 3/4 Exact sRGB Pixel Count (tolerance <= 1/255):")
    print(json.dumps(found_colors, indent=2))
    for k, cnt in found_colors.items():
        assert cnt > 50, f"Color {k} barely found or shifted in render ({cnt} px)!"

    # Remove temporary preview camera & world from clean scene before leaving
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)


# ============================================================================
# 8. MAIN PIPELINE EXECUTION
# ============================================================================
def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def main() -> None:
    print("=" * 72)
    print("BUILDING 3D ASSET: Dented_RedSodaCan (Blender 5.3 Flat-Unlit Pipeline)")
    print("=" * 72)

    # 1. Generate 2048x2048 lossless PNG texture
    generate_can_body_texture(TEXTURE_PATH, size=2048)

    # 2. Reset scene cleanly
    clear_scene()
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # 3. Create Flat Unlit materials
    mat_body = create_unlit_material("MAT_Can_Body_Unlit", image_path=TEXTURE_PATH)
    mat_rim = create_unlit_material("MAT_Can_RimGrey", hex_color=HEX_COLORS["RIM_GREY"])
    mat_hole = create_unlit_material("MAT_Can_HoleDark", hex_color=HEX_COLORS["HOLE_DARK"])

    # 4. Create root Empty at Bottom-Center (0, 0, 0)
    root = bpy.data.objects.new("Dented_RedSodaCan", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.collection.objects.link(root)

    # 5. Build all 5 hierarchical mesh components
    obj_body = build_can_body_dented(root, mat_body)
    obj_top_rim = build_can_top_rim(root, mat_rim)
    obj_top_face = build_can_top_face(root, mat_rim)
    obj_drink_hole = build_can_drink_hole(root, mat_hole)
    obj_bottom_base = build_can_bottom_base(root, mat_rim)

    child_objs = [obj_body, obj_top_rim, obj_top_face, obj_drink_hole, obj_bottom_base]

    # 6. Explicitly Apply All Transforms (Loc=0, Rot=0, Scale=1)
    bpy.context.view_layer.update()
    for obj in [root] + child_objs:
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # 7. Run automated mesh, normal, watertight & bounding box QA
    run_mesh_qa(root, child_objs)

    # 8. Configure Standard color management for clean .blend file & save .blend
    configure_flat_unlit_render(scene)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[SAVE] Saved clean Blender file: {BLEND_PATH}")

    # 9. Export glTF 2.0 (.glb, +Y Up, KHR_materials_unlit)
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_texcoords=True,
        export_normals=True,
    )
    print(f"[EXPORT] Exported glTF 2.0 binary: {GLB_PATH}")

    # 10. Verify GLB KHR_materials_unlit & +Y Up bounds
    verify_glb_unlit(GLB_PATH)

    # 11. Render preview_3_4.png and preview_turnaround.png
    render_previews(scene)

    print("=" * 72)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    main()
