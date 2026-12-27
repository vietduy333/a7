"""
build_coffee_cup.py
Automated Blender 5.3 (bpy) pipeline for generating the minimalist
"CoffeeCup_Squeezed" 3D asset, verifying mesh/material/GLB integrity,
saving .blend, exporting glTF 2.0 (.glb with KHR_materials_unlit + COLOR_0),
and rendering 6-angle turnaround + 3/4 preview PNGs.

Usage:
    blender -b --factory-startup --python d:\\down\\lycafe\\build_coffee_cup.py
"""

import json
import math
import os
import struct
import tempfile
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix


# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_BLEND = os.path.join(SCRIPT_DIR, "coffee_cup_squeezed.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "coffee_cup_squeezed.glb")
OUT_TURNAROUND = os.path.join(SCRIPT_DIR, "preview_turnaround.png")
OUT_PREVIEW_34 = os.path.join(SCRIPT_DIR, "preview_3_4.png")

# Approved Option A topology (strictly < 4,500 tris, within lycf.txt 48-64 / 20-24 range)
RADIAL_SEGS = 48
DENT_INTERVALS = 20  # 21 rings across Z: 0.20 -> 0.77, hitting Z = 0.485 exactly at k=10
STRAW_SEGS = 32
AUTO_SMOOTH_DEG = 40.0
MERGE_DIST = 0.0001
POLYCOUNT_BUDGET = 4500

# sRGB Hex Palette (6 material slots; #592319 is baked via COLOR_0 vertex color)
PALETTE_HEX = {
    "Mat_Lid_OffWhite": "#E6E5DF",
    "Mat_Cup_LightGrey": "#D9D8D0",
    "Mat_Band_RustRed": "#7A3427",
    "Mat_Straw_BeigeGrey": "#C4C1B6",
    "Mat_Hole_Charcoal": "#2B2927",
    "Mat_Bottom_Grey": "#C8C7BE",
}
HEX_BAND_BASE = "#7A3427"
HEX_BAND_DEEP = "#592319"

# Geometry Constants (Blender Z-Up, 1.00 unit = cup body height)
Z_BOTTOM = 0.00
Z_BAND_LOW = 0.16
Z_DENT_LOW = 0.20
Z_DENT_HIGH = 0.77
Z_BAND_HIGH = 0.81
Z_LID_BOTTOM = 0.98
Z_BODY_TOP = 1.00
Z_LID_TOP = 1.08

R_LID_OUTER = 0.450
LID_BEVEL = 0.003
R_HOLE = 0.055
HOLE_DEPTH = 0.030

STRAW_TILT_DEG = 12.0
STRAW_R_OUT = 0.0375
STRAW_R_IN = 0.0325
STRAW_Z_BOTTOM = 0.85
STRAW_HEIGHT_ABOVE_LID = 0.64
STRAW_CAVITY_DEPTH = 0.10

R_BOTTOM_OUTER = 0.320
R_BOTTOM_INNER = 0.290
Z_BOTTOM_RECESS = 0.040


# ==============================================================================
# COLOR MANAGEMENT HELPERS (EXACT IEC 61966-2-1 sRGB -> LINEAR RGB)
# ==============================================================================
def srgb_channel_to_linear(c: float) -> float:
    """Convert a single normalized sRGB channel [0, 1] to Linear RGB."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Convert sRGB HEX string (e.g. '#7A3427') to Blender Linear RGBA tuple."""
    h = hex_str.strip().lstrip("#")
    assert len(h) == 6, f"Invalid hex color: {hex_str}"
    r = srgb_channel_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_channel_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_channel_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def lerp_rgba(c0: tuple, c1: tuple, t: float) -> tuple[float, float, float, float]:
    """Linearly interpolate between two RGBA tuples."""
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
        c0[3] + (c1[3] - c0[3]) * t,
    )


# ==============================================================================
# SCENE CLEANUP & UNLIT MATERIALS (KHR_materials_unlit COMPLIANT)
# ==============================================================================
def reset_scene():
    """Clear all objects, meshes, materials, cameras, and lights."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "NONE"
    scene.unit_settings.scale_length = 1.0

    # Ensure pure Standard color transform (no AgX/Filmic desaturation in renders)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def create_unlit_material(name: str, hex_color: str, use_vertex_color: str | None = None) -> bpy.types.Material:
    """
    Create a material using Blender's official glTF KHR_materials_unlit graph:
        LightPath(Is Camera Ray) -> MixShader(Fac)
        TransparentBSDF          -> MixShader(Shader 1)
        Color/VertexColor -> Emission(1.0) -> MixShader(Shader 2)
        MixShader -> MaterialOutput(Surface)

    This renders 100% unlit in EEVEE/Cycles and exports KHR_materials_unlit in glTF 2.0.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    lin_rgba = hex_to_linear_rgba(hex_color, 1.0)

    # Viewport / fallback matte properties
    mat.diffuse_color = lin_rgba
    mat.metallic = 0.0
    mat.roughness = 1.0
    mat.specular_intensity = 0.0
    mat.use_backface_culling = True

    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (500, 0)

    mix_node = nt.nodes.new("ShaderNodeMixShader")
    mix_node.location = (260, 0)

    lp_node = nt.nodes.new("ShaderNodeLightPath")
    lp_node.location = (0, 220)

    transp_node = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp_node.location = (0, 20)

    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.location = (0, -140)
    emit_node.inputs["Strength"].default_value = 1.0

    if use_vertex_color:
        vc_node = nt.nodes.new("ShaderNodeVertexColor")
        vc_node.layer_name = use_vertex_color
        vc_node.location = (-260, -140)
        nt.links.new(vc_node.outputs["Color"], emit_node.inputs["Color"])
    else:
        emit_node.inputs["Color"].default_value = lin_rgba

    nt.links.new(lp_node.outputs["Is Camera Ray"], mix_node.inputs[0])
    nt.links.new(transp_node.outputs["BSDF"], mix_node.inputs[1])
    nt.links.new(emit_node.outputs["Emission"], mix_node.inputs[2])
    nt.links.new(mix_node.outputs["Shader"], out_node.inputs["Surface"])

    return mat


def create_all_materials() -> dict[str, bpy.types.Material]:
    """Create the exact 6 required material slots."""
    mats = {}
    for mat_name, hex_val in PALETTE_HEX.items():
        if mat_name == "Mat_Band_RustRed":
            mats[mat_name] = create_unlit_material(mat_name, hex_val, use_vertex_color="COLOR_0")
        else:
            mats[mat_name] = create_unlit_material(mat_name, hex_val, use_vertex_color=None)
    return mats


# ==============================================================================
# MESH CLEANUP & SHADING HELPERS
# ==============================================================================
def finalize_bmesh_to_object(
    bm: bmesh.types.BMesh,
    name: str,
    materials: list[bpy.types.Material],
    parent: bpy.types.Object,
    auto_smooth_deg: float = AUTO_SMOOTH_DEG,
) -> bpy.types.Object:
    """
    Merge by distance, recalculate outward normals, apply smooth shading with
    sharp edges strictly where dihedral angle > auto_smooth_deg, and link object.
    """
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=MERGE_DIST)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()

    # Smooth shading + Auto Smooth by angle via sharp edge flags (zero modifiers)
    angle_thresh = math.radians(auto_smooth_deg)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) <= angle_thresh
        else:
            e.smooth = False

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for mat in materials:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return obj


def bridge_rings(bm: bmesh.types.BMesh, ring_a: list, ring_b: list, mat_idx: int = 0):
    """Create a clean quad strip bridging two aligned vertex rings."""
    n = len(ring_a)
    assert len(ring_b) == n
    for j in range(n):
        jn = (j + 1) % n
        f = bm.faces.new((ring_a[j], ring_a[jn], ring_b[jn], ring_b[j]))
        f.material_index = mat_idx


def cap_ring_to_center(bm: bmesh.types.BMesh, ring: list, center_vert, flip: bool = False, mat_idx: int = 0):
    """Cap a ring to a center vertex using pure triangles (0 N-gons)."""
    n = len(ring)
    for j in range(n):
        jn = (j + 1) % n
        if flip:
            f = bm.faces.new((ring[jn], ring[j], center_vert))
        else:
            f = bm.faces.new((ring[j], ring[jn], center_vert))
        f.material_index = mat_idx


# ==============================================================================
# MATHEMATICAL DENT FORMULA (lycf.txt Section 3.1 & 3.2)
# ==============================================================================
def base_radius(z: float) -> float:
    return 0.32 + 0.09 * z


def dent_depth(z: float, theta: float) -> float:
    """
    Exact squeeze dent depth formula from lycf.txt §3.2.
    Strictly 0.0 outside Z: 0.20 -> 0.77 so boundaries remain perfectly circular.
    """
    if z <= Z_DENT_LOW or z >= Z_DENT_HIGH:
        return 0.0

    u = (z - Z_DENT_LOW) / (Z_DENT_HIGH - Z_DENT_LOW)
    f_z = math.sin(math.pi * u) ** 1.2

    r0 = base_radius(z)
    x0 = r0 * math.cos(theta)
    s = math.sin(theta)

    base_d = f_z * (0.19 + 0.13 * (s * s))
    crease_z = 0.485 + 0.04 * x0
    front_weight = max(0.0, -s) ** 3
    crease_d = 0.04 * math.exp(-((z - crease_z) ** 2) / 0.0025) * front_weight

    return base_d + crease_d


# ==============================================================================
# COMPONENT BUILDERS
# ==============================================================================
def build_cup_body(mats: dict, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build Cup_Body:
    - Single manifold mesh with 2 material slots (Mat_Cup_LightGrey & Mat_Band_RustRed)
      to prevent Z-fighting at Z = 0.16 and Z = 0.81.
    - Lock rings at Z = 0.00, 0.16, 0.20, 0.77, 0.81, 0.98, 1.00 + 20 intervals in 0.20->0.77.
    - Subtle 0.003 chamfer on bottom outer rim.
    - Closed top cap at Z = 1.00 (inside Cup_Lid) and closed bottom internal cap at Z = 0.048
      (behind Cup_BottomInner) for 100% watertight manifold topology.
    - COLOR_0 (FLOAT_COLOR, CORNER) smoothly interpolating #7A3427 -> #592319 on Cup_Band.
    """
    bm = bmesh.new()
    depth_layer = bm.verts.layers.float.new("dent_depth")
    thetas = [2.0 * math.pi * j / RADIAL_SEGS for j in range(RADIAL_SEGS)]

    # Build ordered Z rings for the outer wall (from bottom chamfer up to Z = 1.00)
    dent_zs = [
        Z_DENT_LOW + (Z_DENT_HIGH - Z_DENT_LOW) * (k / DENT_INTERVALS)
        for k in range(DENT_INTERVALS + 1)
    ]
    outer_profile: list[tuple[float, float | None, bool]] = [
        # (z, fixed_r_or_None_for_formula, is_outer_wall)
        (0.000, R_BOTTOM_OUTER - 0.003, True),  # bottom outer chamfer start at Z=0.00
        (0.003, base_radius(0.003), True),      # bottom outer chamfer end
        (Z_BAND_LOW, None, True),               # Z = 0.16 exact band lower seam
    ]
    for z_val in dent_zs:
        outer_profile.append((z_val, None, True))
    outer_profile.extend([
        (Z_BAND_HIGH, None, True),              # Z = 0.81 exact band upper seam
        (Z_LID_BOTTOM, None, True),             # Z = 0.98 lid overlap seam
        (Z_BODY_TOP, None, True),               # Z = 1.00 cup rim inside lid
    ])

    # Internal closed bottom rings (watertight seam with Cup_BottomInner at R=0.290, Z=0.00)
    # Tucked upward behind Cup_BottomInner (Z=0.048 > 0.043) so zero overlap / Z-fighting
    ring_internal_top = [
        bm.verts.new((0.305 * math.cos(th), 0.305 * math.sin(th), 0.048))
        for th in thetas
    ]
    ring_bottom_inner = [
        bm.verts.new((R_BOTTOM_INNER * math.cos(th), R_BOTTOM_INNER * math.sin(th), 0.000))
        for th in thetas
    ]
    for v in ring_internal_top + ring_bottom_inner:
        v[depth_layer] = 0.0

    # Create outer wall rings with exact dent formula
    outer_rings = []
    for z_val, fixed_r, _ in outer_profile:
        ring = []
        for th in thetas:
            if fixed_r is not None:
                r = fixed_r
                d = 0.0
            else:
                d = dent_depth(z_val, th)
                clamped_d = min(max(d, 0.0), 0.38)
                r = base_radius(z_val) * (1.0 - clamped_d)
            v = bm.verts.new((r * math.cos(th), r * math.sin(th), z_val))
            v[depth_layer] = d
            ring.append(v)
        outer_rings.append((z_val, ring))

    # Stitch internal bottom cap -> internal wall -> bottom contact rim -> outer wall -> top cap
    v_bot_center = bm.verts.new((0.0, 0.0, 0.048))
    v_bot_center[depth_layer] = 0.0
    v_top_center = bm.verts.new((0.0, 0.0, Z_BODY_TOP))
    v_top_center[depth_layer] = 0.0

    # Slot 0 = Mat_Cup_LightGrey, Slot 1 = Mat_Band_RustRed
    cap_ring_to_center(bm, ring_internal_top, v_bot_center, flip=False, mat_idx=0)
    bridge_rings(bm, ring_internal_top, ring_bottom_inner, mat_idx=0)
    bridge_rings(bm, ring_bottom_inner, outer_rings[0][1], mat_idx=0)

    for i in range(len(outer_rings) - 1):
        z0, r_a = outer_rings[i]
        z1, r_b = outer_rings[i + 1]
        z_mid = 0.5 * (z0 + z1)
        mat_idx = 1 if (Z_BAND_LOW - 1e-6 <= z_mid <= Z_BAND_HIGH + 1e-6) else 0
        bridge_rings(bm, r_a, r_b, mat_idx=mat_idx)

    cap_ring_to_center(bm, outer_rings[-1][1], v_top_center, flip=False, mat_idx=0)

    # Extract per-vertex dent depth BEFORE freeing bmesh (after remove_doubles keeps layer!)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=MERGE_DIST)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()

    # Re-apply auto smooth & build mesh while preserving depth_layer
    angle_thresh = math.radians(AUTO_SMOOTH_DEG)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2:
            # Ensure front dent & crease never receive hard edges
            z_avg = 0.5 * (e.verts[0].co.z + e.verts[1].co.z)
            if Z_DENT_LOW - 1e-4 < z_avg < Z_DENT_HIGH + 1e-4:
                e.smooth = True
            else:
                e.smooth = e.calc_face_angle(0.0) <= angle_thresh
        else:
            e.smooth = False

    bm.verts.index_update()
    vert_depths = [v[depth_layer] for v in bm.verts]

    mesh = bpy.data.meshes.new("Cup_Body")
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mats["Mat_Cup_LightGrey"])
    mesh.materials.append(mats["Mat_Band_RustRed"])

    # Bake COLOR_0 Color Attribute (FLOAT_COLOR, CORNER domain for zero seam bleed)
    color_attr = mesh.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="CORNER")
    mesh.color_attributes.active_color = color_attr
    mesh.color_attributes.render_color_index = 0

    c_base = hex_to_linear_rgba(HEX_BAND_BASE, 1.0)
    c_deep = hex_to_linear_rgba(HEX_BAND_DEEP, 1.0)
    c_white = (1.0, 1.0, 1.0, 1.0)

    for poly in mesh.polygons:
        is_band = (poly.material_index == 1)
        for loop_idx in poly.loop_indices:
            if is_band:
                v_idx = mesh.loops[loop_idx].vertex_index
                d = vert_depths[v_idx]
                t = min(max(d / 0.34, 0.0), 1.0)
                color_attr.data[loop_idx].color = lerp_rgba(c_base, c_deep, t)
            else:
                color_attr.data[loop_idx].color = c_white

    obj = bpy.data.objects.new("Cup_Body", mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return obj


def build_cup_lid(mats: dict, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build Cup_Lid:
    - Height Z: 0.98 -> 1.08 (overlaps cup mouth by 0.02 to eliminate light gaps).
    - R_outer = 0.450, 2-segment 0.003 bevel at top and bottom outer edges.
    - Top face constructed cleanly by bridging two concentric rings (R_hole=0.055 and R=0.447)
      using bmesh.ops.bridge_loops (no Boolean, 0 N-gons).
    - Closed manifold solid whose hidden internal cavity clears Cup_StrawHole completely.
    """
    bm = bmesh.new()
    thetas = [2.0 * math.pi * j / RADIAL_SEGS for j in range(RADIAL_SEGS)]

    b = LID_BEVEL
    c45 = math.cos(math.pi / 4.0)  # 0.70710678

    # Closed loop profile of lid cross-section (9 rings, all clean quads, 0 N-gons)
    profile_rz = [
        (R_HOLE, Z_LID_TOP),                                     # 0: top hole rim
        (R_LID_OUTER - b, Z_LID_TOP),                            # 1: top flat outer edge (bridged)
        (R_LID_OUTER - b + b * c45, Z_LID_TOP - b + b * c45),    # 2: top bevel mid (2-seg)
        (R_LID_OUTER, Z_LID_TOP - b),                            # 3: top bevel end
        (R_LID_OUTER, Z_LID_BOTTOM + b),                         # 4: bottom bevel start
        (R_LID_OUTER - b + b * c45, Z_LID_BOTTOM + b - b * c45), # 5: bottom bevel mid (2-seg)
        (R_LID_OUTER - b, Z_LID_BOTTOM),                         # 6: bottom bevel end
        (0.405, Z_LID_BOTTOM),                                   # 7: underside inner seal into Cup_Body
        (0.060, 1.045),                                          # 8: hidden internal return clearing StrawHole
    ]

    rings = []
    for r, z in profile_rz:
        ring = [bm.verts.new((r * math.cos(th), r * math.sin(th), z)) for th in thetas]
        rings.append(ring)

    # Explicitly create edges on rings 0 & 1 and use bridge_loops for the top lid annulus
    e_ring0 = [bm.edges.new((rings[0][j], rings[0][(j + 1) % RADIAL_SEGS])) for j in range(RADIAL_SEGS)]
    e_ring1 = [bm.edges.new((rings[1][j], rings[1][(j + 1) % RADIAL_SEGS])) for j in range(RADIAL_SEGS)]
    bmesh.ops.bridge_loops(bm, edges=e_ring0 + e_ring1)

    # Bridge remaining rings around the closed cross-section
    for i in range(1, len(rings)):
        r_a = rings[i]
        r_b = rings[(i + 1) % len(rings)]
        bridge_rings(bm, r_a, r_b, mat_idx=0)

    return finalize_bmesh_to_object(bm, "Cup_Lid", [mats["Mat_Lid_OffWhite"]], parent)


def build_cup_straw_hole(mats: dict, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build Cup_StrawHole:
    - Concentric with Cup_Lid top hole (R = 0.055 at Z = 1.080), extruded down 0.030 to Z = 1.050,
      bottom capped cleanly, closed outer backing inside Cup_Lid cavity (R=0.058, Z=1.047)
      so it is 100% closed manifold with zero Z-fighting.
    """
    bm = bmesh.new()
    thetas = [2.0 * math.pi * j / RADIAL_SEGS for j in range(RADIAL_SEGS)]

    ring_top = [bm.verts.new((R_HOLE * math.cos(th), R_HOLE * math.sin(th), Z_LID_TOP)) for th in thetas]
    ring_inner_bot = [
        bm.verts.new((R_HOLE * math.cos(th), R_HOLE * math.sin(th), Z_LID_TOP - HOLE_DEPTH))
        for th in thetas
    ]
    ring_back = [
        bm.verts.new(((R_HOLE + 0.003) * math.cos(th), (R_HOLE + 0.003) * math.sin(th), Z_LID_TOP - HOLE_DEPTH - 0.003))
        for th in thetas
    ]

    v_inner_center = bm.verts.new((0.0, 0.0, Z_LID_TOP - HOLE_DEPTH))
    v_back_center = bm.verts.new((0.0, 0.0, Z_LID_TOP - HOLE_DEPTH - 0.003))

    # Visible dark cavity (wall + floor)
    bridge_rings(bm, ring_top, ring_inner_bot, mat_idx=0)
    cap_ring_to_center(bm, ring_inner_bot, v_inner_center, flip=True, mat_idx=0)

    # Hidden manifold outer backing inside lid
    bridge_rings(bm, ring_back, ring_top, mat_idx=0)
    cap_ring_to_center(bm, ring_back, v_back_center, flip=False, mat_idx=0)

    return finalize_bmesh_to_object(bm, "Cup_StrawHole", [mats["Mat_Hole_Charcoal"]], parent)


def build_cup_straw(mats: dict, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build Cup_Straw:
    - 32 radial segments, pivot at (0, 0, 1.08), tilted +12° toward +X (0° on Y).
    - Baked directly into mesh vertices so Object Transform is identity (0,0,0 / 0,0,0 / 1,1,1).
    - Extends down to Z = 0.85 inside cup, protrudes 0.64 vertically above lid (Z_top = 1.72).
    - R_out = 0.0375, R_in = 0.0325 (wall thickness 0.005), hollowed 0.10 deep at top
      and capped with Mat_Hole_Charcoal.
    """
    bm = bmesh.new()
    alpha = math.radians(STRAW_TILT_DEG)
    cos_a = math.cos(alpha)
    sin_a = math.sin(alpha)

    pivot = Vector((0.0, 0.0, Z_LID_TOP))
    u_axis = Vector((sin_a, 0.0, cos_a))   # Tilted +12° toward +X, 0° on Y
    u_rad = Vector((cos_a, 0.0, -sin_a))   # Perpendicular in X-Z plane
    u_y = Vector((0.0, 1.0, 0.0))          # Perpendicular along Y

    s_bottom = (STRAW_Z_BOTTOM - Z_LID_TOP) / cos_a
    s_top = STRAW_HEIGHT_ABOVE_LID / cos_a
    s_cavity = s_top - STRAW_CAVITY_DEPTH

    phis = [2.0 * math.pi * j / STRAW_SEGS for j in range(STRAW_SEGS)]

    def make_straw_ring(r: float, s: float):
        pts = []
        for phi in phis:
            p = pivot + u_axis * s + u_rad * (r * math.cos(phi)) + u_y * (r * math.sin(phi))
            pts.append(bm.verts.new(p))
        return pts

    v_bot_center = bm.verts.new(pivot + u_axis * s_bottom)
    ring_bot_out = make_straw_ring(STRAW_R_OUT, s_bottom)
    ring_top_out = make_straw_ring(STRAW_R_OUT, s_top)
    ring_top_in = make_straw_ring(STRAW_R_IN, s_top)
    ring_cav_in = make_straw_ring(STRAW_R_IN, s_cavity)
    v_cav_center = bm.verts.new(pivot + u_axis * s_cavity)

    # Slot 0 = Mat_Straw_BeigeGrey, Slot 1 = Mat_Hole_Charcoal
    cap_ring_to_center(bm, ring_bot_out, v_bot_center, flip=True, mat_idx=0)
    bridge_rings(bm, ring_bot_out, ring_top_out, mat_idx=0)
    bridge_rings(bm, ring_top_out, ring_top_in, mat_idx=0)
    bridge_rings(bm, ring_top_in, ring_cav_in, mat_idx=1)
    cap_ring_to_center(bm, ring_cav_in, v_cav_center, flip=False, mat_idx=1)

    return finalize_bmesh_to_object(
        bm,
        "Cup_Straw",
        [mats["Mat_Straw_BeigeGrey"], mats["Mat_Hole_Charcoal"]],
        parent,
    )


def build_cup_bottom_inner(mats: dict, parent: bpy.types.Object) -> bpy.types.Object:
    """
    Build Cup_BottomInner:
    - Watertight contact at R = 0.290, Z = 0.000 with Cup_Body's flat floor rim.
    - Visible recessed wall rising to Z = 0.040 and flat recessed disc at Z = 0.040.
    - Closed manifold back shell at Z = 0.043 (strictly separated from Cup_Body's Z = 0.048
      internal cap -> zero Z-fighting, 0 non-manifold edges).
    """
    bm = bmesh.new()
    thetas = [2.0 * math.pi * j / RADIAL_SEGS for j in range(RADIAL_SEGS)]

    ring_rim = [bm.verts.new((R_BOTTOM_INNER * math.cos(th), R_BOTTOM_INNER * math.sin(th), 0.000)) for th in thetas]
    ring_recess = [
        bm.verts.new(((R_BOTTOM_INNER - 0.002) * math.cos(th), (R_BOTTOM_INNER - 0.002) * math.sin(th), Z_BOTTOM_RECESS))
        for th in thetas
    ]
    ring_back = [
        bm.verts.new(((R_BOTTOM_INNER + 0.005) * math.cos(th), (R_BOTTOM_INNER + 0.005) * math.sin(th), Z_BOTTOM_RECESS + 0.003))
        for th in thetas
    ]

    v_recess_center = bm.verts.new((0.0, 0.0, Z_BOTTOM_RECESS))
    v_back_center = bm.verts.new((0.0, 0.0, Z_BOTTOM_RECESS + 0.003))

    # Visible recessed cavity (wall + bottom disc)
    bridge_rings(bm, ring_rim, ring_recess, mat_idx=0)
    cap_ring_to_center(bm, ring_recess, v_recess_center, flip=True, mat_idx=0)

    # Closed manifold back shell hidden inside Cup_Body
    bridge_rings(bm, ring_back, ring_rim, mat_idx=0)
    cap_ring_to_center(bm, ring_back, v_back_center, flip=False, mat_idx=0)

    return finalize_bmesh_to_object(bm, "Cup_BottomInner", [mats["Mat_Bottom_Grey"]], parent)


# ==============================================================================
# QA AUDITING (MESH INTEGRITY, TRANSFORMS, MATERIALS, GLB BINARY VERIFICATION)
# ==============================================================================
def run_mesh_qa(root: bpy.types.Object) -> dict:
    """Audit all meshes for manifoldness, N-gons, polycount, transforms, and dimensions."""
    expected_children = ["Cup_Body", "Cup_Lid", "Cup_StrawHole", "Cup_Straw", "Cup_BottomInner"]
    actual_children = [obj.name for obj in root.children]
    assert set(actual_children) == set(expected_children), (
        f"Hierarchy mismatch! Expected {expected_children}, got {actual_children}"
    )
    assert len(bpy.data.materials) == 6, f"Expected 6 materials, found {len(bpy.data.materials)}"

    total_tris = 0
    per_mesh = {}
    z_min_global = float("inf")
    z_max_global = float("-inf")

    for obj in root.children:
        assert tuple(round(v, 6) for v in obj.location) == (0.0, 0.0, 0.0), f"{obj.name} location != 0"
        assert tuple(round(v, 6) for v in obj.rotation_euler) == (0.0, 0.0, 0.0), f"{obj.name} rotation != 0"
        assert tuple(round(v, 6) for v in obj.scale) == (1.0, 1.0, 1.0), f"{obj.name} scale != 1"

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        loose_verts = sum(1 for v in bm.verts if len(v.link_edges) == 0)
        loose_edges = sum(1 for e in bm.edges if len(e.link_faces) == 0)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        zs = [v.co.z for v in bm.verts]
        z_min_global = min(z_min_global, min(zs))
        z_max_global = max(z_max_global, max(zs))
        bm.free()

        per_mesh[obj.name] = {
            "tris": tris,
            "non_manifold": non_manifold,
            "loose_verts": loose_verts,
            "loose_edges": loose_edges,
            "ngons": ngons,
        }
        total_tris += tris

        assert non_manifold == 0, f"{obj.name} has {non_manifold} non-manifold edges!"
        assert loose_verts == 0, f"{obj.name} has {loose_verts} loose verts!"
        assert loose_edges == 0, f"{obj.name} has {loose_edges} loose edges!"
        assert ngons == 0, f"{obj.name} has {ngons} N-gons!"

    # Verify minimum front-back wall clearance at Z = 0.485
    body_obj = bpy.data.objects["Cup_Body"]
    y_vals_mid = [
        v.co.y for v in body_obj.data.vertices
        if abs(v.co.z - 0.485) < 0.005 and abs(v.co.x) < 0.05
    ]
    min_front_back_dist = max(y_vals_mid) - min(y_vals_mid)
    assert min_front_back_dist >= 0.45, f"Front-back wall clearance too small: {min_front_back_dist:.4f}"

    # Verify Z_min sits cleanly on Z = 0.00
    assert abs(z_min_global) < 1e-5, f"Bottom does not touch Z=0.00 (Z_min={z_min_global})"

    # Verify Cup_Straw tilt angle (+12° in X-Z, 0° in Y-Z)
    straw_obj = bpy.data.objects["Cup_Straw"]
    top_verts = [v.co for v in straw_obj.data.vertices if v.co.z > 1.70]
    top_center = sum(top_verts, Vector((0, 0, 0))) / len(top_verts)
    straw_vec = top_center - Vector((0.0, 0.0, Z_LID_TOP))
    tilt_x_deg = math.degrees(math.atan2(straw_vec.x, straw_vec.z))
    tilt_y_deg = math.degrees(math.atan2(straw_vec.y, straw_vec.z))
    assert abs(tilt_x_deg - STRAW_TILT_DEG) < 0.05, f"Straw X tilt mismatch: {tilt_x_deg:.3f}°"
    assert abs(tilt_y_deg) < 1e-4, f"Straw Y tilt not zero: {tilt_y_deg:.5f}°"

    # Verify COLOR_0 range on Cup_Body
    col_attr = body_obj.data.color_attributes["COLOR_0"]
    band_r = []
    for poly in body_obj.data.polygons:
        if poly.material_index == 1:
            for li in poly.loop_indices:
                band_r.append(col_attr.data[li].color[0])
    c_base_r = hex_to_linear_rgba(HEX_BAND_BASE)[0]
    c_deep_r = hex_to_linear_rgba(HEX_BAND_DEEP)[0]
    assert abs(max(band_r) - c_base_r) < 1e-4, f"COLOR_0 max R mismatch: {max(band_r)} vs {c_base_r}"
    assert abs(min(band_r) - c_deep_r) < 1e-4, f"COLOR_0 min R mismatch: {min(band_r)} vs {c_deep_r}"

    # Verify polycount budget
    assert total_tris < POLYCOUNT_BUDGET, f"Polycount {total_tris} exceeds budget {POLYCOUNT_BUDGET}!"

    return {
        "total_tris": total_tris,
        "per_mesh": per_mesh,
        "z_min": z_min_global,
        "z_max": z_max_global,
        "front_back_clearance": min_front_back_dist,
        "straw_tilt_x_deg": tilt_x_deg,
        "straw_tilt_y_deg": tilt_y_deg,
    }


def verify_glb_file(glb_path: str) -> dict:
    """Parse exported GLB binary JSON chunk to verify KHR_materials_unlit, COLOR_0, colors, and Y-Up."""
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF" and version == 2, "Invalid GLB header"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON", "First GLB chunk is not JSON"
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    ext_used = gltf.get("extensionsUsed", [])
    assert "KHR_materials_unlit" in ext_used, f"KHR_materials_unlit missing from extensionsUsed: {ext_used}"

    materials = gltf.get("materials", [])
    assert len(materials) == 6, f"Expected 6 materials in GLB, found {len(materials)}"
    for m in materials:
        assert "KHR_materials_unlit" in m.get("extensions", {}), f"Material {m['name']} missing KHR_materials_unlit"
        mname = m["name"]
        if mname != "Mat_Band_RustRed":
            expected_lin = hex_to_linear_rgba(PALETTE_HEX[mname])[:3]
            actual_bcf = m["pbrMetallicRoughness"]["baseColorFactor"][:3]
            for a, e in zip(actual_bcf, expected_lin):
                assert abs(a - e) < 1e-3, f"GLB color mismatch on {mname}: {actual_bcf} vs {expected_lin}"

    # Verify COLOR_0 exists on Cup_Body's Mat_Band_RustRed primitive
    mat_idx_band = next(i for i, m in enumerate(materials) if m["name"] == "Mat_Band_RustRed")
    found_color0 = False
    y_mins = []
    accessors = gltf["accessors"]
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_acc = accessors[prim["attributes"]["POSITION"]]
            if "min" in pos_acc:
                y_mins.append(pos_acc["min"][1])
            if prim.get("material") == mat_idx_band and "COLOR_0" in prim["attributes"]:
                found_color0 = True

    assert found_color0, "COLOR_0 attribute missing on Mat_Band_RustRed primitive in GLB!"
    min_y = min(y_mins)
    assert abs(min_y) < 1e-4, f"GLB +Y Up bottom min_y != 0.0 ({min_y})"

    return {
        "file_size_bytes": os.path.getsize(glb_path),
        "extensions_used": ext_used,
        "material_count": len(materials),
        "has_color_0": found_color0,
        "glb_min_y": min_y,
    }


# ==============================================================================
# RENDERING PREVIEWS (preview_3_4.png & 6-ANGLE preview_turnaround.png)
# ==============================================================================
def setup_render_environment():
    """Configure EEVEE with pure black #000000 world and Standard view transform."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("Preview_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 1.0

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False


def aim_camera(cam_obj: bpy.types.Object, location: tuple, target: tuple, roll_deg: float = 0.0, up_axis: str = "Y"):
    """Position and aim camera cleanly toward target, with optional Z-axis roll."""
    loc = Vector(location)
    tgt = Vector(target)
    direction = (tgt - loc).normalized()

    # Special handling when looking straight along +/-Z
    if abs(direction.z) > 0.999:
        if direction.z < 0:
            # Top-down camera looking along -Z; default +Y up, rolled by roll_deg around Z
            cam_obj.rotation_euler = (0.0, 0.0, math.radians(roll_deg))
        else:
            # Bottom-up camera looking along +Z
            cam_obj.rotation_euler = (math.pi, 0.0, math.radians(roll_deg))
    else:
        rot_quat = direction.to_track_quat("-Z", up_axis)
        cam_obj.rotation_euler = rot_quat.to_euler()
        if abs(roll_deg) > 1e-6:
            cam_obj.rotation_euler.rotate_axis("Z", math.radians(roll_deg))

    cam_obj.location = loc


def render_image_to_numpy(scene: bpy.types.Scene, width: int, height: int, tmp_path: str) -> np.ndarray:
    """Render current scene camera to PNG and load back as (H, W, 4) float32 numpy array."""
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_path)
    arr = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape((height, width, 4))


def create_label_object(text: str, font_obj, mat_white: bpy.types.Material, cam_obj: bpy.types.Object) -> bpy.types.Object:
    """Create a crisp unlit white Vietnamese text label positioned at the bottom of a tile."""
    curve = bpy.data.curves.new(name=f"Label_{text}", type="FONT")
    curve.body = text
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = 0.095
    if font_obj is not None:
        curve.font = font_obj
    curve.materials.append(mat_white)

    txt_obj = bpy.data.objects.new(f"Label_{text}", curve)
    bpy.context.collection.objects.link(txt_obj)
    txt_obj.parent = cam_obj
    # Placed in camera local space: Z = -1.0 (in front of ortho camera), Y = -0.82 (near bottom)
    txt_obj.location = (0.0, -0.82, -1.0)
    txt_obj.rotation_euler = (0.0, 0.0, 0.0)
    return txt_obj


def render_previews():
    """Render preview_3_4.png (1024x1024) and 6-view preview_turnaround.png (1920x1280)."""
    setup_render_environment()
    scene = bpy.context.scene

    cam_data = bpy.data.cameras.new("Preview_Cam")
    cam_obj = bpy.data.objects.new("Preview_Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1. High-resolution 3/4 Perspective Hero Shot (1024x1024, FOV 35°)
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(35.0)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0
    aim_camera(cam_obj, location=(-1.20, -3.35, 2.40), target=(0.04, 0.0, 0.85))
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.filepath = OUT_PREVIEW_34
    bpy.ops.render.render(write_still=True)

    # 2. 6-Angle Turnaround Grid (2 rows x 3 cols, 640x640 per tile -> 1920x1280)
    tile_w, tile_h = 640, 640
    grid_w, grid_h = tile_w * 3, tile_h * 2
    grid_pixels = np.zeros((grid_h, grid_w, 4), dtype=np.float32)
    grid_pixels[:, :, 3] = 1.0

    # Load a Windows font with full Vietnamese Unicode support
    font_obj = None
    for fpath in [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]:
        if os.path.exists(fpath):
            font_obj = bpy.data.fonts.load(fpath)
            break

    # Temporary unlit white material strictly for the 2D label overlay pass
    mat_label = create_unlit_material("_Temp_Label_White", "#FFFFFF", use_vertex_color=None)

    # Separate clean ortho camera solely for rendering Vietnamese text labels
    label_cam_data = bpy.data.cameras.new("_Temp_Label_Cam")
    label_cam_data.type = "ORTHO"
    label_cam_data.ortho_scale = 2.0
    label_cam_obj = bpy.data.objects.new("_Temp_Label_Cam", label_cam_data)
    bpy.context.collection.objects.link(label_cam_obj)
    label_cam_obj.location = (100.0, 100.0, 100.0)
    label_cam_obj.rotation_euler = (0.0, 0.0, 0.0)

    # Panel definitions matching anh1.png layout (row 0 = top, row 1 = bottom)
    panels = [
        # Top row
        {
            "row": 0, "col": 0, "label": "CHÍNH DIỆN",
            "type": "ORTHO", "ortho_scale": 2.35,
            "loc": (0.0, -4.0, 0.78), "target": (0.0, 0.0, 0.78), "roll": 0.0,
        },
        {
            "row": 0, "col": 1, "label": "SAU",
            "type": "ORTHO", "ortho_scale": 2.35,
            "loc": (0.0, 4.0, 0.78), "target": (0.0, 0.0, 0.78), "roll": 0.0,
        },
        {
            "row": 0, "col": 2, "label": "NGHIÊNG 1/2",
            "type": "ORTHO", "ortho_scale": 2.35,
            "loc": (-4.0, 0.0, 0.78), "target": (0.0, 0.0, 0.78), "roll": 0.0,
        },
        # Bottom row
        {
            "row": 1, "col": 0, "label": "NGHIÊNG 3/4",
            "type": "PERSP", "fov": 35.0,
            "loc": (-1.35, -3.75, 2.65), "target": (0.04, 0.0, 0.76), "roll": 0.0,
        },
        {
            "row": 1, "col": 1, "label": "TỪ DƯỚI LÊN",
            "type": "ORTHO", "ortho_scale": 2.05,
            "loc": (0.0, -0.08, -4.0), "target": (0.0, -0.08, 0.0), "roll": 0.0,
        },
        {
            "row": 1, "col": 2, "label": "TỪ TRÊN XUỐNG",
            "type": "ORTHO", "ortho_scale": 2.05,
            # Camera rolled -55° around Z so +X tilted straw points cleanly up-right (~2 o'clock)
            "loc": (0.0, 0.0, 4.0), "target": (0.0, 0.0, 0.0), "roll": -55.0,
        },
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_tile = os.path.join(tmpdir, "tile.png")
        tmp_lbl = os.path.join(tmpdir, "label.png")

        for p in panels:
            # Render 3D cup view
            scene.camera = cam_obj
            cam_data.type = p["type"]
            if p["type"] == "ORTHO":
                cam_data.ortho_scale = p["ortho_scale"]
            else:
                cam_data.lens_unit = "FOV"
                cam_data.angle = math.radians(p["fov"])

            # Slight vertical shift on top-down tile so cup sits cleanly above the bottom label
            if p["label"] == "TỪ TRÊN XUỐNG":
                rad = math.radians(p["roll"])
                # Shift target slightly toward camera's local -Y so cup moves slightly up in frame
                shift = 0.08
                dx = -shift * math.sin(rad)
                dy = shift * math.cos(rad)
                aim_camera(cam_obj, (dx, dy, 4.0), (dx, dy, 0.0), roll_deg=p["roll"])
            else:
                aim_camera(cam_obj, p["loc"], p["target"], roll_deg=p["roll"])

            tile_arr = render_image_to_numpy(scene, tile_w, tile_h, tmp_tile)

            # Render label text onto black background and screen-composite (max)
            txt_obj = create_label_object(p["label"], font_obj, mat_label, label_cam_obj)
            scene.camera = label_cam_obj
            lbl_arr = render_image_to_numpy(scene, tile_w, tile_h, tmp_lbl)
            bpy.data.objects.remove(txt_obj, do_unlink=True)

            combined = np.maximum(tile_arr, lbl_arr)

            # Note: Blender image pixel arrays are bottom-to-top (row 0 = top -> y_start = tile_h)
            y_start = (1 - p["row"]) * tile_h
            x_start = p["col"] * tile_w
            grid_pixels[y_start : y_start + tile_h, x_start : x_start + tile_w, :] = combined

    # Save composited 1920x1280 turnaround PNG directly (already in exact Standard sRGB)
    out_img = bpy.data.images.new("Turnaround_Grid", width=grid_w, height=grid_h, alpha=False)
    out_img.colorspace_settings.name = "sRGB"
    out_img.pixels.foreach_set(grid_pixels.ravel())
    out_img.filepath_raw = OUT_TURNAROUND
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)

    # Clean up temporary preview assets
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.objects.remove(label_cam_obj, do_unlink=True)
    bpy.data.materials.remove(mat_label)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    reset_scene()
    mats = create_all_materials()

    # Root empty at (0, 0, 0)
    root = bpy.data.objects.new("CoffeeCup_Squeezed_Root", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    bpy.context.collection.objects.link(root)

    # Build all 5 mesh components
    build_cup_body(mats, root)
    build_cup_lid(mats, root)
    build_cup_straw_hole(mats, root)
    build_cup_straw(mats, root)
    build_cup_bottom_inner(mats, root)

    # 1. Run pre-export QA audit
    qa_report = run_mesh_qa(root)

    # 2. Save clean .blend file (contains strictly the 6-node asset hierarchy + 6 materials)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    # 3. Export glTF 2.0 .glb (+Y Up, KHR_materials_unlit, COLOR_0)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
        export_vertex_color="MATERIAL",
        export_normals=True,
        export_texcoords=False,
        export_cameras=False,
        export_lights=False,
    )

    # 4. Verify exported .glb binary JSON chunk
    glb_report = verify_glb_file(OUT_GLB)

    # 5. Render preview_3_4.png and 6-view preview_turnaround.png
    render_previews()

    # Print structured QA report
    print("=" * 68)
    print("COFFEE CUP SQUEEZED - PIPELINE QA REPORT")
    print("=" * 68)
    print(f"Total Triangles       : {qa_report['total_tris']} / {POLYCOUNT_BUDGET} budget (PASS)")
    for mname, info in qa_report["per_mesh"].items():
        print(
            f"  - {mname:16s}: {info['tris']:4d} tris | "
            f"non_manifold={info['non_manifold']} | ngons={info['ngons']} | "
            f"loose=({info['loose_verts']},{info['loose_edges']})"
        )
    print(f"Z Bounds (Blender)    : [{qa_report['z_min']:.6f}, {qa_report['z_max']:.6f}]")
    print(f"Min Front-Back Dist   : {qa_report['front_back_clearance']:.4f} unit (>= 0.45 PASS)")
    print(f"Straw Tilt Angle      : X={qa_report['straw_tilt_x_deg']:+.3f} deg, Y={qa_report['straw_tilt_y_deg']:+.5f} deg (PASS)")
    print(f"GLB File Size         : {glb_report['file_size_bytes']:,} bytes")
    print(f"GLB Extensions Used   : {glb_report['extensions_used']}")
    print(f"GLB Materials         : {glb_report['material_count']} (all KHR_materials_unlit)")
    print(f"GLB COLOR_0 Exported  : {glb_report['has_color_0']}")
    print(f"GLB Y-Up Min Y        : {glb_report['glb_min_y']:.6f}")
    print("Output Files:")
    for p in [OUT_BLEND, OUT_GLB, OUT_TURNAROUND, OUT_PREVIEW_34]:
        print(f"  - {p} ({os.path.getsize(p):,} bytes)")
    print("=" * 68)


if __name__ == "__main__":
    main()
