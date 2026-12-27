"""Shared high-level procedural 3D assembly helpers for rooms, shops, buildings, and towns.

Built over `strata_python.model3d.builder` so Potion Shop sets/props (`shop.py`), the building/town generators, and
future game makers reuse one consistent set of woodwork, openings, landmarks, street furniture and physics-rigged
sub-assemblies — all with discrete named parts and `KHR_physics_rigid_bodies` joints for opening, breaking, or
modifying parts cleanly."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from strata_python.colours import hex_value
from strata_python.film_looks import oklab_to_srgb, srgb_to_oklab
from strata_python.model3d.builder import (
    Axis,
    Facing,
    PhysicsJoint,
    SceneBuilder,
    Vec3,
    wall_box,
    wall_frame,
    wall_point,
)
from strata_python.model3d.params import SeededRNG

# ---- colour / palette helpers (OKLCh shifts, matching `strata_python.colours`) ---------------------------------------


def _to_lch(colour: str) -> tuple[float, float, float]:
    clean = hex_value(colour)
    r, g, b = (int(clean[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
    lightness, a, b2 = srgb_to_oklab((r, g, b))
    return lightness, math.hypot(a, b2), math.degrees(math.atan2(b2, a)) % 360.0


def _from_lch(lightness: float, chroma: float, hue: float) -> str:
    cl = max(0.02, min(0.98, lightness))
    cc = max(0.0, chroma)
    rad = math.radians(hue)
    rgb = oklab_to_srgb(cl, cc * math.cos(rad), cc * math.sin(rad))
    return "#" + "".join(f"{round(min(1.0, max(0.0, c)) * 255):02x}" for c in rgb)


def shift_lightness(colour: str, delta: float) -> str:
    """Shift an sRGB hex colour lighter (`delta > 0`) or darker (`delta < 0`) in OKLCh."""
    light, chroma, hue = _to_lch(colour)
    return _from_lch(light + delta, chroma, hue)


def jitter_hex(
    colour: str,
    rng: SeededRNG,
    *,
    lightness: float = 0.04,
    chroma: float = 0.015,
    hue_deg: float = 4.0,
) -> str:
    """Subtle organic shade variation around `colour` for planks, bricks, roofs, or books."""
    light, ch, hue = _to_lch(colour)
    return _from_lch(
        light + rng.uniform(-lightness, lightness),
        ch + rng.uniform(-chroma, chroma),
        hue + rng.uniform(-hue_deg, hue_deg),
    )


def wood_shades(base_hex: str, rng: SeededRNG, count: int = 4) -> list[str]:
    """Generate `count` cohesive plank shades around `base_hex` (mirrors Potion Shop's varied wood)."""
    return [jitter_hex(base_hex, rng, lightness=0.06, chroma=0.018, hue_deg=5.0) for _ in range(max(1, count))]


# ---- woodwork & structural surfaces ----------------------------------------------------------------------------------


def add_plank_surface(
    scene: SceneBuilder,
    node: str,
    materials: Sequence[str],
    origin: Vec3,
    width: float,
    length: float,
    *,
    plank_width: float = 0.22,
    thickness: float = 0.04,
    gap: float = 0.008,
    facing: Facing | Literal["py"] = "py",
    bevel: float = 0.006,
    rng: SeededRNG | None = None,
    uv_scale: float = 1.0,
) -> None:
    """Tile a floor, wall, dock, or counter face with slightly varied wooden planks."""
    if not materials:
        raise ValueError("add_plank_surface requires at least one material.")
    count = max(1, round(width / max(plank_width, 0.05)))
    step = width / count
    pw = max(0.02, step - gap)
    ox, oy, oz = origin
    for i in range(count):
        mat = materials[rng.randint(0, len(materials) - 1) if rng is not None else i % len(materials)]
        mb = scene.mesh(node, mat)
        u0 = i * step + gap * 0.5
        if facing == "py":
            mb.add_beveled_box(
                (ox + u0 + pw * 0.5, oy - thickness * 0.5, oz + length * 0.5),
                (pw, thickness, length),
                bevel,
                uv_scale=uv_scale,
            )
        else:
            wall_box(mb, origin, facing, u0, u0 + pw, 0.0, length, -thickness, 0.0, bevel=bevel, uv_scale=uv_scale)


def add_timber_frame(
    scene: SceneBuilder,
    node: str,
    material: str,
    origin: Vec3,
    width: float,
    height: float,
    *,
    facing: Facing = "pz",
    beam_w: float = 0.14,
    depth: float = 0.06,
    studs: int = 2,
    diagonals: bool = True,
    bevel: float = 0.008,
) -> None:
    """Add half-timbered beams, vertical studs, and optional diagonal braces on a wall face."""
    mb = scene.mesh(node, material)
    u_dir, v_dir, n_dir = wall_frame(origin, facing)
    hb = beam_w * 0.5
    # Top and bottom plates + corner posts.
    wall_box(mb, origin, facing, 0.0, width, 0.0, beam_w, -0.01, depth, bevel=bevel)
    wall_box(mb, origin, facing, 0.0, width, height - beam_w, height, -0.01, depth, bevel=bevel)
    for k in range(studs + 2):
        u = width * (k / (studs + 1))
        u0 = max(0.0, u - hb)
        u1 = min(width, u + hb)
        wall_box(mb, origin, facing, u0, u1, beam_w, height - beam_w, -0.01, depth, bevel=bevel)
    if diagonals and width >= 1.8 and height >= 1.8:
        bay = width / (studs + 1)
        for u_start, u_end in ((beam_w * 0.6, bay - beam_w * 0.4), (width - bay + beam_w * 0.4, width - beam_w * 0.6)):
            p0 = wall_point(origin, u_dir, v_dir, n_dir, u_start, beam_w, depth * 0.4)
            p1 = wall_point(origin, u_dir, v_dir, n_dir, u_end, height - beam_w, depth * 0.4)
            mb.add_capsule(p0, p1, beam_w * 0.28, beam_w * 0.28, segments=6, rings=1, smooth=False)


# ---- openings (multi-part + physics joints) --------------------------------------------------------------------------


def add_framed_window(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    width: float,
    height: float,
    depth: float,
    facing: Facing,
    frame_mat: str,
    glass_mat: str,
    sill_mat: str | None = None,
    lintel_mat: str | None = None,
    mullions_x: int = 1,
    mullions_y: int = 1,
    arch_height: float = 0.0,
    lintel: str = "flat",
    shutters: bool = False,
    shutter_mat: str | None = None,
    flower_box: bool = False,
    foliage_mat: str | None = None,
    flower_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
    damaged: bool = False,
) -> list[str]:
    """Build a recessed multi-part window (frame, breakable glass pane, hinged shutters, optional flower box)."""
    created: list[str] = []
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(center, facing)
    hw, hh = width * 0.5, height * 0.5
    frame_t = 0.055 if detail >= 2 else 0.045
    recess = -min(depth * 0.42, 0.12)
    f_node = parent
    fm = scene.mesh(f_node, frame_mat)

    # Outer frame jambs, head, bottom rail.
    wall_box(
        fm,
        center,
        facing,
        -hw,
        -hw + frame_t,
        -hh,
        hh - arch_height,
        recess - 0.03,
        0.015,
        bevel=0.005 if detail >= 4 else 0.0,
    )
    wall_box(
        fm,
        center,
        facing,
        hw - frame_t,
        hw,
        -hh,
        hh - arch_height,
        recess - 0.03,
        0.015,
        bevel=0.005 if detail >= 4 else 0.0,
    )
    wall_box(fm, center, facing, -hw, hw, -hh, -hh + frame_t, recess - 0.03, 0.015)
    if arch_height > 0.02:
        arch_c = wall_point(center, u_dir, v_dir, n_dir, 0.0, hh - arch_height, recess)
        fm.add_arch(arch_c, width, arch_height, 0.06, frame_t, segments=10, facing=facing)
    else:
        wall_box(fm, center, facing, -hw, hw, hh - frame_t, hh, recess - 0.03, 0.015)

    # Mullions.
    if detail >= 2:
        mw = 0.022
        for ix in range(1, mullions_x + 1):
            u = -hw + width * (ix / (mullions_x + 1))
            wall_box(
                fm,
                center,
                facing,
                u - mw,
                u + mw,
                -hh + frame_t,
                hh - frame_t - arch_height * 0.35,
                recess - 0.015,
                recess + 0.02,
            )
        for iy in range(1, mullions_y + 1):
            v = -hh + height * (iy / (mullions_y + 1))
            wall_box(fm, center, facing, -hw + frame_t, hw - frame_t, v - mw, v + mw, recess - 0.015, recess + 0.02)

    # Sill and lintel.
    if detail >= 2 and sill_mat is not None:
        sm = scene.mesh(f_node, sill_mat)
        wall_box(
            sm, center, facing, -hw - 0.07, hw + 0.07, -hh - 0.07, -hh, -0.04, 0.11, bevel=0.012 if detail >= 4 else 0.0
        )
    if detail >= 3 and lintel_mat is not None and arch_height <= 0.02:
        lm = scene.mesh(f_node, lintel_mat)
        wall_box(
            lm, center, facing, -hw - 0.06, hw + 0.06, hh, hh + 0.12, -0.03, 0.08, bevel=0.012 if detail >= 4 else 0.0
        )
        if lintel == "keystone" and detail >= 3:
            wall_box(lm, center, facing, -0.09, 0.09, hh - 0.02, hh + 0.18, -0.02, 0.105, bevel=0.01)
        elif lintel == "pediment" and detail >= 4:
            p0 = wall_point(center, u_dir, v_dir, n_dir, -hw - 0.10, hh + 0.12, 0.04)
            p1 = wall_point(center, u_dir, v_dir, n_dir, hw + 0.10, hh + 0.12, 0.04)
            p2 = wall_point(center, u_dir, v_dir, n_dir, 0.0, hh + 0.34, 0.04)
            lm.add_capsule(p0, p2, 0.04, 0.04, segments=6, rings=1, smooth=False)
            lm.add_capsule(p1, p2, 0.04, 0.04, segments=6, rings=1, smooth=False)

    # Breakable glass pane part.
    if not damaged:
        glass_node = f"{name}.glass"
        if physics:
            scene.add_part(
                glass_node,
                parent=parent,
                mass=6.0,
                origin=center,
                role="window_glass",
                breakable=True,
                break_force=180.0,
            )
            scene.add_joint(
                PhysicsJoint(f"{name}.glass_joint", "fixed", parent, glass_node, origin=center, break_force=180.0)
            )
        else:
            scene.add_node(glass_node, parent=parent)
        created.append(glass_node)
        gm = scene.mesh(glass_node, glass_mat)
        wall_box(
            gm,
            center,
            facing,
            -hw + frame_t * 0.8,
            hw - frame_t * 0.8,
            -hh + frame_t * 0.8,
            hh - frame_t * 0.8 - arch_height * 0.25,
            recess - 0.02,
            recess + 0.005,
        )

    # Hinged shutters.
    if shutters and shutter_mat is not None and detail >= 3:
        sw = max(0.18, hw * 0.72)
        for side, sign, hinge_u, u_lo, u_hi, lower, upper in (
            ("L", -1.0, -hw - 0.02, -hw - 0.02 - sw, -hw - 0.02, -2.4, 0.0),
            ("R", 1.0, hw + 0.02, hw + 0.02, hw + 0.02 + sw, 0.0, 2.4),
        ):
            sh_node = f"{name}.shutter_{side}"
            hinge_pt = wall_point(center, u_dir, v_dir, n_dir, hinge_u, 0.0, 0.03)
            if physics:
                scene.add_part(
                    sh_node, parent=parent, mass=4.5, origin=hinge_pt, role="shutter", breakable=True, break_force=260.0
                )
                scene.add_joint(
                    PhysicsJoint(
                        f"{name}.shutter_{side}_hinge",
                        "hinge",
                        parent,
                        sh_node,
                        origin=hinge_pt,
                        axis=(0.0, 1.0, 0.0),
                        lower=lower,
                        upper=upper,
                        break_force=260.0,
                    )
                )
            else:
                scene.add_node(sh_node, parent=parent)
            created.append(sh_node)
            sh_m = scene.mesh(sh_node, shutter_mat)
            wall_box(
                sh_m,
                center,
                facing,
                u_lo,
                u_hi,
                -hh + 0.02,
                hh - arch_height * 0.5,
                0.01,
                0.055,
                bevel=0.006 if detail >= 4 else 0.0,
            )
            # Louvres on detailed shutters.
            if detail >= 4:
                louvres = max(3, int(height * 4))
                for k in range(louvres):
                    vy = -hh + 0.1 + (height - arch_height * 0.5 - 0.2) * (k / max(1, louvres - 1))
                    wall_box(sh_m, center, facing, u_lo + 0.03, u_hi - 0.03, vy - 0.018, vy + 0.018, 0.055, 0.072)
            _ = sign

    # Detachable flower box.
    if flower_box and foliage_mat is not None and detail >= 3:
        box_node = f"{name}.flower_box"
        box_c = wall_point(center, u_dir, v_dir, n_dir, 0.0, -hh - 0.02, 0.17)
        if physics:
            scene.add_part(
                box_node, parent=parent, mass=7.0, origin=box_c, role="window_box", breakable=True, break_force=220.0
            )
            scene.add_joint(
                PhysicsJoint(f"{name}.box_joint", "fixed", parent, box_node, origin=box_c, break_force=220.0)
            )
        else:
            scene.add_node(box_node, parent=parent)
        created.append(box_node)
        bm = scene.mesh(box_node, frame_mat)
        wall_box(bm, center, facing, -hw * 0.92, hw * 0.92, -hh - 0.12, -hh + 0.08, 0.08, 0.28, bevel=0.008)
        fol = scene.mesh(box_node, foliage_mat)
        n_tufts = max(3, int(width * 3.5))
        for k in range(n_tufts):
            u = -hw * 0.72 + (width * 0.72) * (k / max(1, n_tufts - 1))
            fol.add_sphere(
                wall_point(center, u_dir, v_dir, n_dir, u, -hh + 0.12, 0.18),
                0.11,
                scale=(1.1, 0.85, 0.95),
                segments=8,
                rings=6,
            )
            if flower_mat is not None and k % 2 == 0:
                scene.mesh(box_node, flower_mat).add_sphere(
                    wall_point(center, u_dir, v_dir, n_dir, u + 0.03, -hh + 0.20, 0.21), 0.045, segments=6, rings=4
                )
    if parent_m is not None:
        for node_name in created:
            scene.transform_part_subtree(node_name, parent_m)
    return created


def add_panelled_door(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    bottom_center: Vec3,
    width: float,
    height: float,
    depth: float,
    facing: Facing,
    frame_mat: str,
    door_mat: str,
    hardware_mat: str,
    style: str = "panel",
    arch_height: float = 0.0,
    fanlight: bool = False,
    glass_mat: str | None = None,
    swing_angle: float = 1.65,
    mass: float = 28.0,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Build a doorway with fixed surround/threshold and a **hinged** rigid-body door leaf with panels and handle."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(bottom_center, facing)
    hw = width * 0.5
    frame_w = 0.09
    recess = -min(depth * 0.28, 0.09)
    fm = scene.mesh(parent, frame_mat)
    # Surround jambs, head, threshold.
    wall_box(
        fm,
        bottom_center,
        facing,
        -hw - frame_w,
        -hw,
        0.0,
        height - arch_height,
        recess - 0.04,
        0.06,
        bevel=0.008 if detail >= 4 else 0.0,
    )
    wall_box(
        fm,
        bottom_center,
        facing,
        hw,
        hw + frame_w,
        0.0,
        height - arch_height,
        recess - 0.04,
        0.06,
        bevel=0.008 if detail >= 4 else 0.0,
    )
    wall_box(fm, bottom_center, facing, -hw - frame_w, hw + frame_w, 0.0, 0.05, recess - 0.04, 0.09)
    if arch_height > 0.02:
        fm.add_arch(
            wall_point(bottom_center, u_dir, v_dir, n_dir, 0.0, height - arch_height, recess + 0.01),
            width + frame_w * 2.0,
            arch_height + frame_w * 0.8,
            0.14,
            frame_w,
            segments=12,
            facing=facing,
        )
    else:
        wall_box(
            fm,
            bottom_center,
            facing,
            -hw - frame_w - 0.04,
            hw + frame_w + 0.04,
            height,
            height + frame_w * 1.15,
            recess - 0.04,
            0.08,
            bevel=0.01 if detail >= 4 else 0.0,
        )

    leaf_node = f"{name}.leaf"
    hinge_origin = wall_point(bottom_center, u_dir, v_dir, n_dir, -hw + 0.01, height * 0.5, recess + 0.02)
    if physics:
        scene.add_part(
            leaf_node,
            parent=parent,
            mass=mass,
            origin=hinge_origin,
            role="door_leaf",
            breakable=True,
            break_force=900.0,
        )
        scene.add_joint(
            PhysicsJoint(
                f"{name}.hinge",
                "hinge",
                parent,
                leaf_node,
                origin=hinge_origin,
                axis=(0.0, 1.0, 0.0),
                lower=0.0,
                upper=swing_angle,
                break_force=900.0,
            )
        )
    else:
        scene.add_node(leaf_node, parent=parent)

    dm = scene.mesh(leaf_node, door_mat)
    leaf_h = height - arch_height * 0.35
    wall_box(
        dm,
        bottom_center,
        facing,
        -hw + 0.012,
        hw - 0.012,
        0.05,
        leaf_h - 0.01,
        recess - 0.03,
        recess + 0.025,
        bevel=0.005 if detail >= 4 else 0.0,
    )
    if detail >= 2 and style == "double":
        wall_box(fm, bottom_center, facing, -0.025, 0.025, 0.05, leaf_h - 0.01, recess + 0.024, recess + 0.042)
    if detail >= 3:
        # Raised door panels (or vertical planks for barn style).
        if style == "barn":
            for k in range(4):
                u = -hw + 0.06 + (width - 0.12) * (k / 4.0)
                wall_box(dm, bottom_center, facing, u, u + 0.025, 0.1, leaf_h - 0.08, recess + 0.025, recess + 0.042)
            wall_box(dm, bottom_center, facing, -hw + 0.05, hw - 0.05, 0.18, 0.28, recess + 0.025, recess + 0.045)
            wall_box(
                dm,
                bottom_center,
                facing,
                -hw + 0.05,
                hw - 0.05,
                leaf_h * 0.55,
                leaf_h * 0.55 + 0.10,
                recess + 0.025,
                recess + 0.045,
            )
        else:
            pw = (width - 0.24) * 0.5
            for u0, u1 in ((-hw + 0.08, -hw + 0.08 + pw), (0.04, hw - 0.08)):
                if u1 - u0 > 0.08:
                    wall_box(
                        dm,
                        bottom_center,
                        facing,
                        u0,
                        u1,
                        0.22,
                        leaf_h * 0.44,
                        recess + 0.025,
                        recess + 0.046,
                        bevel=0.008,
                    )
                    if not (style == "glazed" and glass_mat is not None):
                        wall_box(
                            dm,
                            bottom_center,
                            facing,
                            u0,
                            u1,
                            leaf_h * 0.52,
                            leaf_h - 0.16,
                            recess + 0.025,
                            recess + 0.046,
                            bevel=0.008,
                        )
            if style == "glazed" and glass_mat is not None:
                scene.mesh(leaf_node, glass_mat).add_box(
                    wall_point(bottom_center, u_dir, v_dir, n_dir, 0.0, leaf_h * 0.72, recess + 0.03),
                    (
                        width * 0.58 if facing in ("pz", "nz") else 0.02,
                        leaf_h * 0.28,
                        0.02 if facing in ("pz", "nz") else width * 0.58,
                    ),
                )

    # Brass/iron handle.
    hm = scene.mesh(leaf_node, hardware_mat)
    handle_pt = wall_point(bottom_center, u_dir, v_dir, n_dir, hw - 0.15, min(1.02, height * 0.48), recess + 0.065)
    hm.add_sphere(handle_pt, 0.038, segments=10, rings=6)
    hm.add_capsule(
        wall_point(bottom_center, u_dir, v_dir, n_dir, hw - 0.15, min(1.02, height * 0.48), recess + 0.025),
        handle_pt,
        0.014,
        segments=8,
        rings=2,
    )

    if fanlight and glass_mat is not None and detail >= 3:
        scene.mesh(parent, glass_mat).add_box(
            wall_point(bottom_center, u_dir, v_dir, n_dir, 0.0, height + frame_w * 0.55, recess + 0.01),
            (
                width * 0.78 if facing in ("pz", "nz") else 0.025,
                0.16,
                0.025 if facing in ("pz", "nz") else width * 0.78,
            ),
        )
    if parent_m is not None:
        scene.transform_part_subtree(leaf_node, parent_m)
    return [leaf_node]


# ---- architectural features ------------------------------------------------------------------------------------------


def add_awning(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    origin: Vec3,
    width: float,
    depth: float,
    drop: float,
    facing: Facing,
    mat_a: str,
    mat_b: str | None = None,
    stripes: int = 5,
    scalloped: bool = True,
    bracket_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Detachable striped shop awning with optional scalloped valance and support brackets."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(origin, facing)
    if physics:
        scene.add_part(name, parent=parent, mass=14.0, origin=origin, role="awning", breakable=True, break_force=420.0)
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=origin, break_force=420.0))
    else:
        scene.add_node(name, parent=parent)
    count = max(1, stripes)
    sw = width / count
    hw = width * 0.5
    thick = 0.045
    for i in range(count):
        mat = mat_a if (mat_b is None or i % 2 == 0) else mat_b
        mb = scene.mesh(name, mat)
        u0 = -hw + i * sw
        u1 = u0 + sw
        # Sloped canopy strip extruded between inner wall edge and outer front edge.
        p00 = wall_point(origin, u_dir, v_dir, n_dir, u0, 0.0, 0.0)
        p10 = wall_point(origin, u_dir, v_dir, n_dir, u1, 0.0, 0.0)
        p11 = wall_point(origin, u_dir, v_dir, n_dir, u1, -drop, depth)
        p01 = wall_point(origin, u_dir, v_dir, n_dir, u0, -drop, depth)
        b00 = wall_point(origin, u_dir, v_dir, n_dir, u0, -thick, 0.0)
        b10 = wall_point(origin, u_dir, v_dir, n_dir, u1, -thick, 0.0)
        b11 = wall_point(origin, u_dir, v_dir, n_dir, u1, -drop - thick, depth)
        b01 = wall_point(origin, u_dir, v_dir, n_dir, u0, -drop - thick, depth)
        mb.add_quad(p01, p11, p10, p00)
        mb.add_quad(b00, b10, b11, b01)
        mb.add_quad(b01, b11, p11, p01)
        mb.add_quad(p00, b00, b01, p01)
        mb.add_quad(p11, b11, b10, p10)
        if scalloped and detail >= 3:
            vh = 0.16
            wall_box(mb, origin, facing, u0 + 0.01, u1 - 0.01, -drop - vh, -drop - 0.02, depth - 0.03, depth + 0.01)
    if bracket_mat is not None and detail >= 2:
        bm = scene.mesh(name, bracket_mat)
        for u in (-hw + 0.08, hw - 0.08):
            bm.add_tube(
                [
                    wall_point(origin, u_dir, v_dir, n_dir, u, -drop - 0.25, 0.0),
                    wall_point(origin, u_dir, v_dir, n_dir, u, -drop - 0.03, depth * 0.92),
                ],
                0.022,
                segments=6,
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_hanging_sign(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    mount_point: Vec3,
    width: float,
    height: float,
    facing: Facing,
    bracket_mat: str,
    board_mat: str,
    trim_mat: str | None = None,
    physics: bool = True,
) -> list[str]:
    """Wrought-iron wall bracket with a **swinging hinged** signboard hanging beneath it."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(mount_point, facing)
    bm = scene.mesh(parent, bracket_mat)
    arm_len = max(width + 0.22, 0.72)
    tip = wall_point(mount_point, u_dir, v_dir, n_dir, 0.0, 0.0, arm_len)
    bm.add_tube([mount_point, tip], 0.025, segments=8)
    bm.add_tube(
        [
            wall_point(mount_point, u_dir, v_dir, n_dir, 0.0, -0.34, 0.0),
            wall_point(mount_point, u_dir, v_dir, n_dir, 0.0, -0.02, arm_len * 0.65),
        ],
        0.018,
        segments=6,
    )

    board_node = f"{name}.board"
    hinge_pt = wall_point(mount_point, u_dir, v_dir, n_dir, 0.0, -0.03, arm_len * 0.55)
    if physics:
        scene.add_part(
            board_node, parent=parent, mass=5.5, origin=hinge_pt, role="signboard", breakable=True, break_force=190.0
        )
        scene.add_joint(
            PhysicsJoint(
                f"{name}.swing",
                "hinge",
                parent,
                board_node,
                origin=hinge_pt,
                axis=n_dir,
                lower=-0.9,
                upper=0.9,
                break_force=190.0,
            )
        )
    else:
        scene.add_node(board_node, parent=parent)

    w0, w1 = arm_len * 0.55 - width * 0.5, arm_len * 0.55 + width * 0.5
    wall_box(
        scene.mesh(board_node, board_mat), mount_point, facing, -0.03, 0.03, -height - 0.14, -0.14, w0, w1, bevel=0.008
    )
    for dw in (w0 + 0.08, w1 - 0.08):
        scene.mesh(board_node, bracket_mat).add_tube(
            [
                wall_point(mount_point, u_dir, v_dir, n_dir, 0.0, -0.02, dw),
                wall_point(mount_point, u_dir, v_dir, n_dir, 0.0, -0.15, dw),
            ],
            0.012,
            segments=6,
        )
    if trim_mat is not None:
        wall_box(
            scene.mesh(board_node, trim_mat),
            mount_point,
            facing,
            -0.038,
            0.038,
            -height - 0.18,
            -height - 0.13,
            w0 - 0.02,
            w1 + 0.02,
        )
        wall_box(
            scene.mesh(board_node, trim_mat), mount_point, facing, -0.038, 0.038, -0.16, -0.11, w0 - 0.02, w1 + 0.02
        )
    if parent_m is not None:
        scene.transform_part_subtree(board_node, parent_m)
    return [board_node]


def add_chimney_stack(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    width: float,
    depth: float,
    height: float,
    stack_mat: str,
    cap_mat: str,
    pot_mat: str,
    pots: int = 2,
    detail: int = 3,
    physics: bool = True,
    missing_pots: int = 0,
) -> tuple[list[str], Vec3]:
    """Discrete masonry chimney stack + corbelled cap + individual lathe clay pots; returns `(parts, smoke_anchor)`."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    cx, by, cz = base_center
    created: list[str] = []
    if physics:
        scene.add_part(
            name,
            parent=parent,
            mass=max(120.0, width * depth * height * 1600.0),
            origin=base_center,
            role="chimney",
            breakable=True,
            break_force=3200.0,
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=3200.0))
    else:
        scene.add_node(name, parent=parent)
    created.append(name)
    sm = scene.mesh(name, stack_mat)
    sm.add_box((cx, by + height * 0.5, cz), (width, height, depth))
    cm = scene.mesh(name, cap_mat)
    if detail >= 2:
        cm.add_beveled_box((cx, by + height + 0.06, cz), (width + 0.16, 0.14, depth + 0.16), 0.025)
    if detail >= 4:
        cm.add_beveled_box((cx, by + height - 0.10, cz), (width + 0.08, 0.10, depth + 0.08), 0.015)

    keep_pots = max(0, pots - max(0, missing_pots))
    pot_top = by + height + 0.13
    if detail >= 3 and keep_pots > 0:
        span = max(0.0, width - 0.34)
        for i in range(keep_pots):
            px = cx if keep_pots == 1 else cx - span * 0.5 + span * (i / (keep_pots - 1))
            pot_node = f"{name}.pot_{i + 1}"
            pot_base = (px, by + height + 0.12, cz)
            if physics:
                scene.add_part(
                    pot_node,
                    parent=name,
                    mass=8.0,
                    origin=pot_base,
                    role="chimney_pot",
                    breakable=True,
                    break_force=160.0,
                )
                scene.add_joint(
                    PhysicsJoint(f"{pot_node}.joint", "fixed", name, pot_node, origin=pot_base, break_force=160.0)
                )
            else:
                scene.add_node(pot_node, parent=name)
            created.append(pot_node)
            scene.mesh(pot_node, pot_mat).add_lathe(
                [
                    (0.11, 0.0),
                    (0.12, 0.05),
                    (0.09, 0.14),
                    (0.085, 0.34),
                    (0.115, 0.38),
                    (0.115, 0.44),
                    (0.075, 0.44),
                    (0.075, 0.0),
                ],
                center=pot_base,
                segments=12,
            )
            pot_top = by + height + 0.56
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created, (cx, pot_top, cz)


def add_roof_dormer(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    width: float,
    height: float,
    depth: float,
    facing: Facing,
    wall_mat: str,
    roof_mat: str,
    frame_mat: str,
    glass_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Detachable gabled roof dormer with cheeks, mini roof, and recessed framed window."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    if physics:
        scene.add_part(
            name, parent=parent, mass=180.0, origin=base_center, role="dormer", breakable=True, break_force=2200.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=2200.0))
    else:
        scene.add_node(name, parent=parent)
    hw = width * 0.5
    wm = scene.mesh(name, wall_mat)
    wall_box(wm, base_center, facing, -hw, hw, 0.0, height, -depth, 0.0)
    # Front gable triangle.
    rm = scene.mesh(name, roof_mat)
    peak = height + width * 0.42
    for side in (-1.0, 1.0):
        p0 = wall_point(base_center, u_dir, v_dir, n_dir, 0.0, peak, 0.14)
        p1 = wall_point(base_center, u_dir, v_dir, n_dir, side * (hw + 0.14), height - 0.04, 0.14)
        p2 = wall_point(base_center, u_dir, v_dir, n_dir, side * (hw + 0.14), height - 0.04, -depth - 0.08)
        p3 = wall_point(base_center, u_dir, v_dir, n_dir, 0.0, peak, -depth - 0.08)
        if side < 0.0:
            rm.add_quad(p1, p0, p3, p2)
        else:
            rm.add_quad(p0, p1, p2, p3)
    wm.add_triangle(
        wall_point(base_center, u_dir, v_dir, n_dir, -hw, height, 0.0),
        wall_point(base_center, u_dir, v_dir, n_dir, hw, height, 0.0),
        wall_point(base_center, u_dir, v_dir, n_dir, 0.0, peak - 0.02, 0.0),
    )
    add_framed_window(
        scene,
        parent=name,
        name=f"{name}.win",
        center=wall_point(base_center, u_dir, v_dir, n_dir, 0.0, height * 0.5, 0.06),
        width=width * 0.68,
        height=height * 0.68,
        depth=0.12,
        facing=facing,
        frame_mat=frame_mat,
        glass_mat=glass_mat,
        mullions_x=1,
        mullions_y=1,
        detail=min(detail, 3),
        physics=False,
    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_column(
    scene: SceneBuilder,
    *,
    node: str,
    base_center: Vec3,
    radius: float,
    height: float,
    mat: str,
    capital_mat: str | None = None,
    detail: int = 3,
) -> None:
    """Classical or timber column with square plinth, tapered shaft, and capital."""
    cx, by, cz = base_center
    cm = scene.mesh(node, mat)
    cap_m = scene.mesh(node, capital_mat or mat)
    plinth_h = min(0.24, height * 0.12)
    cap_h = min(0.22, height * 0.11)
    cap_m.add_beveled_box(
        (cx, by + plinth_h * 0.5, cz), (radius * 2.7, plinth_h, radius * 2.7), 0.02 if detail >= 4 else 0.0
    )
    shaft_h = max(0.2, height - plinth_h - cap_h)
    cm.add_cylinder(
        (cx, by + plinth_h + shaft_h * 0.5, cz), radius, radius * 0.88, shaft_h, segments=14 if detail >= 3 else 8
    )
    cap_m.add_beveled_box(
        (cx, by + height - cap_h * 0.5, cz), (radius * 2.8, cap_h, radius * 2.8), 0.02 if detail >= 4 else 0.0
    )


def add_balustrade(
    scene: SceneBuilder,
    *,
    node: str,
    p0: Vec3,
    p1: Vec3,
    height: float,
    rail_mat: str,
    post_mat: str,
    spacing: float = 0.24,
    detail: int = 3,
) -> None:
    """Handrail, base rail, end posts, and turned/square balusters between `p0` and `p1`."""
    rm = scene.mesh(node, rail_mat)
    pm = scene.mesh(node, post_mat)
    rm.add_capsule((p0[0], p0[1] + height, p0[2]), (p1[0], p1[1] + height, p1[2]), 0.04, 0.04, segments=8, rings=2)
    rm.add_capsule((p0[0], p0[1] + 0.08, p0[2]), (p1[0], p1[1] + 0.08, p1[2]), 0.028, 0.028, segments=6, rings=1)
    for end in (p0, p1):
        pm.add_box((end[0], end[1] + height * 0.5, end[2]), (0.10, height + 0.08, 0.10))
    dist = math.dist(p0, p1)
    n = max(1, int(dist / max(spacing, 0.12)))
    for i in range(1, n):
        t = i / n
        bx = p0[0] + (p1[0] - p0[0]) * t
        by = p0[1] + (p1[1] - p0[1]) * t
        bz = p0[2] + (p1[2] - p0[2]) * t
        if detail >= 4:
            pm.add_lathe(
                [
                    (0.022, 0.08),
                    (0.036, height * 0.35),
                    (0.018, height * 0.65),
                    (0.030, height * 0.85),
                    (0.022, height),
                ],
                center=(bx, by, bz),
                segments=8,
            )
        else:
            pm.add_cylinder((bx, by + height * 0.5, bz), 0.022, 0.022, height - 0.08, segments=6)


def add_clock_face(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    radius: float,
    facing: Facing,
    rim_mat: str,
    face_mat: str,
    hand_mat: str,
    hour: int = 10,
    minute: int = 10,
    physics: bool = True,
) -> list[str]:
    """Clock bezel, dial, 12 hour ticks, and **spinning** `hour_hand` & `minute_hand` rigid-body parts."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(center, facing)
    axis: Axis = "z" if facing in ("pz", "nz") else "x"
    scene.mesh(parent, rim_mat).add_torus(center, radius, radius * 0.09, major_segs=24, minor_segs=8, axis=axis)
    dial_c = wall_point(center, u_dir, v_dir, n_dir, 0.0, 0.0, -0.02)
    scene.mesh(parent, face_mat).add_cylinder(dial_c, radius * 0.96, radius * 0.96, 0.08, segments=24, axis=axis)
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        tx = math.sin(ang) * radius * 0.78
        ty = math.cos(ang) * radius * 0.78
        thick = 0.042 * radius if k % 3 == 0 else 0.024 * radius
        wall_box(
            scene.mesh(parent, hand_mat), center, facing, tx - thick, tx + thick, ty - thick, ty + thick, 0.015, 0.05
        )

    scene.mesh(parent, rim_mat).add_sphere(
        wall_point(center, u_dir, v_dir, n_dir, 0.0, 0.0, 0.075), radius * 0.085, segments=8, rings=6
    )

    created: list[str] = []
    for label, length_frac, width_frac, angle_rad, w_off in (
        ("hour_hand", 0.54, 0.095, -2.0 * math.pi * ((hour % 12) + minute / 60.0) / 12.0, 0.06),
        ("minute_hand", 0.78, 0.062, -2.0 * math.pi * (minute / 60.0), 0.085),
    ):
        hand_node = f"{name}.{label}"
        pivot = wall_point(center, u_dir, v_dir, n_dir, 0.0, 0.0, w_off)
        if physics:
            scene.add_part(hand_node, parent=parent, mass=1.5, origin=pivot, role=f"clock_{label}", collider="none")
            scene.add_joint(PhysicsJoint(f"{hand_node}.spin", "spin", parent, hand_node, origin=pivot, axis=n_dir))
        else:
            scene.add_node(hand_node, parent=parent)
        created.append(hand_node)
        tip = wall_point(
            center,
            u_dir,
            v_dir,
            n_dir,
            -math.sin(angle_rad) * radius * length_frac,
            math.cos(angle_rad) * radius * length_frac,
            w_off,
        )
        scene.mesh(hand_node, hand_mat).add_capsule(
            pivot, tip, radius * width_frac * 0.5, radius * width_frac * 0.35, segments=6, rings=1
        )
    if parent_m is not None:
        for hand_node in created:
            scene.transform_part_subtree(hand_node, parent_m)
    return created


# ---- Potion Shop, interior & street props ----------------------------------------------------------------------------


def add_lantern(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    position: Vec3,
    metal_mat: str,
    glow_mat: str,
    chain_len: float = 0.25,
    wall_mounted: bool = False,
    facing: Facing = "pz",
    physics: bool = True,
) -> str:
    """Brass lantern with cap, base, four cage ribs, and glowing bulb (swinging or wall-bracket mounted)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(position, facing)
    mount = wall_point(position, u_dir, v_dir, n_dir, 0.0, 0.0, 0.24) if wall_mounted else position
    if wall_mounted:
        scene.mesh(parent, metal_mat).add_tube([position, mount], 0.02, segments=6)
    if physics:
        scene.add_part(name, parent=parent, mass=2.5, origin=mount, role="lantern", breakable=True, break_force=120.0)
        scene.add_joint(
            PhysicsJoint(
                f"{name}.hinge",
                "hinge",
                parent,
                name,
                origin=mount,
                axis=u_dir,
                lower=-0.6,
                upper=0.6,
                break_force=120.0,
            )
        )
    else:
        scene.add_node(name, parent=parent)
    mm = scene.mesh(name, metal_mat)
    body_c = (mount[0], mount[1] - chain_len - 0.16, mount[2])
    if chain_len > 0.02:
        mm.add_cylinder((mount[0], mount[1] - chain_len * 0.5, mount[2]), 0.012, 0.012, chain_len, segments=6)
    mm.add_cylinder((body_c[0], body_c[1] + 0.15, body_c[2]), 0.15, 0.05, 0.10, segments=8)
    mm.add_cylinder((body_c[0], body_c[1] - 0.16, body_c[2]), 0.12, 0.13, 0.05, segments=8)
    for k in range(4):
        ang = math.pi * 0.25 + k * math.pi * 0.5
        rx, rz = math.cos(ang) * 0.11, math.sin(ang) * 0.11
        mm.add_cylinder((body_c[0] + rx, body_c[1], body_c[2] + rz), 0.011, 0.011, 0.28, segments=6)
    scene.mesh(name, glow_mat).add_sphere(body_c, 0.082, scale=(1.0, 1.25, 1.0), segments=10, rings=8)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_potion_bottle(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    radius: float,
    glass_mat: str,
    liquid_mat: str,
    cork_mat: str,
    fill: float = 0.65,
    physics: bool = True,
) -> str:
    """Round lathe potion flask with glowing liquid core and cork (shared by Potion Shop & shop windows)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name,
            parent=parent,
            mass=0.8,
            origin=base_center,
            role="prop",
            collider="convex_hull",
            breakable=True,
            break_force=40.0,
        )
    else:
        scene.add_node(name, parent=parent)
    scene.mesh(name, glass_mat).add_lathe(
        [
            (0.0, 0.0),
            (radius * 0.55, 0.0),
            (radius, radius * 0.72),
            (radius * 0.92, radius * 1.45),
            (radius * 0.34, radius * 1.95),
            (radius * 0.34, radius * 2.45),
            (radius * 0.44, radius * 2.55),
        ],
        center=base_center,
        segments=14,
    )
    scene.mesh(name, liquid_mat).add_sphere(
        (base_center[0], base_center[1] + radius * (0.45 + 0.42 * fill), base_center[2]),
        radius * 0.80,
        scale=(1.0, max(0.35, min(0.95, fill)), 1.0),
        segments=12,
        rings=8,
    )
    scene.mesh(name, cork_mat).add_cylinder(
        (base_center[0], base_center[1] + radius * 2.65, base_center[2]),
        radius * 0.30,
        radius * 0.34,
        radius * 0.42,
        segments=10,
    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_book_stack(
    scene: SceneBuilder,
    *,
    node: str,
    origin: Vec3,
    count: int,
    materials: Sequence[str],
    rng: SeededRNG,
) -> None:
    """Row of upright slightly varied books resting on `origin` (for Potion Shop shelves & libraries)."""
    ox, oy, oz = origin
    x = ox
    for _ in range(max(1, count)):
        w = rng.uniform(0.05, 0.09)
        h = rng.uniform(0.24, 0.42)
        d = rng.uniform(0.22, 0.30)
        mat = materials[rng.randint(0, len(materials) - 1)]
        scene.mesh(node, mat).add_beveled_box((x + w * 0.5, oy + h * 0.5, oz), (w, h, d), 0.008)
        x += w + 0.012


def add_shelf_with_clutter(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    origin: Vec3,
    width: float,
    depth: float,
    shelf_mat: str,
    glass_mat: str,
    cork_mat: str,
    bottle_mats: Sequence[str],
    book_mats: Sequence[str],
    rng: SeededRNG,
    physics: bool = True,
) -> str:
    """Stocked wooden shelf with potion flasks and books (reusable generalization of `shop.py` shelves)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=16.0, origin=origin, role="shelf", breakable=True, break_force=400.0)
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=origin, break_force=400.0))
    else:
        scene.add_node(name, parent=parent)
    ox, oy, oz = origin
    scene.mesh(name, shelf_mat).add_beveled_box((ox + width * 0.5, oy, oz), (width, 0.06, depth), 0.01)
    x = ox + 0.16
    idx = 0
    while x < ox + width - 0.25:
        if rng.chance(0.55) and bottle_mats:
            r = rng.uniform(0.09, 0.13)
            add_potion_bottle(
                scene,
                parent=name,
                name=f"{name}.bottle_{idx}",
                base_center=(x + r, oy + 0.03, oz),
                radius=r,
                glass_mat=glass_mat,
                liquid_mat=rng.choice(bottle_mats),
                cork_mat=cork_mat,
                fill=rng.uniform(0.45, 0.85),
                physics=False,
            )
            x += r * 2.3 + 0.05
        else:
            n_books = rng.randint(2, 4)
            add_book_stack(scene, node=name, origin=(x, oy + 0.03, oz), count=n_books, materials=book_mats, rng=rng)
            x += n_books * 0.09 + 0.08
        idx += 1
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_barrel(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    radius: float,
    height: float,
    wood_mat: str,
    hoop_mat: str,
    mass: float = 18.0,
    physics: bool = True,
) -> str:
    """Bowed lathe barrel with iron/brass hoops (shops, docks, boathouses, taverns, Potion Shop)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=mass, origin=base_center, role="prop", collider="convex_hull")
    else:
        scene.add_node(name, parent=parent)
    scene.mesh(name, wood_mat).add_lathe(
        [
            (0.0, 0.0),
            (radius * 0.86, 0.0),
            (radius, height * 0.30),
            (radius * 1.03, height * 0.50),
            (radius, height * 0.70),
            (radius * 0.86, height),
            (0.0, height),
        ],
        center=base_center,
        segments=16,
    )
    for frac in (0.18, 0.50, 0.82):
        r = radius * (1.045 if 0.4 < frac < 0.6 else 0.96)
        scene.mesh(name, hoop_mat).add_torus(
            (base_center[0], base_center[1] + height * frac, base_center[2]), r, 0.018, major_segs=16, minor_segs=6
        )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_counter(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    width: float,
    depth: float,
    height: float,
    front_mats: Sequence[str],
    top_mat: str,
    rng: SeededRNG | None = None,
    physics: bool = True,
) -> str:
    """Planked shop/market counter with beveled overhang tabletop."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name, parent=parent, mass=55.0, origin=base_center, role="counter", breakable=True, break_force=700.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=700.0))
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    add_plank_surface(
        scene,
        name,
        front_mats,
        (cx - width * 0.5, by, cz + depth * 0.48),
        width,
        height - 0.08,
        facing="pz",
        thickness=depth * 0.96,
        rng=rng,
    )
    scene.mesh(name, top_mat).add_beveled_box((cx, by + height - 0.04, cz), (width + 0.14, 0.09, depth + 0.14), 0.02)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_crate(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    size: Vec3,
    wood_mat: str,
    trim_mat: str | None = None,
    mass: float = 8.0,
    physics: bool = True,
) -> str:
    """Slatted wooden cargo/market crate with corner battens."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=mass, origin=base_center, role="prop")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    sx, sy, sz = size
    scene.mesh(name, wood_mat).add_box((cx, by + sy * 0.5, cz), (sx * 0.94, sy * 0.94, sz * 0.94))
    bm = scene.mesh(name, trim_mat or wood_mat)
    for ox in (-sx * 0.46, sx * 0.46):
        for oz in (-sz * 0.46, sz * 0.46):
            bm.add_box((cx + ox, by + sy * 0.5, cz + oz), (0.06, sy, 0.06))
    for oy in (0.04, sy - 0.04):
        bm.add_box((cx, by + oy, cz), (sx, 0.07, sz))
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_street_lamp(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    height: float,
    post_mat: str,
    glow_mat: str,
    physics: bool = True,
) -> str:
    """Victorian cast-iron street lamp post with lantern cage."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name, parent=parent, mass=42.0, origin=base_center, role="street_lamp", breakable=True, break_force=850.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=850.0))
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    pm = scene.mesh(name, post_mat)
    pm.add_lathe(
        [
            (0.22, 0.0),
            (0.20, 0.16),
            (0.13, 0.30),
            (0.11, 0.95),
            (0.065, 1.15),
            (0.055, height - 0.55),
            (0.11, height - 0.48),
            (0.06, height - 0.40),
        ],
        center=base_center,
        segments=10,
    )
    add_lantern(
        scene,
        parent=name,
        name=f"{name}.head",
        position=(cx, by + height, cz),
        metal_mat=post_mat,
        glow_mat=glow_mat,
        chain_len=0.0,
        physics=False,
    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_bench(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    length: float,
    wood_mat: str,
    metal_mat: str,
    physics: bool = True,
) -> str:
    """Park bench with cast-iron legs and slatted timber seat/backrest."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=34.0, origin=base_center, role="bench")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    mm = scene.mesh(name, metal_mat)
    for sx in (-length * 0.42, length * 0.42):
        mm.add_box((cx + sx, by + 0.22, cz), (0.06, 0.44, 0.50))
        mm.add_box((cx + sx, by + 0.62, cz - 0.22), (0.06, 0.42, 0.06))
    wm = scene.mesh(name, wood_mat)
    for dz in (-0.14, 0.0, 0.14):
        wm.add_beveled_box((cx, by + 0.46, cz + dz), (length, 0.045, 0.11), 0.008)
    for dy in (0.64, 0.78):
        wm.add_beveled_box((cx, by + dy, cz - 0.20), (length, 0.10, 0.04), 0.008)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_tree(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    height: float,
    trunk_mat: str,
    foliage_mat: str,
    style: str = "round",
    rng: SeededRNG | None = None,
    physics: bool = True,
) -> str:
    """Stylised town tree (`round` broadleaf or `conifer` pine)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=base_center, role="tree")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    trunk_h = height * (0.34 if style == "conifer" else 0.44)
    trunk_r = height * 0.045
    scene.mesh(name, trunk_mat).add_cylinder(
        (cx, by + trunk_h * 0.5, cz), trunk_r * 1.25, trunk_r * 0.72, trunk_h, segments=8
    )
    fm = scene.mesh(name, foliage_mat)
    if style == "conifer":
        for i in range(3):
            y0 = by + trunk_h * 0.75 + i * height * 0.20
            h_tier = height * (0.40 - i * 0.06)
            r_tier = height * (0.28 - i * 0.055)
            fm.add_cone((cx, y0 + h_tier * 0.5, cz), r_tier, h_tier, segments=10)
    else:
        crown_r = height * 0.28
        fm.add_sphere((cx, by + trunk_h + crown_r * 0.65, cz), crown_r, scale=(1.05, 0.92, 1.0), segments=10, rings=8)
        for k in range(3):
            ang = (k * 2.094) + (rng.uniform(-0.3, 0.3) if rng else 0.0)
            fm.add_sphere(
                (
                    cx + math.cos(ang) * crown_r * 0.55,
                    by + trunk_h + crown_r * 0.45,
                    cz + math.sin(ang) * crown_r * 0.55,
                ),
                crown_r * 0.68,
                segments=8,
                rings=6,
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name
