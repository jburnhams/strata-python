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


# ---- streetscape, signs, kerbstones & outdoor furniture --------------------------------------------------------------


def add_chain_span(
    scene: SceneBuilder,
    node: str,
    mat: str,
    p0: Vec3,
    p1: Vec3,
    *,
    sag: float = 0.18,
    radius: float = 0.016,
    segments: int = 10,
) -> None:
    """Catenary-style hanging iron chain connecting `p0` to `p1`."""
    n = max(4, segments)
    pts: list[Vec3] = []
    for i in range(n + 1):
        t = i / n
        drop = sag * 4.0 * t * (1.0 - t)
        pts.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t - drop, p0[2] + (p1[2] - p0[2]) * t))
    scene.mesh(node, mat).add_tube(pts, radius, segments=6)


def add_kerb_run(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    start: Vec3,
    end: Vec3,
    height: float = 0.14,
    width: float = 0.18,
    block_len: float = 0.9,
    kerb_mat: str,
    gutter_mat: str | None = None,
    dropped: bool = False,
    corner_radius: float = 0.0,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Run of chamfered kerb stones between `start` and `end`, optional dropped ramp or 90-degree corner arc."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    mid: Vec3 = ((start[0] + end[0]) * 0.5, min(start[1], end[1]), (start[2] + end[2]) * 0.5)
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=mid, role="kerb")
    else:
        scene.add_node(name, parent=parent)
    km = scene.mesh(name, kerb_mat)
    gm = scene.mesh(name, gutter_mat) if gutter_mat is not None else None
    gap = 0.015 if detail >= 3 else 0.0
    if corner_radius > 0.2:
        dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
        chord = math.hypot(dx, dz)
        if chord <= 1e-4 or chord > 2.0 * corner_radius + 1e-6:
            raise ValueError(
                f"corner_radius={corner_radius} cannot connect start={start} to end={end} "
                f"(horizontal distance {chord:.3f})."
            )
        mx, mz = (start[0] + end[0]) * 0.5, (start[2] + end[2]) * 0.5
        perp_dist = math.sqrt(max(0.0, corner_radius * corner_radius - (chord * 0.5) ** 2))
        cx = mx - (dz / chord) * perp_dist
        cz = mz + (dx / chord) * perp_dist
        start_a = math.atan2(start[2] - cz, start[0] - cx)
        end_a = math.atan2(end[2] - cz, end[0] - cx)
        sweep = (end_a - start_a + math.pi) % (2.0 * math.pi) - math.pi
        segs = 8 if detail >= 3 else 5
        step_a = abs(sweep) / segs
        for i in range(segs):
            t0 = i / segs
            t1 = (i + 1) / segs
            tm = 0.5 * (t0 + t1)
            am = start_a + sweep * tm
            cy = start[1] + dy * tm
            arc_len = max(0.18, corner_radius * step_a - gap)
            px = cx + math.cos(am) * corner_radius
            pz = cz + math.sin(am) * corner_radius
            local = km.__class__()
            local.add_beveled_box((0.0, height * 0.5, 0.0), (width, height, arc_len), 0.02 if detail >= 3 else 0.0)
            km.merge(local, offset=(px, cy, pz), rotate_y=-am)
            if gm is not None:
                gl = gm.__class__()
                gl.add_box((0.0, 0.012, 0.0), (0.24, 0.024, arc_len + 0.02))
                gm.merge(
                    gl,
                    offset=(
                        cx + math.cos(am) * (corner_radius + width * 0.5 + 0.12),
                        cy,
                        cz + math.sin(am) * (corner_radius + width * 0.5 + 0.12),
                    ),
                    rotate_y=-am,
                )
    else:
        dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
        length = math.hypot(dx, dz)
        if length > 1e-4:
            n = max(1, round(length / max(0.25, block_len)))
            yaw = math.atan2(dx, dz)
            step = length / n
            for i in range(n):
                t = (i + 0.5) / n
                bx = start[0] + dx * t
                by = start[1] + dy * t
                bz = start[2] + dz * t
                h_cur = height
                if dropped:
                    h_cur = height * 0.62 if i == 0 or i == n - 1 else max(0.025, height * 0.25)
                bl = max(0.12, step - gap)
                local = km.__class__()
                local.add_beveled_box((0.0, h_cur * 0.5, 0.0), (width, h_cur, bl), 0.02 if detail >= 3 else 0.0)
                km.merge(local, offset=(bx, by, bz), rotate_y=yaw)
                if gm is not None:
                    nx, nz = math.cos(yaw), -math.sin(yaw)
                    gl = gm.__class__()
                    gl.add_box((0.0, 0.012, 0.0), (0.24, 0.024, step))
                    gm.merge(
                        gl, offset=(bx + nx * (width * 0.5 + 0.12), by, bz + nz * (width * 0.5 + 0.12)), rotate_y=yaw
                    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_pavement_slab(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    width: float,
    depth: float,
    height: float = 0.13,
    slab_mat: str,
    grout_mat: str | None = None,
    slab_size: float = 0.75,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Raised jointed flagstone pavement slab with optional stone grout bed."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=center, role="pavement")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = center
    has_bed = grout_mat is not None or detail < 3
    if has_bed:
        scene.mesh(name, grout_mat or slab_mat).add_box((cx, by + height * 0.44, cz), (width, height * 0.88, depth))
    if detail >= 3:
        nx = max(1, round(width / max(0.35, slab_size)))
        nz = max(1, round(depth / max(0.35, slab_size)))
        sw, sd = width / nx, depth / nz
        sm = scene.mesh(name, slab_mat)
        stone_cy = by + height * 0.90 if has_bed else by + height * 0.50
        stone_h = height * 0.20 if has_bed else height
        for ix in range(nx):
            for iz in range(nz):
                px = cx - width * 0.5 + (ix + 0.5) * sw
                pz = cz - depth * 0.5 + (iz + 0.5) * sd
                sm.add_beveled_box((px, stone_cy, pz), (sw - 0.025, stone_h, sd - 0.025), 0.012)
    else:
        scene.mesh(name, slab_mat).add_box((cx, by + height * 0.92, cz), (width, height * 0.16, depth))
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_bollard(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    height: float = 0.92,
    style: str = "cast_iron",
    mat: str,
    trim_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Street bollard (`cast_iron`, `stone`, `timber`, or `bell_top`)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name, parent=parent, mass=28.0, origin=base_center, role="bollard", breakable=True, break_force=1100.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1100.0))
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    bm = scene.mesh(name, mat)
    segs = 12 if detail >= 3 else 8
    if style == "stone":
        bm.add_cylinder((cx, by + height * 0.45, cz), 0.16, 0.13, height * 0.90, segments=segs)
        bm.add_dome((cx, by + height * 0.90, cz), 0.13, height * 0.12, segments=segs, rings=5)
    elif style == "timber":
        bm.add_beveled_box((cx, by + height * 0.48, cz), (0.16, height * 0.96, 0.16), 0.015)
        scene.mesh(name, trim_mat or mat).add_cone((cx, by + height * 0.99, cz), 0.12, 0.08, segments=4)
    elif style == "bell_top":
        bm.add_lathe(
            [
                (0.0, 0.0),
                (0.24, 0.0),
                (0.23, height * 0.18),
                (0.16, height * 0.42),
                (0.11, height * 0.72),
                (0.13, height * 0.85),
                (0.08, height * 0.96),
                (0.0, height),
            ],
            center=base_center,
            segments=segs,
        )
    else:
        bm.add_lathe(
            [
                (0.0, 0.0),
                (0.13, 0.0),
                (0.12, height * 0.12),
                (0.085, height * 0.22),
                (0.075, height * 0.78),
                (0.10, height * 0.82),
                (0.08, height * 0.86),
                (0.09, height * 0.92),
                (0.0, height),
            ],
            center=base_center,
            segments=segs,
        )
        if trim_mat is not None and detail >= 3:
            scene.mesh(name, trim_mat).add_torus(
                (cx, by + height * 0.82, cz), 0.095, 0.012, major_segs=segs, minor_segs=5
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_postbox(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    body_mat: str,
    base_mat: str,
    trim_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """UK red cylindrical pillar postbox with domed cap, posting slot, and hinged collection door."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    cx, by, cz = base_center
    if physics:
        scene.add_part(
            name, parent=parent, mass=110.0, origin=base_center, role="postbox", breakable=True, break_force=2600.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=2600.0))
    else:
        scene.add_node(name, parent=parent)
    segs = 18 if detail >= 3 else 10
    scene.mesh(name, base_mat).add_cylinder((cx, by + 0.14, cz), 0.27, 0.26, 0.28, segments=segs)
    scene.mesh(name, body_mat).add_cylinder((cx, by + 0.82, cz), 0.24, 0.24, 1.08, segments=segs)
    scene.mesh(name, body_mat).add_cylinder((cx, by + 1.38, cz), 0.29, 0.29, 0.07, segments=segs)
    scene.mesh(name, body_mat).add_dome((cx, by + 1.41, cz), 0.28, 0.20, segments=segs, rings=6)
    scene.mesh(name, trim_mat).add_box(
        wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 1.18, 0.23),
        (0.24 if facing in ("pz", "nz") else 0.06, 0.07, 0.06 if facing in ("pz", "nz") else 0.24),
    )
    scene.mesh(name, trim_mat).add_box(
        wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 0.98, 0.24),
        (0.14 if facing in ("pz", "nz") else 0.025, 0.16, 0.025 if facing in ("pz", "nz") else 0.14),
    )

    door_node = f"{name}.door"
    hinge_pt = wall_point(base_center, u_dir, v_dir, n_dir, -0.11, 0.62, 0.23)
    if physics:
        scene.add_part(door_node, parent=name, mass=6.0, origin=hinge_pt, role="door_leaf")
        scene.add_joint(
            PhysicsJoint(
                f"{name}.hinge", "hinge", name, door_node, origin=hinge_pt, axis=(0.0, 1.0, 0.0), lower=0.0, upper=1.45
            )
        )
    else:
        scene.add_node(door_node, parent=name)
    wall_box(scene.mesh(door_node, body_mat), base_center, facing, -0.11, 0.11, 0.38, 0.86, 0.21, 0.255)
    wall_box(scene.mesh(door_node, trim_mat), base_center, facing, 0.06, 0.09, 0.60, 0.64, 0.255, 0.27)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return [name, door_node]


def add_phone_box(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    body_mat: str,
    glass_mat: str,
    trim_mat: str,
    interior_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """K6-style red telephone box with domed crown, breakable glazed sides, hinged door, shelf & handset."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    cx, by, cz = base_center
    w, h = 0.94, 2.38
    hw = w * 0.5
    if physics:
        scene.add_part(
            name, parent=parent, mass=380.0, origin=base_center, role="phone_box", breakable=True, break_force=4200.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=4200.0))
    else:
        scene.add_node(name, parent=parent)
    bm = scene.mesh(name, body_mat)
    # Plinth, corner pilasters, solid back wall panel, cornice & domed crown.
    scene.mesh(name, trim_mat).add_beveled_box((cx, by + 0.08, cz), (w + 0.14, 0.16, w + 0.14), 0.02)
    for sx in (-hw + 0.055, hw - 0.055):
        for sz in (-hw + 0.055, hw - 0.055):
            wall_box(bm, base_center, facing, sx - 0.055, sx + 0.055, 0.16, h - 0.24, sz - 0.055, sz + 0.055)
    # Solid lower dado panels on 3 sides.
    wall_box(bm, base_center, facing, -hw, hw, 0.16, 0.56, -hw, -hw + 0.06)
    wall_box(bm, base_center, facing, -hw, -hw + 0.06, 0.16, 0.56, -hw, hw)
    wall_box(bm, base_center, facing, hw - 0.06, hw, 0.16, 0.56, -hw, hw)
    # Domed crown with vent band.
    bm.add_beveled_box((cx, by + h - 0.16, cz), (w + 0.06, 0.16, w + 0.06), 0.02)
    scene.mesh(name, trim_mat).add_box((cx, by + h - 0.04, cz), (w * 0.90, 0.08, w * 0.90))
    bm.add_dome((cx, by + h - 0.02, cz), hw * 0.98, 0.28, segments=16, rings=6)
    # Interior telephone unit and shelf.
    im = scene.mesh(name, interior_mat)
    wall_box(im, base_center, facing, -0.26, 0.26, 1.04, 1.08, -hw + 0.07, -hw + 0.30)
    wall_box(im, base_center, facing, -0.14, 0.14, 1.18, 1.54, -hw + 0.07, -hw + 0.18)

    created = [name]
    # Breakable glazing on back, left, and right sides.
    for side, u0, u1, w0, w1 in (
        ("back", -hw + 0.10, hw - 0.10, -hw + 0.02, -hw + 0.045),
        ("left", -hw + 0.02, -hw + 0.045, -hw + 0.10, hw - 0.10),
        ("right", hw - 0.045, hw - 0.02, -hw + 0.10, hw - 0.10),
    ):
        gp = f"{name}.glass_{side}"
        gc = wall_point(base_center, u_dir, v_dir, n_dir, (u0 + u1) * 0.5, 1.35, (w0 + w1) * 0.5)
        if physics:
            scene.add_part(gp, parent=name, mass=5.0, origin=gc, role="window_glass", breakable=True, break_force=180.0)
            scene.add_joint(PhysicsJoint(f"{gp}.joint", "fixed", name, gp, origin=gc, break_force=180.0))
        else:
            scene.add_node(gp, parent=name)
        created.append(gp)
        wall_box(scene.mesh(gp, glass_mat), base_center, facing, u0, u1, 0.58, h - 0.28, w0, w1)
        if detail >= 3:
            for y_bar in (1.02, 1.48, 1.84):
                wall_box(
                    bm,
                    base_center,
                    facing,
                    u0 - 0.005,
                    u1 + 0.005,
                    y_bar - 0.015,
                    y_bar + 0.015,
                    w0 - 0.012,
                    w1 + 0.012,
                )

    # Hinged front door.
    door_node = f"{name}.door"
    hinge_pt = wall_point(base_center, u_dir, v_dir, n_dir, -hw + 0.10, 1.15, hw - 0.03)
    if physics:
        scene.add_part(
            door_node, parent=name, mass=18.0, origin=hinge_pt, role="door_leaf", breakable=True, break_force=600.0
        )
        scene.add_joint(
            PhysicsJoint(
                f"{name}.hinge", "hinge", name, door_node, origin=hinge_pt, axis=(0.0, 1.0, 0.0), lower=0.0, upper=1.5
            )
        )
    else:
        scene.add_node(door_node, parent=name)
    created.append(door_node)
    dm = scene.mesh(door_node, body_mat)
    wall_box(dm, base_center, facing, -hw + 0.10, hw - 0.10, 0.18, 0.56, hw - 0.055, hw - 0.01)
    wall_box(dm, base_center, facing, -hw + 0.10, -hw + 0.15, 0.56, h - 0.26, hw - 0.055, hw - 0.01)
    wall_box(dm, base_center, facing, hw - 0.15, hw - 0.10, 0.56, h - 0.26, hw - 0.055, hw - 0.01)
    wall_box(dm, base_center, facing, -hw + 0.10, hw - 0.10, h - 0.32, h - 0.26, hw - 0.055, hw - 0.01)
    wall_box(
        scene.mesh(door_node, glass_mat),
        base_center,
        facing,
        -hw + 0.15,
        hw - 0.15,
        0.56,
        h - 0.32,
        hw - 0.04,
        hw - 0.025,
    )
    wall_box(
        scene.mesh(door_node, trim_mat), base_center, facing, hw - 0.21, hw - 0.17, 1.05, 1.24, hw - 0.01, hw + 0.025
    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created


def add_fingerpost(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    arms: Sequence[tuple[float, float]] = ((0.0, 0.95), (90.0, 0.85), (180.0, 0.90)),
    post_mat: str,
    arm_mat: str,
    trim_mat: str,
    height: float = 2.75,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Traditional directional fingerpost with collared post, finial, and individual pointed arms."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    cx, by, cz = base_center
    if physics:
        scene.add_part(
            name, parent=parent, mass=55.0, origin=base_center, role="signpost", breakable=True, break_force=1200.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1200.0))
    else:
        scene.add_node(name, parent=parent)
    pm = scene.mesh(name, post_mat)
    pm.add_lathe(
        [
            (0.0, 0.0),
            (0.14, 0.0),
            (0.13, 0.22),
            (0.085, 0.42),
            (0.072, height - 0.18),
            (0.095, height - 0.12),
            (0.06, height - 0.06),
            (0.0, height + 0.14),
        ],
        center=base_center,
        segments=12 if detail >= 3 else 8,
    )
    scene.mesh(name, trim_mat).add_sphere((cx, by + height + 0.10, cz), 0.065, segments=8, rings=6)
    created = [name]
    for i, (yaw_deg, arm_len) in enumerate(arms):
        ay = by + height - 0.30 - i * 0.22
        arm_node = f"{name}.arm_{i + 1}"
        if physics:
            scene.add_part(
                arm_node, parent=name, mass=3.2, origin=(cx, ay, cz), role="sign_arm", breakable=True, break_force=220.0
            )
            scene.add_joint(
                PhysicsJoint(f"{arm_node}.joint", "fixed", name, arm_node, origin=(cx, ay, cz), break_force=220.0)
            )
        else:
            scene.add_node(arm_node, parent=name)
        created.append(arm_node)
        local = scene.mesh(arm_node, arm_mat).__class__()
        shaft_len = max(0.35, arm_len - 0.16)
        local.add_beveled_box((shaft_len * 0.5 + 0.06, 0.0, 0.0), (shaft_len, 0.15, 0.045), 0.006)
        tip = [(shaft_len + 0.06, -0.075), (shaft_len + 0.22, 0.0), (shaft_len + 0.06, 0.075)]
        local.add_extruded_xy(tip, -0.022, 0.022)
        scene.mesh(arm_node, arm_mat).merge(local, offset=(cx, ay, cz), rotate_y=math.radians(yaw_deg))
        trim_l = scene.mesh(arm_node, trim_mat).__class__()
        trim_l.add_box((shaft_len * 0.5 + 0.06, 0.0, 0.026), (shaft_len * 0.72, 0.042, 0.012))
        trim_l.add_box((shaft_len * 0.5 + 0.06, 0.0, -0.026), (shaft_len * 0.72, 0.042, 0.012))
        scene.mesh(arm_node, trim_mat).merge(trim_l, offset=(cx, ay, cz), rotate_y=math.radians(yaw_deg))
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created


def add_street_sign(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    style: str = "nameplate",
    post_mat: str,
    plate_mat: str,
    border_mat: str,
    symbol_mat: str | None = None,
    height: float = 2.2,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Street/road/village sign (`nameplate`, `circle`, `triangle`, `octagon`, or `village_welcome`)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    if physics:
        scene.add_part(
            name, parent=parent, mass=24.0, origin=base_center, role="sign", breakable=True, break_force=680.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=680.0))
    else:
        scene.add_node(name, parent=parent)
    pm = scene.mesh(name, post_mat)
    plm = scene.mesh(name, plate_mat)
    bm = scene.mesh(name, border_mat)
    sym = scene.mesh(name, symbol_mat or border_mat)
    if style == "nameplate":
        for sx in (-0.42, 0.42):
            pm.add_cylinder(
                wall_point(base_center, u_dir, v_dir, n_dir, sx, height * 0.28, 0.0),
                0.032,
                0.032,
                height * 0.56,
                segments=8,
            )
        wall_box(bm, base_center, facing, -0.52, 0.52, height * 0.42, height * 0.56, -0.028, 0.028, bevel=0.008)
        wall_box(plm, base_center, facing, -0.49, 0.49, height * 0.435, height * 0.545, -0.032, 0.032)
        wall_box(sym, base_center, facing, -0.34, 0.34, height * 0.475, height * 0.505, 0.032, 0.042)
    elif style == "village_welcome":
        for sx in (-0.68, 0.68):
            pm.add_beveled_box(
                wall_point(base_center, u_dir, v_dir, n_dir, sx, height * 0.5, 0.0), (0.11, height, 0.11), 0.015
            )
        wall_box(pm, base_center, facing, -0.78, 0.78, height - 0.12, height - 0.02, -0.07, 0.07)
        wall_box(bm, base_center, facing, -0.56, 0.56, height - 0.78, height - 0.22, -0.04, 0.04, bevel=0.01)
        wall_box(plm, base_center, facing, -0.50, 0.50, height - 0.72, height - 0.28, -0.045, 0.045)
        wall_box(sym, base_center, facing, -0.34, 0.34, height - 0.55, height - 0.46, 0.045, 0.058)
    else:
        pm.add_cylinder(
            wall_point(base_center, u_dir, v_dir, n_dir, 0.0, height * 0.5, 0.0), 0.036, 0.036, height, segments=10
        )
        sc = wall_point(base_center, u_dir, v_dir, n_dir, 0.0, height + 0.05, 0.035)
        axis: Axis = "z" if facing in ("pz", "nz") else "x"
        if style == "triangle":
            tri = [(-0.36, -0.26), (0.36, -0.26), (0.0, 0.36)]
            inner = [(-0.26, -0.20), (0.26, -0.20), (0.0, 0.24)]
            local_b = bm.__class__()
            local_p = plm.__class__()
            local_b.add_extruded_xy(tri, -0.022, 0.022)
            local_p.add_extruded_xy(inner, -0.026, 0.026)
            ry = {"pz": 0.0, "nz": math.pi, "px": -math.pi * 0.5, "nx": math.pi * 0.5}[facing]
            bm.merge(local_b, offset=sc, rotate_y=ry)
            plm.merge(local_p, offset=sc, rotate_y=ry)
        elif style == "octagon":
            bm.add_cylinder(sc, 0.34, 0.34, 0.042, segments=8, axis=axis, smooth=False)
            plm.add_cylinder(sc, 0.29, 0.29, 0.048, segments=8, axis=axis, smooth=False)
        else:
            bm.add_cylinder(sc, 0.32, 0.32, 0.042, segments=20 if detail >= 3 else 12, axis=axis)
            plm.add_cylinder(sc, 0.27, 0.27, 0.048, segments=20 if detail >= 3 else 12, axis=axis)
            wall_box(sym, base_center, facing, -0.18, 0.18, height + 0.01, height + 0.09, 0.056, 0.068)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_noticeboard(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    frame_mat: str,
    roof_mat: str,
    board_mat: str,
    glass_mat: str,
    flyer_mats: Sequence[str] = (),
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Community noticeboard with twin posts, cork backing, pinned flyers, glass pane & pitched hood roof."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    if physics:
        scene.add_part(
            name, parent=parent, mass=64.0, origin=base_center, role="noticeboard", breakable=True, break_force=1400.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1400.0))
    else:
        scene.add_node(name, parent=parent)
    fm = scene.mesh(name, frame_mat)
    for sx in (-0.72, 0.72):
        wall_box(fm, base_center, facing, sx - 0.055, sx + 0.055, 0.0, 2.02, -0.055, 0.055)
    # Solid backing behind the board plus perimeter frame bars so flyers remain visible through the glass.
    wall_box(fm, base_center, facing, -0.78, 0.78, 1.04, 1.98, -0.08, -0.02, bevel=0.01)
    wall_box(fm, base_center, facing, -0.78, -0.66, 1.04, 1.98, -0.02, 0.075, bevel=0.01)
    wall_box(fm, base_center, facing, 0.66, 0.78, 1.04, 1.98, -0.02, 0.075, bevel=0.01)
    wall_box(fm, base_center, facing, -0.66, 0.66, 1.04, 1.12, -0.02, 0.075, bevel=0.01)
    wall_box(fm, base_center, facing, -0.66, 0.66, 1.90, 1.98, -0.02, 0.075, bevel=0.01)
    wall_box(scene.mesh(name, board_mat), base_center, facing, -0.66, 0.66, 1.12, 1.90, -0.02, 0.04)
    for i, fm_name in enumerate(flyer_mats[:6]):
        col = i % 3
        row = i // 3
        fu = -0.42 + col * 0.42
        fv = 1.66 - row * 0.34
        wall_box(scene.mesh(name, fm_name), base_center, facing, fu - 0.12, fu + 0.12, fv - 0.13, fv + 0.13, 0.04, 0.05)
    # Mini pitched hood roof.
    local_r = scene.mesh(name, roof_mat).__class__()
    local_r.add_roof(1.72, 0.56, 0.0, 0.28, style="gable", axis="x", overhang_x=0.1, overhang_z=0.1, thickness=0.08)
    ry = {"pz": 0.0, "nz": math.pi, "px": -math.pi * 0.5, "nx": math.pi * 0.5}[facing]
    scene.mesh(name, roof_mat).merge(
        local_r, offset=wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 1.96, 0.04), rotate_y=ry
    )

    created = [name]
    if detail >= 2:
        gn = f"{name}.glass"
        gc = wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 1.51, 0.075)
        if physics:
            scene.add_part(gn, parent=name, mass=4.0, origin=gc, role="window_glass", breakable=True, break_force=160.0)
            scene.add_joint(PhysicsJoint(f"{gn}.joint", "fixed", name, gn, origin=gc, break_force=160.0))
        else:
            scene.add_node(gn, parent=name)
        created.append(gn)
        wall_box(scene.mesh(gn, glass_mat), base_center, facing, -0.66, 0.66, 1.12, 1.90, 0.068, 0.082)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created


def add_a_frame_sign(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    frame_mat: str,
    board_mat: str,
    trim_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Folding wooden pavement A-frame chalkboard with hinged back panel."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    ry = {"pz": 0.0, "nz": math.pi, "px": -math.pi * 0.5, "nx": math.pi * 0.5}[facing]
    if physics:
        scene.add_part(
            name, parent=parent, mass=11.0, origin=base_center, role="sign", breakable=True, break_force=340.0
        )
    else:
        scene.add_node(name, parent=parent)
    tilt = 0.22
    front_f = scene.mesh(name, frame_mat).__class__()
    front_f.add_beveled_box((0.0, -0.46, 0.0), (0.62, 0.92, 0.045), 0.008 if detail >= 3 else 0.0)
    front_b = scene.mesh(name, board_mat).__class__()
    front_b.add_box((0.0, -0.39, 0.025), (0.50, 0.68, 0.015))
    apex = wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 0.90, 0.0)
    scene.mesh(name, frame_mat).merge(front_f, offset=apex, rotate_x=-tilt, rotate_y=ry)
    scene.mesh(name, board_mat).merge(front_b, offset=apex, rotate_x=-tilt, rotate_y=ry)

    back_node = f"{name}.back"
    if physics:
        scene.add_part(back_node, parent=name, mass=5.5, origin=apex, role="sign_panel")
        scene.add_joint(
            PhysicsJoint(f"{name}.hinge", "hinge", name, back_node, origin=apex, axis=u_dir, lower=-0.35, upper=0.35)
        )
    else:
        scene.add_node(back_node, parent=name)
    back_f = scene.mesh(back_node, frame_mat).__class__()
    back_f.add_beveled_box((0.0, -0.46, 0.0), (0.62, 0.92, 0.045), 0.008 if detail >= 3 else 0.0)
    back_b = scene.mesh(back_node, board_mat).__class__()
    back_b.add_box((0.0, -0.39, -0.025), (0.50, 0.68, 0.015))
    scene.mesh(back_node, frame_mat).merge(back_f, offset=apex, rotate_x=tilt, rotate_y=ry)
    scene.mesh(back_node, board_mat).merge(back_b, offset=apex, rotate_x=tilt, rotate_y=ry)
    if trim_mat is not None:
        scene.mesh(name, trim_mat).add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, -0.28, 0.22, -0.14),
            wall_point(base_center, u_dir, v_dir, n_dir, -0.28, 0.22, 0.14),
            0.012,
            segments=6,
            rings=1,
        )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return [name, back_node]


def add_bus_shelter(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    frame_mat: str,
    roof_mat: str,
    glass_mat: str,
    bench_mat: str,
    sign_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Town bus shelter with pitched roof, breakable glass panels, bench, and adjacent bus stop flag post."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    if physics:
        scene.add_part(
            name, parent=parent, mass=420.0, origin=base_center, role="bus_shelter", breakable=True, break_force=5200.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=5200.0))
    else:
        scene.add_node(name, parent=parent)
    fm = scene.mesh(name, frame_mat)
    for sx in (-1.55, 0.0, 1.55):
        wall_box(fm, base_center, facing, sx - 0.05, sx + 0.05, 0.0, 2.38, -0.78, -0.68)
    for sx in (-1.55, 1.55):
        wall_box(fm, base_center, facing, sx - 0.05, sx + 0.05, 0.0, 2.32, 0.62, 0.72)
        wall_box(fm, base_center, facing, sx - 0.04, sx + 0.04, 2.28, 2.38, -0.78, 0.72)
    wall_box(fm, base_center, facing, -1.60, 1.60, 0.22, 0.30, -0.78, -0.68)
    wall_box(fm, base_center, facing, -1.60, 1.60, 2.28, 2.38, -0.78, -0.68)
    # Pitched canopy roof.
    local_r = scene.mesh(name, roof_mat).__class__()
    local_r.add_roof(3.4, 1.85, 0.0, 0.48, style="shed", axis="x", overhang_x=0.18, overhang_z=0.22, thickness=0.10)
    ry = {"pz": 0.0, "nz": math.pi, "px": -math.pi * 0.5, "nx": math.pi * 0.5}[facing]
    scene.mesh(name, roof_mat).merge(
        local_r, offset=wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 2.30, 0.0), rotate_y=ry
    )
    # Internal wooden bench.
    wall_box(scene.mesh(name, bench_mat), base_center, facing, -1.25, 1.25, 0.44, 0.50, -0.62, -0.22, bevel=0.01)
    for sx in (-1.05, 0.0, 1.05):
        wall_box(fm, base_center, facing, sx - 0.03, sx + 0.03, 0.0, 0.44, -0.58, -0.28)
    # Adjacent bus stop flag post.
    pole_c = wall_point(base_center, u_dir, v_dir, n_dir, 2.05, 0.0, 0.55)
    fm.add_cylinder((pole_c[0], pole_c[1] + 1.45, pole_c[2]), 0.04, 0.04, 2.90, segments=8)
    wall_box(scene.mesh(name, sign_mat), base_center, facing, 2.05, 2.48, 2.45, 2.86, 0.53, 0.57, bevel=0.008)

    created = [name]
    for side, u0, u1, w0, w1 in (
        ("back_l", -1.48, -0.06, -0.74, -0.72),
        ("back_r", 0.06, 1.48, -0.74, -0.72),
        ("side_l", -1.56, -1.54, -0.66, 0.60),
        ("side_r", 1.54, 1.56, -0.66, 0.60),
    ):
        gn = f"{name}.glass_{side}"
        gc = wall_point(base_center, u_dir, v_dir, n_dir, (u0 + u1) * 0.5, 1.28, (w0 + w1) * 0.5)
        if physics:
            scene.add_part(gn, parent=name, mass=8.0, origin=gc, role="window_glass", breakable=True, break_force=220.0)
            scene.add_joint(PhysicsJoint(f"{gn}.joint", "fixed", name, gn, origin=gc, break_force=220.0))
        else:
            scene.add_node(gn, parent=name)
        created.append(gn)
        wall_box(scene.mesh(gn, glass_mat), base_center, facing, u0, u1, 0.30, 2.26, w0, w1)
    _ = detail
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created


def add_litter_bin(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    style: str = "cast_iron",
    body_mat: str,
    trim_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Street litter bin (`cast_iron` octagonal hooded bin or `slatted` timber park bin)."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name, parent=parent, mass=22.0, origin=base_center, role="litter_bin", breakable=True, break_force=620.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=620.0))
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    bm = scene.mesh(name, body_mat)
    tm = scene.mesh(name, trim_mat)
    segs = 8 if style == "cast_iron" else 12
    bm.add_cylinder((cx, by + 0.36, cz), 0.22, 0.24, 0.72, segments=segs, smooth=False)
    tm.add_cylinder((cx, by + 0.04, cz), 0.25, 0.24, 0.08, segments=segs, smooth=False)
    if style == "cast_iron":
        tm.add_cylinder((cx, by + 0.74, cz), 0.26, 0.26, 0.06, segments=segs, smooth=False)
        bm.add_dome((cx, by + 0.77, cz), 0.25, 0.20, segments=segs, rings=5, smooth=False)
        tm.add_sphere((cx, by + 0.99, cz), 0.045, segments=8, rings=5)
    elif detail >= 3:
        for k in range(10):
            ang = 2.0 * math.pi * k / 10.0
            tm.add_box((cx + math.sin(ang) * 0.24, by + 0.38, cz + math.cos(ang) * 0.24), (0.06, 0.62, 0.028))
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_planter_box(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    width: float = 1.1,
    depth: float = 0.65,
    height: float = 0.55,
    box_mat: str,
    trim_mat: str,
    soil_mat: str,
    foliage_mat: str,
    flower_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Timber or stone planter trough with soil bed, shrubs, and flower clusters."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name, parent=parent, mass=65.0, origin=base_center, role="planter", breakable=True, break_force=1200.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1200.0))
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    bm = scene.mesh(name, box_mat)
    tm = scene.mesh(name, trim_mat)
    bm.add_beveled_box((cx, by + height * 0.5, cz), (width, height, depth), 0.015 if detail >= 3 else 0.0)
    tm.add_beveled_box((cx, by + height - 0.03, cz), (width + 0.08, 0.07, depth + 0.08), 0.012)
    scene.mesh(name, soil_mat).add_box((cx, by + height + 0.01, cz), (width - 0.12, 0.04, depth - 0.12))
    fm = scene.mesh(name, foliage_mat)
    count = max(3, int(width * 3.5))
    for i in range(count):
        tx = cx - width * 0.34 + (width * 0.68) * (i / max(1, count - 1))
        tz = cz + (0.07 if i % 2 == 0 else -0.07)
        fm.add_sphere((tx, by + height + 0.16, tz), 0.18, scale=(1.1, 0.85, 1.0), segments=8, rings=6)
        if flower_mat is not None and (i % 2 == 0 or detail >= 4):
            scene.mesh(name, flower_mat).add_sphere(
                (tx + 0.03, by + height + 0.28, tz + 0.04), 0.065, segments=6, rings=4
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_fountain(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    radius: float = 1.8,
    stone_mat: str,
    trim_mat: str,
    water_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Octagonal town-square stone fountain with moulded coping, water basin, pedestal & splash bowl."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=base_center, role="fountain")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    sm = scene.mesh(name, stone_mat)
    tm = scene.mesh(name, trim_mat)
    segs = 8
    sm.add_cylinder((cx, by + 0.09, cz), radius + 0.22, radius + 0.18, 0.18, segments=segs, smooth=False)
    for k in range(segs):
        a0 = 2.0 * math.pi * k / segs
        a1 = 2.0 * math.pi * (k + 1) / segs
        am = 0.5 * (a0 + a1)
        side_len = 2.0 * radius * math.tan(math.pi / segs) + 0.12
        wall = sm.__class__()
        wall.add_box((0.0, 0.34, 0.0), (0.28, 0.50, side_len))
        sm.merge(
            wall, offset=(cx + math.cos(am) * (radius - 0.10), by, cz + math.sin(am) * (radius - 0.10)), rotate_y=-am
        )
        cope = tm.__class__()
        cope.add_beveled_box((0.0, 0.62, 0.0), (0.36, 0.09, side_len + 0.06), 0.015 if detail >= 3 else 0.0)
        tm.merge(
            cope, offset=(cx + math.cos(am) * (radius - 0.10), by, cz + math.sin(am) * (radius - 0.10)), rotate_y=-am
        )
    scene.mesh(name, water_mat).add_cylinder(
        (cx, by + 0.46, cz), radius - 0.14, radius - 0.14, 0.06, segments=segs, smooth=False
    )
    tm.add_lathe(
        [
            (0.0, 0.18),
            (0.48, 0.18),
            (0.42, 0.35),
            (0.24, 0.68),
            (0.22, 1.18),
            (0.72, 1.38),
            (0.76, 1.50),
            (0.18, 1.50),
            (0.14, 1.85),
            (0.22, 1.98),
            (0.0, 2.22),
        ],
        center=base_center,
        segments=14 if detail >= 3 else 8,
    )
    scene.mesh(name, water_mat).add_cylinder((cx, by + 1.48, cz), 0.66, 0.66, 0.04, segments=12)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_bike_rack(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    hoops: int = 4,
    spacing: float = 0.72,
    metal_mat: str,
    plinth_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Row of tubular Sheffield U-hoops mounted on a bevelled concrete plinth."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(
            name, parent=parent, mass=60.0, origin=base_center, role="bike_rack", breakable=True, break_force=1600.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1600.0))
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    n = max(1, hoops)
    span = (n - 1) * spacing
    scene.mesh(name, plinth_mat).add_beveled_box((cx, by + 0.04, cz), (span + 0.65, 0.08, 1.05), 0.015)
    mm = scene.mesh(name, metal_mat)
    for i in range(n):
        hx = cx - span * 0.5 + i * spacing
        pts = [
            (hx, by + 0.08, cz - 0.34),
            (hx, by + 0.72, cz - 0.34),
            (hx, by + 0.84, cz - 0.22),
            (hx, by + 0.84, cz + 0.22),
            (hx, by + 0.72, cz + 0.34),
            (hx, by + 0.08, cz + 0.34),
        ]
        mm.add_tube(pts, 0.028, segments=8 if detail >= 3 else 6)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_fence_section(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    start: Vec3,
    end: Vec3,
    height: float = 1.1,
    style: str = "picket",
    mat: str,
    post_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Linear fence, railing, stone wall, or trimmed hedge section from `start` to `end`."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    mid: Vec3 = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5, (start[2] + end[2]) * 0.5)
    if physics:
        scene.add_part(name, parent=parent, mass=45.0, origin=mid, role="fence", breakable=True, break_force=1500.0)
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=mid, break_force=1500.0))
    else:
        scene.add_node(name, parent=parent)
    dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
    horiz = math.hypot(dx, dz)
    length = max(0.3, math.hypot(horiz, dy))
    yaw = math.atan2(dx, dz)
    pitch = -math.atan2(dy, horiz) if horiz > 1e-6 else 0.0
    bm = scene.mesh(name, mat)
    pm = scene.mesh(name, post_mat or mat)
    local_b = bm.__class__()
    local_p = pm.__class__()
    if style == "stone_wall":
        local_b.add_box((0.0, height * 0.46, 0.0), (0.34, height * 0.92, length))
        local_p.add_beveled_box((0.0, height * 0.96, 0.0), (0.42, 0.10, length + 0.06), 0.018)
        for z_end in (-length * 0.5, length * 0.5):
            local_p.add_box((0.0, height * 0.52, z_end), (0.46, height * 1.04, 0.46))
    elif style == "hedge":
        local_b.add_beveled_box((0.0, height * 0.5, 0.0), (0.68, height, length), 0.14)
        if detail >= 3:
            n_mounds = max(2, int(length / 0.7))
            for i in range(n_mounds):
                tz = -length * 0.46 + (length * 0.92) * (i / max(1, n_mounds - 1))
                local_b.add_sphere((0.0, height * 0.88, tz), 0.34, scale=(1.05, 0.55, 1.15), segments=8, rings=5)
    elif style == "iron_railing":
        for z_end in (-length * 0.5, length * 0.5):
            local_p.add_box((0.0, height * 0.5, z_end), (0.07, height, 0.07))
            local_p.add_sphere((0.0, height + 0.05, z_end), 0.05, segments=8, rings=5)
        for ry_h in (0.18, height - 0.14):
            local_b.add_box((0.0, ry_h, 0.0), (0.04, 0.04, length))
        bars = max(3, int(length / 0.16))
        for i in range(bars + 1):
            tz = -length * 0.5 + length * (i / bars)
            local_b.add_cylinder((0.0, height * 0.5, tz), 0.013, 0.013, height - 0.06, segments=6)
            if detail >= 3:
                local_b.add_cone((0.0, height + 0.03, tz), 0.022, 0.09, segments=4)
    else:
        for z_end in (-length * 0.5, length * 0.5):
            local_p.add_box((0.0, height * 0.52, z_end), (0.09, height * 1.04, 0.09))
        for ry_h in (height * 0.28, height * 0.74):
            local_p.add_box((0.0, ry_h, 0.0), (0.05, 0.07, length))
        pickets = max(3, int(length / 0.17))
        for i in range(pickets + 1):
            tz = -length * 0.5 + length * (i / pickets)
            local_b.add_box((0.0, height * 0.48, tz), (0.025, height * 0.90, 0.085))
            if detail >= 3:
                local_b.add_cone((0.0, height * 0.97, tz), 0.042, 0.10, segments=4)
    bm.merge(local_b, offset=mid, rotate_x=pitch, rotate_y=yaw)
    pm.merge(local_p, offset=mid, rotate_x=pitch, rotate_y=yaw)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_garden_gate(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    width: float = 1.05,
    height: float = 1.15,
    facing: Facing = "pz",
    style: str = "picket",
    mat: str,
    hardware_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Twin gate posts with a hinged swinging picket or wrought-iron garden gate leaf."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    hw = width * 0.5
    if physics:
        scene.add_part(name, parent=parent, mass=30.0, origin=base_center, role="gate_frame")
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1800.0))
    else:
        scene.add_node(name, parent=parent)
    pm = scene.mesh(name, hardware_mat if style == "iron_railing" else mat)
    for sx in (-hw - 0.06, hw + 0.06):
        wall_box(pm, base_center, facing, sx - 0.06, sx + 0.06, 0.0, height + 0.10, -0.06, 0.06, bevel=0.01)

    leaf = f"{name}.leaf"
    hinge_pt = wall_point(base_center, u_dir, v_dir, n_dir, -hw, height * 0.5, 0.0)
    if physics:
        scene.add_part(
            leaf, parent=name, mass=14.0, origin=hinge_pt, role="door_leaf", breakable=True, break_force=480.0
        )
        scene.add_joint(
            PhysicsJoint(
                f"{name}.hinge", "hinge", name, leaf, origin=hinge_pt, axis=(0.0, 1.0, 0.0), lower=0.0, upper=1.65
            )
        )
    else:
        scene.add_node(leaf, parent=name)
    lm = scene.mesh(leaf, mat)
    for ry_h in (0.24, height - 0.24):
        wall_box(lm, base_center, facing, -hw + 0.02, hw - 0.02, ry_h - 0.035, ry_h + 0.035, -0.025, 0.025)
    bars = max(4, int(width / 0.15))
    for i in range(bars):
        u = -hw + 0.08 + (width - 0.16) * (i / max(1, bars - 1))
        wall_box(lm, base_center, facing, u - 0.035, u + 0.035, 0.06, height - 0.04, -0.015, 0.015)
    wall_box(
        scene.mesh(leaf, hardware_mat),
        base_center,
        facing,
        hw - 0.12,
        hw - 0.04,
        height * 0.55,
        height * 0.62,
        0.018,
        0.05,
    )
    _ = detail
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return [name, leaf]


def add_zebra_crossing(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    road_width: float = 5.0,
    crossing_width: float = 2.8,
    facing: Facing = "pz",
    asphalt_mat: str,
    stripe_mat: str,
    post_dark_mat: str,
    post_light_mat: str,
    globe_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Pedestrian zebra crossing with white stripes and paired UK Belisha beacons."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(center, facing)
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=center, role="crossing")
    else:
        scene.add_node(name, parent=parent)
    wall_box(
        scene.mesh(name, asphalt_mat),
        center,
        facing,
        -crossing_width * 0.5,
        crossing_width * 0.5,
        0.0,
        0.025,
        -road_width * 0.5,
        road_width * 0.5,
    )
    sm = scene.mesh(name, stripe_mat)
    n_stripes = max(4, int(road_width / 0.65))
    pitch = road_width / n_stripes
    for i in range(n_stripes):
        w0 = -road_width * 0.5 + i * pitch + pitch * 0.2
        w1 = w0 + pitch * 0.52
        wall_box(sm, center, facing, -crossing_width * 0.48, crossing_width * 0.48, 0.025, 0.036, w0, w1)
    created = [name]
    for side, sz in (("near", -road_width * 0.5 - 0.32), ("far", road_width * 0.5 + 0.32)):
        bn = f"{name}.beacon_{side}"
        bc = wall_point(center, u_dir, v_dir, n_dir, 0.0, 0.0, sz)
        if physics:
            scene.add_part(bn, parent=name, mass=22.0, origin=bc, role="beacon", breakable=True, break_force=720.0)
            scene.add_joint(PhysicsJoint(f"{bn}.joint", "fixed", name, bn, origin=bc, break_force=720.0))
        else:
            scene.add_node(bn, parent=name)
        created.append(bn)
        for seg in range(7):
            m = post_dark_mat if seg % 2 == 0 else post_light_mat
            scene.mesh(bn, m).add_cylinder(
                (bc[0], bc[1] + 0.16 + seg * 0.32, bc[2]), 0.04, 0.04, 0.32, segments=10 if detail >= 3 else 6
            )
        scene.mesh(bn, globe_mat).add_sphere(
            (bc[0], bc[1] + 2.40, bc[2]), 0.17, segments=14 if detail >= 3 else 8, rings=10
        )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created


def add_road_drain(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    width: float = 0.52,
    depth: float = 0.38,
    metal_mat: str,
    frame_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Slotted cast-iron roadside gully drain grate set in a kerbstone surround."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=18.0, origin=center, role="drain")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = center
    scene.mesh(name, frame_mat).add_box((cx, by + 0.015, cz), (width + 0.12, 0.03, depth + 0.12))
    mm = scene.mesh(name, metal_mat)
    mm.add_box((cx, by + 0.025, cz - depth * 0.44), (width, 0.028, 0.05))
    mm.add_box((cx, by + 0.025, cz + depth * 0.44), (width, 0.028, 0.05))
    bars = 6 if detail >= 3 else 4
    for i in range(bars):
        bx = cx - width * 0.44 + (width * 0.88) * (i / max(1, bars - 1))
        mm.add_box((bx, by + 0.028, cz), (0.035, 0.028, depth))
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_manhole_cover(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    radius: float = 0.34,
    metal_mat: str,
    rim_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Circular cast-iron utility manhole cover with raised lugs."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=38.0, origin=center, role="manhole")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = center
    segs = 20 if detail >= 3 else 12
    scene.mesh(name, rim_mat).add_cylinder((cx, by + 0.012, cz), radius + 0.06, radius + 0.05, 0.024, segments=segs)
    mm = scene.mesh(name, metal_mat)
    mm.add_cylinder((cx, by + 0.018, cz), radius, radius, 0.026, segments=segs)
    if detail >= 3:
        for k in range(6):
            ang = 2.0 * math.pi * k / 6.0
            mm.add_box(
                (cx + math.cos(ang) * radius * 0.55, by + 0.033, cz + math.sin(ang) * radius * 0.55),
                (0.06, 0.012, 0.06),
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_stone_bridge(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    span: float = 7.5,
    width: float = 5.6,
    arch_rise: float = 1.35,
    stone_mat: str,
    trim_mat: str,
    road_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Arched masonry bridge with voussoirs, spandrel walls, road deck, and stone parapets with coping."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=center, role="bridge")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = center
    hw, hs = width * 0.5, span * 0.5
    deck_y = by + arch_rise + 0.48
    segs = 12 if detail >= 3 else 6
    sm = scene.mesh(name, stone_mat)
    tm = scene.mesh(name, trim_mat)
    rm = scene.mesh(name, road_mat)
    # Build arched profile in (z, y) extruded across X.
    poly_zy: list[tuple[float, float]] = [(-hs, by)]
    for i in range(segs + 1):
        ang = math.pi * (1.0 - i / segs)
        az = math.cos(ang) * (hs * 0.78)
        ay = by + math.sin(ang) * arch_rise
        poly_zy.append((az, ay))
    poly_zy.extend([(hs, by), (hs, deck_y), (-hs, deck_y)])
    local_s = sm.__class__()
    local_s.add_extruded_zy(poly_zy, -hw, hw)
    sm.merge(local_s, offset=(cx, 0.0, cz))
    rm.add_box((cx, deck_y + 0.04, cz), (width - 0.84, 0.08, span))
    # Parapets & coping stones.
    for sx in (-hw + 0.22, hw - 0.22):
        sm.add_box((cx + sx, deck_y + 0.48, cz), (0.44, 0.96, span + 0.2))
        tm.add_beveled_box((cx + sx, deck_y + 1.00, cz), (0.54, 0.12, span + 0.34), 0.02)
        for sz in (-hs, hs):
            tm.add_beveled_box((cx + sx, deck_y + 0.56, cz + sz), (0.58, 1.18, 0.58), 0.025)
    # Arch ring voussoirs on both faces.
    if detail >= 3:
        for side_x in (-hw - 0.02, hw + 0.02):
            for i in range(segs + 1):
                ang = math.pi * (i / segs)
                vz = math.cos(ang) * (hs * 0.78)
                vy = by + math.sin(ang) * arch_rise
                vl = tm.__class__()
                is_key = i == segs // 2
                vl.add_box((0.0, 0.0, 0.0), (0.14, 0.42 if is_key else 0.28, 0.26))
                tm.merge(vl, offset=(cx + side_x, vy + 0.12, cz + vz), rotate_x=ang - math.pi * 0.5)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_river_jetty(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    length: float = 4.2,
    width: float = 2.4,
    facing: Facing = "pz",
    wood_mat: str,
    post_mat: str,
    rope_mat: str,
    bell_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Timber planked river landing jetty with pilings, mooring rope, and swinging brass landing bell."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=base_center, role="jetty")
    else:
        scene.add_node(name, parent=parent)
    hw = width * 0.5
    wm = scene.mesh(name, wood_mat)
    pm = scene.mesh(name, post_mat)
    deck_y = 0.34
    planks = max(6, int(length / 0.26))
    for i in range(planks):
        w0 = i * (length / planks)
        w1 = w0 + (length / planks) - 0.02
        wall_box(wm, base_center, facing, -hw, hw, deck_y - 0.05, deck_y, w0, w1)
    for sx in (-hw + 0.16, hw - 0.16):
        wall_box(pm, base_center, facing, sx - 0.08, sx + 0.08, deck_y - 0.22, deck_y - 0.05, 0.0, length)
        posts_w = [0.25, length * 0.5, length - 0.25]
        for pw in posts_w:
            pc = wall_point(base_center, u_dir, v_dir, n_dir, sx, 0.0, pw)
            pm.add_cylinder((pc[0], pc[1] + 0.25, pc[2]), 0.11, 0.10, 1.35, segments=8)
            if detail >= 3:
                scene.mesh(name, rope_mat).add_torus(
                    (pc[0], pc[1] + 0.72, pc[2]), 0.115, 0.022, major_segs=10, minor_segs=5
                )
        add_chain_span(
            scene,
            name,
            rope_mat,
            wall_point(base_center, u_dir, v_dir, n_dir, sx, 0.78, 0.25),
            wall_point(base_center, u_dir, v_dir, n_dir, sx, 0.78, length * 0.5),
            sag=0.14,
            radius=0.02,
        )
    # Landing bell post + swinging brass bell.
    bp = wall_point(base_center, u_dir, v_dir, n_dir, hw - 0.16, deck_y, 0.25)
    pm.add_box((bp[0], bp[1] + 0.95, bp[2]), (0.12, 1.9, 0.12))
    arm_tip = wall_point(base_center, u_dir, v_dir, n_dir, hw - 0.65, deck_y + 1.82, 0.25)
    pm.add_tube([(bp[0], bp[1] + 1.82, bp[2]), arm_tip], 0.032, segments=6)
    bell_node = f"{name}.bell"
    if physics:
        scene.add_part(
            bell_node, parent=name, mass=14.0, origin=arm_tip, role="bell", breakable=True, break_force=320.0
        )
        scene.add_joint(
            PhysicsJoint(
                f"{name}.bell_swing", "hinge", name, bell_node, origin=arm_tip, axis=n_dir, lower=-0.75, upper=0.75
            )
        )
    else:
        scene.add_node(bell_node, parent=name)
    scene.mesh(bell_node, bell_mat).add_lathe(
        [(0.0, -0.32), (0.15, -0.32), (0.12, -0.22), (0.09, -0.10), (0.04, -0.02), (0.0, 0.0)],
        center=arm_tip,
        segments=12,
    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return [name, bell_node]


def add_picnic_table(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    length: float = 1.8,
    wood_mat: str,
    trim_mat: str | None = None,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Outdoor timber picnic table with A-frame legs and twin bench seats."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=58.0, origin=base_center, role="bench")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = base_center
    wm = scene.mesh(name, wood_mat)
    tm = scene.mesh(name, trim_mat or wood_mat)
    for sx in (-length * 0.36, length * 0.36):
        tm.add_capsule((cx + sx, by, cz - 0.56), (cx + sx, by + 0.72, cz - 0.24), 0.045, segments=6, rings=1)
        tm.add_capsule((cx + sx, by, cz + 0.56), (cx + sx, by + 0.72, cz + 0.24), 0.045, segments=6, rings=1)
        tm.add_box((cx + sx, by + 0.40, cz), (0.06, 0.09, 1.38))
    for dz in (-0.24, -0.08, 0.08, 0.24):
        wm.add_beveled_box((cx, by + 0.75, cz + dz), (length, 0.05, 0.14), 0.008 if detail >= 3 else 0.0)
    for side in (-1.0, 1.0):
        for dz in (-0.07, 0.07):
            wm.add_beveled_box(
                (cx, by + 0.45, cz + side * 0.62 + dz), (length, 0.045, 0.12), 0.008 if detail >= 3 else 0.0
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_village_pump(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    facing: Facing = "pz",
    iron_mat: str,
    stone_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Cast-iron village water pump with hinged pump handle and stone trough."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    cx, by, cz = base_center
    if physics:
        scene.add_part(
            name, parent=parent, mass=95.0, origin=base_center, role="pump", breakable=True, break_force=2200.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=2200.0))
    else:
        scene.add_node(name, parent=parent)
    sm = scene.mesh(name, stone_mat)
    im = scene.mesh(name, iron_mat)
    sm.add_beveled_box((cx, by + 0.08, cz), (0.72, 0.16, 1.05), 0.02)
    wall_box(sm, base_center, facing, -0.32, 0.32, 0.16, 0.42, 0.24, 0.68, bevel=0.015)
    im.add_lathe(
        [(0.0, 0.16), (0.16, 0.16), (0.11, 0.35), (0.095, 1.15), (0.13, 1.22), (0.10, 1.32), (0.0, 1.44)],
        center=base_center,
        segments=12 if detail >= 3 else 8,
    )
    im.add_tube(
        [
            wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 0.88, 0.06),
            wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 0.80, 0.34),
        ],
        0.04,
        segments=8,
    )
    handle = f"{name}.handle"
    pivot = wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 1.12, -0.09)
    if physics:
        scene.add_part(handle, parent=name, mass=4.0, origin=pivot, role="lever")
        scene.add_joint(
            PhysicsJoint(f"{name}.hinge", "hinge", name, handle, origin=pivot, axis=u_dir, lower=-0.45, upper=0.45)
        )
    else:
        scene.add_node(handle, parent=name)
    scene.mesh(handle, iron_mat).add_tube(
        [pivot, wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 0.86, -0.56)], 0.024, segments=6
    )
    scene.mesh(handle, iron_mat).add_sphere(
        wall_point(base_center, u_dir, v_dir, n_dir, 0.0, 0.84, -0.58), 0.045, segments=8, rings=6
    )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return [name, handle]


def add_handcart(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    wood_mat: str,
    iron_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> list[str]:
    """Wooden market handcart/barrow with planked bed, handles, and two spinning spoked wheels."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    cx, by, cz = base_center
    wheel_r = 0.44
    if physics:
        scene.add_part(name, parent=parent, mass=44.0, origin=base_center, role="cart")
    else:
        scene.add_node(name, parent=parent)
    wm = scene.mesh(name, wood_mat)
    im = scene.mesh(name, iron_mat)
    wm.add_beveled_box((cx, by + wheel_r + 0.14, cz), (0.98, 0.08, 1.56), 0.01)
    for sx in (-0.46, 0.46):
        wm.add_box((cx + sx, by + wheel_r + 0.36, cz), (0.06, 0.38, 1.56))
    for sz in (-0.75, 0.75):
        wm.add_box((cx, by + wheel_r + 0.36, cz + sz), (0.98, 0.38, 0.06))
    for sx in (-0.38, 0.38):
        wm.add_capsule(
            (cx + sx, by + wheel_r + 0.12, cz + 0.74),
            (cx + sx, by + wheel_r + 0.36, cz + 1.48),
            0.036,
            segments=6,
            rings=1,
        )
        wm.add_box((cx + sx, by + wheel_r * 0.5, cz + 0.62), (0.06, wheel_r, 0.06))
    im.add_cylinder((cx, by + wheel_r, cz - 0.05), 0.03, 0.03, 1.24, axis="x", segments=8)

    created = [name]
    for side, wx in (("L", cx - 0.58), ("R", cx + 0.58)):
        wn = f"{name}.wheel_{side}"
        wc = (wx, by + wheel_r, cz - 0.05)
        if physics:
            scene.add_part(wn, parent=name, mass=8.0, origin=wc, role="wheel")
            scene.add_joint(PhysicsJoint(f"{wn}.spin", "spin", name, wn, origin=wc, axis=(1.0, 0.0, 0.0)))
        else:
            scene.add_node(wn, parent=name)
        created.append(wn)
        scene.mesh(wn, iron_mat).add_torus(
            wc, wheel_r - 0.025, 0.028, major_segs=18 if detail >= 3 else 12, minor_segs=6, axis="x"
        )
        scene.mesh(wn, wood_mat).add_cylinder(wc, 0.075, 0.075, 0.10, axis="x", segments=10)
        spokes = 8 if detail >= 3 else 6
        for k in range(spokes):
            ang = 2.0 * math.pi * k / spokes
            scene.mesh(wn, wood_mat).add_capsule(
                wc,
                (wx, wc[1] + math.sin(ang) * (wheel_r - 0.04), wc[2] + math.cos(ang) * (wheel_r - 0.04)),
                0.018,
                segments=6,
                rings=1,
            )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return created


def add_football_goal(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    base_center: Vec3,
    width: float = 3.2,
    height: float = 1.85,
    depth: float = 1.1,
    facing: Facing = "pz",
    post_mat: str,
    net_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Football goalpost frame with crossbar, back stanchions, and lightweight net cords."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    u_dir, v_dir, n_dir = wall_frame(base_center, facing)
    if physics:
        scene.add_part(
            name, parent=parent, mass=38.0, origin=base_center, role="goal", breakable=True, break_force=1400.0
        )
        scene.add_joint(PhysicsJoint(f"{name}.joint", "fixed", parent, name, origin=base_center, break_force=1400.0))
    else:
        scene.add_node(name, parent=parent)
    hw = width * 0.5
    pm = scene.mesh(name, post_mat)
    for sx in (-hw, hw):
        pm.add_cylinder(
            wall_point(base_center, u_dir, v_dir, n_dir, sx, height * 0.5, 0.0), 0.055, 0.055, height, segments=8
        )
        pm.add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, sx, 0.04, 0.0),
            wall_point(base_center, u_dir, v_dir, n_dir, sx, 0.04, -depth),
            0.036,
            segments=6,
            rings=1,
        )
        pm.add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, sx, height, 0.0),
            wall_point(base_center, u_dir, v_dir, n_dir, sx, height * 0.72, -depth * 0.55),
            0.032,
            segments=6,
            rings=1,
        )
        pm.add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, sx, height * 0.72, -depth * 0.55),
            wall_point(base_center, u_dir, v_dir, n_dir, sx, 0.04, -depth),
            0.032,
            segments=6,
            rings=1,
        )
    pm.add_capsule(
        wall_point(base_center, u_dir, v_dir, n_dir, -hw, height, 0.0),
        wall_point(base_center, u_dir, v_dir, n_dir, hw, height, 0.0),
        0.055,
        segments=8,
        rings=1,
    )
    pm.add_capsule(
        wall_point(base_center, u_dir, v_dir, n_dir, -hw, 0.04, -depth),
        wall_point(base_center, u_dir, v_dir, n_dir, hw, 0.04, -depth),
        0.032,
        segments=6,
        rings=1,
    )
    nm = scene.mesh(name, net_mat)
    cols = max(5, int(width * 2.5)) if detail >= 3 else 4
    rows = 4 if detail >= 3 else 2
    for i in range(cols + 1):
        u = -hw + width * (i / cols)
        nm.add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, u, height, 0.0),
            wall_point(base_center, u_dir, v_dir, n_dir, u, height * 0.72, -depth * 0.55),
            0.011,
            segments=4,
            rings=1,
        )
        nm.add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, u, height * 0.72, -depth * 0.55),
            wall_point(base_center, u_dir, v_dir, n_dir, u, 0.05, -depth),
            0.011,
            segments=4,
            rings=1,
        )
    for j in range(1, rows + 1):
        t = j / (rows + 1)
        vy = height * 0.72 * t + 0.05 * (1.0 - t)
        vz = -depth * 0.55 * t - depth * (1.0 - t)
        nm.add_capsule(
            wall_point(base_center, u_dir, v_dir, n_dir, -hw, vy, vz),
            wall_point(base_center, u_dir, v_dir, n_dir, hw, vy, vz),
            0.011,
            segments=4,
            rings=1,
        )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_railway_track(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    start: Vec3,
    end: Vec3,
    gauge: float = 1.435,
    ballast_mat: str,
    sleeper_mat: str,
    rail_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Straight railway track segment with gravel ballast bed, timber sleepers, and steel rails."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    mid: Vec3 = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5, (start[2] + end[2]) * 0.5)
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=mid, role="rail")
    else:
        scene.add_node(name, parent=parent)
    dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
    horiz = math.hypot(dx, dz)
    length = max(0.8, math.hypot(horiz, dy))
    yaw = math.atan2(dx, dz)
    pitch = -math.atan2(dy, horiz) if horiz > 1e-6 else 0.0
    bm = scene.mesh(name, ballast_mat)
    sm = scene.mesh(name, sleeper_mat)
    rm = scene.mesh(name, rail_mat)
    lb = bm.__class__()
    ls = sm.__class__()
    lr = rm.__class__()
    lb.add_beveled_box((0.0, 0.08, 0.0), (gauge + 1.55, 0.16, length), 0.04 if detail >= 3 else 0.0)
    sleeper_step = 0.65 if detail >= 3 else 1.0
    n_sleepers = max(2, int(length / sleeper_step))
    for i in range(n_sleepers + 1):
        sz = -length * 0.48 + (length * 0.96) * (i / n_sleepers)
        ls.add_box((0.0, 0.19, sz), (gauge + 0.92, 0.11, 0.22))
    hg = gauge * 0.5
    for sx in (-hg, hg):
        lr.add_box((sx, 0.28, 0.0), (0.09, 0.12, length))
        if detail >= 3:
            lr.add_box((sx, 0.34, 0.0), (0.12, 0.035, length))
    bm.merge(lb, offset=mid, rotate_x=pitch, rotate_y=yaw)
    sm.merge(ls, offset=mid, rotate_x=pitch, rotate_y=yaw)
    rm.merge(lr, offset=mid, rotate_x=pitch, rotate_y=yaw)
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name


def add_duck_pond(
    scene: SceneBuilder,
    *,
    parent: str,
    name: str,
    center: Vec3,
    radius_x: float = 2.6,
    radius_z: float = 2.0,
    water_mat: str,
    edge_mat: str,
    plant_mat: str,
    detail: int = 3,
    physics: bool = True,
) -> str:
    """Oval park duck pond with stone rim boulders, elliptical water surface, lily pads, and bankside reeds."""
    parent_m = scene.authoring_to_world_matrix(parent) if physics else None
    if physics:
        scene.add_part(name, parent=parent, mass=0.0, origin=center, role="pond")
    else:
        scene.add_node(name, parent=parent)
    cx, by, cz = center
    em = scene.mesh(name, edge_mat)
    wm = scene.mesh(name, water_mat)
    pm = scene.mesh(name, plant_mat)
    segs = 20 if detail >= 3 else 12
    wm_local = wm.__class__()
    wm_local.add_cylinder((0.0, 0.035, 0.0), 1.0, 1.0, 0.06, segments=segs)
    wm.merge(wm_local, offset=(cx, by, cz), scale=(radius_x, 1.0, radius_z))
    stones = 14 if detail >= 3 else 8
    for i in range(stones):
        ang = 2.0 * math.pi * i / stones
        sx = cx + math.cos(ang) * (radius_x + 0.05)
        sz = cz + math.sin(ang) * (radius_z + 0.05)
        r_b = 0.28 + 0.09 * ((i * 7) % 3)
        em.add_sphere((sx, by + 0.07, sz), r_b, scale=(1.2, 0.55, 0.95), segments=8, rings=5)
    if detail >= 2:
        for lx, lz, lr in (
            (-radius_x * 0.35, radius_z * 0.25, 0.24),
            (radius_x * 0.32, -radius_z * 0.28, 0.20),
            (radius_x * 0.12, radius_z * 0.36, 0.17),
        ):
            pm.add_cylinder((cx + lx, by + 0.075, cz + lz), lr, lr, 0.02, segments=8)
        for rx_s, rz_s in ((-0.75, -0.68), (0.78, 0.62)):
            for k in range(4):
                ox = rx_s * radius_x + (k - 1.5) * 0.14
                oz = rz_s * radius_z + ((k % 2) - 0.5) * 0.16
                pm.add_capsule(
                    (cx + ox, by + 0.05, cz + oz),
                    (cx + ox + 0.05, by + 0.72 + (k % 2) * 0.18, cz + oz),
                    0.025,
                    0.015,
                    segments=5,
                    rings=1,
                )
    if parent_m is not None:
        scene.transform_part_subtree(name, parent_m)
    return name
