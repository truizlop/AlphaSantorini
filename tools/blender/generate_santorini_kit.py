#!/usr/bin/env python3
"""Generate the procedural Santorini web asset kit and export it as one GLB.

Run with Blender, not system Python:

    blender --background --python tools/blender/generate_santorini_kit.py -- \
      --output web/public/assets/models/santorini-kit.glb

Blender uses Z-up internally. The glTF exporter converts the scene to Y-up, so the
level roots arrive in Three.js with a local vertical range of -0.15 through 0.15.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Vector


LEVEL_HEIGHT = 0.30
LEVEL_BOTTOM = -LEVEL_HEIGHT / 2
LEVEL_TOP = LEVEL_HEIGHT / 2
LEVEL_FOOTPRINTS = {
    "Level1": 0.90,
    "Level2": 0.76,
    "Level3": 0.62,
}

MATERIALS: dict[str, bpy.types.Material] = {}
PARTS: dict[str, dict[str, list[bpy.types.Object]]] = defaultdict(
    lambda: defaultdict(list)
)
ROOTS: dict[str, bpy.types.Object] = {}


def parse_args() -> argparse.Namespace:
    script_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "web/public/assets/models/santorini-kit.glb",
    )
    return parser.parse_args(script_args)


def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials):
        for datablock in list(datablocks):
            datablocks.remove(datablock)

    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "BLENDER_EEVEE"
    scene.world.color = (0.055, 0.075, 0.11)


def make_material(
    name: str,
    color: tuple[float, float, float, float],
    roughness: float,
    metallic: float = 0.0,
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.diffuse_color = color
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    MATERIALS[name] = material
    return material


def make_materials() -> None:
    make_material("WhiteStucco", (0.93, 0.89, 0.80, 1.0), roughness=0.92)
    make_material("Limestone", (0.79, 0.69, 0.53, 1.0), roughness=0.88)
    make_material("Cobalt", (0.018, 0.11, 0.50, 1.0), roughness=0.48)
    make_material("CobaltRib", (0.055, 0.28, 0.72, 1.0), roughness=0.50)
    make_material("TerracottaBrick", (0.48, 0.16, 0.075, 1.0), roughness=0.90)
    make_material("DarkBasalt", (0.035, 0.045, 0.060, 1.0), roughness=0.96)
    make_material("AegeanTerrain", (0.48, 0.39, 0.25, 1.0), roughness=0.98)


def make_root(name: str, parent: bpy.types.Object) -> bpy.types.Object:
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.12
    root.parent = parent
    bpy.context.collection.objects.link(root)
    ROOTS[name] = root
    return root


def register_part(
    obj: bpy.types.Object,
    root: bpy.types.Object,
    material: bpy.types.Material,
) -> bpy.types.Object:
    obj.data.materials.clear()
    obj.data.materials.append(material)
    obj.parent = root
    PARTS[root.name][material.name].append(obj)
    return obj


def apply_scale(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.select_set(False)


def add_bevel(obj: bpy.types.Object, width: float, segments: int = 2) -> None:
    if width <= 0:
        return
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    modifier = obj.modifiers.new("Soft masonry edges", "BEVEL")
    modifier.width = width
    modifier.segments = segments
    modifier.limit_method = "ANGLE"
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    obj.select_set(False)


def add_box(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    size: tuple[float, float, float],
    location: tuple[float, float, float],
    bevel: float = 0.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    apply_scale(obj)
    add_bevel(obj, bevel)
    return register_part(obj, root, material)


def add_cylinder(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    radius: float,
    depth: float,
    location: tuple[float, float, float],
    vertices: int = 16,
    bevel: float = 0.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices,
        radius=radius,
        depth=depth,
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    add_bevel(obj, bevel, segments=1)
    return register_part(obj, root, material)


def add_ico_sphere(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    radius: float,
    location: tuple[float, float, float],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    subdivisions: int = 1,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=subdivisions,
        radius=radius,
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    apply_scale(obj)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    return register_part(obj, root, material)


def add_cone(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    radius1: float,
    radius2: float,
    depth: float,
    location: tuple[float, float, float],
    vertices: int = 12,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    return register_part(obj, root, material)


def add_vertical_prism(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    outline: list[tuple[float, float]],
    z_min: float,
    z_max: float,
) -> bpy.types.Object:
    count = len(outline)
    vertices = [(x, y, z_min) for x, y in outline]
    vertices.extend((x, y, z_max) for x, y in outline)
    faces: list[tuple[int, ...]] = [tuple(reversed(range(count)))]
    faces.append(tuple(range(count, count * 2)))
    for index in range(count):
        next_index = (index + 1) % count
        faces.append((index, next_index, count + next_index, count + index))

    mesh = bpy.data.meshes.new(f"{name}Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return register_part(obj, root, material)


def add_arch_panel(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    width: float,
    straight_height: float,
    depth: float,
    location: tuple[float, float, float],
    segments: int = 8,
) -> bpy.types.Object:
    radius = width / 2
    profile: list[tuple[float, float]] = [(-radius, 0.0), (radius, 0.0)]
    profile.append((radius, straight_height))
    for index in range(1, segments + 1):
        angle = math.pi * index / segments
        profile.append(
            (
                math.cos(angle) * radius,
                straight_height + math.sin(angle) * radius,
            )
        )

    x_offset, y_center, z_offset = location
    count = len(profile)
    y_min = y_center - depth / 2
    y_max = y_center + depth / 2
    vertices = [(x + x_offset, y_min, z + z_offset) for x, z in profile]
    vertices.extend((x + x_offset, y_max, z + z_offset) for x, z in profile)
    faces: list[tuple[int, ...]] = [tuple(reversed(range(count)))]
    faces.append(tuple(range(count, count * 2)))
    for index in range(count):
        next_index = (index + 1) % count
        faces.append((index, next_index, count + next_index, count + index))

    mesh = bpy.data.meshes.new(f"{name}Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return register_part(obj, root, material)


def add_cylinder_between(
    name: str,
    root: bpy.types.Object,
    material: bpy.types.Material,
    start: Vector,
    end: Vector,
    radius: float,
    vertices: int = 6,
) -> bpy.types.Object:
    vector = end - start
    midpoint = (start + end) * 0.5
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices,
        radius=radius,
        depth=vector.length,
        location=midpoint,
    )
    obj = bpy.context.object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(
        vector.normalized()
    )
    apply_scale(obj)
    return register_part(obj, root, material)


def add_front_arch(
    root: bpy.types.Object,
    prefix: str,
    body_depth: float,
    x: float,
    bottom: float,
    outer_width: float,
    outer_straight: float,
) -> None:
    wall_y = -body_depth / 2
    add_arch_panel(
        f"{prefix}CobaltArch",
        root,
        MATERIALS["Cobalt"],
        width=outer_width,
        straight_height=outer_straight,
        depth=0.008,
        location=(x, wall_y - 0.004, bottom),
    )
    add_arch_panel(
        f"{prefix}DarkInset",
        root,
        MATERIALS["DarkBasalt"],
        width=outer_width - 0.030,
        straight_height=outer_straight - 0.014,
        depth=0.005,
        location=(x, wall_y - 0.010, bottom + 0.010),
    )
    add_box(
        f"{prefix}Threshold",
        root,
        MATERIALS["Limestone"],
        size=(outer_width + 0.030, 0.035, 0.015),
        location=(x, wall_y - 0.018, bottom + 0.006),
        bevel=0.003,
    )


def add_front_window(
    root: bpy.types.Object,
    prefix: str,
    body_depth: float,
    x: float,
    z: float,
    width: float,
    height: float,
) -> None:
    wall_y = -body_depth / 2
    add_box(
        f"{prefix}BlueFrame",
        root,
        MATERIALS["Cobalt"],
        size=(width, 0.008, height),
        location=(x, wall_y - 0.004, z),
        bevel=0.004,
    )
    add_box(
        f"{prefix}DarkGlass",
        root,
        MATERIALS["DarkBasalt"],
        size=(width - 0.025, 0.005, height - 0.025),
        location=(x, wall_y - 0.010, z),
        bevel=0.002,
    )
    add_box(
        f"{prefix}Sill",
        root,
        MATERIALS["Limestone"],
        size=(width + 0.030, 0.030, 0.012),
        location=(x, wall_y - 0.012, z - height / 2 - 0.004),
        bevel=0.002,
    )


def add_side_window(
    root: bpy.types.Object,
    prefix: str,
    body_width: float,
    y: float,
    z: float,
    side: float,
) -> None:
    wall_x = side * body_width / 2
    add_box(
        f"{prefix}DarkGlass",
        root,
        MATERIALS["DarkBasalt"],
        size=(0.007, 0.105, 0.095),
        location=(wall_x + side * 0.004, y, z),
        bevel=0.003,
    )
    for shutter_side in (-1.0, 1.0):
        add_box(
            f"{prefix}Shutter{shutter_side:+.0f}",
            root,
            MATERIALS["Cobalt"],
            size=(0.009, 0.030, 0.105),
            location=(
                wall_x + side * 0.010,
                y + shutter_side * 0.072,
                z,
            ),
            bevel=0.003,
        )
    add_box(
        f"{prefix}Sill",
        root,
        MATERIALS["Limestone"],
        size=(0.025, 0.195, 0.012),
        location=(wall_x + side * 0.010, y, z - 0.058),
        bevel=0.002,
    )


def add_brick_patch(
    root: bpy.types.Object,
    prefix: str,
    body_depth: float,
    center_x: float,
    center_z: float,
) -> None:
    wall_y = body_depth / 2
    rows = ((3, 0.0), (2, 0.012), (3, -0.004))
    brick_width = 0.050
    gap = 0.008
    for row_index, (count, offset) in enumerate(rows):
        row_width = count * brick_width + (count - 1) * gap
        for column in range(count):
            x = center_x - row_width / 2 + brick_width / 2
            x += column * (brick_width + gap) + offset
            add_box(
                f"{prefix}Brick{row_index}{column}",
                root,
                MATERIALS["TerracottaBrick"],
                size=(brick_width, 0.010, 0.022),
                location=(x, wall_y + 0.005, center_z + row_index * 0.030),
                bevel=0.002,
            )


def add_corner_quoins(
    root: bpy.types.Object,
    body_width: float,
    body_depth: float,
    count: int,
) -> None:
    for side_x in (-1.0, 1.0):
        for side_y in (-1.0, 1.0):
            for index in range(count):
                add_box(
                    f"Quoin{side_x:+.0f}{side_y:+.0f}{index}",
                    root,
                    MATERIALS["Limestone"],
                    size=(0.038, 0.030, 0.025),
                    location=(
                        side_x * (body_width / 2 + 0.004),
                        side_y * (body_depth / 2 + 0.003),
                        -0.080 + index * 0.062,
                    ),
                    bevel=0.003,
                )


def add_level_shell(
    root: bpy.types.Object,
    footprint: float,
    body_width: float,
    body_depth: float,
) -> None:
    add_box(
        "LimestonePlinth",
        root,
        MATERIALS["Limestone"],
        size=(footprint - 0.040, footprint - 0.075, 0.035),
        location=(0.0, 0.0, LEVEL_BOTTOM + 0.0175),
        bevel=0.010,
    )
    add_box(
        "StuccoBody",
        root,
        MATERIALS["WhiteStucco"],
        size=(body_width, body_depth, 0.242),
        location=(0.0, 0.0, 0.006),
        bevel=0.018,
    )
    add_box(
        "LowerMoulding",
        root,
        MATERIALS["WhiteStucco"],
        size=(body_width + 0.045, body_depth + 0.040, 0.018),
        location=(0.0, 0.0, -0.106),
        bevel=0.005,
    )
    add_box(
        "CorniceShadowLine",
        root,
        MATERIALS["Cobalt"],
        size=(footprint - 0.025, footprint - 0.065, 0.010),
        location=(0.0, 0.0, 0.124),
        bevel=0.003,
    )
    add_box(
        "FlatStackingCornice",
        root,
        MATERIALS["Limestone"],
        size=(footprint, footprint - 0.040, 0.022),
        location=(0.0, 0.0, LEVEL_TOP - 0.011),
        bevel=0.006,
    )
    add_corner_quoins(root, body_width, body_depth, count=4)


def build_level_1(root: bpy.types.Object) -> None:
    footprint = LEVEL_FOOTPRINTS[root.name]
    body_width, body_depth = 0.74, 0.68
    add_level_shell(root, footprint, body_width, body_depth)
    add_front_arch(
        root,
        "ArchedDoor",
        body_depth,
        x=0.0,
        bottom=-0.103,
        outer_width=0.180,
        outer_straight=0.115,
    )

    # Three readable stairs stay inside the 0.90 cell footprint.
    for index, (width, depth, height, y) in enumerate(
        (
            (0.34, 0.13, 0.020, -0.365),
            (0.29, 0.095, 0.040, -0.350),
            (0.24, 0.065, 0.060, -0.338),
        )
    ):
        add_box(
            f"FrontStair{index + 1}",
            root,
            MATERIALS["Limestone"],
            size=(width, depth, height),
            location=(0.0, y, LEVEL_BOTTOM + height / 2),
            bevel=0.004,
        )

    add_side_window(root, "EastWindow", body_width, y=0.055, z=0.020, side=1.0)
    add_side_window(root, "WestWindow", body_width, y=0.055, z=0.020, side=-1.0)
    add_brick_patch(root, "RearPatch", body_depth, center_x=0.20, center_z=-0.055)


def build_level_2(root: bpy.types.Object) -> None:
    footprint = LEVEL_FOOTPRINTS[root.name]
    body_width, body_depth = 0.60, 0.55
    add_level_shell(root, footprint, body_width, body_depth)
    add_front_arch(
        root,
        "GalleryArch",
        body_depth,
        x=-0.105,
        bottom=-0.060,
        outer_width=0.145,
        outer_straight=0.075,
    )
    add_front_window(
        root,
        "GalleryWindow",
        body_depth,
        x=0.135,
        z=0.015,
        width=0.105,
        height=0.115,
    )
    add_side_window(root, "UpperEastWindow", body_width, y=0.030, z=0.018, side=1.0)
    add_brick_patch(root, "UpperRearPatch", body_depth, center_x=-0.13, center_z=-0.050)

    # A shallow limestone canopy gives the middle tier the layered Santorini silhouette.
    add_box(
        "DoorCanopy",
        root,
        MATERIALS["Limestone"],
        size=(0.220, 0.055, 0.018),
        location=(-0.105, -body_depth / 2 - 0.024, 0.090),
        bevel=0.005,
    )


def build_level_3(root: bpy.types.Object) -> None:
    footprint = LEVEL_FOOTPRINTS[root.name]
    body_width, body_depth = 0.46, 0.43
    add_level_shell(root, footprint, body_width, body_depth)
    add_front_window(
        root,
        "BelfryLeft",
        body_depth,
        x=-0.105,
        z=0.015,
        width=0.085,
        height=0.125,
    )
    add_front_window(
        root,
        "BelfryRight",
        body_depth,
        x=0.105,
        z=0.015,
        width=0.085,
        height=0.125,
    )
    add_brick_patch(root, "TopRearPatch", body_depth, center_x=0.0, center_z=-0.065)

    for side in (-1.0, 1.0):
        add_box(
            f"BlueRoofMarker{side:+.0f}",
            root,
            MATERIALS["Cobalt"],
            size=(0.055, 0.445, 0.018),
            location=(side * 0.245, 0.0, 0.111),
            bevel=0.004,
        )


def add_hemisphere(
    root: bpy.types.Object,
    radius: float,
    base_z: float,
    rings: int = 7,
    segments: int = 24,
) -> None:
    vertices: list[tuple[float, float, float]] = [(0.0, 0.0, base_z + radius)]
    ring_indices: list[list[int]] = []
    for ring in range(1, rings + 1):
        phi = (math.pi / 2) * ring / rings
        horizontal_radius = radius * math.sin(phi)
        z = base_z + radius * math.cos(phi)
        indices: list[int] = []
        for segment in range(segments):
            angle = math.tau * segment / segments
            indices.append(len(vertices))
            vertices.append(
                (
                    horizontal_radius * math.cos(angle),
                    horizontal_radius * math.sin(angle),
                    z,
                )
            )
        ring_indices.append(indices)

    faces: list[tuple[int, ...]] = []
    first_ring = ring_indices[0]
    for segment in range(segments):
        next_segment = (segment + 1) % segments
        faces.append((0, first_ring[segment], first_ring[next_segment]))
    for ring in range(len(ring_indices) - 1):
        lower = ring_indices[ring + 1]
        upper = ring_indices[ring]
        for segment in range(segments):
            next_segment = (segment + 1) % segments
            faces.append(
                (
                    upper[segment],
                    lower[segment],
                    lower[next_segment],
                    upper[next_segment],
                )
            )
    faces.append(tuple(reversed(ring_indices[-1])))

    mesh = bpy.data.meshes.new("CobaltDomeMesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj = bpy.data.objects.new("CobaltDome", mesh)
    bpy.context.collection.objects.link(obj)
    register_part(obj, root, MATERIALS["Cobalt"])


def build_dome(root: bpy.types.Object) -> None:
    radius = 0.255
    base_z = 0.045
    add_cylinder(
        "StuccoDomeDrum",
        root,
        MATERIALS["WhiteStucco"],
        radius=0.275,
        depth=0.050,
        location=(0.0, 0.0, 0.025),
        vertices=24,
        bevel=0.006,
    )
    add_cylinder(
        "LimestoneDomeRing",
        root,
        MATERIALS["Limestone"],
        radius=0.292,
        depth=0.018,
        location=(0.0, 0.0, 0.009),
        vertices=24,
        bevel=0.004,
    )
    add_hemisphere(root, radius=radius, base_z=base_z)

    # Eight raised meridian ribs make the cobalt dome readable at game-camera scale.
    rib_radius = radius + 0.007
    for rib in range(8):
        azimuth = math.tau * rib / 8
        points: list[Vector] = []
        for point in range(8):
            phi = (math.pi / 2) * (1.0 - point / 7)
            horizontal = rib_radius * math.sin(phi)
            points.append(
                Vector(
                    (
                        horizontal * math.cos(azimuth),
                        horizontal * math.sin(azimuth),
                        base_z + rib_radius * math.cos(phi),
                    )
                )
            )
        for segment, (start, end) in enumerate(zip(points, points[1:])):
            add_cylinder_between(
                f"DomeRib{rib}_{segment}",
                root,
                MATERIALS["CobaltRib"],
                start,
                end,
                radius=0.007,
            )

    finial_base = base_z + radius
    add_cylinder(
        "FinialStem",
        root,
        MATERIALS["Limestone"],
        radius=0.017,
        depth=0.050,
        location=(0.0, 0.0, finial_base + 0.025),
        vertices=10,
        bevel=0.003,
    )
    add_ico_sphere(
        "FinialOrb",
        root,
        MATERIALS["Cobalt"],
        radius=0.028,
        location=(0.0, 0.0, finial_base + 0.068),
        subdivisions=2,
    )
    add_cone(
        "FinialTip",
        root,
        MATERIALS["Limestone"],
        radius1=0.018,
        radius2=0.0,
        depth=0.050,
        location=(0.0, 0.0, finial_base + 0.115),
        vertices=10,
    )
    root["footprint"] = 0.62
    root["kind"] = "dome"


ISLAND_OUTLINE = [
    (-2.70, -3.28),
    (-1.35, -3.42),
    (0.20, -3.38),
    (1.75, -3.43),
    (2.82, -3.22),
    (3.28, -2.72),
    (3.40, -1.25),
    (3.34, 0.30),
    (3.42, 1.80),
    (3.18, 2.78),
    (2.62, 3.30),
    (1.20, 3.42),
    (-0.35, 3.37),
    (-1.90, 3.41),
    (-2.90, 3.18),
    (-3.30, 2.60),
    (-3.40, 1.08),
    (-3.35, -0.48),
    (-3.41, -1.92),
    (-3.15, -2.86),
]


def scaled_outline(scale: float) -> list[tuple[float, float]]:
    return [(x * scale, y * scale) for x, y in ISLAND_OUTLINE]


def build_island(root: bpy.types.Object) -> None:
    add_vertical_prism(
        "BasaltCliffBase",
        root,
        MATERIALS["DarkBasalt"],
        scaled_outline(1.00),
        z_min=-0.72,
        z_max=-0.40,
    )
    add_vertical_prism(
        "BasaltUpperCliff",
        root,
        MATERIALS["DarkBasalt"],
        scaled_outline(0.965),
        z_min=-0.42,
        z_max=-0.20,
    )
    add_vertical_prism(
        "LimestoneShelf",
        root,
        MATERIALS["Limestone"],
        scaled_outline(0.925),
        z_min=-0.22,
        z_max=-0.065,
    )
    add_vertical_prism(
        "TerrainCap",
        root,
        MATERIALS["AegeanTerrain"],
        scaled_outline(0.885),
        z_min=-0.080,
        z_max=0.0,
    )

    # Deterministic rock outcrops break up the cliff silhouette without textures.
    rock_specs = (
        (-2.76, -2.60, 0.27, (1.4, 0.8, 0.7)),
        (-1.25, -3.00, 0.22, (1.2, 0.8, 0.8)),
        (1.30, -3.02, 0.25, (1.3, 0.7, 0.8)),
        (2.78, -2.45, 0.24, (0.8, 1.3, 0.8)),
        (3.00, -0.75, 0.28, (0.7, 1.4, 0.7)),
        (2.98, 1.75, 0.23, (0.7, 1.2, 0.9)),
        (2.35, 2.78, 0.27, (1.2, 0.8, 0.7)),
        (0.55, 3.00, 0.24, (1.4, 0.7, 0.8)),
        (-1.72, 2.98, 0.26, (1.3, 0.7, 0.7)),
        (-2.85, 2.20, 0.24, (0.8, 1.3, 0.8)),
        (-3.00, 0.10, 0.27, (0.7, 1.4, 0.7)),
        (-2.98, -1.65, 0.22, (0.7, 1.2, 0.8)),
    )
    for index, (x, y, radius, scale) in enumerate(rock_specs):
        add_ico_sphere(
            f"CliffRock{index}",
            root,
            MATERIALS["DarkBasalt"],
            radius=radius,
            location=(x, y, -0.13),
            scale=scale,
            subdivisions=1,
        )

    # Stone pavers and cobalt ceramic strips frame, but do not cover, the 5x5 board.
    paver_locations = (
        (-2.66, -2.25),
        (-2.70, -1.35),
        (-2.68, 1.35),
        (-2.63, 2.25),
        (2.66, -2.25),
        (2.70, -1.35),
        (2.68, 1.35),
        (2.63, 2.25),
        (-2.20, -2.70),
        (2.20, -2.70),
        (-2.20, 2.70),
        (2.20, 2.70),
    )
    for index, (x, y) in enumerate(paver_locations):
        add_box(
            f"EdgePaver{index}",
            root,
            MATERIALS["Limestone"],
            size=(0.30, 0.22, 0.035),
            location=(x, y, 0.010),
            bevel=0.025,
        )
    for index, (x, y, size) in enumerate(
        (
            (0.0, -2.74, (0.58, 0.045, 0.018)),
            (0.0, 2.74, (0.58, 0.045, 0.018)),
            (-2.74, 0.0, (0.045, 0.58, 0.018)),
            (2.74, 0.0, (0.045, 0.58, 0.018)),
        )
    ):
        add_box(
            f"CobaltEdgeInlay{index}",
            root,
            MATERIALS["Cobalt"],
            size=size,
            location=(x, y, 0.016),
            bevel=0.008,
        )
    root["kind"] = "terrain-base"
    root["topElevation"] = 0.0


def merge_parts_by_material() -> None:
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)
    for root_name, material_parts in PARTS.items():
        root = ROOTS[root_name]
        for material_name, objects in material_parts.items():
            live_objects = [obj for obj in objects if obj.name in bpy.data.objects]
            if not live_objects:
                continue
            # Bake every primitive into root-local coordinates before joining. This is
            # especially important for the angled dome-rib cylinders: otherwise the
            # joined mesh inherits the first cylinder's rotation as a glTF node transform.
            for obj in live_objects:
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            bpy.ops.object.select_all(action="DESELECT")
            for obj in live_objects:
                obj.select_set(True)
            active = live_objects[0]
            bpy.context.view_layer.objects.active = active
            if len(live_objects) > 1:
                bpy.ops.object.join()
            active.name = f"{root_name}__{material_name}"
            active.data.name = f"{root_name}__{material_name}Mesh"
            active.data.materials.clear()
            active.data.materials.append(MATERIALS[material_name])
            for polygon in active.data.polygons:
                polygon.material_index = 0
            active.parent = root
            bpy.ops.object.origin_set(type="ORIGIN_CURSOR", center="MEDIAN")
            active.select_set(False)


def root_bounds(root: bpy.types.Object) -> tuple[Vector, Vector]:
    minimum = Vector((math.inf, math.inf, math.inf))
    maximum = Vector((-math.inf, -math.inf, -math.inf))
    root_inverse = root.matrix_world.inverted()
    for child in root.children:
        if child.type != "MESH":
            continue
        transform = root_inverse @ child.matrix_world
        for corner in child.bound_box:
            point = transform @ Vector(corner)
            minimum.x = min(minimum.x, point.x)
            minimum.y = min(minimum.y, point.y)
            minimum.z = min(minimum.z, point.z)
            maximum.x = max(maximum.x, point.x)
            maximum.y = max(maximum.y, point.y)
            maximum.z = max(maximum.z, point.z)
    return minimum, maximum


def validate_and_report() -> None:
    expected_roots = ("Level1", "Level2", "Level3", "Dome", "IslandBase")
    assert tuple(ROOTS) == expected_roots
    print(f"[santorini-kit] named roots: {', '.join(expected_roots)}")

    for root_name in expected_roots:
        root = ROOTS[root_name]
        minimum, maximum = root_bounds(root)
        dimensions = maximum - minimum
        mesh_count = sum(child.type == "MESH" for child in root.children)
        vertices = sum(
            len(child.data.vertices) for child in root.children if child.type == "MESH"
        )
        triangles = sum(
            len(child.data.loop_triangles)
            for child in root.children
            if child.type == "MESH"
        )
        print(
            "[santorini-kit] "
            f"{root_name}: bounds=({minimum.x:.4f}, {minimum.y:.4f}, {minimum.z:.4f})"
            f"..({maximum.x:.4f}, {maximum.y:.4f}, {maximum.z:.4f}), "
            f"meshes={mesh_count}, vertices={vertices}, triangles={triangles}"
        )

        if root_name in LEVEL_FOOTPRINTS:
            footprint = LEVEL_FOOTPRINTS[root_name]
            assert abs(minimum.z - LEVEL_BOTTOM) < 1e-6
            assert abs(maximum.z - LEVEL_TOP) < 1e-6
            assert abs(dimensions.z - LEVEL_HEIGHT) < 1e-6
            assert dimensions.x <= footprint + 1e-6
            assert dimensions.y <= footprint + 1e-6
            assert abs(dimensions.x - footprint) < 1e-6
            assert root.location.length < 1e-9
            assert mesh_count <= len(MATERIALS)


def export_glb(output: Path) -> None:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(output),
        export_format="GLB",
        use_selection=False,
        export_yup=True,
        export_extras=True,
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
        export_animations=False,
    )
    print(f"[santorini-kit] exported: {output}")
    print(f"[santorini-kit] bytes: {output.stat().st_size}")


def main() -> None:
    args = parse_args()
    reset_scene()
    make_materials()

    kit_root = bpy.data.objects.new("SantoriniKit", None)
    kit_root.empty_display_type = "PLAIN_AXES"
    kit_root["generator"] = "tools/blender/generate_santorini_kit.py"
    kit_root["levelHeight"] = LEVEL_HEIGHT
    bpy.context.collection.objects.link(kit_root)

    for root_name in ("Level1", "Level2", "Level3", "Dome", "IslandBase"):
        make_root(root_name, kit_root)

    for level_name, build in (
        ("Level1", build_level_1),
        ("Level2", build_level_2),
        ("Level3", build_level_3),
    ):
        root = ROOTS[level_name]
        build(root)
        root["kind"] = "stackable-level"
        root["levelHeight"] = LEVEL_HEIGHT
        root["footprint"] = LEVEL_FOOTPRINTS[level_name]

    build_dome(ROOTS["Dome"])
    build_island(ROOTS["IslandBase"])
    merge_parts_by_material()
    validate_and_report()
    export_glb(args.output)


if __name__ == "__main__":
    main()
