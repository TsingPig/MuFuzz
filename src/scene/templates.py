"""Synthetic scene templates.

A template describes how to build an L1 SyntheticSceneSeed from an actor
seed. Each template is a small declarative dict consumed by
`scene.composer.compose_scene`.

Most templates rely on MJCF primitives. The industrial L1 templates may also
reference local, source-traceable mesh assets copied from the fetched upstream
repositories into each generated scene directory.
"""
from __future__ import annotations

from typing import Dict, Any, List


# Each template is:
#   tags:       list of tags propagated to the SceneSeed
#   arena:      dict describing the floor/ground (optional)
#   props:      list of dicts describing additional bodies
#   placement:  placement spec for the actor relative to the arena
#   description: human-readable summary
TEMPLATES: Dict[str, Dict[str, Any]] = {
    "arm_table_cube": {
        "tags": ["scene", "tabletop", "contact", "arm"],
        "description": "Actor sits next to a static table with a small cube on top.",
        "arena": {"type": "plane", "size": [2.0, 2.0, 0.1], "rgba": [0.7, 0.7, 0.7, 1]},
        "props": [
            {"name": "table", "type": "box", "size": [0.4, 0.4, 0.02],
             "pos": [0.5, 0.0, 0.4], "rgba": [0.6, 0.4, 0.2, 1], "mass": 5.0,
             "static": True},
            {"name": "cube", "type": "box", "size": [0.025, 0.025, 0.025],
             "pos": [0.5, 0.0, 0.45], "rgba": [0.2, 0.6, 0.9, 1], "mass": 0.05,
             "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.0], "quat": [1, 0, 0, 0]},
    },
    "gripper_object_lift": {
        "tags": ["scene", "manipulation", "contact", "gripper"],
        "description": "Gripper actor placed above a small object on a plane.",
        "arena": {"type": "plane", "size": [1.0, 1.0, 0.05]},
        "props": [
            {"name": "object", "type": "box", "size": [0.02, 0.02, 0.02],
             "pos": [0.0, 0.0, 0.04], "rgba": [0.1, 0.7, 0.3, 1], "mass": 0.02,
             "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.2]},
    },
    "quadruped_slope": {
        "tags": ["scene", "locomotion", "slope", "quadruped"],
        "description": "Quadruped actor placed on top of a tilted ramp.",
        "arena": {"type": "plane", "size": [3.0, 3.0, 0.1]},
        "props": [
            {"name": "ramp", "type": "box", "size": [1.0, 0.6, 0.05],
             "pos": [0.5, 0.0, 0.05], "euler": [0.0, -0.25, 0.0],
             "rgba": [0.4, 0.4, 0.4, 1], "mass": 50.0, "static": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.4]},
    },
    "humanoid_obstacle": {
        "tags": ["scene", "locomotion", "obstacle", "humanoid"],
        "description": "Humanoid actor faces a low obstacle.",
        "arena": {"type": "plane", "size": [4.0, 4.0, 0.1]},
        "props": [
            {"name": "obstacle", "type": "box", "size": [0.1, 0.5, 0.15],
             "pos": [0.8, 0.0, 0.15], "rgba": [0.9, 0.2, 0.2, 1], "mass": 20.0,
             "static": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 1.0]},
    },
    "mobile_base_wall": {
        "tags": ["scene", "navigation", "wall", "mobile_base"],
        "description": "Mobile base actor placed in front of a wall.",
        "arena": {"type": "plane", "size": [4.0, 4.0, 0.1]},
        "props": [
            {"name": "wall", "type": "box", "size": [0.05, 1.0, 0.5],
             "pos": [1.0, 0.0, 0.5], "rgba": [0.8, 0.8, 0.4, 1], "mass": 100.0,
             "static": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.05]},
    },
    "hand_object": {
        "tags": ["scene", "manipulation", "hand", "contact"],
        "description": "Robot hand actor placed near a small graspable object.",
        "arena": {"type": "plane", "size": [1.0, 1.0, 0.05]},
        "props": [
            {"name": "object", "type": "sphere", "size": [0.025],
             "pos": [0.05, 0.0, 0.05], "rgba": [0.9, 0.9, 0.1, 1], "mass": 0.03,
             "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.15]},
    },
    "home_tabletop_service": {
        "tags": ["scene", "home", "tabletop", "service_robot", "manipulation", "high_value"],
        "description": "Household service robot reaches over a dining table with a cup and small item.",
        "arena": {"type": "plane", "size": [2.4, 2.0, 0.1], "friction": [0.75, 0.01, 0.0005]},
        "props": [
            {"name": "dining_table", "type": "box", "size": [0.5, 0.38, 0.035], "pos": [0.55, 0.0, 0.48], "rgba": [0.52, 0.36, 0.2, 1], "static": True},
            {"name": "cup", "type": "cylinder", "size": [0.04, 0.07], "pos": [0.45, -0.12, 0.57], "rgba": [0.9, 0.92, 0.86, 1], "mass": 0.12, "freejoint": True},
            {"name": "remote", "type": "box", "size": [0.08, 0.025, 0.012], "pos": [0.68, 0.14, 0.535], "rgba": [0.05, 0.05, 0.06, 1], "mass": 0.08, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, -0.42, 0.22]},
    },
    "kitchen_counter_sort": {
        "tags": ["scene", "home", "kitchen", "counter", "manipulation", "high_value"],
        "description": "Robot sorts small kitchen objects on a counter with a shallow tray.",
        "arena": {"type": "plane", "size": [2.2, 1.8, 0.1], "friction": [0.8, 0.01, 0.0005]},
        "props": [
            {"name": "counter", "type": "box", "size": [0.62, 0.32, 0.04], "pos": [0.56, 0.0, 0.5], "rgba": [0.68, 0.68, 0.62, 1], "static": True},
            {"name": "tray", "type": "box", "size": [0.18, 0.12, 0.025], "pos": [0.72, 0.12, 0.56], "rgba": [0.18, 0.32, 0.45, 0.65], "static": True},
            {"name": "can", "type": "cylinder", "size": [0.035, 0.055], "pos": [0.45, -0.1, 0.59], "rgba": [0.85, 0.25, 0.2, 1], "mass": 0.16, "freejoint": True},
            {"name": "sponge", "type": "box", "size": [0.055, 0.035, 0.02], "pos": [0.54, 0.1, 0.565], "rgba": [0.95, 0.82, 0.16, 1], "mass": 0.05, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, -0.44, 0.2]},
    },
    "home_shelf_fetch": {
        "tags": ["scene", "home", "shelf", "fetch", "manipulation", "navigation", "high_value"],
        "description": "Home robot approaches a low shelf with books, a box, and a small graspable item.",
        "arena": {"type": "plane", "size": [3.0, 2.4, 0.1], "friction": [0.82, 0.01, 0.0005]},
        "props": [
            {"name": "shelf_back", "type": "box", "size": [0.04, 0.58, 0.48], "pos": [1.05, 0.0, 0.48], "rgba": [0.45, 0.32, 0.2, 1], "static": True},
            {"name": "shelf_board", "type": "box", "size": [0.34, 0.55, 0.03], "pos": [0.88, 0.0, 0.5], "rgba": [0.55, 0.39, 0.24, 1], "static": True},
            {"name": "book_stack", "type": "box", "size": [0.09, 0.13, 0.055], "pos": [0.8, -0.18, 0.585], "rgba": [0.15, 0.25, 0.55, 1], "static": True},
            {"name": "toy", "type": "sphere", "size": [0.045], "pos": [0.72, 0.16, 0.58], "rgba": [0.9, 0.35, 0.25, 1], "mass": 0.06, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, -0.5, 0.28]},
    },
    "home_living_room_navigation": {
        "tags": ["scene", "home", "living_room", "navigation", "obstacle", "high_value"],
        "description": "Mobile or legged robot navigates around household furniture and a loose toy.",
        "arena": {"type": "plane", "size": [3.4, 2.8, 0.1], "friction": [0.78, 0.01, 0.0005]},
        "props": [
            {"name": "sofa", "type": "box", "size": [0.42, 0.18, 0.18], "pos": [0.85, 0.5, 0.18], "rgba": [0.28, 0.34, 0.42, 1], "static": True},
            {"name": "coffee_table", "type": "box", "size": [0.28, 0.18, 0.055], "pos": [0.75, -0.05, 0.16], "rgba": [0.5, 0.32, 0.18, 1], "static": True},
            {"name": "toy_ball", "type": "sphere", "size": [0.055], "pos": [0.42, -0.38, 0.07], "rgba": [0.85, 0.18, 0.18, 1], "mass": 0.08, "freejoint": True},
        ],
        "actor_placement": {"pos": [-0.25, 0.0, 0.32]},
    },
    "factory_machine_tending": {
        "tags": ["scene", "factory", "machine_tending", "fixture", "manipulation", "high_value"],
        "description": "Industrial manipulator tends a machine fixture with a door, vise, and movable workpiece.",
        "arena": {"type": "plane", "size": [2.8, 2.0, 0.1], "friction": [0.82, 0.01, 0.0005]},
        "props": [
            {"name": "machine_body", "type": "box", "size": [0.34, 0.42, 0.32], "pos": [0.86, 0.0, 0.36], "rgba": [0.24, 0.27, 0.3, 1], "static": True},
            {"name": "door", "type": "box", "size": [0.035, 0.28, 0.22], "pos": [0.54, 0.0, 0.42], "rgba": [0.08, 0.16, 0.24, 0.55], "static": True},
            {"name": "vise", "type": "box", "size": [0.12, 0.08, 0.055], "pos": [0.48, -0.18, 0.17], "rgba": [0.18, 0.2, 0.22, 1], "static": True},
            {"name": "workpiece", "type": "cylinder", "size": [0.045, 0.075], "pos": [0.46, -0.18, 0.25], "rgba": [0.55, 0.58, 0.62, 1], "mass": 0.45, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, -0.46, 0.2]},
    },
    "actor_floor_friction_variants": {
        "tags": ["scene", "friction", "floor"],
        "description": "Actor placed on a plane with perturbed friction.",
        "arena": {"type": "plane", "size": [3.0, 3.0, 0.1], "friction": [0.2, 0.005, 0.0001]},
        "props": [],
        "actor_placement": {"pos": [0.0, 0.0, 0.1]},
    },
    "actor_contact_stress": {
        "tags": ["scene", "contact_stress"],
        "description": "Actor surrounded by 4 small obstacles to maximize contacts.",
        "arena": {"type": "plane", "size": [2.0, 2.0, 0.1]},
        "props": [
            {"name": "p1", "type": "box", "size": [0.05, 0.05, 0.05],
             "pos": [0.3, 0.0, 0.05], "mass": 0.5, "freejoint": True},
            {"name": "p2", "type": "box", "size": [0.05, 0.05, 0.05],
             "pos": [-0.3, 0.0, 0.05], "mass": 0.5, "freejoint": True},
            {"name": "p3", "type": "box", "size": [0.05, 0.05, 0.05],
             "pos": [0.0, 0.3, 0.05], "mass": 0.5, "freejoint": True},
            {"name": "p4", "type": "box", "size": [0.05, 0.05, 0.05],
             "pos": [0.0, -0.3, 0.05], "mass": 0.5, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.2]},
    },
    "actor_mass_perturbation_context": {
        "tags": ["scene", "mass_context"],
        "description": "Actor placed near a heavy mass that may settle into contact.",
        "arena": {"type": "plane", "size": [2.0, 2.0, 0.1]},
        "props": [
            {"name": "weight", "type": "box", "size": [0.1, 0.1, 0.1],
             "pos": [0.4, 0.0, 0.1], "mass": 5.0, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.2]},
    },
    "contact_clutter_freejoint": {
        "tags": ["scene", "contact-heavy", "multi-body", "freejoint", "high_value"],
        "description": "Actor starts inside a sparse clutter field of freejoint props.",
        "arena": {"type": "plane", "size": [2.5, 2.5, 0.1], "friction": [0.7, 0.01, 0.0005]},
        "props": [
            {"name": "block_a", "type": "box", "size": [0.045, 0.035, 0.035],
             "pos": [0.22, 0.00, 0.06], "mass": 0.25, "freejoint": True},
            {"name": "block_b", "type": "box", "size": [0.035, 0.045, 0.035],
             "pos": [-0.22, 0.04, 0.06], "mass": 0.25, "freejoint": True},
            {"name": "cyl", "type": "cylinder", "size": [0.04, 0.08],
             "pos": [0.0, 0.24, 0.09], "mass": 0.2, "freejoint": True},
            {"name": "sphere", "type": "sphere", "size": [0.05],
             "pos": [0.0, -0.24, 0.08], "mass": 0.18, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.16]},
    },
    "sliding_push_lane": {
        "tags": ["scene", "sliding", "pushing", "manipulation-like", "high_value"],
        "description": "Actor is aligned with a low-friction lane and movable puck.",
        "arena": {"type": "plane", "size": [2.0, 1.2, 0.1], "friction": [0.08, 0.004, 0.0001]},
        "props": [
            {"name": "rail_left", "type": "box", "size": [0.9, 0.025, 0.04],
             "pos": [0.35, 0.22, 0.04], "mass": 10.0, "static": True},
            {"name": "rail_right", "type": "box", "size": [0.9, 0.025, 0.04],
             "pos": [0.35, -0.22, 0.04], "mass": 10.0, "static": True},
            {"name": "puck", "type": "cylinder", "size": [0.055, 0.025],
             "pos": [0.55, 0.0, 0.045], "mass": 0.12, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.12]},
    },
    "stacking_blocks": {
        "tags": ["scene", "stacking", "contact-heavy", "multi-body", "high_value"],
        "description": "Two light freejoint blocks start in a near-stack configuration.",
        "arena": {"type": "plane", "size": [1.4, 1.4, 0.1]},
        "props": [
            {"name": "lower", "type": "box", "size": [0.05, 0.05, 0.035],
             "pos": [0.35, 0.0, 0.045], "mass": 0.18, "freejoint": True},
            {"name": "upper", "type": "box", "size": [0.045, 0.045, 0.03],
             "pos": [0.35, 0.0, 0.12], "mass": 0.12, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.16]},
    },
    "reset_after_contact_context": {
        "tags": ["scene", "reset-sensitive", "contact", "high_value"],
        "description": "Actor starts near one movable prop and one fixed stop for reset-sensitive contacts.",
        "arena": {"type": "plane", "size": [1.8, 1.8, 0.1], "friction": [0.6, 0.008, 0.0002]},
        "props": [
            {"name": "movable", "type": "sphere", "size": [0.055],
             "pos": [0.28, 0.0, 0.075], "mass": 0.15, "freejoint": True},
            {"name": "stop", "type": "box", "size": [0.08, 0.28, 0.08],
             "pos": [0.55, 0.0, 0.08], "mass": 20.0, "static": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.14]},
    },
    "actuator_heavy_probe": {
        "tags": ["scene", "actuator-heavy", "near-limit", "high_value"],
        "description": "High-DOF actors are placed near small contact props for ctrl saturation probes.",
        "arena": {"type": "plane", "size": [2.0, 2.0, 0.1]},
        "props": [
            {"name": "target_a", "type": "sphere", "size": [0.04],
             "pos": [0.25, 0.15, 0.06], "mass": 0.08, "freejoint": True},
            {"name": "target_b", "type": "box", "size": [0.04, 0.04, 0.04],
             "pos": [0.35, -0.15, 0.06], "mass": 0.10, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, 0.0, 0.18]},
    },
    "actor_reset_context": {
        "tags": ["scene", "reset"],
        "description": "Bare actor on a plane, used to test reset reproducibility.",
        "arena": {"type": "plane", "size": [2.0, 2.0, 0.1]},
        "props": [],
        "actor_placement": {"pos": [0.0, 0.0, 0.05]},
    },
    "industrial_conveyor_pick": {
        "tags": ["scene", "industrial", "warehouse", "conveyor", "mesh_prop", "high_value"],
        "description": "Arm or mobile manipulator beside a conveyor with realistic package meshes and a tote stop.",
        "arena": {"type": "plane", "size": [3.0, 2.0, 0.1], "friction": [0.75, 0.01, 0.0005]},
        "props": [
            {"name": "conveyor", "type": "box", "size": [0.85, 0.18, 0.045], "pos": [0.55, 0.0, 0.43], "rgba": [0.16, 0.18, 0.2, 1], "static": True},
            {"name": "rail_left", "type": "box", "size": [0.85, 0.025, 0.06], "pos": [0.55, 0.22, 0.51], "rgba": [0.72, 0.72, 0.65, 1], "static": True},
            {"name": "rail_right", "type": "box", "size": [0.85, 0.025, 0.06], "pos": [0.55, -0.22, 0.51], "rgba": [0.72, 0.72, 0.65, 1], "static": True},
            {"name": "mesh_can", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/can.stl", "pos": [0.45, -0.05, 0.53], "mass": 0.18, "freejoint": True, "inertial_radius": 0.05, "rgba": [0.9, 0.45, 0.25, 1]},
            {"name": "tote", "type": "box", "size": [0.18, 0.28, 0.12], "pos": [0.95, 0.55, 0.52], "rgba": [0.1, 0.35, 0.6, 0.45], "static": True},
        ],
        "actor_placement": {"pos": [0.0, -0.55, 0.18]},
    },
    "industrial_bin_picking_cell": {
        "tags": ["scene", "industrial", "bin_picking", "manipulation", "mesh_prop", "high_value"],
        "description": "Manipulator reaches into a rimmed bin containing multiple lightweight mesh objects.",
        "arena": {"type": "plane", "size": [2.4, 2.0, 0.1], "friction": [0.8, 0.01, 0.0005]},
        "props": [
            {"name": "bin_floor", "type": "box", "size": [0.32, 0.24, 0.025], "pos": [0.55, 0.0, 0.42], "rgba": [0.18, 0.18, 0.18, 1], "static": True},
            {"name": "bin_back", "type": "box", "size": [0.32, 0.025, 0.14], "pos": [0.55, 0.265, 0.56], "rgba": [0.35, 0.38, 0.4, 1], "static": True},
            {"name": "bin_front", "type": "box", "size": [0.32, 0.025, 0.11], "pos": [0.55, -0.265, 0.53], "rgba": [0.35, 0.38, 0.4, 1], "static": True},
            {"name": "bin_left", "type": "box", "size": [0.025, 0.24, 0.14], "pos": [0.205, 0.0, 0.56], "rgba": [0.35, 0.38, 0.4, 1], "static": True},
            {"name": "bin_right", "type": "box", "size": [0.025, 0.24, 0.14], "pos": [0.895, 0.0, 0.56], "rgba": [0.35, 0.38, 0.4, 1], "static": True},
            {"name": "mesh_milk", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/milk.stl", "pos": [0.48, -0.06, 0.58], "mass": 0.22, "freejoint": True, "inertial_radius": 0.07},
            {"name": "mesh_bread", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/bread.stl", "pos": [0.62, 0.08, 0.58], "mass": 0.12, "freejoint": True, "inertial_radius": 0.06},
        ],
        "actor_placement": {"pos": [-0.05, -0.48, 0.18]},
    },
    "industrial_pallet_loading": {
        "tags": ["scene", "industrial", "pallet", "logistics", "contact-heavy", "high_value"],
        "description": "Robot works beside a pallet stack with strapped cartons and a fixed pallet base.",
        "arena": {"type": "plane", "size": [3.5, 2.5, 0.1], "friction": [0.9, 0.01, 0.0005]},
        "props": [
            {"name": "pallet_deck", "type": "box", "size": [0.42, 0.32, 0.035], "pos": [0.75, 0.0, 0.12], "rgba": [0.55, 0.36, 0.18, 1], "static": True},
            {"name": "pallet_left_runner", "type": "box", "size": [0.42, 0.035, 0.055], "pos": [0.75, 0.25, 0.055], "rgba": [0.45, 0.28, 0.12, 1], "static": True},
            {"name": "pallet_right_runner", "type": "box", "size": [0.42, 0.035, 0.055], "pos": [0.75, -0.25, 0.055], "rgba": [0.45, 0.28, 0.12, 1], "static": True},
            {"name": "carton_a", "type": "box", "size": [0.14, 0.11, 0.10], "pos": [0.68, -0.08, 0.26], "rgba": [0.66, 0.48, 0.28, 1], "mass": 2.0, "freejoint": True},
            {"name": "carton_b", "type": "box", "size": [0.12, 0.10, 0.09], "pos": [0.86, 0.09, 0.25], "rgba": [0.7, 0.52, 0.32, 1], "mass": 1.6, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, -0.55, 0.25]},
    },
    "industrial_shelf_inspection": {
        "tags": ["scene", "industrial", "shelf", "inspection", "navigation", "mesh_prop", "high_value"],
        "description": "Mobile or legged robot inspects a warehouse shelf with mesh inventory objects.",
        "arena": {"type": "plane", "size": [4.0, 2.6, 0.1], "friction": [0.85, 0.01, 0.0005]},
        "props": [
            {"name": "shelf_back", "type": "box", "size": [0.05, 0.9, 0.75], "pos": [1.25, 0.0, 0.75], "rgba": [0.38, 0.4, 0.42, 1], "static": True},
            {"name": "shelf_lower", "type": "box", "size": [0.45, 0.85, 0.035], "pos": [1.02, 0.0, 0.42], "rgba": [0.55, 0.56, 0.52, 1], "static": True},
            {"name": "shelf_upper", "type": "box", "size": [0.45, 0.85, 0.035], "pos": [1.02, 0.0, 0.82], "rgba": [0.55, 0.56, 0.52, 1], "static": True},
            {"name": "mesh_bottle", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/bottle.stl", "pos": [0.82, -0.22, 0.49], "mass": 0.25, "freejoint": True, "inertial_radius": 0.07},
            {"name": "aisle_box", "type": "box", "size": [0.2, 0.16, 0.16], "pos": [0.55, 0.55, 0.16], "rgba": [0.64, 0.46, 0.27, 1], "static": True},
        ],
        "actor_placement": {"pos": [0.0, -0.55, 0.35]},
    },
    "industrial_loading_dock_ramp": {
        "tags": ["scene", "industrial", "dock", "ramp", "locomotion", "high_value"],
        "description": "Legged or humanoid robot starts near a loading-dock ramp, curb, and pallet stop.",
        "arena": {"type": "plane", "size": [4.0, 3.0, 0.1], "friction": [0.95, 0.01, 0.0005]},
        "props": [
            {"name": "dock_ramp", "type": "box", "size": [0.95, 0.72, 0.055], "pos": [0.7, 0.0, 0.12], "euler": [0.0, -0.18, 0.0], "rgba": [0.28, 0.3, 0.32, 1], "static": True},
            {"name": "curb", "type": "box", "size": [0.08, 0.75, 0.12], "pos": [1.55, 0.0, 0.18], "rgba": [0.8, 0.72, 0.18, 1], "static": True},
            {"name": "wheel_chock", "type": "box", "size": [0.16, 0.08, 0.055], "pos": [1.15, -0.46, 0.07], "euler": [0.0, 0.28, 0.0], "rgba": [0.9, 0.18, 0.12, 1], "static": True},
        ],
        "actor_placement": {"pos": [-0.2, 0.0, 0.55]},
    },
    "industrial_assembly_fixture": {
        "tags": ["scene", "industrial", "assembly", "fixture", "manipulation", "high_value"],
        "description": "Manipulator faces an assembly fixture with pegs, stops, and a movable part.",
        "arena": {"type": "plane", "size": [2.4, 2.0, 0.1], "friction": [0.8, 0.01, 0.0005]},
        "props": [
            {"name": "bench", "type": "box", "size": [0.55, 0.4, 0.04], "pos": [0.55, 0.0, 0.42], "rgba": [0.45, 0.46, 0.48, 1], "static": True},
            {"name": "peg_a", "type": "cylinder", "size": [0.025, 0.09], "pos": [0.48, -0.12, 0.55], "rgba": [0.12, 0.12, 0.12, 1], "static": True},
            {"name": "peg_b", "type": "cylinder", "size": [0.025, 0.09], "pos": [0.68, 0.12, 0.55], "rgba": [0.12, 0.12, 0.12, 1], "static": True},
            {"name": "workpiece", "type": "box", "size": [0.09, 0.055, 0.035], "pos": [0.6, 0.0, 0.51], "rgba": [0.2, 0.45, 0.75, 1], "mass": 0.5, "freejoint": True},
        ],
        "actor_placement": {"pos": [0.0, -0.48, 0.18]},
    },
    "industrial_mobile_aisle": {
        "tags": ["scene", "industrial", "warehouse", "aisle", "navigation", "high_value"],
        "description": "Robot navigates a narrow shelf aisle with pallet obstacles and a soft target corridor.",
        "arena": {"type": "plane", "size": [4.0, 3.0, 0.1], "friction": [0.85, 0.01, 0.0005]},
        "props": [
            {"name": "left_rack", "type": "box", "size": [1.35, 0.06, 0.55], "pos": [0.75, 0.72, 0.55], "rgba": [0.34, 0.36, 0.38, 1], "static": True},
            {"name": "right_rack", "type": "box", "size": [1.35, 0.06, 0.55], "pos": [0.75, -0.72, 0.55], "rgba": [0.34, 0.36, 0.38, 1], "static": True},
            {"name": "pallet_left", "type": "box", "size": [0.24, 0.18, 0.09], "pos": [0.45, 0.36, 0.09], "rgba": [0.58, 0.39, 0.2, 1], "static": True},
            {"name": "pallet_right", "type": "box", "size": [0.24, 0.18, 0.09], "pos": [1.05, -0.34, 0.09], "rgba": [0.58, 0.39, 0.2, 1], "static": True},
        ],
        "actor_placement": {"pos": [-0.3, 0.0, 0.35]},
    },
    "industrial_humanoid_package_station": {
        "tags": ["scene", "industrial", "humanoid", "package", "ergonomics", "high_value"],
        "description": "Humanoid or biped stands before a waist-height package station with realistic box constraints.",
        "arena": {"type": "plane", "size": [3.2, 2.4, 0.1], "friction": [0.9, 0.01, 0.0005]},
        "props": [
            {"name": "workbench", "type": "box", "size": [0.45, 0.35, 0.04], "pos": [0.78, 0.0, 0.72], "rgba": [0.36, 0.38, 0.39, 1], "static": True},
            {"name": "package", "type": "box", "size": [0.16, 0.12, 0.10], "pos": [0.72, 0.0, 0.86], "rgba": [0.72, 0.52, 0.32, 1], "mass": 1.8, "freejoint": True},
            {"name": "backstop", "type": "box", "size": [0.04, 0.36, 0.18], "pos": [1.04, 0.0, 0.86], "rgba": [0.18, 0.2, 0.22, 1], "static": True},
        ],
        "actor_placement": {"pos": [0.0, -0.45, 0.95]},
    },
    "industrial_dexterous_object_station": {
        "tags": ["scene", "industrial", "dexterous", "hand", "mesh_prop", "high_value"],
        "description": "Dexterous hand/gripper interacts with a small mesh object on a stable pedestal.",
        "arena": {"type": "plane", "size": [1.8, 1.6, 0.1], "friction": [0.82, 0.01, 0.0005]},
        "props": [
            {"name": "pedestal", "type": "box", "size": [0.18, 0.18, 0.055], "pos": [0.25, 0.0, 0.18], "rgba": [0.42, 0.42, 0.42, 1], "static": True},
            {"name": "mesh_lemon", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/lemon.stl", "pos": [0.25, 0.0, 0.26], "mass": 0.08, "freejoint": True, "inertial_radius": 0.045},
            {"name": "guard", "type": "box", "size": [0.04, 0.28, 0.08], "pos": [0.48, 0.0, 0.25], "rgba": [0.65, 0.68, 0.7, 1], "static": True},
        ],
        "actor_placement": {"pos": [0.0, -0.18, 0.28]},
    },
    "industrial_bimanual_sorting_table": {
        "tags": ["scene", "industrial", "bimanual", "sorting", "mesh_prop", "high_value"],
        "description": "Bimanual robot sorts two mesh packages across a wide table with left/right tote zones.",
        "arena": {"type": "plane", "size": [3.0, 2.2, 0.1], "friction": [0.82, 0.01, 0.0005]},
        "props": [
            {"name": "sort_table", "type": "box", "size": [0.78, 0.44, 0.045], "pos": [0.62, 0.0, 0.46], "rgba": [0.42, 0.43, 0.45, 1], "static": True},
            {"name": "left_tote", "type": "box", "size": [0.18, 0.18, 0.10], "pos": [0.7, 0.34, 0.58], "rgba": [0.16, 0.36, 0.62, 0.45], "static": True},
            {"name": "right_tote", "type": "box", "size": [0.18, 0.18, 0.10], "pos": [0.7, -0.34, 0.58], "rgba": [0.62, 0.28, 0.18, 0.45], "static": True},
            {"name": "mesh_cereal", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/cereal.stl", "pos": [0.48, 0.06, 0.55], "mass": 0.2, "freejoint": True, "inertial_radius": 0.07},
            {"name": "mesh_can", "type": "mesh", "mesh_file": "seeds/_assets/robosuite__robosuite_models_assets_objects_square-nut/meshes/can.stl", "pos": [0.58, -0.08, 0.55], "mass": 0.16, "freejoint": True, "inertial_radius": 0.05},
        ],
        "actor_placement": {"pos": [0.0, -0.55, 0.22]},
    },
}


HIGH_QUALITY_MAIN = "high_quality_main"
STRESS_ONLY = "stress_only"
NEEDS_PROTOCOL = "needs_protocol"
LOW_VALUE_OR_QUARANTINE = "low_value_or_quarantine"

MAIN_POOL_QUALITY_LABELS = {HIGH_QUALITY_MAIN}

TEMPLATE_METADATA: Dict[str, Dict[str, str]] = {
    "arm_table_cube": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "object_interaction_contact",
        "protocol": "short_zero_control_table_contact",
        "oracle_expectation": "finite rollout; cube/table contacts remain bounded; no large penetration",
    },
    "gripper_object_lift": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "gripper_object_interaction",
        "protocol": "short_zero_control_gripper_object_settle",
        "oracle_expectation": "finite rollout; object contact forces remain bounded; reset remains reproducible",
    },
    "quadruped_slope": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "locomotion_slope_contact",
        "protocol": "short_zero_control_slope_settle",
        "oracle_expectation": "finite rollout; no immediate non-finite state or explosive contact on slope",
    },
    "humanoid_obstacle": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "locomotion_obstacle_contact",
        "protocol": "short_zero_control_obstacle_settle",
        "oracle_expectation": "finite rollout; obstacle contact does not produce unstable penetration",
    },
    "mobile_base_wall": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "mobile_base_obstacle_contact",
        "protocol": "short_zero_control_wall_contact",
        "oracle_expectation": "finite rollout; wall proximity does not create invalid contact force spikes",
    },
    "hand_object": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "hand_object_contact",
        "protocol": "short_zero_control_hand_object_settle",
        "oracle_expectation": "finite rollout; hand/object contacts remain bounded and reproducible",
    },
    "home_tabletop_service": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "household_tabletop_object_contact",
        "protocol": "short_zero_control_home_tabletop_settle",
        "oracle_expectation": "finite rollout; household table, cup, and small object contacts remain bounded",
    },
    "kitchen_counter_sort": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "kitchen_counter_sorting_contact",
        "protocol": "short_zero_control_kitchen_counter_settle",
        "oracle_expectation": "finite rollout; tray and kitchen-object contacts stay stable and resettable",
    },
    "home_shelf_fetch": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "home_shelf_fetch_obstacle_contact",
        "protocol": "short_zero_control_home_shelf_settle",
        "oracle_expectation": "finite rollout; shelf, books, and small object contacts remain physically plausible",
    },
    "home_living_room_navigation": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "living_room_navigation_obstacle_contact",
        "protocol": "short_zero_control_living_room_settle",
        "oracle_expectation": "finite rollout; furniture proximity and loose object contacts remain bounded",
    },
    "factory_machine_tending": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "factory_machine_fixture_contact",
        "protocol": "short_zero_control_machine_tending_settle",
        "oracle_expectation": "finite rollout; machine fixture and workpiece contacts do not produce invalid dynamics",
    },
    "actor_floor_friction_variants": {
        "quality_label": NEEDS_PROTOCOL,
        "stress_target": "floor_friction_sensitivity",
        "protocol": "needs_explicit_locomotion_or_push_protocol",
        "oracle_expectation": "requires protocol before entering main pool",
    },
    "actor_contact_stress": {
        "quality_label": STRESS_ONLY,
        "stress_target": "contact_heavy_context",
        "protocol": "short_zero_control_contact_settle",
        "oracle_expectation": "finite rollout; contact count/force remain bounded under clutter proximity",
    },
    "actor_mass_perturbation_context": {
        "quality_label": STRESS_ONLY,
        "stress_target": "inertia_and_contact_probe",
        "protocol": "short_zero_control_heavy_mass_settle",
        "oracle_expectation": "finite rollout; heavy free body does not trigger unstable contact or energy spikes",
    },
    "contact_clutter_freejoint": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "freejoint_clutter_contact",
        "protocol": "short_zero_control_clutter_settle",
        "oracle_expectation": "finite rollout; movable props produce bounded contacts without initial blow-up",
    },
    "sliding_push_lane": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "sliding_object_interaction",
        "protocol": "short_zero_control_lane_settle",
        "oracle_expectation": "finite rollout; low-friction puck and rails remain physically plausible",
    },
    "stacking_blocks": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "stacked_object_contact",
        "protocol": "short_zero_control_stack_settle",
        "oracle_expectation": "finite rollout; near-stack contact does not produce penetration or force spikes",
    },
    "reset_after_contact_context": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "reset_after_contact",
        "protocol": "short_zero_control_then_reset_replay",
        "oracle_expectation": "finite rollout; reset replay remains reproducible after contact-rich settle",
    },
    "actuator_heavy_probe": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "actuator_constraint_contact",
        "protocol": "short_zero_control_actuator_probe",
        "oracle_expectation": "finite rollout; actuator-heavy model remains stable near small contact props",
    },
    "actor_reset_context": {
        "quality_label": LOW_VALUE_OR_QUARANTINE,
        "stress_target": "reset_only_floor_context",
        "protocol": "none_bare_floor_only",
        "oracle_expectation": "excluded from main pool unless upgraded with explicit interaction protocol",
    },
    "industrial_conveyor_pick": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "conveyor_pick_place_contact_with_mesh_assets",
        "protocol": "short_zero_control_conveyor_contact_settle",
        "oracle_expectation": "finite rollout; conveyor props, rails, and mesh package settle without penetration or non-finite state",
    },
    "industrial_bin_picking_cell": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "bin_picking_mesh_object_clutter",
        "protocol": "short_zero_control_bin_clutter_settle",
        "oracle_expectation": "finite rollout; bin walls and mesh objects keep bounded contacts and reset replay remains stable",
    },
    "industrial_pallet_loading": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "pallet_stack_contact_and_package_inertia",
        "protocol": "short_zero_control_pallet_stack_settle",
        "oracle_expectation": "finite rollout; pallet/carton contacts remain bounded under gravity and actor proximity",
    },
    "industrial_shelf_inspection": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "warehouse_shelf_obstacle_and_inventory_contact",
        "protocol": "short_zero_control_shelf_inspection_settle",
        "oracle_expectation": "finite rollout; shelf, inventory, and aisle obstacles do not destabilize the actor model",
    },
    "industrial_loading_dock_ramp": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "dock_ramp_locomotion_contact",
        "protocol": "short_zero_control_ramp_settle",
        "oracle_expectation": "finite rollout; ramp/curb contacts stay bounded with no immediate solver blow-up",
    },
    "industrial_assembly_fixture": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "assembly_fixture_peg_and_workpiece_contact",
        "protocol": "short_zero_control_assembly_fixture_settle",
        "oracle_expectation": "finite rollout; peg/workpiece contacts remain stable and finite",
    },
    "industrial_mobile_aisle": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "narrow_aisle_navigation_obstacle_contact",
        "protocol": "short_zero_control_aisle_settle",
        "oracle_expectation": "finite rollout; rack and pallet proximity remains physically plausible",
    },
    "industrial_humanoid_package_station": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "humanoid_package_station_contact_and_balance",
        "protocol": "short_zero_control_package_station_settle",
        "oracle_expectation": "finite rollout; humanoid/biped starts near package station without non-finite dynamics",
    },
    "industrial_dexterous_object_station": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "dexterous_mesh_object_contact",
        "protocol": "short_zero_control_dexterous_object_settle",
        "oracle_expectation": "finite rollout; hand/gripper and small mesh object contacts remain bounded",
    },
    "industrial_bimanual_sorting_table": {
        "quality_label": HIGH_QUALITY_MAIN,
        "stress_target": "bimanual_sorting_table_mesh_object_contact",
        "protocol": "short_zero_control_bimanual_sort_settle",
        "oracle_expectation": "finite rollout; table, totes, and mesh objects settle without invalid contacts",
    },
}

LOW_VALUE_TEMPLATES = {
    name for name, meta in TEMPLATE_METADATA.items()
    if meta.get("quality_label") in {NEEDS_PROTOCOL, LOW_VALUE_OR_QUARANTINE}
}

TEMPLATE_COMPATIBILITY: Dict[str, List[str]] = {
    "arm_table_cube": ["arm", "gripper", "manipulator"],
    "gripper_object_lift": ["gripper", "arm", "manipulator"],
    "quadruped_slope": ["quadruped", "locomotion"],
    "humanoid_obstacle": ["humanoid", "biped", "locomotion"],
    "mobile_base_wall": ["mobile_base", "locomotion"],
    "hand_object": ["hand", "gripper", "manipulator"],
    "home_tabletop_service": ["arm", "hand", "gripper", "manipulator", "mobile_base", "humanoid"],
    "kitchen_counter_sort": ["arm", "hand", "gripper", "manipulator", "mobile_base", "humanoid"],
    "home_shelf_fetch": ["arm", "hand", "gripper", "manipulator", "mobile_base", "humanoid"],
    "home_living_room_navigation": ["mobile_base", "quadruped", "humanoid", "biped"],
    "factory_machine_tending": ["arm", "gripper", "manipulator"],
    "contact_clutter_freejoint": ["any"],
    "sliding_push_lane": ["arm", "gripper", "manipulator", "mobile_base"],
    "stacking_blocks": ["arm", "gripper", "hand", "manipulator"],
    "reset_after_contact_context": ["any"],
    "actuator_heavy_probe": ["actuator_heavy", "hand", "humanoid", "quadruped", "arm"],
    "actor_contact_stress": ["any"],
    "actor_mass_perturbation_context": ["any"],
    "actor_floor_friction_variants": ["locomotion", "mobile_base", "quadruped", "humanoid"],
    "actor_reset_context": ["any"],
    "industrial_conveyor_pick": ["arm", "gripper", "manipulator", "mobile_base"],
    "industrial_bin_picking_cell": ["arm", "gripper", "manipulator"],
    "industrial_pallet_loading": ["arm", "gripper", "manipulator", "humanoid", "mobile_base"],
    "industrial_shelf_inspection": ["quadruped", "mobile_base", "humanoid", "arm"],
    "industrial_loading_dock_ramp": ["quadruped", "humanoid", "biped", "mobile_base"],
    "industrial_assembly_fixture": ["arm", "gripper", "manipulator"],
    "industrial_mobile_aisle": ["quadruped", "mobile_base", "humanoid", "biped"],
    "industrial_humanoid_package_station": ["humanoid", "biped"],
    "industrial_dexterous_object_station": ["hand", "gripper", "manipulator"],
    "industrial_bimanual_sorting_table": ["arm", "gripper", "manipulator"],
}


def list_templates() -> List[str]:
    return list(TEMPLATES.keys())


def get_template(name: str) -> Dict[str, Any]:
    if name not in TEMPLATES:
        raise KeyError(f"unknown scene template: {name}")
    return TEMPLATES[name]


def template_quality(name: str) -> str:
    return TEMPLATE_METADATA.get(name, {}).get("quality_label", NEEDS_PROTOCOL)


def template_metadata(name: str) -> Dict[str, str]:
    meta = dict(TEMPLATE_METADATA.get(name, {}))
    meta.setdefault("quality_label", NEEDS_PROTOCOL)
    meta.setdefault("stress_target", "unknown")
    meta.setdefault("protocol", "needs_protocol")
    meta.setdefault("oracle_expectation", "requires explicit oracle expectation")
    return meta


def actor_profile(actor_seed_id: str, features: Dict[str, Any] | None = None) -> List[str]:
    sid = (actor_seed_id or "").lower()
    features = features or {}
    labels: set[str] = set()
    if any(k in sid for k in ("humanoid", "talos", "cassie", "booster", "apollo", "g1", "h1", "op3", "toddlerbot", "berkeley")):
        labels.update({"humanoid", "biped", "locomotion"})
    if any(k in sid for k in ("quadruped", "ant", "dog", "go1", "go2", "a1", "b1", "spot", "anymal", "barkour", "cheetah", "walker", "hopper")):
        labels.update({"quadruped", "locomotion"})
    if any(k in sid for k in ("arm", "panda", "franka", "ur5", "ur10", "iiwa", "kinova", "jaco", "xarm", "sawyer", "piper", "lite6", "aloha", "trossen", "vx300s", "wx250s", "flexiv", "rizon", "z1")):
        labels.update({"arm", "manipulator"})
    if any(k in sid for k in ("gripper", "robotiq", "hand", "shadow", "allegro", "leap", "dexee", "aero_hand")):
        labels.update({"hand", "gripper", "manipulator"})
    if any(k in sid for k in ("cart", "car", "base", "rover", "wheel", "tiago", "tidybot")):
        labels.update({"mobile_base", "locomotion"})
    if int(features.get("nu") or 0) >= 8:
        labels.add("actuator_heavy")
    if int(features.get("ntendon") or 0) > 0:
        labels.add("tendon")
    if int(features.get("neq") or 0) > 0:
        labels.add("equality")
    if not labels:
        labels.add("generic")
    return sorted(labels)


def actor_matches_template(template_name: str, actor_seed_id: str,
                           features: Dict[str, Any] | None = None) -> bool:
    return compatibility_status(template_name, actor_seed_id, features) == "compatible"


def compatibility_status(template_name: str, actor_seed_id: str,
                         features: Dict[str, Any] | None = None) -> str:
    allowed = TEMPLATE_COMPATIBILITY.get(template_name, ["any"])
    if "any" in allowed:
        return "compatible"
    labels = set(actor_profile(actor_seed_id, features))
    return "compatible" if labels.intersection(allowed) else "incompatible"


def l1_quality_label(template_name: str, *, compile_status: str,
                     rollout_status: str, actor_placement_applied: bool,
                     compatibility: str) -> str:
    base = template_quality(template_name)
    if compile_status != "ok" or not actor_placement_applied:
        return LOW_VALUE_OR_QUARANTINE
    if compatibility != "compatible":
        return NEEDS_PROTOCOL
    if base == HIGH_QUALITY_MAIN and rollout_status != "ok":
        return NEEDS_PROTOCOL
    return base


def is_main_pool_l1_seed(seed: Any) -> bool:
    return (
        getattr(seed, "quality_label", "") in MAIN_POOL_QUALITY_LABELS
        and getattr(seed, "compile_status", "") == "ok"
        and getattr(seed, "rollout_status", "") == "ok"
        and bool(getattr(seed, "actor_placement_applied", False))
        and (getattr(seed, "compatibility_status", "") or getattr(seed, "actor_compatibility", "")) == "compatible"
        and bool(getattr(seed, "template_name", None))
        and bool(getattr(seed, "stress_target", None))
        and bool(getattr(seed, "protocol", None))
        and bool(getattr(seed, "oracle_expectation", None))
    )
