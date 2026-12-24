"""Compose an L1 SyntheticSceneSeed from an actor MJCF and a template.

Strategy
--------
We build a small wrapper MJCF that:
  1. <include file="..."/> the actor model.xml (so we don't need to know
     the actor's internal structure; mesh paths, defaults, etc. are
     resolved through the actor's directory by way of meshdir/texturedir).
  2. Adds a <worldbody> with arena + prop bodies derived from the template.
  3. Optionally moves the included actor by wrapping it in a body offset.

This is intentionally conservative: we never edit the actor file. If the
include or compile fails, the result is marked failed and the caller
should route the seed to quarantine.
"""
from __future__ import annotations

import os
import random
import copy
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from lxml import etree

from ..mjcf.spec_loader import safe_compile
from .placements import sample_placement
from .templates import get_template


@dataclass
class ComposeRequest:
    actor_xml_path: str            # absolute path to actor model.xml
    template_name: str
    out_dir: str                   # output directory for scene_xml + provenance
    actor_seed_id: Optional[str] = None
    seed: int = 0
    extra_tags: List[str] = field(default_factory=list)
    overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComposeResult:
    ok: bool
    scene_xml_path: Optional[str] = None
    error: Optional[str] = None
    placement_config: Dict[str, Any] = field(default_factory=dict)
    generation_config: Dict[str, Any] = field(default_factory=dict)
    model_features: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)


def _make_arena(arena: Optional[Dict[str, Any]]) -> Optional[etree._Element]:
    if not arena:
        return None
    geom = etree.Element("geom")
    geom.set("name", "arena_floor")
    geom.set("type", str(arena.get("type", "plane")))
    sz = arena.get("size", [2.0, 2.0, 0.1])
    geom.set("size", " ".join(f"{v}" for v in sz))
    if "rgba" in arena:
        geom.set("rgba", " ".join(f"{v}" for v in arena["rgba"]))
    if "friction" in arena:
        geom.set("friction", " ".join(f"{v}" for v in arena["friction"]))
    geom.set("contype", "1")
    geom.set("conaffinity", "1")
    return geom


def _make_prop(prop: Dict[str, Any]) -> etree._Element:
    body = etree.Element("body")
    body.set("name", f"prop_{prop['name']}")
    pos = prop.get("pos", [0, 0, 0])
    body.set("pos", " ".join(f"{v}" for v in pos))
    if "euler" in prop:
        body.set("euler", " ".join(f"{v}" for v in prop["euler"]))
    if "quat" in prop:
        body.set("quat", " ".join(f"{v}" for v in prop["quat"]))
    if not prop.get("static", False) and prop.get("freejoint", False):
        etree.SubElement(body, "freejoint")
    geom = etree.SubElement(body, "geom")
    geom.set("name", f"propgeom_{prop['name']}")
    geom_type = str(prop.get("type", "box"))
    geom.set("type", geom_type)
    sz = prop.get("size", [0.05, 0.05, 0.05])
    if geom_type == "mesh":
        mesh_name = prop.get("_mesh_name") or prop.get("mesh")
        if mesh_name:
            geom.set("mesh", str(mesh_name))
    else:
        geom.set("size", " ".join(f"{v}" for v in sz))
    if "rgba" in prop:
        geom.set("rgba", " ".join(f"{v}" for v in prop["rgba"]))
    geom.set("contype", "1")
    geom.set("conaffinity", "1")
    if not prop.get("static", False) and "mass" in prop:
        # Light inertial fallback so freejoint bodies are well-defined.
        inertial = etree.SubElement(body, "inertial")
        inertial.set("pos", "0 0 0")
        inertial.set("mass", str(prop["mass"]))
        # diagonal inertia matrix; rough sphere-equivalent
        m = float(prop["mass"])
        s = float(prop.get("inertial_radius", max(sz) if sz else 0.05))
        I = max(2.0 / 5.0 * m * s * s, 1e-6)
        inertial.set("diaginertia", f"{I} {I} {I}")
    return body


def _safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in text).strip("_") or "asset"


def _ensure_asset(root: etree._Element) -> etree._Element:
    asset = root.find("asset")
    if asset is not None:
        return asset
    asset = etree.Element("asset")
    compiler = root.find("compiler")
    if compiler is not None:
        root.insert(list(root).index(compiler) + 1, asset)
    else:
        root.insert(0, asset)
    return asset


def _mesh_file_ref(root: etree._Element, copied_mesh: str, out_dir: str) -> str:
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir") if compiler is not None else None
    if meshdir:
        base = meshdir if os.path.isabs(meshdir) else os.path.abspath(os.path.join(out_dir, meshdir))
    else:
        base = out_dir
    return os.path.relpath(os.path.abspath(copied_mesh), start=os.path.abspath(base)).replace("\\", "/")


def _prepare_mesh_props(root: etree._Element, props: List[Dict[str, Any]],
                        out_dir: str) -> List[Dict[str, Any]]:
    prepared: List[Dict[str, Any]] = []
    asset = None
    for prop in props:
        prop2 = dict(prop)
        if str(prop2.get("type", "box")) != "mesh":
            prepared.append(prop2)
            continue
        mesh_file = prop2.get("mesh_file") or prop2.get("file")
        if not mesh_file:
            prepared.append(prop2)
            continue
        raw_src = str(mesh_file)
        if os.path.isabs(raw_src):
            src = raw_src
        else:
            cwd_src = os.path.abspath(raw_src)
            repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", raw_src))
            src = cwd_src if os.path.isfile(cwd_src) else repo_src
        if not os.path.isfile(src):
            raise FileNotFoundError(f"mesh prop file not found: {raw_src}")
        assets_dir = os.path.join(out_dir, "assets")
        os.makedirs(assets_dir, exist_ok=True)
        dst_name = f"{_safe_name(str(prop2.get('name', 'mesh')))}_{os.path.basename(src)}"
        dst = os.path.join(assets_dir, dst_name)
        shutil.copy2(src, dst)
        if src.lower().endswith(".obj"):
            mtl = os.path.splitext(src)[0] + ".mtl"
            if os.path.isfile(mtl):
                shutil.copy2(mtl, os.path.join(assets_dir, os.path.basename(mtl)))
        if asset is None:
            asset = _ensure_asset(root)
        mesh_name = f"mesh_{_safe_name(str(prop2.get('name', 'mesh')))}"
        mesh = etree.SubElement(asset, "mesh")
        mesh.set("name", mesh_name)
        mesh.set("file", _mesh_file_ref(root, dst, out_dir))
        if "mesh_scale" in prop2:
            mesh.set("scale", " ".join(f"{v}" for v in prop2["mesh_scale"]))
        prop2["_mesh_name"] = mesh_name
        prepared.append(prop2)
    return prepared


def _parse_vec(text: Optional[str], n: int, default: float = 0.0) -> List[float]:
    vals = [default] * n
    if not text:
        return vals
    parts = str(text).split()
    for idx, part in enumerate(parts[:n]):
        try:
            vals[idx] = float(part)
        except Exception:
            vals[idx] = default
    return vals


def _fmt_vec(vals: List[float]) -> str:
    return " ".join(f"{v:.8g}" for v in vals)


def _rel_from_out(path: str, out_dir: str) -> str:
    if os.path.isabs(path):
        try:
            return os.path.relpath(path, out_dir).replace("\\", "/")
        except ValueError:
            return os.path.abspath(path).replace("\\", "/")
    return path.replace("\\", "/")


def _rewrite_include_paths(elem: etree._Element, actor_dir: str,
                           out_dir: str) -> None:
    includes = []
    if elem.tag == "include" and elem.get("file"):
        includes.append(elem)
    includes.extend(elem.xpath(".//include[@file]"))
    for inc in includes:
        raw = inc.get("file")
        if not raw or os.path.isabs(raw):
            continue
        inc.set("file", _rel_from_out(os.path.join(actor_dir, raw), out_dir))


def _normalise_compiler_paths(compiler: etree._Element, actor_dir: str,
                              out_dir: str) -> etree._Element:
    out = copy.deepcopy(compiler)
    for attr in ("meshdir", "texturedir", "assetdir"):
        raw = out.get(attr)
        if not raw or os.path.isabs(raw):
            continue
        out.set(attr, _rel_from_out(os.path.join(actor_dir, raw), out_dir))
    out.set("angle", out.get("angle") or "radian")
    out.set("autolimits", out.get("autolimits") or "true")
    return out


def _copy_actor_top_level(root: etree._Element, actor_root: etree._Element,
                          actor_dir: str, out_dir: str) -> None:
    actor_compiler = actor_root.find("compiler")
    if actor_compiler is not None:
        root.append(_normalise_compiler_paths(actor_compiler, actor_dir, out_dir))
    else:
        compiler = etree.SubElement(root, "compiler")
        compiler.set("angle", "radian")
        compiler.set("autolimits", "true")
        compiler.set("meshdir", _rel_from_out(actor_dir, out_dir))
        compiler.set("texturedir", _rel_from_out(actor_dir, out_dir))
    for child in actor_root:
        if child.tag in {"compiler", "worldbody"}:
            continue
        copied = copy.deepcopy(child)
        _rewrite_include_paths(copied, actor_dir, out_dir)
        root.append(copied)


def _apply_actor_placement(actor_worldbody: etree._Element,
                           placement: Dict[str, Any],
                           actor_dir: str,
                           out_dir: str) -> List[etree._Element]:
    pos = [float(v) for v in placement.get("pos", [0.0, 0.0, 0.0])[:3]]
    quat = [float(v) for v in placement.get("quat", [1.0, 0.0, 0.0, 0.0])[:4]]
    placed: List[etree._Element] = []
    for child in actor_worldbody:
        if callable(child.tag):  # skip comments, PIs, etc.
            continue
        copied = copy.deepcopy(child)
        _rewrite_include_paths(copied, actor_dir, out_dir)
        cur_pos = _parse_vec(copied.get("pos"), 3)
        copied.set("pos", _fmt_vec([cur_pos[i] + pos[i] for i in range(3)]))
        if quat != [1.0, 0.0, 0.0, 0.0] and copied.tag == "body" and not copied.get("quat"):
            copied.set("quat", _fmt_vec(quat))
        placed.append(copied)
    return placed


def compose_scene(req: ComposeRequest) -> ComposeResult:
    actor_path = os.path.abspath(req.actor_xml_path)
    if not os.path.isfile(actor_path):
        return ComposeResult(ok=False, error=f"actor xml not found: {actor_path}")

    try:
        template = get_template(req.template_name)
    except KeyError as exc:
        return ComposeResult(ok=False, error=str(exc))

    rng = random.Random(req.seed)

    try:
        actor_tree = etree.parse(actor_path)
        actor_root = actor_tree.getroot()
        actor_worldbody = actor_root.find("worldbody")
        if actor_worldbody is None:
            return ComposeResult(ok=False, error="actor_worldbody_missing")
    except Exception as exc:
        return ComposeResult(ok=False, error=f"actor_parse_failed: {type(exc).__name__}: {exc}")

    # Build composed MJCF.
    root = etree.Element("mujoco")
    root.set("model", f"scene_{req.template_name}_{req.seed}")
    _copy_actor_top_level(root, actor_root, os.path.dirname(actor_path), req.out_dir)

    worldbody = etree.SubElement(root, "worldbody")
    arena_geom = _make_arena(template.get("arena"))
    if arena_geom is not None:
        worldbody.append(arena_geom)

    placement = sample_placement(template.get("actor_placement", {}), rng)
    for actor_child in _apply_actor_placement(
            actor_worldbody, placement, os.path.dirname(actor_path), req.out_dir):
        worldbody.append(actor_child)

    try:
        props = _prepare_mesh_props(root, template.get("props", []), req.out_dir)
    except Exception as exc:  # noqa: BLE001
        return ComposeResult(ok=False, error=f"mesh_prop_prepare_failed: {type(exc).__name__}: {exc}")

    for prop in props:
        worldbody.append(_make_prop(prop))

    # Serialize wrapper.
    os.makedirs(req.out_dir, exist_ok=True)
    scene_xml_path = os.path.join(req.out_dir, "scene.xml")
    tree = etree.ElementTree(root)
    tree.write(scene_xml_path, pretty_print=True, encoding="utf-8", xml_declaration=False)

    # Compile.
    with open(scene_xml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()
    outcome = safe_compile(xml_text, asset_dir=req.out_dir)
    if not outcome.ok:
        return ComposeResult(
            ok=False,
            scene_xml_path=scene_xml_path,
            error=f"compile_failed: {outcome.error_type}: {outcome.error_msg}",
            placement_config=placement,
            generation_config={
                "template": req.template_name,
                "seed": req.seed,
                "actor_placement_applied": True,
                "mesh_props": [p.get("name") for p in props if p.get("type") == "mesh"],
            },
            tags=list(template.get("tags", [])) + list(req.extra_tags),
        )

    return ComposeResult(
        ok=True,
        scene_xml_path=scene_xml_path,
        placement_config=placement,
        generation_config={
            "template": req.template_name,
            "seed": req.seed,
            "actor_placement_applied": True,
            "mesh_props": [p.get("name") for p in props if p.get("type") == "mesh"],
        },
        model_features={
            "nq": outcome.nq, "nv": outcome.nv, "nu": outcome.nu,
            "nbody": outcome.nbody, "ngeom": outcome.ngeom,
            "njnt": outcome.njnt, "neq": outcome.neq, "ntendon": outcome.ntendon,
        },
        tags=list(template.get("tags", [])) + list(req.extra_tags),
    )
