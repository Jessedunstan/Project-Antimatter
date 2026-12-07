"""Headless Blender (bpy) 3D Asset & Character Pipeline for Antimatter Background Worker.

Generates editable native `.blend` files alongside game-ready `.glb`, `.obj`,
rendered `preview.png`, and structured `manifest.json` bundles inside
`workspace/assets_3d/<job_id>_<slug>/`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:40] or "asset"


def find_blender_executable() -> Optional[Path]:
    """Locate local Blender binary across PATH and standard Windows install paths."""
    import shutil

    on_path = shutil.which("blender")
    if on_path:
        p = Path(on_path).resolve()
        if p.exists():
            return p

    candidates: List[Path] = []
    for root in (
        Path("C:/Program Files/Blender Foundation"),
        Path.home() / "AppData/Local/Programs/Blender Foundation",
    ):
        if root.exists():
            for exe in sorted(root.glob("Blender*/blender.exe")):
                candidates.append(exe)

    return candidates[-1] if candidates else None


def generate_bpy_script(prompt: str, output_dir: Path, mode: str = "bpy_procedural") -> str:
    """Create a standalone headless Blender Python (bpy) generation & export script."""
    safe_prompt = json.dumps(prompt)
    safe_mode = json.dumps(mode)
    out_dir_str = json.dumps(str(output_dir.resolve()))

    return f'''"""Auto-generated Antimatter Headless Blender Asset Builder."""
import json
import math
import os
import bpy

PROMPT = {safe_prompt}
MODE = {safe_mode}
OUTPUT_DIR = {out_dir_str}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Reset scene cleanly
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def make_material(name: str, base_color, roughness: float = 0.45, metallic: float = 0.1):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def add_bevel_and_smooth(obj, width: float = 0.03):
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = 2
    bpy.ops.object.shade_smooth()


created_objects = []
prompt_lower = PROMPT.lower()

# Deterministic procedural geometry builder keyed off prompt keywords & mode
is_character = (MODE == "mpfb2_character") or any(
    k in prompt_lower for k in ("character", "human", "bust", "robot", "avatar", "head", "person")
)

if is_character:
    # Multi-part stylized anatomical character bust / mannequin armature ready for sculpting or MPFB2
    mat_skin = make_material("AntimatterBody", (0.76, 0.58, 0.48), roughness=0.52, metallic=0.02)
    mat_accent = make_material("AntimatterTrim", (0.20, 0.45, 0.78), roughness=0.30, metallic=0.35)

    # Torso / shoulders
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.45, location=(0.0, 0.0, 0.45))
    torso = bpy.context.active_object
    torso.name = "Bust_Torso"
    torso.scale = (1.15, 0.65, 0.95)
    torso.data.materials.append(mat_accent)
    bpy.ops.object.shade_smooth()
    created_objects.append(torso)

    # Neck
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.14, depth=0.32, location=(0.0, 0.0, 0.95))
    neck = bpy.context.active_object
    neck.name = "Bust_Neck"
    neck.data.materials.append(mat_skin)
    bpy.ops.object.shade_smooth()
    created_objects.append(neck)

    # Cranial head
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=0.28, location=(0.0, 0.0, 1.25))
    head = bpy.context.active_object
    head.name = "Bust_Head"
    head.scale = (0.88, 0.96, 1.12)
    head.data.materials.append(mat_skin)
    bpy.ops.object.shade_smooth()
    created_objects.append(head)

    # Bilateral ears
    for side, sx in (("Left", -0.25), ("Right", 0.25)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.06, location=(sx, 0.0, 1.24))
        ear = bpy.context.active_object
        ear.name = f"Bust_Ear_{{side}}"
        ear.scale = (0.45, 0.75, 1.35)
        ear.data.materials.append(mat_skin)
        bpy.ops.object.shade_smooth()
        created_objects.append(ear)

    # Plinth base
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.58, depth=0.14, location=(0.0, 0.0, 0.07))
    plinth = bpy.context.active_object
    plinth.name = "Display_Plinth"
    plinth.data.materials.append(make_material("PlinthSlate", (0.14, 0.16, 0.20), roughness=0.4, metallic=0.6))
    add_bevel_and_smooth(plinth, 0.015)
    created_objects.append(plinth)
else:
    # Modular sci-fi / stylized hard-surface prop assembly (pedestal, body, chamfer ribs, glowing core)
    mat_primary = make_material("ChassisAlloy", (0.24, 0.28, 0.34), roughness=0.35, metallic=0.75)
    mat_trim = make_material("TrimOrange", (0.85, 0.42, 0.14), roughness=0.32, metallic=0.20)
    mat_core = make_material("EmissiveCore", (0.15, 0.75, 0.95), roughness=0.15, metallic=0.10)

    bpy.ops.mesh.primitive_cube_add(size=1.1, location=(0.0, 0.0, 0.55))
    body = bpy.context.active_object
    body.name = "Prop_MainBody"
    body.data.materials.append(mat_primary)
    add_bevel_and_smooth(body, 0.04)
    created_objects.append(body)

    # Top collar cap
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.38, depth=0.18, location=(0.0, 0.0, 1.15))
    collar = bpy.context.active_object
    collar.name = "Prop_TopCollar"
    collar.data.materials.append(mat_trim)
    add_bevel_and_smooth(collar, 0.02)
    created_objects.append(collar)

    # Core emblem
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.22, location=(0.0, -0.56, 0.62))
    core = bpy.context.active_object
    core.name = "Prop_Core"
    core.data.materials.append(mat_core)
    bpy.ops.object.shade_smooth()
    created_objects.append(core)

    # Ground base plate
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(0.0, 0.0, 0.06))
    base = bpy.context.active_object
    base.name = "Prop_BasePlate"
    base.scale = (1.0, 1.0, 0.09)
    base.data.materials.append(mat_primary)
    add_bevel_and_smooth(base, 0.02)
    created_objects.append(base)

# Add studio key light and camera for preview render
bpy.ops.object.light_add(type="SUN", location=(3.5, -3.5, 4.5))
sun = bpy.context.active_object
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0.0, math.radians(40))

bpy.ops.object.camera_add(location=(2.35, -2.55, 1.55))
cam = bpy.context.active_object
cam.rotation_euler = (math.radians(66), 0.0, math.radians(42))
scene.camera = cam

# Configure render engine cleanly across Blender 4.x / 5.x
for engine_candidate in ("BLENDER_WORKBENCH", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = engine_candidate
        break
    except Exception:
        continue

scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.image_settings.file_format = "PNG"

blend_path = os.path.join(OUTPUT_DIR, "model.blend")
glb_path = os.path.join(OUTPUT_DIR, "model.glb")
obj_path = os.path.join(OUTPUT_DIR, "model.obj")
preview_path = os.path.join(OUTPUT_DIR, "preview.png")

# Save editable .blend first
bpy.ops.wm.save_as_mainfile(filepath=blend_path)

# Export .glb & .obj (select mesh objects cleanly)
bpy.ops.object.select_all(action="DESELECT")
total_verts = 0
total_faces = 0
depsgraph = bpy.context.evaluated_depsgraph_get()
for obj in created_objects:
    obj.select_set(True)
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    total_verts += len(mesh.vertices)
    total_faces += len(mesh.polygons)
    eval_obj.to_mesh_clear()

bpy.ops.export_scene.gltf(filepath=glb_path, use_selection=True, export_format="GLB")
if hasattr(bpy.ops.wm, "obj_export"):
    bpy.ops.wm.obj_export(filepath=obj_path, export_selected_objects=True)
else:
    bpy.ops.export_scene.obj(filepath=obj_path, use_selection=True)

# Render preview pass
scene.render.filepath = preview_path
bpy.ops.render.render(write_still=True)

manifest = {{
    "generator": f"blender_{{bpy.app.version_string}}",
    "mode": MODE,
    "prompt": PROMPT,
    "vertices": total_verts,
    "faces": total_faces,
    "files": ["model.blend", "model.glb", "model.obj", "preview.png"],
}}
with open(os.path.join(OUTPUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("ANTIMATTER_3D_DONE", json.dumps(manifest))
'''


def _write_python_fallback_obj(output_dir: Path, prompt: str, mode: str) -> Dict[str, Any]:
    """Generate a lightweight watertight fallback OBJ when Blender binary is absent."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Unit beveled pedestal cube fallback
    vertices = [
        (-0.5, 0.0, -0.5),
        (0.5, 0.0, -0.5),
        (0.5, 0.0, 0.5),
        (-0.5, 0.0, 0.5),
        (-0.5, 1.0, -0.5),
        (0.5, 1.0, -0.5),
        (0.5, 1.0, 0.5),
        (-0.5, 1.0, 0.5),
    ]
    faces = [
        (1, 2, 3, 4),
        (5, 8, 7, 6),
        (1, 5, 6, 2),
        (2, 6, 7, 3),
        (3, 7, 8, 4),
        (4, 8, 5, 1),
    ]
    obj_lines = [f"# Antimatter Fallback Mesh: {prompt}"]
    for v in vertices:
        obj_lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
    for f in faces:
        obj_lines.append(f"f {f[0]} {f[1]} {f[2]} {f[3]}")
    (output_dir / "model.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

    manifest = {
        "generator": "python_fallback",
        "mode": mode,
        "prompt": prompt,
        "vertices": len(vertices),
        "faces": len(faces),
        "files": ["model.obj"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


async def run_3d_asset_job(
    job_id: str,
    name: str,
    payload: Dict[str, Any],
    workspace_dir: Path,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """Execute an AFK 3D asset generation job using headless Blender (or pure-Python fallback)."""
    prompt = str(payload.get("prompt") or name or "Stylized 3D prop").strip()
    mode = str(payload.get("mode") or "bpy_procedural").strip()
    slug = _slugify(name or prompt)
    asset_id = f"{job_id}_{slug}"
    output_dir = workspace_dir.resolve() / "assets_3d" / asset_id
    output_dir.mkdir(parents=True, exist_ok=True)

    blender_exe = find_blender_executable()
    if blender_exe is not None and mode != "sdf_fallback":
        script_path = output_dir / "build_asset.py"
        script_path.write_text(generate_bpy_script(prompt, output_dir, mode=mode), encoding="utf-8")

        proc = await asyncio.create_subprocess_exec(
            str(blender_exe),
            "-b",
            "--factory-startup",
            "-P",
            str(script_path),
            cwd=str(output_dir),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError(f"Blender timed out after {timeout_sec}s while building '{asset_id}'.")

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender exited with code {proc.returncode}:\n{stderr_text[-800:] or stdout_text[-800:]}"
            )

        manifest_path = output_dir / "manifest.json"
        if not manifest_path.exists():
            raise RuntimeError(f"Blender succeeded but manifest.json missing in {output_dir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["asset_id"] = asset_id
        manifest["output_dir"] = str(output_dir)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "manifest": manifest,
            "log": stdout_text[-2000:],
        }

    manifest = _write_python_fallback_obj(output_dir, prompt=prompt, mode=mode)
    manifest["asset_id"] = asset_id
    manifest["output_dir"] = str(output_dir)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "manifest": manifest,
        "log": f"Generated fallback 3D OBJ mesh at {output_dir} (blender executable not detected).",
    }


def list_generated_3d_assets(workspace_dir: Path) -> List[Dict[str, Any]]:
    """Scan workspace/assets_3d/ and return manifest metadata for every generated bundle."""
    assets_dir = workspace_dir.resolve() / "assets_3d"
    if not assets_dir.exists():
        return []

    bundles: List[Dict[str, Any]] = []
    for folder in sorted(assets_dir.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        manifest_path = folder / "manifest.json"
        if manifest_path.exists():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                data.setdefault("asset_id", folder.name)
                bundles.append(data)
                continue
            except Exception:
                pass
        files = sorted(f.name for f in folder.iterdir() if f.is_file())
        bundles.append({"asset_id": folder.name, "files": files, "generator": "unknown", "mode": "unknown", "prompt": folder.name})
    return bundles


def launch_blender_with_file(blend_path: Path) -> bool:
    """Open an existing .blend file in interactive Blender GUI (non-blocking)."""
    blender_exe = find_blender_executable()
    if blender_exe is None or not blend_path.exists() or sys.platform != "win32":
        return False
    subprocess.Popen(
        [str(blender_exe), str(blend_path.resolve())],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True
