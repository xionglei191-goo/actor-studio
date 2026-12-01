"""Render the fitted CC0 dental mesh into the photograph's oral material, using Blender."""
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
scene = bpy.context.scene
teeth = next(o for o in scene.objects if o.type == "MESH" and "teeth" in o.name.lower())
for obj in scene.objects:
    if obj.type == "MESH":
        obj.hide_render = obj != teeth
evaluated = teeth.evaluated_get(bpy.context.evaluated_depsgraph_get())
vertices = np.array([evaluated.matrix_world @ v.co for v in evaluated.data.vertices])
front = vertices[vertices[:, 1] < np.percentile(vertices[:, 1], 20)]
center = Vector((float(vertices[:, 0].mean()), float(front[:, 1].mean()), float(np.median(front[:, 2]))))
camera = scene.camera
camera.location = center + Vector((0, -.5, 0))
camera.rotation_euler = (center-camera.location).to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = float(np.ptp(vertices[:, 0])) * 1.03
scene.render.resolution_x, scene.render.resolution_y = 600, 320
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"
scene.cycles.samples = 12
scene.render.filepath = str(root / ".cache/dental-front.png")
bpy.ops.render.render(write_still=True)
