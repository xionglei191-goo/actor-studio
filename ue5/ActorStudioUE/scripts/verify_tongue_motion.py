"""PIE regression on L_BioFrameStudio. Sample evaluated MetaHuman controls and jaw-relative tongue bones."""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import unreal

project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
face_names = json.loads((project.parent.parent / "assets/rig.json").read_text("utf8"))["face"]
report = Path(os.environ.get("ACTOR_TONGUE_REPORT", project / "Saved/tongue-motion.json"))
editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
controls = ("tongueTipUp", "tongueUp", "tongueIn", "tongueDown", "tongueOut", "tongueThin", "tongueThick", "tonguePress")
poses = ("rest", "tip", "blade", "back", "drop", "open_rest", "open_mid", "open_tip", "open_mixed", "speech_raise", "speech_lower", "speech_zero", "release")
rows = []
mesh = anim = None
bones = []
frame = 0
started = time.monotonic()
surface = None
if os.environ.get("ACTOR_TONGUE_SURFACE") == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tongue_surface_samples import TongueSurfaceSamples, calibration_poses
    surface = TongueSurfaceSamples(int(os.environ.get("ACTOR_TONGUE_SURFACE_LOD", 0)),
                                   dental_frame=os.environ.get("ACTOR_TONGUE_DENTAL_FRAME") == "1")
    cases = calibration_poses()
    custom = os.environ.get("ACTOR_TONGUE_SURFACE_CASES")
    if custom:
        cases.update(json.loads(Path(custom).read_text("utf-8-sig")))
    poses = tuple(cases)


def packet(phase):
    face = [0.] * len(face_names)
    lateral = 0.
    height = None
    if surface is None:
        face[face_names.index("jawOpen")] = .82 if phase.startswith("open_") else .08
        if phase.startswith("speech_"):
            face[face_names.index("jawOpen")] = .50
            height = {"speech_raise": 6., "speech_lower": -6., "speech_zero": 0.}[phase]
        open_poses = {"open_rest": (0., 0., 0., 0.), "open_mid": (.55, 0., 0., 0.),
                      "open_tip": (.98, 0., 0., 0.), "open_mixed": (.91, .60, .27, .01)}
        tip, blade, back, drop = open_poses.get(phase, tuple(.8 * (phase == k) for k in ("tip", "blade", "back", "drop")))
    elif isinstance(cases[phase], dict):
        face = cases[phase]["face"]
        tip, blade, back, drop = cases[phase]["tongue"]
        lateral = cases[phase].get("lateral",0.)
        height = cases[phase].get("tongue_tip_height_mm")
    else:
        jaw, tip, blade, back, drop = cases[phase]
        face[face_names.index("jawOpen")] = jaw
    tongue = unreal.BioFrameTongue(tongue_tip_up=tip, tongue_blade_arch=blade,
                                   tongue_back_retract=back, tongue_drop=drop)
    return unreal.BioFramePacket(l2_face=face, l3_organs=unreal.BioFrameOrgans(
        tongue=tongue, tongue_lateral_aperture=lateral, pupil_mm=3.4,
        has_tongue_tip_height=height is not None, tongue_tip_height_mm=height or 0.))


def verify():
    if surface is not None:
        surface.write(report.with_suffix(".mesh.json.gz"))
        return
    for index in range(1, 5):
        row = rows[index]
        assert row["curves"][controls[index-1]] > .03, row
        driven = {controls[index-1]}
        if row["phase"] == "back":
            assert .003 < row["curves"]["tongueUp"] < .025, row
            driven.add("tongueUp")
        assert max(abs(v) for k,v in row["curves"].items() if k not in driven) < .002, row
        assert max(row["bone_travel_mm"].values()) > .1, row
    sample = {r["phase"]: r for r in rows}
    for name, tip, arch in (("open_rest", 0., 0.), ("open_mid", .275, 0.), ("open_mixed", .455, .21)):
        curves = sample[name]["curves"]
        assert abs(curves["tongueTipUp"] - tip) < .015 and abs(curves["tongueUp"] - arch) < .015, sample[name]
    assert sample["speech_raise"]["curves"]["tonguePress"] > .03
    assert sample["speech_lower"]["curves"]["tongueIn"] > .10
    assert sample["speech_zero"]["curves"]["tonguePress"] < .002
    peak = sample["open_tip"]["curves"]
    assert peak["tongueTipUp"] > .94 and peak["tongueUp"] > .25, sample["open_tip"]
    assert peak["tongueOut"] < .002, sample["open_tip"]
    assert max(rows[-1]["bone_travel_mm"].values()) < .15, rows[-1]
    assert max(abs(x) for x in rows[-1]["curves"].values()) < .002, rows[-1]


def finish(error=None):
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(passed=not error, samples=rows, error=error), indent=2), encoding="utf8")
    unreal.unregister_slate_post_tick_callback(callback)
    level.editor_request_end_play()
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def tick(_dt):
    global mesh, anim, frame, bones
    try:
        if time.monotonic() - started > max(200, 5*len(poses)+100):
            raise RuntimeError("Timed out waiting for evaluated tongue bones")
        if anim is None:
            world = editor.get_game_world()
            if not world:
                return
            actors = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Actor)
            actor = next((a for a in actors if a.get_actor_label() == "BioActor_MHC_Face"), None)
            if not actor:
                return
            mesh = actor.get_component_by_class(unreal.SkeletalMeshComponent)
            if not mesh.get_anim_instance():
                return
            if surface is not None:
                mesh.set_forced_lod(surface.lod + 1)
            for bridge in (a for a in actors if isinstance(a, unreal.BioFrameLiveLinkBridgeActor)):
                bridge.set_actor_tick_enabled(False)
            mesh.set_anim_instance_class(None)
            mesh.set_anim_instance_class(unreal.BioFrameAnimInstance)
            anim = mesh.get_anim_instance()
            anim.set_editor_property("drive_face_curves", True)
            anim.set_editor_property("live_link_subject_name", unreal.LiveLinkSubjectName(name="TongueMotionCheck"))
            bones = [str(mesh.get_bone_name(i)) for i in range(mesh.get_num_bones())
                     if "tongue" in str(mesh.get_bone_name(i)).lower()]
            if not bones or mesh.get_bone_index("FACIAL_C_Jaw") < 0:
                raise RuntimeError("No jaw or tongue bones on the studio face")
        phase = poses[len(rows)]
        anim.apply_bio_frame_packet(packet(phase))
        frame += 1
        if frame < 28:
            return
        if surface is not None:
            surface.capture(mesh, phase)
        curves = {c: round(anim.get_curve_value("CTRL_expressions_"+c), 5) for c in controls}
        jaw = mesh.get_socket_transform("FACIAL_C_Jaw", unreal.RelativeTransformSpace.RTS_WORLD)
        points = {}
        for b in bones:
            p = unreal.MathLibrary.inverse_transform_location(jaw, mesh.get_socket_location(b))
            points[b] = [round(float(v)*10., 4) for v in (p.x, p.y, p.z)]
        origin = rows[0]["points_mm"] if rows else points
        dist = {b: round(sum((p-q)**2 for p,q in zip(v, origin[b]))**.5, 4) for b,v in points.items()}
        rows.append(dict(phase=phase, curves=curves, points_mm=points, bone_travel_mm=dist))
        if surface is not None and surface.dental_frame:
            space = unreal.RelativeTransformSpace.RTS_COMPONENT
            marks = ("FACIAL_C_LipUpper", "FACIAL_C_LipLower", "FACIAL_C_TeethLower")
            lip_jaw = {}
            for name in marks:
                p = mesh.get_socket_transform(name, space).translation
                lip_jaw[name] = [round(v * 10, 4) for v in (p.x, p.y, p.z)]
            rows[-1]["lip_jaw_mm"] = lip_jaw
        frame = 0
        if len(rows) == len(poses):
            verify()
            finish()
    except Exception:
        finish(traceback.format_exc())


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
unreal.SystemLibrary.execute_console_command(editor.get_editor_world(), "t.IdleWhenNotForeground 0")
unreal.SystemLibrary.execute_console_command(editor.get_editor_world(), "t.MaxFPS 30")
callback = unreal.register_slate_post_tick_callback(tick)
level.editor_request_begin_play()
