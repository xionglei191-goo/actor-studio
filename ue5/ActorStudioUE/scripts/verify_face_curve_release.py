"""Run with -ExecutePythonScript in L_BioFrameStudio. Check the MetaHuman face in PIE."""
import json
import math
import os
import time
import traceback
from pathlib import Path

import unreal


project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
root = project.parent.parent
face_names = json.loads((root / "assets/rig.json").read_text("utf8"))["face"]
report_path = Path(os.environ.get("ACTOR_FACE_RELEASE_REPORT", project / "Saved/face-curve-release.json"))
editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
contact_levels = {"contact_reference": .50, "contact_press": .90, "contact_return": .50}
gaze_angles = {"gaze_split": (-12., 12.), "gaze_swap": (12., -12.), "gaze_closed": (12., 12.),
               "gaze_wide": (12., 12.), "gaze_forward": (0., 0.)}
phases = [("neutral", 15), ("left", 30), ("release_left", 35), ("right", 30),
          ("release_right", 35), ("both", 30), ("release_both", 60),
          *((name, 35) for name in contact_levels), ("release_contact", 35), *((name, 35) for name in gaze_angles)]
controls = ["eyeBlink", "browRaiseIn", "eyeCheekRaise", "mouthCornerPull"]
samples = []
contact_reference = {}
face_anim = None
phase_index = 0
frame = 0
started = time.monotonic()


def packet(side):
    values = [0.0] * len(face_names)
    active = [s for s in ("Left", "Right") if side in (s.lower(), "both")]
    for s in active:
        values[face_names.index("mouthSmile" + s)] = 0.8
        values[face_names.index("cheekSquint" + s)] = 0.6
    values[face_names.index("browInnerUp")] = float(bool(active))
    if side in contact_levels:
        # Hold the aperture actuator saturated and keep the jaw fixed across all three poses.
        values[face_names.index("mouthClose")] = 1.
        values[face_names.index("jawOpen")] = .10
    if side == "gaze_wide":
        for eye in ("Left", "Right"):
            values[face_names.index("eyeWide" + eye)] = 1.
    directions = [unreal.Vector(0., math.sin(math.radians(a)), math.cos(math.radians(a)))
                  for a in gaze_angles.get(side, (0., 0.))]
    closed = side == "gaze_closed"
    return unreal.BioFramePacket(l2_face=values, l3_organs=unreal.BioFrameOrgans(
        left_eye_dir=directions[0], right_eye_dir=directions[1],
        upper_lid_l=float(closed or "Left" in active), upper_lid_r=float(closed or "Right" in active),
        blink_pulse=float(closed or bool(active)), bilabial_seal=contact_levels.get(side, 0.), pupil_mm=3.4))


def check_gaze_fit(phase):
    result = {}
    for side, angle in zip(("L", "R"), gaze_angles[phase]):
        for stem, tonic, per_degree in (("eyeLowerLidUp", .80, .025), ("eyeRelax", .06, .010)):
            # This portrait caps non-blink expression curves at .82 after mixing.
            expected = max(0., min(.82, tonic + angle * per_degree))
            if phase in ("gaze_closed", "gaze_wide"):
                expected = 0.
            name = stem + side
            result[name] = float(face_anim.get_curve_value("CTRL_expressions_" + name))
            if abs(result[name] - expected) > .008:
                raise AssertionError(f"{phase}: {name} = {result[name]:.4f}, expected {expected:.4f}")
    return result


def check_contact_height(phase):
    mesh = face_anim.get_owning_component()
    head = mesh.get_socket_transform("head", unreal.RelativeTransformSpace.RTS_WORLD)
    # Head-local +X is vertical on the studio portrait. Both points use the same head transform.
    bones = ("FACIAL_C_LipUpper", "FACIAL_C_LipLower", "FACIAL_C_TeethLower")
    heights = {name: 10. * unreal.MathLibrary.inverse_transform_location(head, mesh.get_socket_location(name)).x
               for name in bones}
    if phase == "contact_reference":
        contact_reference.update(heights)
    drop = [contact_reference[name] - heights[name] for name in bones]
    if phase == "contact_press":
        upper, lower, incisor = drop
        if min(upper, lower) < .35 or abs(upper-lower) > .12 or abs(incisor) > .03:
            raise AssertionError(f"Expected both lips to descend together over the fixed incisor, got {drop} mm")
    if phase == "contact_return" and max(abs(value) for value in drop) > .04:
        raise AssertionError(f"Lip contact height did not return to reference: {drop} mm")
    return heights


def finish(error=None):
    result = {"passed": error is None, "map": "L_BioFrameStudio", "samples": samples}
    if error:
        result["error"] = error
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf8")
    unreal.unregister_slate_post_tick_callback(callback)
    level.editor_request_end_play()
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def tick(_dt):
    global face_anim, phase_index, frame
    try:
        if time.monotonic() - started > 240:
            raise RuntimeError("Timed out waiting for the face or its curve samples")
        if face_anim is None:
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
            for bridge in (a for a in actors if isinstance(a, unreal.BioFrameLiveLinkBridgeActor)):
                bridge.set_actor_tick_enabled(False)
            mesh.set_anim_instance_class(None)
            mesh.set_anim_instance_class(unreal.BioFrameAnimInstance)
            face_anim = mesh.get_anim_instance()
            face_anim.set_editor_property("drive_face_curves", True)
            face_anim.set_editor_property("ocular_lids_active", True)
            face_anim.set_editor_property("live_link_subject_name", unreal.LiveLinkSubjectName(name="FaceReleaseCheck"))
        phase, duration = phases[phase_index]
        if frame in (5, 12, duration):
            values = {c + s: float(face_anim.get_curve_value("CTRL_expressions_" + c + s))
                      for c in controls for s in ("L", "R")}
            samples.append({"phase": phase, "frame": frame, "values": values})
            if frame == duration:
                if phase in contact_levels:
                    samples[-1]["head_local_height_mm"] = check_contact_height(phase)
                if phase in gaze_angles:
                    samples[-1]["gaze_fit"] = check_gaze_fit(phase)
                if phase == "release_contact" and abs(face_anim.get_curve_value("CTRL_expressions_mouthDown")) > .001:
                    raise AssertionError("Mouth height control did not release at rest")
                for c in controls:
                    for s in ("L", "R"):
                        active = phase in ("left", "right", "both") and (
                            c == "browRaiseIn" or phase == "both" or phase[0] == s.lower())
                        active = active or (phase == "gaze_closed" and c == "eyeBlink")
                        value = values[c + s]
                        if (active and value < 0.12) or (not active and abs(value) > 0.001):
                            raise AssertionError(f"{phase}: {c + s} = {value} (active={active})")
                phase_index += 1
                frame = 0
                if phase_index == len(phases):
                    finish()
                    return
                phase = phases[phase_index][0]
        face_anim.apply_bio_frame_packet(packet(phase))
        frame += 1
    except Exception:
        finish(traceback.format_exc())


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
unreal.SystemLibrary.execute_console_command(editor.get_editor_world(), "t.IdleWhenNotForeground 0")
unreal.SystemLibrary.execute_console_command(editor.get_editor_world(), "t.MaxFPS 30")
callback = unreal.register_slate_post_tick_callback(tick)
level.editor_request_begin_play()
