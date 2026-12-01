"""Run the camera on a private Unreal game instance, using a dedicated project and command port."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def private_project():
    from training.v10_capture_affect.data import CACHE
    frozen = os.environ.get("V10_PRIVATE_REVIEW_STAGE")
    if not frozen:
        return (CACHE / "ue/ActorStudioUE").resolve()
    path = Path(frozen).resolve()
    if not (path / "ActorStudio.uproject").is_file() or not (path.parent / "hashes.json").is_file():
        raise ValueError("Frozen private stage or its manifest is missing")
    return path


def record(job, destination, expected_project):
    import unreal as ue

    observed = Path(ue.Paths.convert_relative_path_to_full(ue.Paths.project_dir())).resolve()
    assert observed == Path(expected_project).resolve()
    spec = json.loads(Path(job).read_text(encoding="utf8"))
    preset = spec["settings"].get("preset")
    if preset == "portrait-800x560-noraytracing" and "-noraytracing" not in ue.SystemLibrary.get_command_line().lower():
        raise ValueError("Private review stage launched with a different rendering configuration")
    output = Path(destination)
    output.mkdir(exist_ok=True, parents=True)
    world = next(
        w
        for w in ue.ObjectIterator(ue.World)
        if w.get_path_name() == "/Game/Maps/L_BioFrameStudio.L_BioFrameStudio"
    )
    actors = {a.get_actor_label(): a for a in ue.GameplayStatics.get_all_actors_of_class(world, ue.Actor)}
    bridge = actors["BioFrame_LiveLinkBridge"]
    camera = actors["CineCamera_BioFrame85mm"]
    assert ue.GameplayStatics.get_player_controller(world, 0).get_view_target() == camera
    mesh = [
        actors["BioActor_MHC_" + part].get_component_by_class(ue.SkeletalMeshComponent)
        for part in ("Body", "Face")
    ]
    anims = [m.get_anim_instance() for m in mesh]
    assert all(anims)
    pos = ue.Vector(154.3, 0.0, 138.3)
    rot = ue.MathLibrary.find_look_at_rotation(pos, ue.Vector(13.3, 0.0, 136.8))
    camera.set_actor_location_and_rotation(pos, rot, False, True)
    lens = camera.get_cine_camera_component()
    focus = lens.get_editor_property("focus_settings")
    focus.manual_focus_distance = 141.0
    lens.set_editor_property("focus_settings", focus)

    def console(command):
        ue.SystemLibrary.execute_console_command(world, command)

    console("t.OverrideFPS 30")
    console("DisableAllScreenMessages")
    console("r.MotionBlurQuality 0")
    bridge.set_actor_tick_enabled(False)
    stages = {
        n: getattr(ue.BioFrameStage, n.upper()) for n in ("listening", "speaking", "pre_speech", "post_speech")
    }

    def packet(raw):
        organs = dict(raw["l3_organs"])
        for key in ("gaze_target_mm", "gaze_target_world", "left_eye_dir", "right_eye_dir"):
            organs[key] = ue.Vector(*organs[key])
        t = organs["tongue"]
        organs["tongue"] = ue.BioFrameTongue(
            tongue_drop=t["tongueDrop"],
            tongue_tip_up=t["tongueTipUp"],
            tongue_blade_arch=t["tongueBladeArch"],
            tongue_back_retract=t["tongueBackRetract"],
        )
        clock = dict(raw["clock"], stage=stages[raw["clock"]["stage"]], utterance_id="blind-review")
        return ue.BioFramePacket(
            version=raw["version"],
            seq=raw["seq"],
            timestamp_ms=raw["timestamp_ms"],
            clock=ue.BioFrameClock(**clock),
            l0_affect=ue.BioFrameAffect(**{k: v for k, v in raw["l0_affect"].items() if k != "breath_volume"}),
            l1_body={k: ue.Quat(*q) for k, q in raw["l1_body"].items()},
            l2_face=raw["l2_face"],
            l3_organs=ue.BioFrameOrgans(**organs),
        )

    items = spec["samples"]
    requested = set(spec["settings"]["images"])
    progress = {"index": 0, "tick": 0, "started": time.monotonic()}
    progress["last_write"] = progress["started"]
    rows = []

    def finish(error=None):
        bridge.set_actor_tick_enabled(True)
        ue.unregister_slate_post_tick_callback(progress["handle"])
        hashes = {str(k): v for k, v in dict(view="front", resolution=[800, 560], eye_focus_cm=141.0).items()}
        if preset:
            hashes["preset"] = preset
        (output / "result.json").write_text(
            json.dumps(dict(error=error, images=len(rows), rows=rows, camera=hashes)), encoding="utf8"
        )

    def step(_):
        try:
            i = progress["index"]
            if i >= len(items):
                finish()
                return
            label = items[i]["label"]
            path = output / (label + ".png")
            tick = progress["tick"]
            now = time.monotonic()
            stalled = now - progress["last_write"] > 120
            exceeded = now - progress["started"] > max(120.0, len(items) * 1.2)
            timeout = stalled if spec["settings"].get("wait_for_active_capture") else exceeded
            if timeout:
                raise TimeoutError("Capture timed out at " + label)
            if tick == 0:
                p = packet(items[i]["packet"])
                for a in anims:
                    a.apply_bio_frame_packet(p)
                if label in requested:
                    progress["tick"] = 1
                else:
                    progress["index"] += 1
            elif tick == 1:
                # Sample deformed bone locations after a game tick with the selected packet.
                q = ue.RelativeTransformSpace.RTS_COMPONENT
                body = mesh[1]

                def point(name):
                    v = body.get_socket_transform(name, q).translation
                    return [v.x, v.y, v.z]

                upper, lower = [point("FACIAL_C_Lip" + n) for n in ("Upper", "Lower")]
                rows.append(dict(label=label, upper=upper, lower=lower))
                console('Shot -nosuffix filename="' + path.as_posix() + '"')
                progress["tick"] = 2
            elif path.is_file():
                progress.update(index=i + 1, tick=0, last_write=time.monotonic())
                if len(rows) % 90 == 0:
                    (output / "count.txt").write_text(str(len(rows)), encoding="ascii")
        except Exception:
            finish(traceback.format_exc())

    progress["handle"] = ue.register_slate_post_tick_callback(step)


def command(private, source):
    from remote_execution import RemoteExecution, RemoteExecutionConfig

    cfg = RemoteExecutionConfig()
    cfg.multicast_group_endpoint = ("239.0.0.1", 19766)
    cfg.command_endpoint = ("127.0.0.1", 19776)
    remote = RemoteExecution(cfg)
    remote.start()
    try:
        for _ in range(40):
            eligible = [n for n in remote.remote_nodes if Path(n["project_root"]).resolve() == private]
            if len(eligible) == 1:
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("Private Unreal instance unavailable")
        remote.open_command_connection(eligible[0]["node_id"])
        reply = remote.run_command(source)
        if not reply["success"]:
            raise RuntimeError(reply.get("result"))
        return reply.get("result")
    finally:
        remote.stop()


def main():
    from training.v10_capture_affect.data import CACHE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "render", "quit"))
    args = parser.parse_args()
    sys.path.insert(0, "F:/Epic Games/UE_5.8/Engine/Plugins/Experimental/PythonScriptPlugin/Content/Python")
    private = private_project()
    root = CACHE / "review"
    if args.action == "probe":
        print(command(private, "import unreal; print(unreal.Paths.project_dir())"))
    elif args.action == "quit":
        print(
            command(
                private,
                "import unreal; w=next(i for i in unreal.ObjectIterator(unreal.World) if i.get_path_name()=='/Game/Maps/L_BioFrameStudio.L_BioFrameStudio'); unreal.SystemLibrary.execute_console_command(w,'quit')",
            )
        )
    else:
        job = root / "stage-job.json"
        dest = root / ("frames-" + hashlib.sha256(job.read_bytes()).hexdigest()[:10])
        if dest.exists() and not (dest / "result.json").is_file():
            dest = dest.with_name(dest.name + "-" + str(int(time.time())))
        elif (dest / "result.json").is_file() and json.loads((dest / "result.json").read_text())["error"]:
            dest = dest.with_name(dest.name + "-" + str(int(time.time())))
        (root / "last-render.txt").write_text(str(dest), encoding="utf8")
        if not (dest / "result.json").is_file():
            file = str(Path(__file__).resolve())
            source = f"import pathlib; scope={{'__name__':'private_camera'}}; exec(compile(pathlib.Path({file!r}).read_bytes(),{file!r},'exec'),scope); scope['record']({str(job)!r},{str(dest)!r},{str(private)!r})"
            command(private, source)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
