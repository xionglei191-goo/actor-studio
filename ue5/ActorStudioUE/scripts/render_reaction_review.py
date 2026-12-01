from pathlib import Path
import json
import os
import time
import traceback
import unreal

root=Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())).parent.parent
run=Path(os.environ.get("ACTOR_REACTION_REVIEW_DIR", root/".cache/reaction-review"))
dest=run/"renders"
dest.mkdir(exist_ok=True)
takes=json.loads((run/"preview.json").read_text("utf8"))
jobs=[(i,side) for i,take in enumerate(takes) for side in take.get("modes", ("legacy","small","large"))]
sub=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
level=unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
state={"job":-1, "world":None, "finished":False}
started=time.monotonic()

def unpack(raw):
    organs=dict(raw["l3_organs"])
    organs["has_tongue_tip_height"] = "tongue_tip_height_mm" in organs
    for key in ("gaze_target_mm","gaze_target_world","left_eye_dir","right_eye_dir"):
        organs[key]=unreal.Vector(*organs[key])
    t=organs["tongue"]
    organs["tongue"]=unreal.BioFrameTongue(tongue_drop=t["tongueDrop"],tongue_tip_up=t["tongueTipUp"],tongue_blade_arch=t["tongueBladeArch"],tongue_back_retract=t["tongueBackRetract"])
    stages = {"listening":unreal.BioFrameStage.LISTENING, "speaking":unreal.BioFrameStage.SPEAKING, "post_speech":unreal.BioFrameStage.POST_SPEECH, "pre_speech":unreal.BioFrameStage.PRE_SPEECH}
    clock=dict(raw["clock"],stage=stages[raw["clock"]["stage"]])
    affect = dict(raw["l0_affect"])
    # The sender already applies breath volume to the body pose. UE reads nasal inhale separately.
    affect.pop("breath_volume", None)
    return unreal.BioFramePacket(version=raw["version"],seq=raw["seq"],timestamp_ms=raw["timestamp_ms"],clock=unreal.BioFrameClock(**clock),l0_affect=unreal.BioFrameAffect(**affect),l1_body={k:unreal.Quat(*q) for k,q in raw["l1_body"].items()},l2_face=raw["l2_face"],l3_organs=unreal.BioFrameOrgans(**organs))

def setup():
    w=sub.get_game_world()
    if not w: return False
    actors={a.get_actor_label():a for a in unreal.GameplayStatics.get_all_actors_of_class(w,unreal.Actor)}
    if not {"BioActor_MHC_Body","BioActor_MHC_Face","CineCamera_BioFrame85mm"}<=actors.keys(): return False
    meshes=[actors[k].get_component_by_class(unreal.SkeletalMeshComponent) for k in ("BioActor_MHC_Body","BioActor_MHC_Face")]
    if not all(m.get_anim_instance() for m in meshes): return False
    for a in actors.values():
        if isinstance(a,unreal.BioFrameLiveLinkBridgeActor): a.set_actor_tick_enabled(False)
    camera=actors["CineCamera_BioFrame85mm"]
    loc=unreal.Vector(132,0,141)
    target=unreal.Vector(9,0,137)
    camera.set_actor_location_and_rotation(loc,unreal.MathLibrary.find_look_at_rotation(loc,target),False,True)
    lens=camera.get_cine_camera_component()
    fb=lens.get_editor_property("filmback");fb.sensor_width=28;fb.sensor_height=28
    lens.set_editor_property("filmback",fb)
    lens.set_editor_property("current_focal_length",53)
    lens.set_editor_property("current_aperture",8)
    focus=lens.focus_settings;focus.manual_focus_distance=(loc-target).length();lens.focus_settings=focus
    unreal.GameplayStatics.get_player_controller(w,0).set_view_target_with_blend(camera,0)
    for cmd in ("t.IdleWhenNotForeground 0","t.OverrideFPS 30","r.OneFrameThreadLag 0","r.ScreenPercentage 100","r.HighResScreenshotDelay 0","r.MotionBlurQuality 0"):
        unreal.SystemLibrary.execute_console_command(w,cmd)
    state.update(world=w,meshes=meshes,config=[{k:m.get_anim_instance().get_editor_property(k) for k in ("drive_body_bones","drive_face_curves","mesh_faces_plus_y","ocular_lids_active","affect_mpc","ocular_mpc","portrait_body_stabilization")} for m in meshes])
    return True

def finish(error=None):
    if state["finished"]: return
    state["finished"]=True
    if error: (run/"render-error.txt").write_text(error,encoding="utf8")
    else: (run/"render-done.json").write_text(json.dumps({"jobs":jobs,"counts":[t["frame_count"] for t in takes],"runtime_s":time.monotonic()-started}),"utf8")
    unreal.unregister_slate_post_tick_callback(callback)
    level.editor_request_end_play()
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)

def next_take():
    state["job"]+=1
    if state["job"]>=len(jobs):
        finish()
        return
    i,side=jobs[state["job"]]
    controls=[unpack(x) for x in json.loads((run/f"take-{i}-{side}.json").read_text("utf8"))]
    anims=[]
    for m,properties in zip(state["meshes"],state["config"]):
        m.set_anim_instance_class(None);m.set_anim_instance_class(unreal.BioFrameAnimInstance)
        a=m.get_anim_instance()
        for k,v in properties.items(): a.set_editor_property(k,v)
        a.set_editor_property("live_link_subject_name",unreal.LiveLinkSubjectName(name="ConversationReview"))
        a.apply_bio_frame_packet(controls[0]);anims.append(a)
    state.update(anims=anims,controls=controls,idx=0,warm=36,pending=None,wait=0,readback=[])
    (run/"render-progress.txt").write_text(f"{i} {side}","utf8")

def tick(_dt):
    try:
        if time.monotonic()-started>1000: raise RuntimeError("Render timeout")
        if not state["world"]:
            if not setup(): return
            next_take()
            return
        i,side=jobs[state["job"]]
        if state["pending"] is not None:
            pending, final_path = state["pending"]
            if not pending.is_file():
                state["wait"]+=1
                if state["wait"]>150: raise RuntimeError(str(pending))
                return
            try:
                pending.replace(final_path)
            except PermissionError:
                state["wait"]+=1
                if state["wait"]>150: raise
                return
            state["readback"].append([float(state["anims"][1].get_curve_value("CTRL_expressions_"+n+s)) for n in ("mouthCornerPull","eyeCheekRaise") for s in ("L","R")])
            state["pending"]=None
            if state["idx"]==len(state["controls"]):
                (dest/f"{i}-{side}-curves.json").write_text(json.dumps(state["readback"]),"utf8")
                next_take()
                return
        if state["warm"]>0:
            state["warm"]-=1
            return
        k=state["idx"]
        for a in state["anims"]: a.apply_bio_frame_packet(state["controls"][k])
        state["idx"]+=1
        num=k-takes[i]["preroll_frames"]
        if num>=0:
            path=dest/f"{i}-{side}-{num:03d}.png"
            pending=dest/f"shot-{i}-{side}-{num:03d}-{int(started*1000)}.png"
            state.update(pending=(pending,path),wait=0)
            unreal.SystemLibrary.execute_console_command(state["world"],'Shot -nosuffix filename="'+pending.as_posix()+'"')
    except Exception:
        finish(traceback.format_exc())

unreal.EditorPythonScripting.set_keep_python_script_alive(True)
for cmd in ("t.IdleWhenNotForeground 0","t.MaxFPS 30"):
    unreal.SystemLibrary.execute_console_command(sub.get_editor_world(),cmd)
callback=unreal.register_slate_post_tick_callback(tick)
level.editor_request_begin_play()
