"""Frame-locked capture of the production portrait in an independent UE game process."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback


def capture(job, destination, expected_project):
    import unreal as ue

    observed = Path(ue.Paths.convert_relative_path_to_full(ue.Paths.project_dir())).resolve()
    if observed != Path(expected_project).resolve():
        raise RuntimeError('Unexpected Unreal project')
    world = next(w for w in ue.ObjectIterator(ue.World)
                 if w.get_path_name() == '/Game/Maps/L_BioFrameStudio.L_BioFrameStudio')
    actors = {a.get_actor_label(): a for a in ue.GameplayStatics.get_all_actors_of_class(world, ue.Actor)}
    camera = actors['CineCamera_BioFrame85mm']
    if ue.GameplayStatics.get_player_controller(world, 0).get_view_target() != camera:
        raise RuntimeError('Production camera is not active')
    bridge = actors['BioFrame_LiveLinkBridge']
    bridge.set_actor_tick_enabled(False)
    meshes = [actors['BioActor_MHC_'+part].get_component_by_class(ue.SkeletalMeshComponent)
              for part in ('Body','Face')]
    anims = [m.get_anim_instance() for m in meshes]
    lens = camera.get_cine_camera_component()
    camera_record = dict(name=camera.get_actor_label(), lens_mm=lens.current_focal_length,
                         pose=str(camera.get_actor_transform()), meshes=[m.skeletal_mesh_asset.get_path_name() for m in meshes])
    for cmd in ('DisableAllScreenMessages','t.OverrideFPS 30','r.MotionBlurQuality 0','r.OneFrameThreadLag 0'):
        ue.SystemLibrary.execute_console_command(world, cmd)
    stages = {k:getattr(ue.BioFrameStage, k.upper()) for k in ('speaking','pre_speech','post_speech','listening')}

    def make(raw):
        org = dict(raw['l3_organs'])
        for name in ('left_eye_dir','right_eye_dir','gaze_target_world','gaze_target_mm'):
            org[name] = ue.Vector(*org[name])
        t = org['tongue']
        org['tongue'] = ue.BioFrameTongue(tongue_drop=t['tongueDrop'],tongue_tip_up=t['tongueTipUp'],
                                          tongue_blade_arch=t['tongueBladeArch'],tongue_back_retract=t['tongueBackRetract'])
        org['has_tongue_tip_height'] = 'tongue_tip_height_mm' in org
        clock = dict(raw['clock'], stage=stages[raw['clock']['stage']], utterance_id='solo-study')
        affect = {k:v for k,v in raw['l0_affect'].items() if k != 'breath_volume'}
        return ue.BioFramePacket(version=raw['version'], seq=raw['seq'], timestamp_ms=raw['timestamp_ms'],
            clock=ue.BioFrameClock(**clock), l0_affect=ue.BioFrameAffect(**affect),
            l1_body={k:ue.Quat(*q) for k,q in raw['l1_body'].items()}, l2_face=raw['l2_face'],
            l3_organs=ue.BioFrameOrgans(**org))

    dest = Path(destination)
    dest.mkdir(exist_ok=True, parents=True)
    raw = json.loads(Path(job).read_text(encoding='utf8'))
    jobs = [(r['tag'], make(r['p'])) for r in raw]
    state = dict(i=0, phase=0, hold=0, last=time.monotonic(), start=time.monotonic(), last_take=None)
    readings = []
    def finish(error=None):
        bridge.set_actor_tick_enabled(True)
        ue.unregister_slate_post_tick_callback(state['handle'])
        (dest/'result.json').write_text(json.dumps(dict(error=error, camera=camera_record, images=len(readings),
            seconds=time.monotonic()-state['start'], readback=readings)), encoding='utf8')

    def tick(dt):
        try:
            i = state['i']
            if i >= len(jobs):
                finish()
                return
            tag, packet = jobs[i]
            fn = dest/(tag+'.png')
            if time.monotonic()-state['last'] > 150:
                raise TimeoutError(tag)
            if state['phase'] == 0:
                for a in anims:
                    a.apply_bio_frame_packet(packet)
                group = tag.split('-')[0]
                state['hold'] = 24 if group != state['last_take'] else (6 if group=='cal' else 1)
                state['last_take'] = group
                state['phase'] = 1
            elif state['phase'] == 1 and state['hold'] > 1:
                state['hold'] -= 1
            elif state['phase'] == 1:
                face = meshes[1]
                lip = [face.get_socket_transform('FACIAL_C_Lip'+s, ue.RelativeTransformSpace.RTS_COMPONENT).translation
                       for s in ('Upper','Lower')]
                readings.append([tag, (lip[0] - lip[1]).length(),
                    anims[1].get_curve_value('CTRL_expressions_mouthCornerPullL'),
                    anims[1].get_curve_value('CTRL_expressions_browRaiseInL')])
                ue.SystemLibrary.execute_console_command(world, 'Shot -nosuffix filename="'+fn.as_posix()+'"')
                state['phase'] = 2
            elif fn.is_file():
                state.update(i=i+1, phase=0, last=time.monotonic())
                if i % 50 == 0:
                    (dest/'progress.txt').write_text(f'{i+1}/{len(jobs)} {tag}', encoding='ascii')
        except Exception:
            finish(traceback.format_exc())
    state['handle'] = ue.register_slate_post_tick_callback(tick)


def call(project, source, *, multicast_port=26766, command_port=26776):
    sys.path.insert(0, 'F:/Epic Games/UE_5.8/Engine/Plugins/Experimental/PythonScriptPlugin/Content/Python')
    from remote_execution import RemoteExecution, RemoteExecutionConfig
    cfg = RemoteExecutionConfig()
    cfg.multicast_group_endpoint = ('239.0.0.1', multicast_port)
    cfg.command_endpoint = ('127.0.0.1', command_port)
    remote = RemoteExecution(cfg)
    remote.start()
    try:
        for _ in range(100):
            nodes = [n for n in remote.remote_nodes if Path(n['project_root']).resolve() == project.resolve()]
            if len(nodes)==1:
                break
            time.sleep(.25)
        else:
            raise RuntimeError('Private stage unavailable')
        remote.open_command_connection(nodes[0]['node_id'])
        result = remote.run_command(source)
        if not result['success']:
            raise RuntimeError(result)
        return result['result']
    finally:
        remote.stop()


def calibration_job(path):
    from scipy.spatial.transform import Rotation
    import numpy as np
    from runtime.bioframe import BioFrame
    from tools.solo_performance_study.tracking import ROOT, FACE, read, write
    rest=read(ROOT/'web/neutral.json')
    neutral=Rotation.from_quat(rest['Head'])
    jobs=[]
    for key in ('neutral','xp','xm','yp','ym','zp','zm','bl','br','sl','sr','brow','jaw'):
        p=BioFrame().to_dict()
        p['l1_body']=dict(rest)
        if len(key)==2 and key[0] in 'xyz':
            delta=np.zeros(3)
            delta['xyz'.index(key[0])]=10 if key[1]=='p' else -10
            p['l1_body']['Head']=(Rotation.from_rotvec(delta,degrees=True)*neutral).as_quat().tolist()
        if key in ('bl','br'):
            p['l3_organs']['upper_lid_'+key[1]]=1.
        if key in ('sl','sr'):
            p['l2_face'][FACE.index('mouthSmile'+('Left' if key=='sl' else 'Right'))]=.85
        if key in ('brow','jaw'):
            name,value=('browInnerUp',.85) if key=='brow' else ('jawOpen',.70)
            p['l2_face'][FACE.index(name)]=value
        jobs.append(dict(tag='cal-'+key,p=p))
    write(path,jobs)


if __name__ == '__main__':
    from tools.solo_performance_study.tracking import WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='Job name, or quit to stop only this private stage')
    arg = parser.parse_args()
    project = WORK/'ue/ActorStudioUE'
    if arg.name == 'quit':
        print(call(project, "import unreal; w=next(w for w in unreal.ObjectIterator(unreal.World) if w.get_path_name()=='/Game/Maps/L_BioFrameStudio.L_BioFrameStudio'); unreal.SystemLibrary.execute_console_command(w, 'quit')"))
    else:
        src = str(Path(__file__).resolve())
        job, dest = WORK/(arg.name+'.json'), WORK/('frames-'+arg.name)
        if arg.name=='calibrate' and not job.exists():
            calibration_job(job)
        if dest.exists() and any(dest.glob('*.png')):
            raise RuntimeError('Job already captured or in progress: '+str(dest))
        cmd = f"import pathlib; env={{'__name__':'solo_stage'}}; exec(compile(pathlib.Path({src!r}).read_bytes(),{src!r},'exec'),env); env['capture']({str(job)!r},{str(dest)!r},{str(project)!r})"
        print(call(project, cmd), flush=True)
