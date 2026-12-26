"""Frame-locked capture of the production portrait in an independent UE game process."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback


def sequence_phases(count):
    """Indices of the new command, requested shot and completed pose per Slate tick.

    In the offscreen game the shot requested on the next callback captures
    the pose submitted here. The evaluated mesh can be queried on the callback
    after that. Drain both pending stages, including a single-frame take.
    """
    for tick in range(count + 2 if count else 0):
        yield (tick if tick < count else None,
               tick - 1 if 1 <= tick <= count else None,
               tick - 2 if tick >= 2 else None)


def capture(job, destination, expected_project, *, sequence=False, trace=False):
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
        clock = dict(raw['clock'], stage=stages[raw['clock']['stage']],
                     utterance_id=raw['clock'].get('utterance_id') or 'solo-study')
        affect = {k:v for k,v in raw['l0_affect'].items() if k != 'breath_volume'}
        return ue.BioFramePacket(version=raw['version'], seq=raw['seq'], timestamp_ms=raw['timestamp_ms'],
            clock=ue.BioFrameClock(**clock), l0_affect=ue.BioFrameAffect(**affect),
            l1_body={k:ue.Quat(*q) for k,q in raw['l1_body'].items()}, l2_face=raw['l2_face'],
            l3_organs=ue.BioFrameOrgans(**org))

    dest = Path(destination)
    dest.mkdir(exist_ok=True, parents=True)
    raw = json.loads(Path(job).read_text(encoding='utf8'))
    if sequence:
        if any(r['seq'] != i or abs(r['timestamp_ms'] - i * 1000 / 60) > .01
               for i, r in enumerate(raw)):
            raise ValueError('Expected an uninterrupted 60 Hz sequence')
        jobs = [(f'{i:05d}', r) for i, r in enumerate(raw[::2])]
    else:
        jobs = [(r['tag'], make(r['p'])) for r in raw]
    bridge.set_actor_tick_enabled(False)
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
    def read_pose(i):
        body, face = meshes
        curve = anims[1].get_curve_value
        row = [i, curve('CTRL_expressions_mouthCornerPullL'), curve('CTRL_expressions_browRaiseInL')]
        if trace:
            # Read the evaluated skeleton rather than the commanded pose.
            def rotations(mesh, names):
                return [[q.x, q.y, q.z, q.w] for q in
                        (mesh.get_socket_transform(name).rotation for name in names)]

            row.append(rotations(body, ('head', 'spine_05', 'clavicle_l', 'clavicle_r')))
            points = ('C_LipUpper', 'C_LipLower', 'L_LipCorner', 'R_LipCorner', 'L_Eye', 'R_Eye')
            row.append([[v.x, v.y, v.z] for v in
                        (face.get_socket_location('FACIAL_' + name) for name in points)])
            row.append([curve('CTRL_expressions_' + name) for name in
                        ('eyeBlinkL', 'jawOpen', 'eyeBlinkR', 'mouthCornerPullR', 'eyeSquintInnerL')])
            row.append(rotations(face, ('head', 'FACIAL_L_Eye', 'FACIAL_R_Eye')))
        return row

    phases = sequence_phases(len(jobs))

    def continuous_tick(dt):
        """Advance once per game frame; never settle each pose separately."""
        try:
            if not jobs:
                finish()
                return
            if state['hold'] < 30:
                packet = make(jobs[0][1])
                for anim in anims:
                    anim.apply_bio_frame_packet(packet)
                state['hold'] += 1
                return
            incoming, shot, i = next(phases)
            if i is not None:
                if not (dest/(jobs[i][0]+'.bmp')).is_file():
                    raise RuntimeError(f'Missing screen readback at {i}')
                readings.append(read_pose(i))
                if len(readings) == len(jobs):
                    finish()
                    return
                if i % 100 == 0:
                    (dest/'progress.txt').write_text(f'{i+1}/{len(jobs)}', encoding='ascii')
            if incoming is not None:
                packet = make(jobs[incoming][1])
                for anim in anims:
                    anim.apply_bio_frame_packet(packet)
            if shot is not None:
                path = dest/(jobs[shot][0]+'.bmp')
                ue.SystemLibrary.execute_console_command(world, 'Shot -nosuffix filename="'+path.as_posix()+'"')
        except Exception:
            finish(traceback.format_exc())

    state['handle'] = ue.register_slate_post_tick_callback(continuous_tick if sequence else tick)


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


def encode_recording(images, speech, output):
    """Encode the same clock used by capture. Reject incomplete or stale readbacks."""
    import imageio_ffmpeg
    import soundfile as sf
    import subprocess

    info = sf.info(speech)
    report = json.loads((images / 'result.json').read_bytes())
    frames = (info.frames + 799) // 800
    if (info.samplerate != 24000 or info.channels != 1 or info.frames % 400 or not frames
            or report['error'] or report['images'] != frames
            or len(report['readback']) != frames or len(list(images.glob('*.bmp'))) != frames):
        raise ValueError('Expected complete 30 fps readback and 24 kHz mono speech on the 60 Hz clock')
    for i, item in enumerate(report['readback']):
        frame = images / f'{i:05d}.bmp'
        if item[0] != i or not frame.is_file() or frame.stat().st_size != 6220854:
            raise ValueError(f'Incomplete or non-1080p capture at frame {i}')
    if output.exists():
        raise FileExistsError(output)
    ff = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-v', 'error', '-xerror']
    subprocess.run([*ff, '-n', '-framerate', '30', '-start_number', '0', '-i', str(images / '%05d.bmp'),
                    '-i', str(speech), '-map', '0:v', '-map', '1:a',
                    '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,'
                           'setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '13', '-threads', '7',
                    '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str(output)], check=True)
    subprocess.run([*ff, '-i', str(output), '-f', 'null', '-'], check=True)


def render_performance(folder, name):
    """A private offscreen game owns the bridge. Never attach to a live studio."""
    import hashlib
    import os
    import shutil
    import soundfile as sf
    import subprocess
    import tempfile
    import uuid

    root = Path(__file__).resolve().parents[2]
    project = root / 'ue5/ActorStudioUE'
    folder = folder.resolve()
    take = folder / name
    output = take / 'performance.mp4'
    job, speech = take / 'frames.json', folder / 'dialogue.wav'
    if output.exists():
        raise FileExistsError(output)
    if not job.is_file():
        raise FileNotFoundError(job)
    timeline = json.loads((folder / 'timeline.json').read_bytes())
    if (timeline['fps'] != 60 or sf.info(speech).frames != len(json.loads(job.read_bytes())) * 400
            or timeline['audio_sha256'] != hashlib.sha256(speech.read_bytes()).hexdigest()):
        raise ValueError('Dialogue audio and timeline do not match')
    frames = (sf.info(speech).frames + 799) // 800
    if shutil.disk_usage(take).free < frames * 6220854 + 2 * 1024**3:
        raise OSError('Insufficient room for temporary 1080p frames and the encoded film')
    engine = 'F:/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe'
    tag = uuid.uuid4().hex
    guard = ("import os, unreal as u, pathlib\n"
             f"if os.environ.get('BIOFRAME_CAPTURE') != {tag!r}: raise RuntimeError('Wrong game instance')\n"
             "w=next(w for w in u.ObjectIterator(u.World) if w.get_path_name() == "
             "'/Game/Maps/L_BioFrameStudio.L_BioFrameStudio')\n")
    def send(cmd):
        call(project, guard + cmd, multicast_port=6766, command_port=29674)

    with tempfile.TemporaryDirectory(dir=take, prefix='.frames-') as tmp:
        images = Path(tmp).resolve()
        if images.parent != take.resolve():
            raise RuntimeError('Unexpected capture path')
        args = [engine, str(project / 'ActorStudio.uproject'), '/Game/Maps/L_BioFrameStudio',
                '-game', '-RenderOffScreen', '-ResX=1920', '-ResY=1080', '-ForceRes', '-NoSound',
                '-Unattended', '-NoSplash', '-NoP4', '-DisableAllScreenMessages',
                '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False',
                '-ExecCmds=t.IdleWhenNotForeground 0,t.MaxFPS 30,r.Streaming.PoolSize 1550,Trace.Disable screenshot',
                '-abslog=' + str(take / 'render.log')]
        game = subprocess.Popen(args, env={**os.environ, 'BIOFRAME_CAPTURE': tag},
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        ready = False
        try:
            deadline = time.monotonic() + 120
            while game.poll() is None:
                try:
                    send("u.SystemLibrary.execute_console_command(w, 'r.ScreenPercentage 140')")
                    ready = True
                    break
                except RuntimeError as exc:
                    if time.monotonic() >= deadline or 'Wrong game instance' in str(exc):
                        raise
                    time.sleep(1)
            if not ready:
                raise RuntimeError('Game exited before recording. See render.log')
            src = str(Path(__file__).resolve())
            send("env={'__name__':'performance'}\n"
                 f"exec(compile(pathlib.Path({src!r}).read_bytes(), {src!r}, 'exec'), env)\n"
                 f"env['capture']({str(job)!r},{str(images)!r},{str(project)!r},sequence=True,trace=True)")
            report = images / 'result.json'
            last_count, last_change = -1, time.monotonic()
            while not report.is_file():
                if game.poll() is not None or time.monotonic() - last_change > 180:
                    raise RuntimeError(f'Interrupted at {last_count}/{frames}. See render.log')
                count = len(list(images.glob('*.bmp')))
                if count != last_count:
                    last_count, last_change = count, time.monotonic()
                time.sleep(1)
        finally:
            if game.poll() is None:
                try:
                    if ready:
                        send("u.SystemLibrary.execute_console_command(w, 'quit')")
                        game.wait(timeout=45)
                finally:
                    if game.poll() is None:
                        game.terminate()
                        game.wait(timeout=30)
        shutil.copyfile(report, take / 'capture.json')
        movie = images / 'performance.mp4'
        encode_recording(images, speech, movie)
        movie.rename(output)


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
