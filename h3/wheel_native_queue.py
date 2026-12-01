"""Replay eligible teacher takes as soon as their three separate neutral references arrive."""

import subprocess
import time

from h3 import affect_replay as replay
from h3.affect_pilot import read, save
from h3.wheel_review import WORK, panel, verify_native_setup


def main():
    rows=panel()
    verify_native_setup()
    inputs=WORK/"input/records"
    receipts=WORK/"native-receipts"
    receipts.mkdir(exist_ok=True)
    owned_stage=False
    stage_ready=False
    previous=None
    try:
        while True:
            available=[r for r in rows if (inputs/r["id"]/"verified.json").is_file()]
            neutral=[r for r in available if r["emotion"]=="neutral"]
            refs={(r["actor"],r["line"]) for r in neutral}
            ready=[r for r in available if all((r["actor"],n) in refs for n in range(4) if n!=r["line"])]
            to_prepare=[r for r in ready if not (receipts/(r["ue_code"]+".json")).is_file()]
            if to_prepare:
                for r in to_prepare:
                    folder=inputs/r["id"]
                    if not (folder/"audio.wav").is_file():
                        replay.ff("-i",folder/"movie.mp4","-map","0:a:0","-ac","1","-ar","24000","-c:a","pcm_s16le",folder/"audio.wav")
                replay.prepare_packets(rows=to_prepare,reference_rows=neutral,work=WORK,import_root=inputs.parent,
                                       calibration_dir=replay.WORK/"calibration-frames")
                packet_report=read(WORK/"retarget-checks.json")
                save(receipts/"camera.json",packet_report["calibration"])
                for record in packet_report["records"]:
                    save(receipts/(record["ue_code"]+".json"),record,immutable=True)
            jobs=[WORK/"jobs"/(r["ue_code"]+".json") for r in ready
                  if not (WORK/"blind/ue"/(r["ue_code"]+".mp4")).is_file()]
            if jobs:
                if not stage_ready:
                    starter=replay.ROOT/"tools/solo_performance_study/start_stage.ps1"
                    observed=subprocess.run(["powershell.exe","-NoProfile","-File",str(starter),
                                             "-Study","h3-affect-round8-20261130"],
                                            cwd=replay.ROOT,text=True,capture_output=True,check=True)
                    # When a matching editor was already running, the shared helper returns a ProcessId table.
                    owned_stage=observed.stdout.strip().isdecimal()
                    stage_ready=True
                    verify_native_setup()
                    ready_by=time.monotonic()+180
                    while True:
                        try:
                            replay.stage.call(replay.RIG,"import unreal; unreal.log('Wheel teacher capture ready')",
                                              multicast_port=27766,command_port=27776)
                            break
                        except RuntimeError:
                            if time.monotonic()>ready_by:
                                raise
                replay.render(work=WORK,jobs=jobs)
            done=sum((WORK/"blind/ue"/(r["ue_code"]+".mp4")).is_file() for r in rows)
            observation=(len(available),len(ready),done)
            if previous!=observation or done==72:
                save(WORK/"native-progress.json",dict(verified_teachers=len(available),eligible_for_replay=len(ready),
                                                      rendered=done,utc=time.time()))
                print("Available / eligible / rendered",*observation,flush=True)
                previous=observation
            if done==72:
                records=[read(receipts/(r["ue_code"]+".json")) for r in rows]
                save(WORK/"retarget-checks.json",dict(calibration=read(receipts/"camera.json"),records=records))
                verify_native_setup()
                break
            progress=WORK/"current.json"
            if progress.is_file() and read(progress).get("terminal") and read(progress).get("completed",0)<72:
                raise RuntimeError("The teacher requires attention")
            time.sleep(45)
    finally:
        if owned_stage:
            replay.stage.call(replay.RIG,
                "import unreal; w=next(w for w in unreal.ObjectIterator(unreal.World) if w.get_path_name()=='/Game/Maps/L_BioFrameStudio.L_BioFrameStudio'); unreal.SystemLibrary.execute_console_command(w,'quit')",
                multicast_port=27766,command_port=27776)


if __name__=="__main__":
    main()
