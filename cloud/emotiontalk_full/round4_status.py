"""Read this Colab worker and its persisted experiment receipts."""
from pathlib import Path
import json,os,subprocess,time,shutil
def r4state():
    b=Path('/content/emotiontalk-full')
    l=b/'round4';s=Path('/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round4-expression')
    def load(p):
        return json.loads(p.read_bytes()) if p.is_file() else {}
    queue=load(s/'queue.json')
    status={'time':time.time(),'queue':queue,'short':load(s/'short-tracks/progress.json'),'shards':len(list((b/'shards').glob('*.unpacked'))),'tarGB':round(sum(p.stat().st_size for p in b.glob('Multimodal.tar*') if p.is_file())/1e9,1),'diskFreeGB':round(shutil.disk_usage(b).free/1e9,1),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip(),'workers':{}}
    for f in l.glob('*.pid'):
        pid=f.read_text().strip(); proc=Path('/proc',pid,'cmdline')
        live=proc.is_file() and bool(proc.read_bytes())
        logfile=f.with_suffix('.log');log=logfile.read_bytes()[-450:].decode(errors='replace') if logfile.is_file() else ''
        status['workers'][f.stem]={'pid':pid,'live':live,'tail':log}
    status['progress']=load(s/str(queue.get('arm') or 'cue')/'train-progress.json')
    status['evaluation']=load(s/'assessment-progress.json')
    status['covered_arms']=[a for a in ('cue','timing','context-control','context-new') if (s/a/'coverage.json').is_file()]
    status['finished']={n:(s/n).is_file() for n in ('cue-export.json','trained.json','assessment.json')}
    return status
print('R4STATUS='+json.dumps(r4state()))
