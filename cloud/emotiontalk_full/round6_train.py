"""Full-parameter, paired experiment on real timed versus actor-average sadness targets."""

import fcntl
import hashlib
import json
from pathlib import Path
import time

import torch

import bootstrap as b
import round2_contrast as prior
import round5_train as historical
import round6_supervision as loss
import trainer as t


STAGE = b.RUN / "round6-trajectories"
LOCAL = b.LOCAL / "round6"
TRIALS = (("trace",8173), ("mean",8173), ("trace",8174), ("mean",8174))
QC = "5477eaafae94c40a9d41023133f8046eabd90413dd2f88bc0e6dae7ca9b5b55c"
PLAN = "912fa03d8a525ef51004046cc602ddcc22544fcd76430181c2ec8462e69d937d"
PANEL = "de9c697aff675cad37ff7110b57497cee9fb1c3ced2a91c5212eb54d7a8a80f8"


def state(phase, key=None):
    t.write_json(STAGE/"queue.json",dict(state=phase,arm=key,updated=time.time(),gpu=torch.cuda.get_device_name()))


def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    guard = (LOCAL/"training.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (STAGE/"trained.json").is_file():
        return
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    scripts = Path(__file__).parent
    if b.digest(scripts/"registered.md") != PLAN or b.digest(scripts/"voices.json") != PANEL:
        raise ValueError("Registration or external voice panel differs")
    state("verifying_trajectories")
    rows, qc = t.restore_tracks()
    train = [r for r in rows if r["role"] == "train_full"]
    dev = [r for r in rows if r["role"] == "dev_select"]
    if (len(train),len(dev),qc) != (11640,598,QC):
        raise ValueError("Cohorts differ from registration")
    for field in ("speaker","group","script_sha256"):
        if {r[field] for r in train if r[field]} & {r[field] for r in dev if r[field]}:
            raise ValueError("Train/development overlap in "+field)
    state("computing_actor_targets")
    targets, support = prior.actor_targets(train)
    train_sad, dev_sad = loss.SadExamples(train), loss.SadExamples(dev)
    if len(dev_sad.static) != 2:
        raise ValueError("Development evaluation requires both held-out actors")
    t.write_json(STAGE/"target-support.json",dict(general=support,train=train_sad.support,dev=dev_sad.support))
    ck = torch.load(t.fit.BASE,map_location="cpu",weights_only=True)
    teacher = t.fit.load_model(ck).to(device).requires_grad_(False).eval()
    projector = t.fit.FaceProjector(t.V10PerformanceEngine(), t.CHANNELS).to(device).requires_grad_(False).eval()
    scales = t.protection_scale(teacher,train,device,False)
    signature = dict(plan=PLAN,panel=PANEL,controller=b.digest(Path(__file__)),objective=b.digest(Path(loss.__file__)),
                     coverage=b.digest(Path(historical.__file__)),trainer=b.digest(Path(t.__file__)),prior=b.digest(Path(prior.__file__)),
                     qc=QC,base=b.digest(t.fit.BASE),epochs=12,trials=[list(x) for x in TRIALS],train=len(train),
                     dev=len(dev),parameters=17070343)
    if (STAGE/"plan.json").is_file() and t.read_json(STAGE/"plan.json") != signature:
        raise ValueError("Another release already owns these checkpoints")
    t.write_json(STAGE/"plan.json",signature)
    sealed = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    defaults = t.CONFIG.copy()
    trials, exports, sadness = {}, {}, {}
    for arm, seed in TRIALS:
        key = f"{arm}-{seed}"
        work = STAGE/key
        t.RUN,t.OUTPUT = work,work/"trials"
        t.CONFIG = dict(defaults,min_epochs=12,max_epochs=12,round6_arm=arm,round6_signature=sealed)
        t.update = loss.objective(arm,targets,train_sad,device)
        state("training",key)
        result = t.training_trial("full",seed,"full",train,dev,364,qc,ck,teacher,projector,scales,device,False)
        folder = historical.coverage(train,result,work,seed)
        state("exporting",key)
        receipt, assessment = work/"export.json", work/"sadness-dev.json"
        if not (receipt.is_file() and assessment.is_file()):
            best = result["best"]
            weight = b.stage_file(folder/best["file"],LOCAL/(key+"-best.pt"),best["sha256"])
            net = t.fit.load_model(torch.load(weight,map_location="cpu",weights_only=True)).to(device).eval()
            metric = loss.evaluate_sadness(net,projector,dev_sad,train_sad.scale,device)
            t.write_json(assessment,dict(arm=arm,seed=seed,best_sha256=best["sha256"],**metric))
            export = t.export_checked(net.cpu(),ck,work/"export","full")
            t.write_json(receipt,dict(registered_arm=arm,seed=seed,best=best,export=export))
            del net
        trials[key],exports[key],sadness[key] = result,t.read_json(receipt),t.read_json(assessment)
        if (sadness[key]["best_sha256"] != result["best"]["sha256"]
                or exports[key]["best"] != result["best"]):
            raise ValueError("Model and held-out metrics refer to different checkpoints")
        if key == "trace-8173":
            t.write_json(STAGE/"candidate-export.json",exports[key])
    pairs = {}
    for seed in (8173,8174):
        trace,mean = (sadness[f"{arm}-{seed}"] for arm in ("trace","mean"))
        level = trace["level_mae"]/mean["level_mae"]
        motion = trace["motion_mae"]/mean["motion_mae"]
        pairs[str(seed)] = dict(level_ratio=level,motion_ratio=motion,passes=level<=.98 and motion<=1.02)
    t.write_json(STAGE/"trained.json",dict(signature=signature,trials=trials,exports=exports,paired_development=pairs,
                 steps=sum(r["steps"] for r in trials.values()),finished=time.time()))
    state("trained")


if __name__ == "__main__":
    main()
