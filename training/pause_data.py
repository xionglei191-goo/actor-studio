"""Add independent natural dialogue dyads and align local head/shoulder kinematics with facial AUs."""
from concurrent.futures import ThreadPoolExecutor
import io
import json

import numpy as np
import requests

from runtime.rig import ROOT
from training import natural_listener_data as source
from training.train_reactions import write_json


CACHE = ROOT/".cache/listener-pause"
EVIDENCE = ROOT/"evidence/reactions"
# SMPL-H body_pose contains the 21 local joints after the root. These are not rig-space angles.
JOINTS = ("head","neck","upper_spine","left_collar","right_collar","left_upper_arm","right_upper_arm")
SMPL_IDS = (14,11,8,12,13,15,16)
# Six unused dyads remain in the publisher's test after excluding the earlier experiment.
# Reserve another ten unused publisher-train dyads by ID before reading audio or movement.
EXTRA = (("test",6),("dev",6),("train",30))


def body_for(row):
    target=CACHE/(row["scene"]+"-body.npz")
    manifest=target.with_suffix(".json")
    if target.is_file() and manifest.is_file():
        meta=json.loads(manifest.read_bytes())
        if meta["sha256"]==source.digest(target.read_bytes()):
            return meta
    poses,masks,urls=[],[],[]
    for actor in row["actors"]:
        key=row["scene"]+"_"+actor
        fields={}
        for kind in ("body_pose","is_valid"):
            url=f"{source.BASE}/{row['part']}/smplh/{kind}/{key}.npy"
            raw=source.remote(url)
            fields[kind]=np.load(io.BytesIO(raw),allow_pickle=False)
            urls.append(dict(actor=actor,feature=kind,url=url,sha256=source.digest(raw)))
        angles=fields["body_pose"]
        if angles.ndim!=3 or angles.shape[1:]!=(21,3):
            raise ValueError(f"Unexpected SMPL-H pose for {key}")
        start=round(row["offset_s"]*30)
        stop=start+round(row["seconds"]*30)
        pose=angles[start:stop,SMPL_IDS,:].astype("f")
        valid=fields["is_valid"].reshape(-1)[start:stop].astype(bool)
        if len(pose)!=stop-start or len(valid)!=len(pose):
            raise ValueError(f"Body and microphone clocks differ for {key}")
        poses.append(pose)
        masks.append(valid & np.isfinite(pose).all(axis=(1,2)))
    with target.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f,pose=poses,valid=masks)
    target.with_suffix(".part").replace(target)
    note=dict(sha256=source.digest(target.read_bytes()),sources=urls)
    write_json(manifest,note)
    return note


def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    previous=json.loads((source.CACHE/"manifest.json").read_bytes())
    index=source.remote(source.INDEX)
    if source.digest(index)!=previous["filelist_sha256"]:
        raise ValueError("Published recording index differs from the original split")
    fresh=source.pairs(index,EXTRA,excluded=previous["records"],seed="persistent listener v1 ")
    reserve={r["scene"] for r in fresh if r["part"]=="train"}
    reserve=set(sorted(reserve,key=lambda scene:source.digest(("sealed pause "+scene).encode()))[:10])
    selection=[dict(r,cohort="previous",split=r["part"]) for r in previous["records"]]
    selection.extend(dict(r,cohort="fresh",split="test" if r["scene"] in reserve else r["part"]) for r in fresh)
    write_json(CACHE/"split-before-fit.json",[{k:r[k] for k in ("scene","actors","part","split","cohort")} for r in selection])
    def get(row):
        try:
            data=source.fetch_pair(row)
            body=body_for(data)
        except requests.HTTPError as error:
            if error.response.status_code not in (403,404):
                raise
            return dict(scene=row["scene"],actors=row["actors"],cohort=row["cohort"],split=row["split"],
                        part=row["part"],omitted=error.response.status_code,url=error.response.url)
        print(row["cohort"],data["part"],data["scene"],flush=True)
        return dict(**{k:data[k] for k in ("scene","actors","part","seconds","offset_s","sha256","sources")},
                    cohort=row["cohort"],split=row["split"],body=body)
    with ThreadPoolExecutor(7) as pool:
        records=list(pool.map(get,selection))
    doc=dict(source="Seamless Interaction naturalistic, Meta",url="https://huggingface.co/datasets/facebook/seamless-interaction",
             license="CC BY-NC 4.0",revision=source.REV,filelist_sha256=previous["filelist_sha256"],
             split_unit="Publisher participant and session IDs, globally unique across all dyads",
             local_body_joints=JOINTS,planned_count=len(selection),records=[r for r in records if "body" in r],
             omitted=[r for r in records if "omitted" in r])
    write_json(CACHE/"manifest.json",doc)
    write_json(EVIDENCE/"listener-pause-sources.json",doc)


if __name__=="__main__":
    prepare()
