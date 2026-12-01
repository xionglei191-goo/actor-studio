"""Use the authors' word-level TextGrids to condition motion windows on the spoken passage."""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def annotate(rows, captures, folder):
    records={r["id"]:r for r in captures}
    for row in rows:
        if row["source"]!="BEAT":continue
        capture=records[Path(row["file"]).stem.removeprefix("beat_")]
        # Earlier BEAT .txt files can be gesture-event annotations. Only the word tier supplies speech.
        row["text"]="";row["segments"]=[]
        if "alignment" not in capture:continue
        grid=(folder/capture["alignment"]).read_text(encoding="utf-8-sig")
        tier=re.search(r'name\s*=\s*"words"(.*?)(?=\n\s*item\s*\[|\Z)',grid,re.S|re.I)
        if not tier:continue
        words=[(float(s),float(e),w.strip()) for s,e,w in re.findall(
            r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*"([^"]*)"',tier[1])
            if w.strip().lower() not in {"","sp","sil","spn","<unk>"}]
        join="" if row["language"]=="zh" else " "
        row["text"]=join.join(w for _,_,w in words)
        for start in range(0,row["frames"],180):
            n=min(180,row["frames"]-start)
            if n<15:continue
            a=start/30;b=(start+n)/30
            text=join.join(w for s,e,w in words if a<=(s+e)/2<b)
            history=join.join(w for s,e,w in words if a-12<=(s+e)/2<a)
            row["segments"].append({"offset":start,"frames":n,"text":text,"history":history})
    return rows


if __name__=="__main__":
    folder=ROOT/".cache/captures";path=ROOT/".cache/prepared/manifest.json"
    captures=json.loads((folder/"manifest.json").read_text(encoding="utf8"))["recordings"]
    manifest=json.loads(path.read_text(encoding="utf8"))
    annotate(manifest["recordings"],captures,folder)
    segments=sum(len(r.get("segments",[])) for r in manifest["recordings"])
    if segments<500:raise ValueError(f"Only {segments} timed speech windows found")
    temp=path.with_suffix(".aligned");temp.write_text(json.dumps(manifest,ensure_ascii=False),encoding="utf8");temp.replace(path)
    print("Timed six-second passages",segments,flush=True)
