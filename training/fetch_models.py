"""Fetch selected public assets from immutable revisions, with SHA-256 verification."""
import argparse
import hashlib
import json
from pathlib import Path

import requests

ROOT=Path(__file__).resolve().parents[1]
BGE="7999e1d3359715c523056ef9478215996d62a620"
CAVFA="c1f6d1008b4f119dafff2e29b57c751396e3151e"
CAVFA_HASH="6b07b348e102d48e10aabb814a6e9c1bbd9c31afb724b913bb516653f19b4d6f"
DIALOGUE_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
DIALOGUE_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
DIALOGUE_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"


def digest(file):
    with file.open("rb") as reader:return hashlib.file_digest(reader,"sha256").hexdigest()


def download(url,path,sha):
    if path.is_file() and digest(path)==sha:return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".part")
    if tmp.exists() and digest(tmp)==sha:tmp.replace(path);return
    existing=tmp.stat().st_size if tmp.exists() else 0
    with requests.get(url,headers={"Range":f"bytes={existing}-"} if existing else {},
                      stream=True,timeout=(20,90)) as result:
        if result.status_code==416 and tmp.exists():
            tmp.unlink();return download(url,path,sha)
        result.raise_for_status()
        append=result.status_code==206 and result.headers.get("Content-Range","").startswith(f"bytes {existing}-")
        if result.status_code==206 and not append:raise IOError("Unverified byte range")
        with tmp.open("ab" if append else "wb") as dest:
            for block in result.iter_content(2**20):dest.write(block)
    if digest(tmp)!=sha:raise IOError("Invalid SHA-256: "+str(tmp))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--with-captures", action="store_true")
    mode.add_argument("--dialogue-only", action="store_true", help="Get just the optional local reply model")
    a = p.parse_args()
    if a.dialogue_only:
        url = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/{DIALOGUE_REVISION}/"
        download(url + "LICENSE", ROOT / "licenses/Qwen2.5-1.5B-Instruct.txt",
                 "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e")
        download(url + DIALOGUE_FILE, ROOT / ".cache/dialogue" / DIALOGUE_FILE, DIALOGUE_SHA)
        return
    from huggingface_hub import snapshot_download
    folder=ROOT/".cache/bge-small-zh"
    snapshot_download("BAAI/bge-small-zh-v1.5",revision=BGE,local_dir=folder,
                      allow_patterns=["config.json","model.safetensors","vocab.txt","tokenizer*.json","special_tokens_map.json"])
    if digest(folder/"model.safetensors")!="354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026":
        raise IOError("Invalid semantic encoder")
    if a.with_captures:
        download("https://huggingface.co/datasets/TianshunHan/3D-CAVFA/resolve/"+CAVFA+"/3D-CAVFA.zip",
                 ROOT/".cache/3D-CAVFA.zip",CAVFA_HASH)


if __name__=="__main__":main()
