"""Retrieve selected members of the official Ten24 personal-use sample by HTTP Range."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import zlib

import requests


ROOT = Path(__file__).resolve().parent
PRODUCT = "https://www.3dscanstore.com/blog/Free-3D-Head-Model"
LICENSE = "https://www.3dscanstore.com/terms-and-conditions-licensing"
ZIP = "https://samplescan.s3.us-west-2.amazonaws.com/3D_ScanStore_Free+Head.zip"
SELECTION = [
    "FBX/Head.fbx", "OBJ/Head.obj", "Blender/Blender Scene.blend", "FBX/Eye Wet.fbx",
    "FBX/Realtime Eyeball Left.fbx", "FBX/Realtime Eyeball Right.fbx",
    "FBX/Lens Left.fbx", "FBX/Lens Right.fbx", "FBX/Lashes.fbx", "FBX/Brows.fbx",
    *["Textures/JPG/Face/Face_" + n + ".jpg" for n in ["Albedo", "Normal", "Roughness", "Specular"]],
    "Textures/Displacement/Face_Displacement.tif",
    *["Textures/JPG/Eyes/Eyes_Balls_" + n + ".jpg" for n in ["Diffuse","Normals","Roughness","Spec","Height"]],
    "Textures/JPG/Eyes/Lens_Normal.jpg", "Textures/JPG/Masks/Eye_Wet.jpg",
    "Textures/JPG/Masks/Eyes_Balls_SSS_Mask.jpg", "Textures/JPG/Masks/Face_Details_Mask.jpg",
    "Textures/JPG/Masks/Face_Micro Normal.jpg", "Textures/JPG/Masks/Face_Scatter map.jpg",
]


def write_json(dest, value):
    temp = dest.with_name(dest.name + "." + str(os.getpid()) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def get_range(start, end, total, etag):
    response = requests.get(ZIP, headers={"Accept-Encoding":"identity", "If-Match":etag,
        "Range":f"bytes={start}-{end}"}, stream=True, timeout=(15, 90))
    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}" or response.headers.get("ETag") != etag:
        response.close()
        raise ValueError(f"Invalid or changed source for range {start}-{end}")
    return response


def read_index(total, etag):
    start = max(0, total-65557)
    with get_range(start, total-1, total, etag) as res:
        tail = res.content
    pos = tail.rfind(b"PK\x05\x06")
    assert pos >= 0
    sig, disk, first, on_disk, count, nbytes, at, comment = struct.unpack_from("<4s4H2IH",tail,pos)
    assert disk == first == 0 and on_disk == count
    if at >= start:
        data = tail[at-start:at-start+nbytes]
    else:
        with get_range(at, at+nbytes-1, total, etag) as res:
            data = res.content
    i, entries = 0, {}
    while i < len(data):
        f = struct.unpack_from("<4s6H3I5H2I", data, i)
        assert f[0] == b"PK\x01\x02"
        n, extra, comm = f[10:13]
        name = data[i+46:i+46+n].decode("utf-8" if f[3] & 0x800 else "cp437")
        assert name not in entries
        entries[name] = {"member":name,"zipCRC32":f"{f[7]:08x}","compressedBytes":f[8],
            "bytes":f[9],"compressionMethod":f[4],"localHeaderOffset":f[-1]}
        i += 46+n+extra+comm
    assert len(entries) == count
    write_json(ROOT/"archive-index.json", {"source":ZIP,"sourceBytes":total,"sourceETag":etag,
        "entries":list(entries.values()),"centralDirectoryOffset":at,"centralDirectoryBytes":nbytes,
        "centralDirectorySHA256":hashlib.sha256(data).hexdigest()})
    return entries


def verified_file(file, info):
    if not file.exists() or file.stat().st_size != info["bytes"]:
        return None
    h, crc = hashlib.sha256(), 0
    with file.open("rb") as source:
        for piece in iter(lambda:source.read(1<<20), b""):
            h.update(piece)
            crc = zlib.crc32(piece, crc)
    return h.hexdigest() if f"{crc:08x}" == info["zipCRC32"] else None


def retrieve(info, total, etag):
    name, offset = info["member"], info["localHeaderOffset"]
    file = ROOT.joinpath(*name.split("/"))
    sha = verified_file(file, info)
    if sha is not None:
        print("VERIFIED", name, flush=True)
        return {**info,"sha256":sha}
    file.parent.mkdir(parents=True,exist_ok=True)
    temp = file.with_name(file.name + "." + str(os.getpid()) + ".part")
    for attempt in range(3):
        try:
            with get_range(offset,offset+29,total,etag) as res:
                f = struct.unpack("<4s5H3I2H", res.content)
            assert f[0] == b"PK\x03\x04" and f[3] == info["compressionMethod"] and not f[2] & 1
            header = f[-2]+f[-1]
            first = offset+30
            last = first+header+info["compressedBytes"]-1
            with get_range(first, last, total, etag) as res, temp.open("wb") as target:
                prefix = res.raw.read(header)
                assert prefix[:f[-2]].decode("utf-8" if f[2] & 0x800 else "cp437") == name
                decoder = zlib.decompressobj(-15) if f[3] == 8 else None
                assert f[3] in (0,8)
                h,crc,length,compressed = hashlib.sha256(),0,0,0
                def emit(piece):
                    nonlocal crc,length
                    target.write(piece)
                    h.update(piece)
                    crc = zlib.crc32(piece, crc)
                    length += len(piece)
                for chunk in iter(lambda:res.raw.read(1<<20),b""):
                    compressed += len(chunk)
                    emit(decoder.decompress(chunk) if decoder else chunk)
                if decoder:
                    emit(decoder.flush())
                    assert decoder.eof and not decoder.unused_data
                if compressed != info["compressedBytes"] or length != info["bytes"] or f"{crc:08x}" != info["zipCRC32"]:
                    raise ValueError("ZIP member verification failed: " + name)
            temp.replace(file)
            print("READY", name, length, h.hexdigest(), flush=True)
            return {**info,"sha256":h.hexdigest()}
        except Exception:
            if temp.exists():
                temp.unlink()
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def main():
    probe = requests.head(ZIP,headers={"Accept-Encoding":"identity"},timeout=20)
    probe.raise_for_status()
    total, etag = int(probe.headers["Content-Length"]),probe.headers["ETag"]
    entries = read_index(total,etag)
    assert all(name in entries for name in SELECTION)
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda name:retrieve(entries[name],total,etag),SELECTION))
    write_json(ROOT/"source-manifest.json", {
        "retrievedUtc":stamp(),"publisher":"Ten24 / 3D Scan Store","productPage":PRODUCT,
        "licenseURL":LICENSE,"scope":"Private local noncommercial personal digital-character research and rendering.",
        "sourceURL":ZIP,"sourceETag":etag,"sourceLastModified":probe.headers.get("Last-Modified"),
        "sourceArchiveBytes":total,"centralDirectoryFile":"archive-index.json",
        "licenseEvidence":"legal/license-sources.json","geometryInspection":"source-geometry.json",
        "archiveSHA256":"Not computed: only selected byte ranges were requested. S3 multipart ETag is not a whole-file SHA.",
        "verification":"Every uncompressed original is verified against its exact ZIP length and CRC32, hashed with SHA-256, and written under its original member path.",
        "uncompressedSelectedBytes":sum(x["bytes"] for x in files),
        "compressedSelectedBytes":sum(x["compressedBytes"] for x in files),
        "selectedOriginals":files,
    })


if __name__ == "__main__":
    main()
