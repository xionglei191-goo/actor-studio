"""Resolve optional standalone bundles or serve the same entry as browser modules."""
from functools import lru_cache
from hashlib import sha256
import json

ENTRY_NAMES = {"studio", "eye-lab", "head-stage-v6", "head-study"}


# File metadata in the cache keys lets a running server pick up a new build.
@lru_cache(maxsize=8)
def _read_entry(path, modified):
    return json.loads(path.read_text(encoding="utf-8"))


def entry_info(web, name):
    path = web / "vendor" / (name + ".json")
    try:
        return _read_entry(path, path.stat().st_mtime_ns)
    except FileNotFoundError:
        return {}


@lru_cache(maxsize=8)
def _digest(path, modified, size):
    return sha256(path.read_bytes()).hexdigest()


def browser_filename(web, filename):
    if not filename.endswith(".bundle.js"):
        return filename
    name = filename.removesuffix(".bundle.js")
    if name not in ENTRY_NAMES:
        return filename
    bundle = web / filename
    source = name + ".js"
    try:
        stat = bundle.stat()
        expected = entry_info(web, name).get("sha256")
        if not expected or not (web / source).is_file():
            return filename
        if _digest(bundle, stat.st_mtime_ns, stat.st_size) == expected:
            return filename
    except FileNotFoundError:
        pass
    return source
