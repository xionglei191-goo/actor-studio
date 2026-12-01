"""Alias/wrapper delegating Lumen studio room creation to setup_scene.py."""
from __future__ import annotations

try:
    from .setup_scene import (  # type: ignore[import-not-found]
        CAMERA_CONFIG,
        MAP_ASSET_PATH,
        MPC_AFFECT_PATH,
        MPC_OCULAR_PATH,
        SCAN_V6_LIGHTS_GLTF_MM,
        get_scene_manifest,
        setup_scene,
    )
except ImportError:
    from setup_scene import (  # type: ignore[no-redef]
        CAMERA_CONFIG,
        MAP_ASSET_PATH,
        MPC_AFFECT_PATH,
        MPC_OCULAR_PATH,
        SCAN_V6_LIGHTS_GLTF_MM,
        get_scene_manifest,
        setup_scene,
    )


def setup_lumen_room():
    return setup_scene()


if __name__ == "__main__":
    setup_lumen_room()
