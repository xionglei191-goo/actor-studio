# UE5 Flagship Setup & Pixel Streaming 2 Guide

The complete Windows 11 + RTX 4070 Unreal Engine 5.6+ setup, plugin build, shader/rig automation, and Pixel Streaming 2 runbook lives at:

- **[`ue5/ActorStudioUE/README_UE5_SETUP.md`](./ActorStudioUE/README_UE5_SETUP.md)**

## Quick Summary

1. **Install onto `F:\` (NOT `C:\`)**: `C:\` has only ~30 GB free; install Visual Studio 2022/2026 C++ (`Desktop` + `Game development with C++`, Windows 11 SDK with `dxc.exe`, `.NET 8 SDK`), Epic Games Launcher, and **UE 5.6+** onto **`F:\`**.
2. **Manual Epic / MetaHuman Login & Ten24 Isolation**: Sign in manually inside Quixel Bridge / MetaHuman Creator; keep all Ten24 East Asian calibration assets (`assets/private/ten24-head/runtime/v8/identity-fitted-head.glb` & raw scans) strictly isolated under `ue5/ActorStudioUE/Content/PrivateTen24/` (personal non-commercial R&D only).
3. **Build `BioFrameLiveLink` C++ Plugin**: Generate VS files for `ue5/ActorStudioUE/ActorStudio.uproject` and build `ActorStudioEditor Win64 Development`.
4. **Run UE5 Python Automation Scripts in Order**:
   - `ue5/ActorStudioUE/scripts/build_ocular_material.py`
   - `ue5/ActorStudioUE/scripts/import_east_asian_metahuman.py`
   - `ue5/ActorStudioUE/scripts/setup_scene.py` (creates `/Game/Maps/L_BioFrameStudio`)
   - `ue5/ActorStudioUE/scripts/setup_tongue_rig.py`
5. **RTX 4070 12 GB VRAM & Launch**: Stop redundant GPU services (`:8010` / `:8743`) if VRAM headroom is below 5.5 GB, start `python -m runtime.serve`, then launch Pixel Streaming 2:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\ue5\ActorStudioUE\scripts\launch_ps2.ps1 -Preset desktop -StartSignalling
   ```
   Connect desktop or mobile browsers to `:8764/?view=detail` and switch `#render-mode` to `ue5-ps2`.
