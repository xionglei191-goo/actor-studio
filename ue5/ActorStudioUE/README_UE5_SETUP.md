# ActorStudioUE — Windows 11 + RTX 4070 UE5.6+ Installation & Pixel Streaming 2 Runbook

This runbook covers end-to-end setup, C++ plugin compilation, asset/shader staging, and Pixel Streaming 2 launch for **ActorStudioUE** (`BioFrame v1` Mainline 1) on Windows 11 Pro with an NVIDIA GeForce RTX 4070 (12 GB VRAM).

---

## 0. Local Machine Boundaries & Disk Allocation (Read First)

- **GPU**: NVIDIA GeForce RTX 4070 (`12,282 MiB` VRAM, CUDA `13.3`).
- **Disk Space Constraint**: Drive `C:\` has only **~30 GB free** (`30.25 GB` verified). Visual Studio + Windows SDK + Unreal Engine 5.6+ + MetaHuman assets require **120–180 GB**.
  - **CRITICAL**: Install Visual Studio, Windows SDK, .NET SDK, Epic Games Launcher cache/vault, and Unreal Engine 5.6+ onto **`F:\`** (`~431 GB` free), NOT `C:\`.
- **Manual Interactive Gate**: Epic Games Launcher sign-in and MetaHuman Creator download require interactive browser/launcher login (`LOGIN_REQUIRED`) and cannot be headless-automated.
- **Ten24 License Boundary**: Raw Ten24 scans and `assets/private/ten24-head/runtime/v8/identity-fitted-head.glb` carry a **personal non-commercial R&D license** (`assets/private/ten24-head/README.md`). Stage all Ten24 meshes/textures strictly under **`ue5/ActorStudioUE/Content/PrivateTen24/`** and never commit or redistribute them.

---

## 1. Install Visual Studio C++, Windows SDK & .NET SDK onto `F:\`

1. Download the Visual Studio 2022 (17.10+) or Visual Studio 2026 Installer.
2. Under **Installation locations** in the VS Installer, change **all three paths** off `C:\`:
   - **Visual Studio IDE**: `F:\VS2022\IDE`
   - **Download cache**: `F:\VS2022\Cache`
   - **Shared components, tools, and SDKs**: `F:\VS2022\Shared`
3. Select these **Workloads**:
   - **Desktop development with C++**
   - **Game development with C++**
4. Under **Individual components**, verify these are checked:
   - **MSVC v143 - VS 2022 C++ x64/arm64 build tools (Latest)**
   - **Windows 11 SDK (10.0.22621.0 or newer)** — includes `dxc.exe` / `fxc.exe`
   - **.NET 8.0 SDK (x64)** (required by UnrealBuildTool)
   - **C++ CMake tools for Windows**
5. Verify toolchain from PowerShell after installation:
   ```powershell
   where.exe cl msbuild dxc dotnet
   ```

---

## 2. Install Epic Games Launcher & Unreal Engine 5.6+ onto `F:\`

1. Install **Epic Games Launcher** to `F:\Epic Games\Launcher` (and set Vault Cache path in Launcher Settings -> Edit Vault Cache Location to `F:\EpicVaultCache`).
2. Sign in manually to your Epic Games account.
3. Install **Unreal Engine 5.6** (or newer 5.6+) to **`F:\UE_5.6`**:
   - In **Options**, enable:
     - **Engine Source** (optional, helpful for C++ debugging)
     - **Editor symbols for debugging** (optional)
     - **Target Platforms -> Windows**
     - **Starter Content / Templates** (optional)
4. Verify required built-in plugins exist in `ActorStudio.uproject` and UE 5.6:
   - `PixelStreaming2`
   - `LiveLink`
   - `RigLogic`
   - `MetaHuman`
   - `HairStrands` (Groom)
   - `Substrate`
   - `AppleARKitFaceSupport`
   - `WebSockets`
   - `Networking`
   - `PythonScriptPlugin` & `EditorScriptingUtilities`

---

## 3. Manual MetaHuman Sign-In & Ten24 `Content/PrivateTen24/` Isolation

1. Launch Unreal Editor (`F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor.exe`), open **Quixel Bridge / MetaHuman Creator** (or **Window -> Quixel Bridge**), and complete **manual Epic account sign-in**.
2. Download a base **MetaHuman** preset (for Mesh-to-MetaHuman and `IK_SMPLX_To_MetaHuman` rig alignment) into `Content/MetaHumans/DefaultBase/`.
3. **Ten24 East Asian Calibration Mesh Isolation**:
   - Copy or reference `F:\Digital human\actor-studio\assets\private\ten24-head\runtime\v8\identity-fitted-head.glb` (and optional raw `OBJ/Head.obj`, `FBX/*`, 8K displacement/albedo maps) **only** into:
     `F:\Digital human\actor-studio\ue5\ActorStudioUE\Content\PrivateTen24\`
   - Do NOT copy Ten24 raw textures or meshes into shared/public `Content/` folders or external repositories.
   - Verify `.gitignore` excludes `ue5/ActorStudioUE/Content/PrivateTen24/` if syncing to a remote.

---

## 4. Build the `BioFrameLiveLink` C++ Plugin

The `BioFrameLiveLink` plugin (`ue5/ActorStudioUE/Plugins/BioFrameLiveLink/`) receives `BioFrame v1` JSON frames over WebSocket (`ws://127.0.0.1:8764/api/bioframe`) and UDP (`127.0.0.1:9765`), converts glTF Y-up metres + `[x,y,z,w]` quaternions to UE5 left-handed Z-up cm (`FBioFrameCoordConvert`), and drives MetaHuman LiveLink + `MPC_BioFrameAffect` / `MPC_BioFrameOcular`.

1. Generate Visual Studio project files:
   ```powershell
   & "F:\UE_5.6\Engine\Binaries\DotNET\UnrealBuildTool\UnrealBuildTool.exe" `
     -projectfiles -project="F:\Digital human\actor-studio\ue5\ActorStudioUE\ActorStudio.uproject" `
     -game -rocket -progress
   ```
2. Build **Development Editor (Win64)**:
   ```powershell
   & "F:\UE_5.6\Engine\Build\BatchFiles\Build.bat" `
     ActorStudioEditor Win64 Development `
     -Project="F:\Digital human\actor-studio\ue5\ActorStudioUE\ActorStudio.uproject" `
     -WaitMutex -FromMsBuild
   ```
3. Confirm `ue5/ActorStudioUE/Plugins/BioFrameLiveLink/Binaries/Win64/UnrealEditor-BioFrameLiveLink.dll` builds cleanly with 0 errors.

---

## 5. Run UE5 Asset, Ocular Material, Scene & Tongue Rig Scripts

First, generate the offline ocular textures (`1024x160` iris structure/fiber/pigment, `32x168` Kubelka-Munk spectral LUT, `768x384` scleral atlas) from the project Python environment (works even before UE5 is opened):

```powershell
Set-Location "F:\Digital human\actor-studio"
& ".\.env\Scripts\python.exe" ue5\ActorStudioUE\scripts\build_ocular_material.py --generate-assets-only
```

Next, run the four editor automation scripts inside UE 5.6 Editor Python (`UnrealEditor-Cmd.exe` or UE5 Editor **Tools -> Execute Python Script**):

1. **Build Ocular & Substrate Skin Materials (`BioOcularEye.ush` / `BioSkinSubstrate.ush`)**:
   ```powershell
   & "F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" `
     "F:\Digital human\actor-studio\ue5\ActorStudioUE\ActorStudio.uproject" `
     -ExecutePythonScript="F:\Digital human\actor-studio\ue5\ActorStudioUE\scripts\build_ocular_material.py" `
     -unattended -nop4 -nosplash
   ```
2. **Import East Asian Mesh-to-MetaHuman & Groom Hair (`Content/PrivateTen24/`)**:
   ```powershell
   & "F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" `
     "F:\Digital human\actor-studio\ue5\ActorStudioUE\ActorStudio.uproject" `
     -ExecutePythonScript="F:\Digital human\actor-studio\ue5\ActorStudioUE\scripts\import_east_asian_metahuman.py" `
     -unattended -nop4 -nosplash
   ```
3. **Build Scanned-Grade Lumen Room & `85mm f/2.0` CineCamera**:
   ```powershell
   & "F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" `
     "F:\Digital human\actor-studio\ue5\ActorStudioUE\ActorStudio.uproject" `
     -ExecutePythonScript="F:\Digital human\actor-studio\ue5\ActorStudioUE\scripts\setup_scene.py" `
     -unattended -nop4 -nosplash
   ```
4. **Configure 4-DOF Hydrostatic Tongue & Bilabial Seal ControlRig Mapping**:
   ```powershell
   & "F:\UE_5.6\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" `
     "F:\Digital human\actor-studio\ue5\ActorStudioUE\ActorStudio.uproject" `
     -ExecutePythonScript="F:\Digital human\actor-studio\ue5\ActorStudioUE\scripts\setup_tongue_rig.py" `
     -unattended -nop4 -nosplash
   ```

Inside the UE5 Editor:
- Open `Content/Maps/L_BioFrameStudio`.
- Complete the interactive **Mesh to MetaHuman** conversion step on the staged `Content/PrivateTen24/` East Asian head if using Epic's cloud MetaHuman identity solver, then assign `M_BioOcularEye` and `M_BioSkinSubstrate` to the MetaHuman eye and face slots.

---

## 6. RTX 4070 12 GB VRAM Budget & Python `BioFrame v1` Backend

Before launching UE5 Lumen + Pixel Streaming 2 NVENC on RTX 4070 (`12,282 MiB` VRAM):

1. Check GPU memory with `nvidia-smi`. If `LiveTalking-OpenAI` (`:8010`) and `Qwen3-TTS` (`:8743`) are both resident (~10 GB combined), **stop redundant GPU services (`:8010` / `:8743`)** or switch to single-instance TTS so UE5 has **>= 5.5–6.5 GB free VRAM** (alongside `r.Streaming.PoolSize=2500`).
2. Start the `actor-studio` Python `BioFrame v1` backend (`:8764` HTTP/WS + `:9765` UDP):
   ```powershell
   Set-Location "F:\Digital human\actor-studio"
   & ".\.env\Scripts\python.exe" -m runtime.serve
   ```

---

## 7. Launch Pixel Streaming 2 & Connect Desktop / Mobile Browsers

Use `ue5/ActorStudioUE/scripts/launch_ps2.ps1` (or wrapper `launch_pixel_streaming.ps1`):

- **Dry-run validation (checks VRAM, `:8010`/`:8743` contention, and prints full UE5 CLI)**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ue5\ActorStudioUE\scripts\launch_ps2.ps1 -Preset desktop -StartSignalling -DryRun
  ```
- **Desktop Preset (`1920x1080`, `4000–8000 kbps` H.264 NVENC, port `8888`)**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ue5\ActorStudioUE\scripts\launch_ps2.ps1 -Preset desktop -StartSignalling -SignallingPort 8888
  ```
- **Mobile Preset (`720x1280`, `2000–4000 kbps` H.264 NVENC, port `8888`)**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ue5\ActorStudioUE\scripts\launch_ps2.ps1 -Preset mobile -StartSignalling -SignallingPort 8888
  ```

### Connecting Desktop & Mobile Browsers
1. **Desktop browser**: Open `http://127.0.0.1:8764/?view=detail` and switch **`#render-mode`** from `threejs` to **`ue5-ps2`**.
   - Click anywhere on the streamed `#ps2-video` viewport to send normalized `(u, v)` spatial attention clicks over the `cirrus` DataChannel and `POST /api/attention`.
2. **Mobile browser (same LAN / Wi-Fi)**: Open `http://<PC-LAN-IP>:8764/?view=detail` (ensure Windows Firewall allows TCP `8764`, TCP `8888`, and WebRTC UDP ports), switch `#render-mode` to **`ue5-ps2`**, and tap `#ps2-video` to trigger spatial attention.

---

## 8. Pre-Flight & Automated Verification Commands

Run these checks from `F:\Digital human\actor-studio` even when UE5 is not yet installed:

```powershell
# 1. Static & numerical parity check for BioOcularEye.ush & BioSkinSubstrate.ush
& ".\.env\Scripts\python.exe" tools\check-hlsl-ocular.py

# 2. UE5 project, INI, BioFrameLiveLink C++ & retargeting config check
& ".\.env\Scripts\python.exe" tools\check-ue5-project.py

# 3. Playwright Chrome WebRTC loopback desktop + mobile check for web/pixel-streaming.js
node tools\check-ps2-web.mjs

# 4. Dry-run PowerShell launcher check
powershell -ExecutionPolicy Bypass -File .\ue5\ActorStudioUE\scripts\launch_ps2.ps1 -Preset desktop -StartSignalling -DryRun
powershell -ExecutionPolicy Bypass -File .\ue5\ActorStudioUE\scripts\launch_pixel_streaming.ps1 -Preset mobile -DryRun
```
