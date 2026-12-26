"""Run the workbench, optionally with the local 1080p conversation stage."""
import argparse
import asyncio
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import webbrowser
from contextlib import ExitStack
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
BASE = f"http://{HOST}:8764"


def active():
    try:
        with requests.Session() as local:
            local.trust_env = False
            info = local.get(BASE + "/api/meta", timeout=1, allow_redirects=False).json()
        return info.get("application") == "actor-studio" and "models" in info
    except (requests.RequestException, ValueError, AttributeError):
        return False


def port_busy(port):
    with socket.socket() as probe:
        probe.settimeout(.35)
        return probe.connect_ex((HOST, port)) == 0


def stage_commands(ready):
    editor = Path(os.environ.get("ACTOR_UE_EDITOR", "F:/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe"))
    project = ROOT / "ue5/ActorStudioUE/ActorStudio.uproject"
    node = shutil.which("node")
    if not node or not editor.is_file() or not project.is_file():
        raise FileNotFoundError("语音实景需要 Node.js、UE 和工程文件。可设置 ACTOR_UE_EDITOR 指向 UnrealEditor.exe。")
    library = editor.resolve().parents[2] / "Plugins/Media/PixelStreaming2/Resources/WebServers/Signalling"
    if not (library / "dist/cjs/pixelstreamingsignalling.js").is_file():
        raise FileNotFoundError(f"请先准备 UE 的 Pixel Streaming 信令库。缺少 {library}")
    signal = [node, ROOT / "runtime/local-signal.cjs", library, ready]
    game = [
        editor, project, "/Game/Maps/L_BioFrameStudio", "-game", "-RenderOffScreen", "-ForceRes",
        "-ResX=1920", "-ResY=1080", "-NoSound", "-Unattended", "-NoSplash", "-NoP4",
        "-PixelStreamingURL=ws://127.0.0.1:8889", "-PixelStreamingEncoderCodec=H264",
        "-PixelStreamingEncoderMinBitrate=4000000", "-PixelStreamingEncoderTargetBitrate=6000000",
        "-PixelStreamingEncoderMaxBitrate=8000000", "-PixelStreamingWebRTCFps=30",
        "-DisableAllScreenMessages",
        "-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False,"
        "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRemoteExecution=False,"
        "[/Script/BioFrameLiveLink.BioFrameSettings]:UdpBindAddress=127.0.0.1,"
        # Budget the caches before opening the map. A late console change
        # can leave the larger startup allocations competing with speech.
        "[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1100,"
        "[/Script/Engine.RendererSettings]:r.Shadow.Virtual.MaxPhysicalPages=1536,"
        "[/Script/Engine.RendererSettings]:r.LumenScene.SurfaceCache.AtlasSize=2048",
        "-ExecCmds=t.IdleWhenNotForeground 0,t.MaxFPS 30,r.Streaming.PoolSize 1100,"
        "r.ScreenPercentage 75,r.TSR.History.ScreenPercentage 100",
    ]
    return signal, game


def stop_owned(child):
    if child.stdin:
        child.stdin.close()
    if child.poll() is None:
        child.terminate()
        child.wait(timeout=8)


async def main(conversation=False):
    with ExitStack() as stack:
        children = []

        def spawn(command, pipe=False):
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("SPEECH_KEY", "LLAMA_"))}
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE if pipe else subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            stack.callback(stop_owned, child)
            children.append(child)

        if conversation:
            for port in (8888, 8889):
                if port_busy(port):
                    raise RuntimeError(f"端口 {port} 已占用。已有实景时可直接打开 {BASE}/?render=ue5&conversation=1")
            ready = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "ready"
            signal, game = stage_commands(ready)

        server = task = None
        if port_busy(8764):
            if not active():
                raise RuntimeError("8764 端口已有其他程序在使用。")
        else:
            if conversation:
                os.environ["ACTOR_BIOFRAME_UDP_PORT"] = "0"
                os.environ.setdefault("OMP_NUM_THREADS", "3")
                os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
                os.environ.setdefault("ACTOR_REPLY_DEVICE", "stage")
                if os.name != "nt":
                    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            import uvicorn
            sys.path.insert(0, str(ROOT))
            # A reset browser socket on Windows can leave wait_closed() pending.
            # Always allow the owning launcher to release the stage and GPU.
            server = uvicorn.Server(uvicorn.Config("runtime.serve:app", host=HOST, port=8764,
                                                   access_log=False, timeout_graceful_shutdown=8))
            task = asyncio.create_task(server.serve())

        try:
            if server:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("工作台未能启动。")
                    await asyncio.sleep(.1)
            url = BASE
            if conversation:
                print("正在载入本机语音和 UE 实景。按 Ctrl+C 结束本次启动的服务。", flush=True)
                spawn(signal, pipe=True)
                spawn(game)
                async with asyncio.timeout(150):
                    while not ready.is_file():
                        if any(p.poll() is not None for p in children):
                            raise RuntimeError("信令或 UE 已提前退出，请检查引擎和显存。")
                        if task and task.done():
                            return await task
                        await asyncio.sleep(.25)
                url += "/?render=ue5&conversation=1"
            print(url, flush=True)
            await asyncio.to_thread(webbrowser.open, url)
            if children:
                while all(p.poll() is None for p in children) and not (task and task.done()):
                    await asyncio.sleep(.4)
            elif task:
                await task
        finally:
            if task:
                server.should_exit = True
                await task


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversation", action="store_true", help="启动本机 UE 三维语音对话")
    try:
        asyncio.run(main(parser.parse_args().conversation))
    except KeyboardInterrupt:
        pass
