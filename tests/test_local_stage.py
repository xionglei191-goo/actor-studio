"""Exercise the existing-service and owned-stage boundaries without opening a device."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from runtime import launch


class StageTests(unittest.IsolatedAsyncioTestCase):
    async def test_reuse_an_existing_workbench(self):
        with (patch.object(launch, "port_busy", return_value=True),
              patch.object(launch, "active", return_value=True),
              patch.object(launch.webbrowser, "open") as browser,
              patch.object(launch.subprocess, "Popen") as start):
            await launch.main()
        browser.assert_called_once_with(launch.BASE)
        start.assert_not_called()

    async def test_occupied_player_does_not_start_or_stop_anything(self):
        with (patch.object(launch, "port_busy", side_effect=lambda port: port == 8888),
              patch.object(launch.subprocess, "Popen") as start,
              self.assertRaisesRegex(RuntimeError, "8888")):
            await launch.main(True)
        start.assert_not_called()

    async def test_early_exit_unwinds_only_owned_processes(self):
        signal, game = MagicMock(), MagicMock()
        signal.poll.return_value = None
        game.poll.return_value = 1
        with (patch.object(launch, "port_busy", side_effect=lambda port: port == 8764),
              patch.object(launch, "active", return_value=True),
              patch.object(launch, "stage_commands", return_value=(["node"], ["engine"])),
              patch.dict(launch.os.environ, {"SPEECH_KEY": "test-secret"}),
              patch.object(launch.subprocess, "Popen", side_effect=[signal, game]) as start,
              patch.object(launch.webbrowser, "open") as browser,
              self.assertRaisesRegex(RuntimeError, "提前退出")):
            await launch.main(True)
        browser.assert_not_called()
        signal.terminate.assert_called_once()
        game.terminate.assert_not_called()
        for call in start.call_args_list:
            self.assertNotIn("SPEECH_KEY", call.kwargs["env"])

    def test_stage_settings_preserve_output_size_and_loopback(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "engine path"
            editor = engine / "Binaries/Win64/UnrealEditor.exe"
            lib = engine / "Plugins/Media/PixelStreaming2/Resources/WebServers/Signalling"
            for target in (editor, lib / "dist/cjs/pixelstreamingsignalling.js"):
                target.parent.mkdir(parents=True)
                target.touch()
            with (patch.dict(launch.os.environ, {"ACTOR_UE_EDITOR": str(editor)}),
                  patch.object(launch.shutil, "which", return_value="node")):
                signal, game = launch.stage_commands(Path(d) / "ready")
            self.assertEqual(signal[2], lib)
            self.assertIn("-ResX=1920", game)
            self.assertIn("-ResY=1080", game)
            self.assertIn("-PixelStreamingURL=ws://127.0.0.1:8889", game)
            self.assertIn("-PixelStreamingWebRTCFps=30", game)
            self.assertIn("UdpBindAddress=127.0.0.1", " ".join(map(str, game)))
            startup = next(x for x in game if str(x).startswith("-ini:Engine:"))
            for setting in ("r.Shadow.Virtual.MaxPhysicalPages=1536",
                            "r.LumenScene.SurfaceCache.AtlasSize=2048", "r.Streaming.PoolSize=1100"):
                self.assertIn(setting, startup)
