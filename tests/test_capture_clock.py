"""Check image and pose ownership on the post-tick recording clock."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from tools.solo_performance_study.stage import encode_recording, render_performance, sequence_phases


class CaptureClockTests(unittest.TestCase):
    def test_movie_rejects_a_different_audio_track_or_an_existing_film(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            take = p / "reactive"
            take.mkdir()
            (take / "frames.json").write_text("[{}, {}, {}]")
            voice = p / "dialogue.wav"
            sf.write(voice, np.zeros(1200), 24000)
            sha = hashlib.sha256(voice.read_bytes()).hexdigest()
            (p / "timeline.json").write_text(json.dumps(dict(fps=60, audio_sha256=sha)))
            sf.write(voice, np.full(1200, .1), 24000)
            with self.assertRaises(ValueError):
                render_performance(p, "reactive")
            (take / "performance.mp4").write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                render_performance(p, "reactive")
            self.assertEqual((take / "performance.mp4").read_bytes(), b"keep")

    def test_a_last_half_frame_is_required_before_encoding(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            voice = p / "dialogue.wav"
            sf.write(voice, np.zeros(1200), 24000)
            (p / "result.json").write_text(json.dumps(dict(images=1, error=None, readback=[[0]])))
            (p / "00000.bmp").touch()
            with self.assertRaises(ValueError):
                encode_recording(p, voice, p / "film.mp4")
            self.assertFalse((p / "film.mp4").exists())

    def test_empty_and_single_frame(self):
        self.assertEqual(list(sequence_phases(0)), [])
        self.assertEqual(list(sequence_phases(1)), [
            (0, None, None), (None, 0, None), (None, None, 0)
        ])

    def test_readback_belongs_to_submitted_command(self):
        for n in (2, 3, 30, 3421):
            queued = submitted = None
            received = []
            for incoming, capture, readback in sequence_phases(n):
                self.assertEqual(readback, queued)
                self.assertEqual(capture, submitted)
                if readback is not None:
                    received.append(readback)
                queued, submitted = capture, incoming
            self.assertIsNone(submitted)
            self.assertIsNone(queued)
            self.assertEqual(received, list(range(n)))
