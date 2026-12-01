"""Incremental PCM from the studio's local Qwen3-TTS runtime."""
import ctypes as ct
import os
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock, Thread
from weakref import finalize

import numpy as np


_Cancel = ct.CFUNCTYPE(ct.c_bool, ct.c_void_p)
_Output = ct.CFUNCTYPE(ct.c_bool, ct.POINTER(ct.c_float), ct.c_int, ct.c_void_p)


class NativeVoice:
    rate = 24000
    seconds_per_token = 1 / 12.5

    def __init__(self, directory, device=None):
        directory = Path(directory).resolve()
        talker = directory / "qwen-talker-1.7b-customvoice-Q8_0.gguf"
        codec = directory / "qwen-tokenizer-12hz-BF16.gguf"
        for path in (talker, codec):
            if not path.is_file():
                raise FileNotFoundError(path)
        self._dll_paths = []
        cuda = os.environ.get("CUDA_PATH")
        if cuda:
            for path in (Path(cuda) / "bin" / "x64", Path(cuda) / "bin"):
                if path.is_dir():
                    self._dll_paths.append(os.add_dll_directory(str(path)))
        cpu_library = directory / "studio-voice-cpu.dll"
        automatic = device is None and cpu_library.is_file()
        if automatic:
            # This Windows release has real sm_89 kernels. Let other devices use
            # the same weights on the CPU without starting an incompatible kernel.
            import torch
            device = "CUDA0" if torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (8, 9) else "CPU"
        self.device = device or "auto"
        library = cpu_library if device == "CPU" and cpu_library.is_file() else directory / "studio-voice.dll"
        try:
            self._lib = ct.CDLL(str(library))
        except OSError as exc:
            # A machine with the right GPU may lack the CUDA toolkit DLLs.
            if not automatic or library == cpu_library or getattr(exc, "winerror", None) != 126:
                raise
            self._lib = ct.CDLL(str(cpu_library))
            device = self.device = "CPU"
        self._lib.studio_voice_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p]
        self._lib.studio_voice_open.restype = ct.c_void_p
        self._lib.studio_voice_speak.argtypes = [
            ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_int64, ct.c_int, _Cancel, _Output,
        ]
        self._lib.studio_voice_speak.restype = ct.c_int
        self._lib.qt_last_error.argtypes = []
        self._lib.qt_last_error.restype = ct.c_char_p
        self._lib.qt_free.argtypes = [ct.c_void_p]
        self._lib.qt_free.restype = None
        self._lock = Lock()
        self._handle = self._lib.studio_voice_open(
            os.fsencode(talker), os.fsencode(codec), device.encode("ascii") if device else None)
        if not self._handle:
            raise RuntimeError(self._error("Failed to open the speech model"))
        self._release = finalize(self, self._lib.qt_free, self._handle)

    def _error(self, default):
        message = self._lib.qt_last_error()
        return message.decode("utf-8", errors="replace") if message else default

    def close(self):
        with self._lock:
            self._release()
            self._handle = None

    def stream(self, text, instruction, seed, token_limit, cancelled=None):
        chunks = SimpleQueue()
        done = object()
        stop = Event()

        def stopped():
            return stop.is_set() or (cancelled is not None and cancelled.is_set())

        should_stop = _Cancel(lambda _: stopped())

        @_Output
        def accept(samples, count, _):
            if stopped():
                return False
            try:
                # The codec owns the pointer until this callback returns.
                chunks.put(np.ctypeslib.as_array(samples, shape=(count,)).copy())
            except Exception as exc:
                chunks.put(exc)
                stop.set()
                return False
            return True

        def synthesize():
            try:
                with self._lock:
                    if self._handle is None:
                        raise RuntimeError("The speech model is closed")
                    if stopped():
                        return
                    status = self._lib.studio_voice_speak(
                        self._handle, text.encode("utf-8"), instruction.encode("utf-8"),
                        seed, token_limit, should_stop, accept)
                    if status and not (status == -5 and stopped()):
                        raise RuntimeError(self._error(f"Speech synthesis failed ({status})"))
            except Exception as exc:
                chunks.put(exc)
            finally:
                chunks.put(done)

        if stopped():
            return
        producer = Thread(target=synthesize, name="studio-voice", daemon=True)
        producer.start()
        try:
            while True:
                value = chunks.get()
                if isinstance(value, Exception):
                    raise value
                if value is done or stopped():
                    break
                yield value, self.rate
        finally:
            stop.set()
            producer.join()
