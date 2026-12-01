"""Measure the clock of original speech against visible mouth motion using the authors' SyncNet."""
import argparse
from fractions import Fraction
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def read_audio(wav):
    rate, samples = wavfile.read(wav)
    if samples.dtype != np.int16:
        raise ValueError(f'Expected 16-bit PCM in {wav}')
    samples = samples.astype(np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    ratio = Fraction(16000, rate)
    return resample_poly(samples, ratio.numerator, ratio.denominator)


def read_tiles(frame_count, fps, image_at, tracker=None):
    """Resample the picture clock to 25 Hz. Apply the SyncNet face framing with a tracked box."""
    if fps <= 0 or frame_count < 5:
        raise ValueError('Missing pictures or invalid frame rate')
    if tracker is not None:
        import mediapipe as mp
        anchors, boxes = [], []
        for i in np.unique(np.r_[np.arange(0, frame_count, max(1, round(fps*.32))), frame_count-1]):
            image = image_at(int(i))
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            found = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
            if len(found) != 1:
                continue
            h, w = image.shape[:2]
            points = np.array([(p.x*w, p.y*h) for p in found[0][:468]])
            lo, hi = points.min(axis=0), points.max(axis=0)
            anchors.append(i)
            boxes.append([*((lo+hi)*.5), max(hi-lo)*.5])
        if not boxes:
            raise ValueError('No single face in this take')
        boxes = np.array(boxes)

    indices = np.rint(np.arange(int(np.ceil(frame_count*25/fps)))*fps/25).astype(int).clip(0, frame_count-1)
    result = []
    for i in indices:
        image = image_at(int(i))
        if tracker is None:
            tile = cv2.resize(image, (224, 224))
        else:
            x, y, size = [np.interp(i, anchors, axis) for axis in boxes.T]
            # Original crop_scale=.4, with more context below the face than above.
            scale = 224 / (2.8*size)
            transform = np.array([[scale, 0., -(x-1.4*size)*scale], [0., scale, -(y-size)*scale]])
            tile = cv2.warpAffine(image, transform, (224, 224), borderValue=(110,110,110))
        result.append(tile)
    return np.stack(result)


def video_tiles(path, tracker=None):
    reader = cv2.VideoCapture(str(path))
    cursor = -1
    image = None

    def at(i):
        nonlocal cursor, image
        if cursor != i:
            if cursor < i <= cursor+30:
                for _ in range(i-cursor-1):
                    if not reader.grab():
                        raise ValueError(f'Cannot advance to frame {i} in {path}')
            elif cursor+1 != i:
                reader.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, image = reader.read()
            if not ok:
                raise ValueError(f'Cannot decode frame {i} in {path}')
            cursor = i
        return image

    try:
        return read_tiles(int(reader.get(cv2.CAP_PROP_FRAME_COUNT)), reader.get(cv2.CAP_PROP_FPS), at, tracker)
    finally:
        reader.release()


class ClockExpert:
    def __init__(self, model_dir, device='cpu', batch=8):
        import torch
        spec = importlib.util.spec_from_file_location('syncnet_reference_model', model_dir/'SyncNetModel.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.net = module.S().eval().to(device)
        self.net.load_state_dict(torch.load(model_dir/'syncnet_v2.model', map_location='cpu', weights_only=True))
        self.device, self.batch = device, batch

    def features(self, tiles, audio):
        import python_speech_features
        import torch
        mfcc = python_speech_features.mfcc(audio, 16000).T.astype('f')
        n = min(len(tiles)-4, (mfcc.shape[1]-20)//4+1)
        if n < 8:
            raise ValueError('Too little speech for an audiovisual clock')
        image, sound = [], []
        with torch.inference_mode():
            for start in range(0, n, self.batch):
                idx = np.arange(start, min(start+self.batch, n))
                pixels = tiles[idx[:, None] + np.arange(5)].transpose(0, 4, 1, 2, 3)
                cepstra = np.stack([mfcc[:, 4*i:4*i+20] for i in idx])[:,None]
                image.append(self.net.forward_lip(torch.from_numpy(pixels).to(self.device, dtype=torch.float32)).cpu().numpy())
                sound.append(self.net.forward_aud(torch.from_numpy(cepstra).to(self.device)).cpu().numpy())
        return np.concatenate(image), np.concatenate(sound)


def offset_curve(visual, audio, max_shift=15):
    """A positive offset means the corresponding sound occurs later than the image."""
    n = min(len(visual), len(audio))
    shift = min(max_shift, (n-10)//2)
    if shift < 1:
        raise ValueError('Insufficient common overlap for the requested shifts')
    at = np.arange(shift, n-shift)
    offsets = np.arange(-shift, shift+1)
    distances = np.stack([np.linalg.norm(visual[at]-audio[at+k], axis=1) for k in offsets], axis=1)

    def score(rows):
        curve = rows.mean(axis=0)
        best = int(curve.argmin())
        return dict(audio_minus_video_frames=int(offsets[best]), confidence=round(float(np.median(curve)-curve[best]),3),
                    zero_distance=round(float(curve[shift]),3), best_distance=round(float(curve[best]),3))
    result = score(distances)
    result.update(rate=25, common_windows=len(at), half_offsets=[score(part)['audio_minus_video_frames'] for part in np.array_split(distances,2)],
                  distances=distances.mean(axis=0).round(3).tolist())
    return result


def reference_delay(measurement):
    """Independent audio-minus-picture delay in seconds, or None for an ambiguous take."""
    offset = measurement['audio_minus_video_frames']
    limit = (len(measurement['distances'])-1)//2
    if (measurement['common_windows'] < 15 or measurement['confidence'] < 2.
            or abs(offset) >= limit-1
            or max(abs(half-offset) for half in measurement['half_offsets']) > 2):
        return None
    return offset/measurement['rate'] if abs(offset) >= 2 else 0.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','wav','syncnet_dir','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--landmarker', type=Path, help='Supply for a full portrait. Omit for the official pre-cropped face.')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.landmarker is not None:
        from tools.landmarks import detector
        with detector(args.landmarker) as tracker:
            tiles = video_tiles(args.video, tracker)
    else:
        tiles = video_tiles(args.video)
    result = offset_curve(*ClockExpert(args.syncnet_dir, args.device).features(tiles, read_audio(args.wav)))
    args.output.write_text(json.dumps(result, indent=2), encoding='utf8')

