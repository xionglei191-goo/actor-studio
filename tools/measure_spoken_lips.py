"""Track synchronized Mandarin speech from a face video in a head-relative coordinate system."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from runtime.features import FPS, offline
from tools.landmarks import detector


CHANNELS = ('inner_lip_gap', 'upper_inner_lip_up', 'lower_inner_lip_down', 'mouth_width',
            'corner_lift', 'cheek_height', 'eye_aperture', 'brow_height', 'horizontal_gaze')
IDS = (33, 133, 362, 263, 2, 13, 14, 61, 291, 117, 346, 159, 145, 386, 374, 105, 334, 468, 473)


def geometry(points):
    left, right = points[:2].mean(0), points[2:4].mean(0)
    axis = right - left
    span = np.linalg.norm(axis)
    if span < 15:
        return None
    unit = axis / span
    down = np.array([-unit[1], unit[0]])
    origin = (left + right) * .5
    x, y = (points - origin) @ unit / span, (points - origin) @ down / span
    upper_up, lower_down = y[4]-y[5], y[6]-y[4]
    gaze = np.mean([(x[17]-.5*(x[0]+x[1])) / max(.05, x[1]-x[0]),
                    (x[18]-.5*(x[2]+x[3])) / max(.05, x[3]-x[2])])
    return np.array([upper_up + lower_down, upper_up, lower_down, x[8]-x[7],
                     .5*(y[5]+y[6]-y[7]-y[8]), y[4]-.5*(y[9]+y[10]),
                     .5*(y[12]-y[11]+y[14]-y[13]), -.5*(y[15]+y[16]), gaze])


def image_geometry(tracker, bgr, at_ms=None):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = tracker.detect(image) if at_ms is None else tracker.detect_for_video(image, at_ms)
    if len(result.face_landmarks) != 1:
        return None
    h, w = rgb.shape[:2]
    pts = result.face_landmarks[0]
    return geometry(np.array([(pts[i].x*w, pts[i].y*h) for i in IDS]))


def geometry_on_audio_clock(times, values, audio_frames, fps):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype='f')
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError('Expected increasing presentation times')
    frame_duration = np.median(np.diff(times)) if len(times) > 1 else 1./fps
    end = times[-1] + frame_duration
    if abs(audio_frames/FPS - end) > max(4/FPS, 2*frame_duration):
        raise ValueError(f'Video/audio duration mismatch, {end:.3f} vs {audio_frames/FPS:.3f} seconds')
    at = np.arange(min(audio_frames, int(np.ceil(end*FPS-1e-6)))) / FPS
    right = np.searchsorted(times, at).clip(0, len(times)-1)
    left = np.maximum(right-1, 0)
    nearest = np.where(abs(at-times[left]) < abs(at-times[right]), left, right)
    duration = times[right] - times[left]
    alpha = ((at-times[left])/np.maximum(duration, 1e-9)).clip(0, 1)
    result = (1.-alpha[:, None])*values[left] + alpha[:, None]*values[right]
    result[(at < times[0]) | (duration > 2.5*frame_duration)] = np.nan
    # Keep a measured frame even when its neighbor was occluded. The last picture
    # stays on screen for its own frame duration.
    exact = (abs(at-times[nearest]) < .0005) | (at >= times[-1])
    result[exact] = values[nearest[exact]]
    return result.astype('f')


def measure(video, wav, model, output, *, independent=False):
    reader = cv2.VideoCapture(str(video))
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'Invalid frame rate in {video.name}')
        times, values = [], []
        with detector(model, video=not independent) as tracker:
            while True:
                ok, bgr = reader.read()
                if not ok:
                    break
                time_s = reader.get(cv2.CAP_PROP_POS_MSEC) / 1000.
                if not np.isfinite(time_s) or (times and time_s <= times[-1]):
                    time_s = times[-1] + 1./fps if times else 0.
                row = image_geometry(tracker, bgr, None if independent else round(1000*time_s))
                times.append(time_s)
                values.append(row if row is not None else np.full(len(CHANNELS), np.nan))
    finally:
        reader.release()
    rate, raw = wavfile.read(wav)
    pcm = raw.astype('f') / 32768.
    if pcm.ndim == 2:
        pcm = pcm.mean(axis=1)
    divisor = np.gcd(rate, 24000)
    audio = offline(resample_poly(pcm, 24000//divisor, rate//divisor), 24000)
    motion = geometry_on_audio_clock(times, values, len(audio), fps)
    np.savez_compressed(output, audio=audio[:len(motion)], geometry=motion, source_fps=fps,
                        tracking_mode='image' if independent else 'video')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('video', 'wav', 'landmarker', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--independent', action='store_true', help='Detect each frame independently to inspect short closures and releases')
    args = parser.parse_args()
    measure(args.video, args.wav, args.landmarker, args.output, independent=args.independent)
