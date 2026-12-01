"""Measure lip projection and separation in the corrected SAIT-EMA sensor recordings."""
import argparse
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from scipy.io import wavfile


def phone_intervals(grid, tier="phones"):
    section = re.search(r'name\s*=\s*"' + re.escape(tier) + r'"(.*?)(?=\n\s*item\s*\[|\Z)', grid, re.S)
    if section is None:
        raise ValueError(f'No {tier} tier')
    pattern = r'intervals\s*\[\d+\]\s*:\s*xmin\s*=\s*([\d.e+-]+)\s*xmax\s*=\s*([\d.e+-]+)\s*text\s*=\s*"([^"]+)"'
    return [(float(a), float(b), phone) for a,b,phone in re.findall(pattern, section[1])]


def read_position_file(file):
    with file.open('rb') as f:
        if not f.readline().startswith(b'AG50xDATA'):
            raise ValueError(f'Unexpected POS header in {file}')
        offset = int(f.readline().strip())
        f.seek(0)
        header = f.read(offset).decode('latin1')
        channels = int(re.search(r'NumberOfChannels=(\d+)', header)[1])
        rate = int(re.search(r'SamplingFrequencyHz=(\d+)', header)[1])
        data = np.frombuffer(f.read(), dtype='<f4').reshape(-1, channels, 7)
    return rate, data


def sensor_track(file, speaker):
    rate, data = read_position_file(file)
    # The deposited reader uses sensors 7, 8 and 9 for the mandible, lower lip,
    # and upper lip. The three reference channel numbers differ in four speakers.
    refs = (11,12,13) if speaker in ('A_F001','L_M002','L_M003') else (1,5,3) if speaker=='L_F003' else (1,2,3)
    nose, left, right = (data[:,idx-1,:3].astype(float) for idx in refs)
    jaw, lower, upper = (data[:,idx-1,:3].astype(float) for idx in (7,8,9))
    forward = nose[:, :2] - .5*(left[:, :2]+right[:, :2])
    length = np.linalg.norm(forward, axis=1)
    good = length > 30.
    forward = forward / np.maximum(1e-9, length[:, None])
    def projection(points):
        return np.einsum('ij,ij->i', (points-nose)[:, :2], forward)
    track = np.column_stack((projection(upper), projection(lower), upper[:,2]-lower[:,2],
                             upper[:,2]-jaw[:,2]))
    good &= np.isfinite(track).all(axis=1) & (np.abs(track).max(axis=1)<200.)
    track[~good] = np.nan
    return rate, track


def summarize(file, wave, grid, speaker):
    rate, track = sensor_track(file, speaker)
    sr, pcm = wavfile.read(wave, mmap=True)
    if abs(len(track)/rate - len(pcm)/sr) > .05:
        raise ValueError(f'Audio and EMA duration mismatch for {file}')
    times = np.arange(len(track))/rate
    windows = []
    for start,end,phone in phone_intervals(grid):
        lo, hi = start+.4*(end-start), start+.6*(end-start)
        middle = track[(times >= lo) & (times <= hi)]
        valid = int(np.isfinite(middle).all(axis=1).sum())
        value = np.nanmedian(middle, axis=0).round(4).tolist() if len(middle) and valid >= .9*len(middle) else None
        windows.append(dict(phone=phone, start=start, end=end,
                            valid_samples=valid, total_samples=len(middle), median_mm=value))
    return dict(sensor_hz=rate, audio_hz=sr, duration_s=round(len(pcm)/sr,5), phones=windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection', type=Path, help='JSON list of speaker, id, word records')
    parser.add_argument('folder', type=Path, help='Speaker subdirectories containing each .pos and .wav pair')
    parser.add_argument('grids_zip', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.selection.read_text(encoding='utf8'))
    with zipfile.ZipFile(args.grids_zip) as z:
        for row in rows:
            speaker, ident = row['speaker'], row['id']
            stem = args.folder/speaker/ident
            grid = z.read(f'TextGrids/{speaker}/{ident}.TextGrid').decode('utf-8-sig')
            row.update(summarize(stem.with_suffix('.pos'), stem.with_suffix('.wav'), grid, speaker))
    result = dict(columns=['upper_lip_forward_from_nose_mm','lower_lip_forward_from_nose_mm',
                          'vertical_upper_to_lower_sensor_mm','vertical_upper_to_incisor_sensor_mm'], takes=rows)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')

