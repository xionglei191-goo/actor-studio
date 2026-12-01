"""Compare visible b/p/m closures on independently tracked reference and actor pictures."""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from runtime.features import FPS
from runtime.phonetics import PhoneticCoarticulator
from runtime.speech_alignment import aligner_recognizer
from tools.check_mandarin_connected_contacts import contact_track
from tools.measure_audiovisual_offset import reference_delay


def reference_events(syllables, centers, gap):
    """Associate observed closures with nearby recognized syllables without counting a closure twice."""
    selected = {}
    for idx, center in centers.items():
        syl = syllables[idx]
        if syl['initial'] not in ('b', 'p', 'm'):
            continue
        lo = max(2, int(np.ceil(max(center-8, centers.get(idx-1, -np.inf)-.5))))
        hi = min(len(gap)-3, int(np.floor(min(center+2, centers.get(idx+1, np.inf)-2))))
        if hi <= lo or not np.isfinite(gap[lo:hi+1]).all():
            continue
        low = lo + int(np.argmin(gap[lo:hi+1]))
        if gap[low] > .035:
            continue
        start = last = low
        while start > 1 and low-start < 9 and gap[start-1] < .038:
            start -= 1
        while last < len(gap)-2 and last-low < 9 and gap[last+1] < .038:
            last += 1
        opening = np.flatnonzero(gap[last+1:last+9] > .065)
        if last == start or not len(opening):
            continue
        distance = abs((start+last)*.5-(center-2.5))
        key = (start, last)
        if key not in selected or distance < selected[key][0]:
            selected[key] = (distance, dict(word=syl['char'], initial=syl['initial'], start=start,
                                           last=last, release=last+1+int(opening[0])))
    return [event for _, event in sorted(selected.values(), key=lambda row:row[1]['start'])]


def compare_event(event, actor):
    start, last, release = (event[k] for k in ('start', 'last', 'release'))
    gap = actor[start:last+1]
    if len(gap) != last-start+1 or not np.isfinite(gap).all():
        return dict(**event, covered_frames=None, release_error_frames=None)
    nearby = np.arange(max(0, start-1), min(len(actor), last+2))
    contacts = nearby[actor[nearby] < .04]
    error = None
    if len(contacts):
        after = np.arange(contacts[-1]+1, min(len(actor), release+9))
        opened = after[actor[after] > .065]
        if len(opened):
            error = int(opened[0])-release
    return dict(**event, covered_frames=int(np.sum(gap < .04)), release_error_frames=error)


def compare(reference, actor, wave, text, clock):
    delay = reference_delay(clock)
    if delay is None:
        raise ValueError('The reference recording did not pass the audiovisual clock check')
    with np.load(reference) as data:
        if str(data['tracking_mode']) != 'image':
            raise ValueError('Use independent image tracking on the source')
        source = data['geometry'][:, 0]
    with np.load(actor) as data:
        if str(data['tracking_mode']) != 'image':
            raise ValueError('Use independent image tracking on the actor')
        screen = data['geometry'][:, 0]
    rate, pcm = wavfile.read(wave)
    if pcm.dtype != np.int16:
        raise ValueError('Expected a signed 16-bit source waveform')
    pcm = pcm.astype('f')/32768.
    divisor = gcd(24000, rate)
    pcm = resample_poly(pcm if pcm.ndim == 1 else pcm.mean(1), 24000//divisor, rate//divisor)
    recognizer = aligner_recognizer()
    if recognizer is None:
        raise ValueError('The studio Mandarin recognizer is required')
    driver = PhoneticCoarticulator(text)
    contact_track(pcm, text, recognizer, controller=driver)
    t = np.arange(len(pcm)*FPS//24000)
    gap = np.interp(t-FPS*delay, np.arange(len(source)), source, left=np.nan, right=np.nan)
    events = reference_events(driver.syllables, driver.timing.anchors, gap)
    return dict(fps=FPS, source_picture_lead_seconds=delay,
                events=[compare_event(e, screen) for e in events])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('reference', 'actor', 'wave', 'clock', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--text', required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.actor, args.wave, args.text,
                     json.loads(args.clock.read_text(encoding='utf8')))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')

