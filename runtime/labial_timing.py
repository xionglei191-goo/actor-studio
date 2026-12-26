"""Estimate bilabial contact and its release on the existing Mandarin speech clock."""
import json
from functools import lru_cache

import numpy as np

from runtime.labial_duration import ContactDuration, duration_calibration
from runtime.rig import ROOT


def acoustic_features(windows):
    # The eleven-frame input is centred at index six. Positive taps use the
    # existing four-frame lookahead, including for the quiet interval before /p/.
    frames = windows[:, [1, 3, 5, 6, 7, 9, 10]]
    bands = frames[:, :, :64].reshape(len(frames), 7, 8, 8).mean(axis=3)
    prosody = frames[:, :, 64:67].copy()
    prosody[:, :, 1] *= prosody[:, :, 2]
    spectrum = np.concatenate((bands, prosody), axis=2)
    relative = spectrum[:, :, :9] - spectrum[:, :3, :9].mean(axis=1, keepdims=True)
    return np.column_stack((spectrum.reshape(len(frames), -1),
                            relative[:, [2, 3, 4, 5]].reshape(len(frames), -1)))


def lexical_features(positions, initials, centers, clauses, frames):
    index = np.floor(positions).astype(int)
    neighbors = index[:, None] + np.arange(-2, 3)
    safe = neighbors.clip(0, len(initials)-1)
    valid = ((positions[:, None] >= 0) & (neighbors >= 0) & (neighbors < len(initials))
             & (clauses[safe] == clauses[index.clip(0, len(initials)-1), None]))
    phase = positions[:, None] - neighbors
    elapsed = frames[:, None] - centers
    planned = np.maximum(0., 1. - abs(phase - .10)/.95)
    observed = np.nan_to_num(np.maximum(0., 1. - abs(elapsed + 2.75)/9.))
    rows = np.arange(len(frames))
    columns = []
    eligible = np.zeros(len(frames))
    for initial in ('b', 'p', 'm'):
        matching = valid & (initials[safe] == initial)
        local, heard = planned*matching, observed*matching
        a, b = local.argmax(1), heard.argmax(1)
        l, h = local[rows, a], heard[rows, b]
        columns.extend((l, l*phase[rows, a], h, h*np.nan_to_num(elapsed[rows, b]/6.)))
        eligible = np.maximum(eligible, np.maximum(l, h))
    return np.column_stack(columns), eligible


@lru_cache(maxsize=1)
def calibration():
    path = ROOT / 'assets/labial-timing.json'
    if not path.exists():
        return None
    config = json.loads(path.read_text(encoding='utf8'))
    if config.get('format') != 'mandarin-bilabial-v1':
        raise ValueError('Unknown bilabial timing calibration')
    params = {k: np.asarray(config['coefficients'][k], dtype='f' if k in ('vector', 'bias') else float)
              for k in ('mean', 'scale', 'vector', 'bias')}
    feature_count = 7*11 + 4*9 + 3*4 + 4
    if (params['mean'].shape != (feature_count,) or params['scale'].shape != (feature_count,)
            or params['vector'].shape != (feature_count,) or params['bias'].shape != ()
            or not 0 < config['release'] <= config['onset'] < 1 or np.any(params['scale'] <= 0)
            or not all(np.isfinite(v).all() for v in params.values())):
        raise ValueError('Incompatible bilabial timing calibration')
    return params, config


def posterior(features, params):
    z = ((features - params['mean'])/params['scale']).clip(-4., 4.).astype(np.float32)
    score = np.einsum('nf,f->n', z, params['vector'], optimize=False) + params['bias']
    return 1./(1. + np.exp(-score.clip(-30., 30.)))


def contact_envelope(original, probability, eligible, config, state):
    out = np.empty_like(original)
    onset, release = config['onset'], config['release']
    for i, raw in enumerate(original):
        base, p, e = float(raw), float(probability[i]), float(eligible[i])
        room = max(0., min(1., (e-.13)/.56))
        engaged = max(0., min(1., (max(state, base)-.18)/.60))
        threshold = onset + (release-onset)*engaged
        drive = max(0., min(1., .5+(p-threshold)/.42))*room
        drive *= drive*(3.-2.*drive)
        if e > .22:
            base *= .36 + .64*max(0., min(1., (p-.055)/.31))
        out[i] = max(base, drive)
        state = float(out[i])
    return out, state


class ContactContext:
    """Capture the phonetic position and word anchors that were known on each frame."""

    def __init__(self, syllables, clauses):
        self.initials = np.array([r['initial'] for r in syllables])
        self.clauses = np.array(clauses, dtype=int)

    def begin(self, n):
        self.positions = np.full(n, -1., dtype='f')
        self.centers = np.full((n, 5), np.nan, dtype='f')
        self.scheduled = np.zeros(n, dtype='f')

    def observe(self, i, idx, phase, timing, strength):
        self.positions[i] = idx + phase
        self.scheduled[i] = strength
        if timing is not None:
            self.centers[i] = [timing.anchors.get(j, np.nan) for j in range(idx-2, idx+3)]

    def features(self, windows, first_frame, original, labiodental, rounding):
        n = len(original)
        lexical, eligible = lexical_features(self.positions, self.initials, self.centers, self.clauses,
                                             first_frame + np.arange(n))
        features = np.column_stack((acoustic_features(windows), lexical, self.scheduled,
                                    original, labiodental, rounding))
        return features, eligible


class LabialTiming(ContactContext):
    def __init__(self, syllables, clauses, model):
        super().__init__(syllables, clauses)
        self.parameters, self.config = model
        self.state = 0.
        duration = duration_calibration() if len(syllables) > 1 else None
        self.duration = ContactDuration(duration) if duration is not None else None

    def refine(self, windows, first_frame, original, labiodental, rounding):
        features, eligible = self.features(windows, first_frame, original, labiodental, rounding)
        # Loudness-only input has no spectral evidence. Include quiet real examples
        # while fitting, but leave the original driver in control for these inputs.
        spectral = windows[:, 5:8, :64].std(axis=2).max(axis=1)
        support = np.clip((spectral-.03)/.10, 0., 1.)
        probability = posterior(features, self.parameters)
        result, self.state = contact_envelope(original, probability, eligible*support, self.config, self.state)
        if self.duration is not None:
            # A real stop can be silent at its center. Its neighboring spectra
            # distinguish it from an input containing loudness alone.
            span = windows[:, :, :64].std(axis=2).max(axis=1)
            result = self.duration.refine(windows, features, eligible, result, probability,
                                          np.clip((span-.03)/.10, 0., 1.))
        # Reject an extrapolated stop in an unbroken vowel. A nasal can
        # stay voiced through contact, so never veto a possible /m/ here.
        # The voicing, level and spectrum tests use the existing lookahead.
        if len(self.initials) > 1:
            indices = np.floor(self.positions).astype(int)
            next_ids = indices[:, None] + np.arange(2)
            safe = next_ids.clip(0, len(self.initials)-1)
            candidates = self.initials[safe]
            local = (next_ids >= 0) & (next_ids < len(self.initials))
            stops = np.isin(candidates, ('b', 'p')) & local
            age = self.centers[:, 2:4] - (first_frame + np.arange(len(result)))[:, None]
            early = stops & (np.isnan(age) | (age > 3.))
            level = windows[:, 5:9, 64]
            steady = ((windows[:, 5:9, 66].min(axis=1) > .72) & (level.min(axis=1) > .15)
                      & (np.ptp(level, axis=1) < .34) & (support > .9))
            # A rounded onset after silence may look like contact to the
            # acoustic classifier. Let it open before the next labial stop.
            rounded = (rounding > .75) & (original < .30) & stops[:, 1] & ~stops[:, 0]
            steady_stop = steady & early.any(1) & ~(stops & ~early).any(1)
            hold = ((steady_stop | rounded)
                    & ~(self.initials[(indices-1).clip(0, len(self.initials)-1)] == 'm')
                    & ~(candidates == 'm').any(1))
            result[hold] = np.minimum(result[hold], .12)
        return result

