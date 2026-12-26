"""Shared binocular fixation targets for speech. Times are on the utterance audio clock."""
import hashlib
import json
import math
import random
import re
from functools import lru_cache

import numpy as np
from runtime.rig import ROOT


# The existing Chinese sentence encoder can distinguish the purpose of the same reply in context.
_CONTEXTS = (
    ('ordinary', '两个人平静地交谈，叙述日常发生的事情。'),
    ('recall', '在脑海中搜寻记忆，努力回想当时的事情，想清楚再回答。'),
    ('reassure', '对方很不安，说话人温柔安慰对方，让他放心、感到安全。'),
    ('orient', '旁边突然有异响，说话人警觉地寻找声音和动静的来源。'),
)


def gaze_cues(encoder, text, history):
    joint = encoder.encode(text, history)
    context = .45 * joint + .55 * encoder.encode('', history) if history.strip() else joint
    scores = [float(np.dot(encoder.encode(description, ''), context)) for _, description in _CONTEXTS]
    best = int(np.argmax(scores))
    # A persistent external fixation needs an event in the scene. Similarity
    # to the nearest of four phrases alone can misclassify plain narration.
    if _CONTEXTS[best][0] == 'orient':
        scene = history + ' ' + text
        if not re.search(r'异响|动静|听见|听到|声音|声响|响起|敲门|响了|爆炸|旁边突然|身后突然|看那边', scene):
            return {}
    if best and scores[best] - sorted(scores)[-2] >= .035:
        return {'gaze_' + _CONTEXTS[best][0]: True}
    return {}


def gaze_seed_for_line(seed, text):
    words = ''.join(char for char in text.casefold() if char.isalnum())
    if not words:
        return seed
    # Replaying a line is deterministic. A conversation using the studio's fixed
    # performance seed need not begin every line with the same fixation sequence.
    fingerprint = hashlib.blake2s(words.encode('utf8'), digest_size=4, person=b'gaze').digest()
    return int(seed) ^ int.from_bytes(fingerprint, 'big')


@lru_cache(maxsize=1)
def recall_timing(path=ROOT / 'assets/recall-gaze-timing.json'):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf8'))
    levels = np.asarray(data['quantiles'], dtype=float)
    if (data['format'] != 'recall-gaze-v1' or levels.ndim != 1 or len(levels) < 2
            or not np.isfinite(levels).all() or not (0 < levels[0] < levels[-1] < 1)
            or not np.all(np.diff(levels) > 0)):
        raise ValueError('Invalid recall gaze timing quantiles')
    model = {'quantiles': levels}
    for region in ('partner', 'away'):
        dwell = np.asarray(data[region], dtype=float)
        if (dwell.shape != levels.shape or not np.isfinite(dwell).all()
                or dwell.min() <= 0 or not np.all(np.diff(dwell) >= 0)):
            raise ValueError(f'Invalid gaze dwell times for {region}')
        model[region] = dwell
    return model


class SpeakingGaze:
    """Choose and hold a target. The existing eye solver supplies saccades, convergence and drift."""

    def __init__(self):
        self.recall_durations = recall_timing()
        self.reset()

    def reset(self):
        self.last = None
        self.face_feature_mm = None
        self.orient_world = None
        self.recall_dwell = False
        self.next_face_feature = None

    def _dwell(self, region):
        calibration = self.recall_durations
        return float(np.interp(self.dwell_rng.random(), calibration['quantiles'], calibration[region]))

    def _partner_feature(self, side):
        # The stage uses 62 mm between the eyes and 1.14 eye spacings to the mouth.
        if self.region_rng.random() < .625:
            return side * self.rng.uniform(26., 36.), self.rng.uniform(-3., 3.)
        return side * self.rng.uniform(0., 12.), -62. * 1.14 + self.rng.uniform(-4., 4.)

    def sample(self, time_s, affect, cues, jaw, seed, *, speech_active=None):
        joy, trust, fear, surprise, sad, disgust, anger, anticipation = affect[:8]
        restraint, _, conflict = affect[11:14]
        recall = bool(cues.get('gaze_recall') or cues.get('hesitation'))
        comfort = bool(cues.get('gaze_reassure'))
        orient = bool(cues.get('gaze_orient'))
        timed_recall = recall and not (comfort or orient) and self.recall_durations is not None
        if not orient:
            self.orient_world = None
        seek = min(1., max(fear*.83, surprise*.96, anticipation*.72, .90*orient))
        withdraw = min(1., max(.90*recall, .82*sad, .72*disgust, conflict*(.50+.5*restraint)))
        engage = min(1., max(.92*comfort, .88*trust, .65*joy, .82*anger, .65*cues.get('question', False)))
        if self.last is None or time_s < self.last - 1e-6 or seed != self.seed:
            self.seed = seed
            self.rng = random.Random(seed)
            self.region_rng = random.Random(int(seed) ^ 0xFACE)
            self.dwell_rng = random.Random(int(seed) ^ 0xD0E11)
            self.target = 'partner'
            self.offset = (0., 0.)
            self.face_feature_mm = None
            self.orient_world = None
            self.recall_dwell = False
            self.next_face_feature = None
            self.side = self.rng.choice((-1., 1.))
            self.until = .53 + .22*self.rng.random() + .42*engage - .35*max(seek, withdraw)
            if time_s < 0. and (recall or orient) and not comfort:
                self.until = time_s + self.rng.uniform(.045, .085)
            self.quiet = 0.
            self.last = time_s

        dt = max(0., time_s - self.last)
        self.last = time_s
        if self.recall_dwell and not timed_recall:
            # A new event or partner response can interrupt a long thinking glance.
            self.target, self.offset = 'partner', (0., 0.)
            self.face_feature_mm = self.next_face_feature = None
            self.recall_dwell, self.until = False, time_s
        # Older motion-only recordings supply no acoustic activity.
        active = jaw > .12 if speech_active is None else speech_active
        boundary = self.quiet >= .16 and active
        self.quiet = 0. if active else self.quiet + dt
        if self.target != 'partner' and (time_s >= self.until or (boundary and engage > .45)):
            from_recall = self.target == 'recall' and timed_recall
            self.target, self.offset = 'partner', (0., 0.)
            self.face_feature_mm = None
            self.recall_dwell = from_recall
            if from_recall:
                self.until = time_s + self._dwell('partner')
                self.next_face_feature = time_s + self.region_rng.uniform(.68, 1.28)
            else:
                self.until = time_s + self.rng.uniform(.68, 1.28) + .85*engage - .24*seek
        elif self.target == 'partner' and time_s >= self.until:
            self.face_feature_mm = self.next_face_feature = None
            # Some fixations stay on the partner's face. Active retrieval or an external event
            # can recruit a larger gaze shift. Anger directed at a partner can sustain eye contact.
            outside = max(withdraw, seek) * (1. - .78*engage)
            if self.rng.random() < outside or (recall or orient) and not comfort:
                self.target = 'recall' if withdraw >= seek else 'orient'
                horizontal = self.side * self.rng.uniform(5., 8.) * (.68 + .54*max(withdraw, seek))
                vertical = (-2.2 - 3.*sad - 1.6*disgust if self.target == 'recall'
                            else self.rng.uniform(-1., 2.) + 1.7*surprise)
                duration = self.rng.uniform(.32, .54) + .30*withdraw - .09*seek
                self.recall_dwell = self.target == 'recall' and timed_recall
                if self.recall_dwell:
                    duration = self._dwell('away')
            else:
                self.target = 'face'
                x, y = self._partner_feature(self.side)
                self.face_feature_mm = (x, y)
                horizontal, vertical = math.degrees(math.atan2(x, 920.)), math.degrees(math.atan2(y, 920.))
                duration = self.rng.uniform(.30, .52) + .22*engage
            self.offset = (math.radians(horizontal), math.radians(vertical))
            self.until = time_s + duration
            self.side = self.rng.choice((-1., 1.))
        elif self.next_face_feature is not None and self.next_face_feature <= time_s < self.until-.22:
            # Several fixations on different features can belong to one on-face dwell.
            self.face_feature_mm = self._partner_feature(self.region_rng.choice((-1., 1.)))
            self.next_face_feature = time_s + self.region_rng.uniform(.68, 1.28)
        return self.offset
