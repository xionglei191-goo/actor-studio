"""Speech reactions in syllable coordinates. Known script, no extra audio lookahead."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import re

import numpy as np

from runtime.action_director import _apply_joint_rotvec_offsets
from runtime.phrase_intent import PROFILES, count_syllables
from runtime.rig import FACE, ROOT

_REPLY_CHANNELS = [i for i, name in enumerate(FACE) if name.startswith(
    ('brow', 'cheekSquint', 'eyeSquint', 'eyeWide'))]


@dataclass(frozen=True)
class Beat:
    start: int
    stop: int   # exclusive
    kind: str
    strength: float


KINDS = ('concern', 'relief', 'joy', 'loss', 'aside')
_ASIDE = re.compile(r'有趣的是|有意思的是|好玩的是|说来好笑|说来有趣|忍不住笑|逗笑了|笑出声|趣事|小插曲')
_POSITIVE = re.compile(r'成长|成就|收获|进步|精彩|美好|鼓励|共享|分享|有趣|可喜|值得|出色|欣赏|成功|夺冠|喜爱|进展|突破')
_NOUN = re.compile(r'的(?=[\u4e00-\u9fff]{2,5}(?:[。！？，、；,;!?\n]|$))')
_END = re.compile(r'[。！？；\n!?;]|接下来|我们继续|回到正题')


def validate_beats(items, text):
    if items is None:
        return None
    if not isinstance(items, list) or len(items) > 32:
        raise ValueError('acting_beats must contain up to 32 beats')
    n = count_syllables(text)
    beats = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {'start','stop','kind','strength'}:
            raise ValueError('expected start, stop, kind and strength')
        b = Beat(**item)
        if (type(b.start) is not int or type(b.stop) is not int
                or not 0 <= b.start < b.stop <= n or (beats and b.start < beats[-1].stop)
                or b.kind not in KINDS or type(b.strength) not in (int, float)
                or not 0 < b.strength <= 1):
            raise ValueError('invalid acting beat or overlapping syllables')
        beats.append(b)
    return tuple(beats)


def infer_beats(plan, text):
    """Group compatible repeated appraisals. A fixed neutral instruction stays neutral."""
    if plan.affect_source == 'style':
        return ()
    n = count_syllables(text)
    if not n:
        return ()
    groups = []
    for start, v in plan.affect_keys or ((0, plan.affect),):
        k = int(np.argmax(v[:8]))
        strength = v[k]
        # Avoid staging incidental or highly ambiguous compound emotions.
        if strength < .32 or strength - sorted(v[:8])[-2] < .12:
            k = -1
        if groups and groups[-1][1] == k:
            groups[-1][2] = max(groups[-1][2], strength)
        else:
            groups.append([start, k, strength])
    if len(groups) == 1 and not max(plan.affect[:8]) and plan.affect_source == 'text':
        beats = []
        for m in _ASIDE.finditer(text):
            if re.search(r'(?:没|不|并不|并没|毫无)$',text[:m.start()]):
                continue
            start = count_syllables(text[:m.start()])
            end = _END.search(text, m.end())
            stop = min(start+17, count_syllables(text[:end.start()]) if end else n)
            if start < stop and (not beats or start >= beats[-1].stop):
                beats.append(Beat(start,stop,'aside',.78))
        return tuple(beats[:32])
    output = []
    for j,(start,k,value) in enumerate(groups):
        stop = groups[j+1][0] if j+1 < len(groups) else n
        prev = groups[j-1][1] if j else -1
        kind = {0:'joy', 2:'concern', 4:'loss'}.get(k)
        if k == 1 and prev in (2,4):
            kind = 'relief'
        if kind and start < stop:
            if plan.affect_source == 'delivery' and len(groups) == 1:
                from runtime.dialogue_intent import delivery_span
                start, stop = delivery_span(plan.tts_instruct, text) or (start, stop)
            output.append(Beat(start,stop,kind,min(1.,float(value)*1.12)))
    return tuple(output)


@lru_cache(maxsize=1)
def cheek_profile():
    # Only AU06 transferred in the repeated-take phase comparison.
    data = json.loads((ROOT/'assets/acting-phases.json').read_bytes())
    profile = np.asarray(data['curves']['joy_AU06'])
    if data['version'] != 1 or profile.shape != (6,) or not np.all((profile>.5)&(profile<1.5)):
        raise ValueError('invalid cheek profile')
    return profile


def ease(t):
    t = min(1.,max(0.,t))
    return t*t*(3.-2.*t)


def bump(t, rise, hold, release):
    return ease(t/rise)*(1.-ease((t-hold)/release))


class ActingDirector:
    """An utterance owns its own response state. Return gaze intent, never eye rotation."""
    def __init__(self, plan, text, beats=None, *, dialogue_history=None, _reply=False):
        explicit = validate_beats(beats,text)
        self.beats = infer_beats(plan,text) if explicit is None else explicit
        self.is_reply = _reply
        self.reply_objective = self.reply = None
        self.automatic_speech = (explicit is None and not self.beats and plan.affect_source=='text'
                                 and not plan.affect_keys and max(plan.affect[:8]) == 0.)
        if (dialogue_history and not self.beats and explicit is None and plan.affect_source == 'text'
                and not plan.affect_keys and plan.confidence < .45):
            from runtime.dialogue_intent import reply_attitude
            direction = reply_attitude(dialogue_history, text)
            if direction is not None and count_syllables(text):
                kind, strength, self.reply_objective = direction
                score = [asdict(Beat(0, count_syllables(text), kind, strength))]
                self.reply = ActingDirector(plan, text, score, _reply=True)
        # A predicted shift in intent is not evidence of a blink. Only an
        # explicit performance score retains the original timed release.
        self.scored = explicit is not None and not _reply
        self.share = self.automatic_speech and any(
            not re.search(r'(?:并未|没有|谈不上|毫无|不|没|未)(?:取得|获得|任何|新的){0,2}$',text[:m.start()])
            for m in _POSITIVE.finditer(text))
        # Preview a noun phrase from the known script, never future audio.
        self.resolutions = tuple(count_syllables(text[:m.start()]) for m in _NOUN.finditer(text)) if self.share else ()
        self.last_peak = self.last_valley = -100.
        self.style = PROFILES[plan.expressivity]
        self.side = 1. if plan.gaze_seed & 1 else -1.
        self.index = -1
        self.age = self.cursor = self.word = self.interest = 0.
        self.activation = np.zeros(13)
        self.corner_motion = np.zeros(3)
        self.cheek = cheek_profile()

    def public_plan(self, plan, history):
        # The nearest conversational prototype can describe a different
        # situation. For a context-free neutral reading show the resolved
        # delivery. Keep the affect vector and the synthesis instruction intact.
        view = plan.to_dict()
        if self.reply_objective:
            view['objective'] = self.reply_objective
            view['archetype'] = self.reply.beats[0].kind
            view['reply_source'] = 'dialogue'
            # Match the voice to the selected reply, not an unrelated weak
            # text prior. Keep the acoustic face and mouth conditioning intact.
            view['tts_instruct'] = self.reply_objective + '，语气自然、克制。'
        if (not history.strip() and plan.affect_source == 'text'
                and not plan.affect_keys and max(plan.affect[:8]) == 0.):
            if self.beats:
                labels = dict(concern='担心', relief='释然', joy='喜悦', loss='失落', aside='短暂带笑')
                view['objective'] = '按台词转折，' + '、'.join(labels[b.kind] for b in self.beats)
            elif self.share:
                view['objective'] = '平静讲述，随重音流露笑意'
            else:
                view['objective'] = '平静地说出这句话'
        return view

    def describe(self):
        if self.reply is not None:
            return self.reply.describe()
        return [asdict(b) for b in self.beats]

    def apply_reply(self, motion, clock, phon, seal, attention):
        """Interpret an ambiguous reply only after the original smile has been solved.

        The coordinated smile limiter depends on cheek pressure. Feeding the
        tentative cheek pose to it would also shift lip depth and lower-lip support.
        """
        if self.reply is None:
            return attention
        layer = motion.copy()
        cue = self.reply.apply(layer, clock, phon, seal)
        # Brows, cheeks, eyes and posture only. Never publish the layer's mouth.
        motion[:, _REPLY_CHANNELS] = layer[:, _REPLY_CHANNELS]
        motion[:, 51:] = layer[:, 51:]
        if attention is not None:
            weight = cue[:, :1]
            room = (1. - weight) * attention[:, :1]
            cue[:, 1:3] = (weight * cue[:, 1:3] + room * attention[:, 1:3]) / np.maximum(weight + room, 1e-7)
            cue[:, :1] += room
            cue[:, 3] += attention[:, 3]
            cue[:, 4] = attention[:, 4]
        return cue

    def _step(self, syllable, phase, word):
        # Repeated or revised recognition hypotheses cannot restart a response.
        if syllable >= 0:
            self.cursor = max(self.cursor,float(syllable+phase))
        while self.index+1 < len(self.beats) and self.cursor >= self.beats[self.index+1].start-.48:
            self.index += 1
            self.age = 0.
        b = self.beats[self.index] if self.index>=0 else None
        self.age += 1./30.
        t = self.age
        corner = retract = cheek = down = inner = knit = open_eye = lid = 0.
        pitch = yaw = roll = focus = avert = blink = 0.
        if b and self.cursor < b.stop:
            u = min(1.,max(0.,(self.cursor-b.start)/(b.stop-b.start)))
            s = b.strength*self.style
            # The phase fit describes relative cheek recruitment, not an intensity or a blink.
            j = max(0.,min(5.,6.*u-.5))
            m = min(4,int(j))
            cheek_mod = self.cheek[m]+(j-m)*(self.cheek[m+1]-self.cheek[m])
            if b.kind == 'concern':
                ready = s*(.27+.73*bump(t,.28,.56,.81))
                focus, avert = min(.95,s), .36*bump(t,.12,.29,.16)
                inner, knit, open_eye = .19*ready, .12*ready, .10*ready
                pitch, roll = -1.8*ready, 1.1*ready
                retract = .40*s
            elif b.kind == 'relief':
                # Find the other person, release the held breath, then soften.
                loosen = s*bump(t-.18,.37,.58,.65)
                return_smile = s*ease((t-.39)/.55)*(.65+.35*ease((u-.5)/.35))
                focus, avert = min(.99,1.2*s), .60*bump(t-.18,.19,.35,.46)
                blink = float(self.scored and .32<t<.41 and s>.52)
                corner, cheek = .54*return_smile, .22*return_smile*cheek_mod
                inner, knit = .12*loosen, -.21*loosen
                if self.is_reply:
                    # Release only the tension already present. The uncertain
                    # base reading often lifts AND knits the brows throughout
                    # a short answer. Don't add a second worried expression.
                    inner = knit = -max(loosen, return_smile)
                pitch, yaw, roll = 3.9*loosen+.65*return_smile, 1.5*loosen, 2.3*return_smile
                lid = .070*loosen + .016*return_smile
            elif b.kind == 'loss':
                # The look leaves first. A trace of the old smile may outlast it.
                away = bump(t,.20,.66,.63)
                ache = s*ease((t-.21)/.49)*(.55+.45*bump(t-.23,.38,.75,.84)
                                             +.38*bump(u-.47,.20,.34,.20))
                catch = s*bump(t-.09,.22,.46,.72)
                focus = min(1.,s*1.42)
                avert = away + .42*bump(u-.48,.10,.15,.16)
                blink = float(self.scored and .23<t<.32 and s>.50)
                inner, knit = .63*ache, .26*ache
                lid = .043*ache+.073*catch
                open_eye = -.56*ache
                down, retract = .53*ache, .74*ache
                pitch, yaw, roll = 3.4*catch+1.7*ache, 3.2*catch, -1.4*ache
            else:
                aside = b.kind == 'aside'
                # A parenthesis can finish before the sentence. The smile is
                # allowed to subside as the speaker picks up the main thread.
                if aside:
                    smile = s*bump(u,.23,.66,.32)*bump(t,.34,3.60,1.00)
                    focus, avert = .79*ease(t/.18), .47*bump(t,.17,.31,.32)
                else:
                    smile = s*(.50+.50*bump(u,.34,.65,.35))*ease(t/.27)
                    focus = .53
                corner = .58*smile
                cheek = .27*smile*cheek_mod
                open_eye = .09*s*bump(t,.18,.24,.24)
                inner = .14*s*bump(t,.19,.33,.42)
                pitch, yaw, roll = .95*smile, 2.3*smile, 2.6*smile
                lid = .045*smile
        elif self.automatic_speech:
            # Negative cues may release a smile even without a positive global
            # appraisal. Only an inviting context may recruit a new smile.
            self.word += .36*(float(word)-self.word)
            self.interest = max(.91*self.interest, ease((self.word-.025)/.16))
            # A smile that has already occurred may return as the speaker
            # reaches the point of the phrase. A noun alone cannot start one.
            if self.interest > .75:
                self.last_peak = t
            if self.word < -.10 and t-self.last_peak < .95:
                self.last_valley = t
            returning = 0.
            if self.share and self.last_peak < self.last_valley and t-self.last_valley < .85:
                for k in self.resolutions:
                    returning = max(returning, bump(self.cursor-k+2.15, 1.8, 4.5, 2.4))
                returning *= 1.-ease((t-self.last_valley-.50)/.35)
            rise = max(self.interest,.90*returning)*self.style if self.share else 0.
            retract = (.78 if self.share else .26)*ease((-self.word-.02)/.17)
            retract *= 1.-returning
            corner = .51*rise
            cheek = .19*rise
            lid = .065*rise
            roll, pitch = 1.9*rise, 1.1*rise
            focus = .65*rise

        goal = np.array([corner,retract,cheek,down,inner,knit,open_eye,lid,
                         pitch,self.side*yaw,self.side*roll,focus,avert])
        # Different attack/release constants preserve short overlaps across turns.
        rate = np.where(np.abs(goal)>np.abs(self.activation), _ATTACK, _RELEASE)
        self.activation += rate*(goal-self.activation)
        return (*self.activation,blink)

    def apply(self, motion, clock, phon, seal):
        if not self.beats and not self.automatic_speech:
            return None
        words = phon.get('phrase_corners')
        if words is None:
            words = np.zeros(len(motion))
        rows = [self._step(*args) for args in zip(clock.last_syllable_indices,
                clock.last_syllable_phases,words,strict=True)]
        smile,relax,cheek,frown,inner,knit,widen,lid,pitch,yaw,roll,focus,away,blink = np.asarray(rows).T
        face = motion[:,:51]
        # Preserve seal, lip-to-tooth contact, strong pursing and rounded vowels.
        pressure = np.maximum(phon['bilabial_stiffness'],phon['labiodental_stiffness'])
        pressure = np.maximum(pressure,face[:,35:37].max(1))
        if seal is not None:
            pressure = np.maximum(pressure,seal)
        roundness = np.maximum(phon['rounding_stiffness'], np.maximum(face[:,31],face[:,37]))
        # Keep the gesture between vowels. The rig already damps lateral pull
        # on rounded phonemes. Reserve a hard veto for actual speech contacts.
        free = np.clip((.45-pressure)/.36,0.,1.)*np.clip((.78-roundness)/.55,0.,1.)
        actions = np.column_stack((smile,relax,frown))
        for i,target in enumerate(actions):
            self.corner_motion += .32*(free[i]*target-self.corner_motion)
            self.corner_motion *= min(1., max(0., (.55-pressure[i])/.24),
                                      max(0., (.88-roundness[i])/.20))
            target[:] = self.corner_motion
        smile,relax_lip,frown_lip = actions.T
        def add(slot,amount):
            v = face[:,slot]
            v += np.where(amount>=0.,1.-v,v)*amount
        add(2,inner)
        for side in range(2):
            bias = 1.+(.045 if side==0 else -.045)*self.side
            add(43+side,-relax_lip)
            add(43+side,smile*bias)
            add(29+side,frown_lip*bias)
            add(6+side,-.48*relax)
            add(6+side,cheek*bias)
            add(18+side,.32*cheek-.32*relax)
            add(20+side,widen-.48*cheek)
            add(side,knit*bias)
            add(3+side,-.56*frown)
        np.clip(face,0.,1.,out=face)
        rot = np.deg2rad(np.column_stack((pitch,yaw,roll)))
        if np.any(rot):
            offsets = {'Head':rot,'Spine2':rot*.16,'Spine1':rot*.09}
            motion[:,51:] = _apply_joint_rotvec_offsets(motion[:,51:],offsets)
        return np.column_stack((focus, self.side*away*7., -away*9., lid, blink)).astype('f')


_ATTACK = np.array([.30,.41,.25,.19,.24,.22,.32,.31,.20,.19,.17,.54,.73])
_RELEASE = np.array([.18,.35,.20,.22,.19,.17,.30,.23,.15,.12,.16,.30,.46])

