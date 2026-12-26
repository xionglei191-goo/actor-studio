"""One utterance-local motion clock. All times are aligned to the oral driver's 30 Hz centers."""
from dataclasses import dataclass
from functools import lru_cache
import math
import random

import numpy as np

from runtime.action_director import _apply_joint_rotvec_offsets
from runtime.phrase_intent import NEUTRAL, PROFILES
from runtime.rig import FACE, ROOT
from runtime.visible_speech import SpeechCoupling
from runtime.speaking_intent import _ACTIVATION, _body_embedding


@lru_cache(maxsize=1)
def dynamics_weights():
    with np.load(ROOT/'assets/expression-dynamics.npz', allow_pickle=False) as w:
        if int(w['version']) != 1 or list(w['channels']) != ['smile','cheek','brow','upper_lip']:
            raise ValueError('Unknown expression dynamics checkpoint')
        return dict(w)


class Dynamics:
    """Same GRU gates as the training model, with no torch dependency in the frame loop."""
    def __init__(self):
        self.w = dynamics_weights()
        self.state = np.zeros(self.w['output_weight'].shape[1], dtype='f')

    def predict(self, features):
        w = self.w
        x = (features - w['mean']) / w['std']
        gates = x @ w['gru_weight_ih_l0'].T + w['gru_bias_ih_l0']
        output = np.empty((len(x), 4), dtype='f')
        h = self.state
        for i, row in enumerate(gates):
            r, z, n = row.reshape(3,-1)
            hr, hz, hn = (w['gru_weight_hh_l0'] @ h + w['gru_bias_hh_l0']).reshape(3,-1)
            reset = 1. / (1. + np.exp(-np.clip(r+hr,-50,50)))
            update = 1. / (1. + np.exp(-np.clip(z+hz,-50,50)))
            h += (1.-update)*(np.tanh(n+reset*hn)-h)
            output[i] = w['output_weight'] @ h + w['output_bias']
        return output


def axes(values):
    arousal = min(.95, .20 + .72 * max(values[:8] * _ACTIVATION) + .08 * values[8])
    return float(arousal), float(2*values[9]-1), float(values[11])


def ease(t):
    t = min(1., max(0.,t))
    return t*t*(3.-2.*t)


@dataclass
class MotionBatch:
    affect: np.ndarray
    embedding: np.ndarray
    expression: np.ndarray
    pose: np.ndarray


class PerformanceMotion:
    """Keep the word cursor, posture and soft-tissue state across synthesis packet boundaries."""
    def __init__(self, plan, encoder, text, embedding):
        self.plan = plan
        self.scale = PROFILES[plan.expressivity]
        self.rng = random.Random(plan.gaze_seed ^ 0x5EED)
        keys = plan.affect_keys or ((0,plan.affect),)
        self.indices = [i for i,_ in keys]
        self.values = np.array([v for _,v in keys],dtype='f')
        self.embeddings = [embedding]
        for value in self.values[1:]:
            how = '克制流露。' if value[11]>=.55 else '自然流露。'
            self.embeddings.append(_body_embedding(encoder, text, value[:8], how))
        self.embeddings = np.array(self.embeddings, dtype='f')
        self.dynamics = Dynamics()
        self.coupling = SpeechCoupling()
        self.cursor = self.energy = self.recruit = self.quiet = self.accent = 0.
        self.clause = self.key = -1
        self.side = self.rng.choice((-1.,1.))
        self.bias = self.rng.uniform(-.065,.065)
        self.pose = np.zeros(4)
        self.velocity = np.zeros(4)
        self.envelope = self.side_target = self.nod = 0.
        self.cooldown = self.focus_wait = 0
        self.prominence = self.pulse = 0.
        self.pitch = None
        self.armed = True
        self.rest_frames = 0
        self.soft = np.zeros(4)
        self.val = self.values[0].copy()
        self.vector = self.embeddings[0].copy()

    def _step(self, feature, idx, phase, clause, prediction, focus):
        # Revisions of the streaming word alignment cannot replay a completed reaction.
        self.cursor = max(self.cursor, float(idx+phase))
        j = max(0, int(np.searchsorted(self.indices, self.cursor+.70, side='right'))-1)
        t = ease((self.cursor - self.indices[j] + .70)/1.65) if j else 1.
        k = max(0,j-1)
        target = (1.-t)*self.values[k]+t*self.values[j]
        self.vector += .32*((1.-t)*self.embeddings[k]+t*self.embeddings[j]-self.vector)
        level = min(1.,max(0.,(float(feature[64])+.95)/1.60))
        self.energy += .065*(level-self.energy)
        attack = max(0.,level-self.energy)
        self.quiet = self.quiet+1 if level<.12 else 0
        if clause != self.clause or j != self.key:
            # Change support only at meaningful boundaries, not with every syllable.
            if self.clause>=0 and self.rng.random()<.72:
                self.side *= -1.
            self.side_target = self.side*self.rng.uniform(.36,1.)
            self.envelope = self.rng.uniform(.86,1.10)
            self.clause,self.key = clause,j
            self.recruit = .85
            self.rest_frames = 0
        # A marked phrase can settle before the next accent, even in a steady voiced vowel.
        # A pitch excursion is relative to this speaker's recent voiced baseline.
        # Reset after a pause so the next onset does not inherit an unrelated F0.
        change = 0.
        if feature[66] > .34 and level > .12:
            pitch = float(feature[65])
            if self.pitch is None:
                self.pitch = pitch
            change = min(1., abs(pitch-self.pitch))
            self.pitch += .075*(pitch-self.pitch)
        elif self.quiet >= 8:
            self.pitch = None
        urgency = max(float(target[2]), float(target[3]), float(target[6]))
        self.recruit *= .92 - .040*urgency
        self.accent += (.26 if attack>self.accent else .105)*(attack-self.accent)
        self.focus_wait = max(0, self.focus_wait-1)
        emphasis = min(1., .80*attack + 2.5*float(focus) + .32*change)
        self.prominence += .055*(emphasis-self.prominence)
        self.pulse *= .875 - .045*urgency
        if emphasis < max(.35, self.prominence+.01) or self.quiet >= 4:
            self.armed = True
        if self.armed and not self.focus_wait and emphasis > max(.43, self.prominence+.16):
            self.pulse = emphasis
            self.focus_wait = 12
            self.armed = False
        self.cooldown = max(0,self.cooldown-1)
        self.nod *= .80
        if self.cooldown==0 and attack>.29 and self.energy>.15 and self.rng.random()<.45:
            self.nod = self.rng.uniform(.45,1.) * min(1.,attack*2.4)
            self.cooldown = self.rng.randint(23,43)
        # Speech contains many local peaks. Repeated peaks should not hold the
        # same emotional pose at full effort for the length of a clause.
        baseline = .12 + .10*level + .98*self.recruit + .25*self.accent + 1.35*self.pulse
        if np.any(target[:8]):
            # Preserve an articulated onset. Between accents allow the primary
            # intent to settle independently of ongoing voiced speech.
            self.rest_frames = 0 if self.pulse > .84 else self.rest_frames + 1
            ease_out = ease(self.rest_frames/9.)
            tonic = .105 + .055*level + .12*self.accent
            excursion = max(.88*self.recruit, 1.05*self.pulse)
            baseline = tonic + excursion*(1. - .55*ease_out)
        gain = min(1.08,self.scale*self.envelope*baseline)
        if self.quiet>4:
            gain *= .65+.35*math.exp(-(self.quiet-4)/7)
        desired = NEUTRAL + (target-NEUTRAL)*gain
        desired[11] = target[11] + (1.-self.scale)*.16
        # Preserve a weak or intentionally neutral appraisal and its primary direction.
        desired[8] += .12*self.accent + .11*self.pulse
        self.val += .28*(np.clip(desired,0.,1.)-self.val)
        a = self.val
        joy,trust,fear,surprise,sad,disgust,anger,anticipation = map(float,a[:8])
        opposition = max(fear,sad,anger,disgust)*(1.-a[13])
        warmth = (joy+.36*trust)*(1.-.70*a[11]) - .38*opposition
        if self.plan.affect_source == 'text':
            warmth += .07*(1.-opposition)*level
        # The small speech model contributes only bounded local changes, never a new emotion.
        smile, cheek, brow, lip = np.tanh(prediction*2.6)
        contact = self.scale*(1.-.58*a[11])
        # Let the visible reaction peak on a salient sound, then settle.
        # A neutral statement has no sustained primary expression to amplify.
        accent = self.pulse * max(a[:8]) * contact
        lift = warmth*(.13+.18*self.accent+.32*self.pulse) + .065*smile*contact*level
        goal = np.array([lift,
                         (.12+.20*self.pulse)*warmth+.035*cheek*level+.07*disgust,
                         .048*brow*level+.065*contact*self.accent+.07*surprise+.12*contact*self.pulse+.15*accent,
                         .045*lip*level+.065*max(0.,warmth)+.10*contact*self.pulse])
        self.soft += (goal-self.soft)*np.where(goal>self.soft,[.30,.24,.39,.35],[.19,.14,.22,.25])
        # Head, shoulder girdle and chest have separate, critically damped responses.
        lateral = self.side_target * (.47+.59*self.recruit+.34*self.pulse) * (.65+.35*level)
        pose_goal = self.scale*np.array([
            .8*self.nod + .8*sad - .62*surprise - .45*fear,
            lateral*(1.65+fear+.7*anticipation-.55*anger),
            lateral*(1.42+.85*trust+sad),
            (1.12*lateral + .42*anger - .56*fear)])
        omega = np.array([14.,8.,7.,5.])
        delta = self.pose-pose_goal
        c = self.velocity + omega*delta
        decay = np.exp(-omega/30.)
        self.pose[:] = pose_goal+(delta+c/30.)*decay
        self.velocity[:] = (self.velocity-omega*c/30.)*decay
        return self.val.copy(),self.vector.copy(),self.soft.copy(),self.pose.copy()

    def advance(self, features, clock, focus=None):
        predicted = self.dynamics.predict(features)
        if focus is None:
            focus = np.zeros(len(features))
        steps = [self._step(*args) for args in zip(features, clock.last_syllable_indices,
                 clock.last_syllable_phases, clock.last_clause_indices, predicted, focus, strict=True)]
        return MotionBatch(*(np.asarray(items,dtype='f') for items in zip(*steps)))

    def compose(self, motion, batch, phon, seal=None):
        """Anatomical coupling after the speech pass. Never re-open a sealed syllable."""
        face = motion[:,:51]
        smile, cheek, brow, lip = batch.expression.T
        pitch,yaw,roll,support = np.deg2rad(batch.pose).T
        x = batch.affect
        contact = np.maximum(phon['bilabial_stiffness'],phon['labiodental_stiffness'])
        if seal is not None:
            contact = np.maximum(contact, seal)
        rounding = np.maximum(phon['rounding_stiffness'],np.maximum(face[:,31],face[:,37]))
        gap = np.maximum(0.,face[:,24]-face[:,26])
        room = np.clip(1-4*contact,0,1) * np.clip(gap/.14,0,1) * (1.-.92*np.clip(rounding*1.6,0,1))
        room *= phon['speech_gate']
        # The paired rig probes at jaw=.20 measured 1.932 mm gap per .5 upper
        # and 1.852 mm per .5 lower. Share the excursion, without moving the jaw.
        # Keep the rounding, seal and lip-to-tooth portions of a syllable intact.
        # A small background purse is common on this rig. Avoid counting it
        # twice as a rounded vowel, which otherwise cancels most lip travel.
        free = np.clip(1. - 4.*contact, 0., 1.) * phon['speech_gate']
        spread = np.clip((.36-rounding)/.22, 0., 1.)
        transfer_room = free * np.clip((gap-.015)/.085, 0., 1.) * spread**2*(3.-2.*spread)
        for side in (0,1):
            gain = 1.+self.bias*(1-2*side)
            def add(slot, signal):
                v = face[:,slot]
                v += np.where(signal>=0,1.-v, v)*gain*signal
            # Expression lifts can persist during lip contact, with no transverse stretch on /u/.
            add(43+side, smile*(1.-.9*rounding)*np.clip(1.-contact*2.,0,1))
            support_cheek = np.maximum(0.,face[:,43+side]-.12)*(1.-x[:,2])*(1.-x[:,4])
            add(6+side, cheek+.26*support_cheek)
            add(18+side, (.19*support_cheek+.34*cheek)*(1.-face[:,20+side]))
            add(20+side, .16*(x[:,2]+x[:,3])-.38*support_cheek +
                1.1*np.maximum(0.,brow)*(1.-x[:,6])*(1.-face[:,18+side]))
            add(3+side, .68*brow*(1.-x[:,6]))
            add(47+side, room*np.clip(.44*face[:,47+side]+.30*gap+lip, -.04, .30))
            upper, lower = face[:,47+side], face[:,33+side]
            # Transfer preferentially at the vowel peak, not throughout the
            # whole syllable. The lower lip always keeps a share of the motion.
            share = np.clip(.15 + 1.4*lower + .55*lip, .15, .72)
            shift = np.minimum(.29, lower*share)*transfer_room
            ratio = 1.852/1.932
            shift = np.clip(shift, 0., np.maximum(0., (.58-upper)/ratio))
            lower -= shift
            upper += ratio*shift
            # Vertical release during protrusion. Keep the pucker, funnel,
            # closure, tongue and mandible channels under phonetic control.
            relax = np.clip((np.maximum(face[:,31], face[:,37])-.13)/.22, 0., 1.)
            upper *= 1. - .68*free*relax**2*(3.-2.*relax)
        inner = FACE.index('browInnerUp')
        face[:,inner] += (1.-face[:,inner])*brow*(1.-x[:,6])
        if 'visible_travel' in phon:
            self.coupling.apply(face, phon['visible_travel'], x, phon['speech_gate'], contact,
                                rounding, coverage=phon.get('lip_coverage'))
        np.clip(face,0.,1.,out=face)
        def xyz(a,b,c):
            return np.column_stack((a,b,c))
        offsets = {'Head':xyz(pitch,yaw,roll),
                   'Spine':xyz(.08*pitch,.13*support,.12*support),
                   'Spine1':xyz(.12*pitch,.24*support,.24*support),
                   'Spine2':xyz(.17*pitch,.37*support,.40*support),
                   'LeftShoulder':xyz(.28*support,.33*support,.58*support),
                   'RightShoulder':xyz(-.28*support,-.33*support,.58*support)}
        motion[:,51:] = _apply_joint_rotvec_offsets(motion[:,51:],offsets)
