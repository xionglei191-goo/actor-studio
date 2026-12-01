"""Resolve one utterance's existing 14-D affect contract before any speech driver runs."""
from dataclasses import replace

import numpy as np

from runtime.action_director import ActionPlan, EXCLAMATION_RE, HESITATION_RE, QUESTION_RE
from runtime.speaking_blinks import speech_blink_scale
from runtime.speaking_gaze import gaze_cues, gaze_seed_for_line
from runtime.v9_performance import PLUTCHIK_NAMES, PLUTCHIK_PRESETS, affect_vector_from_plan

PRIMARY_LABELS = ('喜悦', '信任', '恐惧', '惊讶', '悲伤', '厌恶', '愤怒', '期待')
# Relative activation of the eight speaking intentions. The wire format has no arousal slot.
_ACTIVATION = np.array([.78, .24, .92, .96, .32, .62, .88, .57])

EXPRESSION_STYLES = {
    'calm': (.20, .03, .20, '平静自然地说，语气放松。'),
    'emphatic': (.94, .04, .32, '把要点说得坚定、有力，吐字清楚，保持自然的语速。'),
    'warm_smile': (.52, .76, .12, '带着自然的笑意，放松地把话说给熟悉的人听。'),
    'held_smile': (.46, .72, .75, '心里觉得好笑，忍住笑意，仍把话说清楚。'),
    'held_displeasure': (.46, -.72, .75, '心里有些不满，克制地把话说完。'),
}


def primary_choices():
    """Single-emotion controls for the studio. Existing named compound presets keep their values."""
    choices = {'neutral': {'label': '中性', 'affect': [0.] * 8 + [0., .5, .5, .1, .5, 0.]}}
    for i, (key, label) in enumerate(zip(PLUTCHIK_NAMES, PRIMARY_LABELS)):
        values = [0.] * 8 + list(PLUTCHIK_PRESETS[key][8:])
        values[i] = .9
        choices[key] = {'label': label, 'affect': values}
    return choices


def expression_plan(plan, style):
    if style in (None, 'auto'):
        return plan
    arousal, valence, restraint, instruction = EXPRESSION_STYLES[style]
    return replace(plan, arousal=arousal, valence=valence, restraint=restraint,
                   breathing_hz=.22 + .10 * arousal, tts_instruct=instruction)


def _label(primary):
    ranked = sorted(range(8), key=lambda i: -primary[i])
    terms = []
    for i in ranked:
        if primary[i] <= 0:
            continue
        degree = '明显的' if primary[i] >= .65 else '一些' if primary[i] >= .3 else '轻微的'
        terms.append(degree + PRIMARY_LABELS[i])
    return '、'.join(terms) or '平静'


def _body_embedding(encoder, text, primary, delivery):
    # Each primary has a fixed semantic direction. A weak emotion travels a
    # shorter distance from the neutral performance in H's embedding space.
    neutral = encoder.encode(text, '平静地说出这句话，' + delivery)
    strength = float(max(primary))
    if strength == 0.:
        return neutral
    mixture = np.zeros_like(neutral)
    for weight, label in zip(primary, PRIMARY_LABELS):
        if weight > 0.:
            anchor = encoder.encode(text, f'带着明显的{label}说出这句话，' + delivery)
            mixture += weight * anchor
    body = (1. - strength) * neutral + (strength / sum(primary)) * mixture
    return body / max(float(np.linalg.norm(body)), 1.e-8)


def resolve_speaking_plan(encoder, director, text, history, *, affect=None, preset=None, style=None, gaze_seed=23):
    """Resolve once. Replaying the local router's vector reproduces its physical drivers."""
    supplied = affect is not None or bool(preset and preset.strip().lower() not in ('', 'live'))
    local = None
    gaze = gaze_cues(encoder, text, history)
    blink_scale = speech_blink_scale(encoder.encode(text, ''))
    gaze_seed = gaze_seed_for_line(gaze_seed, text)
    if supplied:
        values = affect_vector_from_plan(None, affect=affect, affect_preset=preset)
        source = 'explicit' if affect is not None else 'preset'
    else:
        local = director.direct(text, history, embedding=encoder.encode(text, history))
        local = expression_plan(local, style)
        values = affect_vector_from_plan(local)
        if style in EXPRESSION_STYLES:
            # Keep manual delivery controls, including non-emotional emphasis.
            values[:8] = 0.
            if style in ('warm_smile', 'held_smile'):
                values[0] = local.valence
            elif style == 'held_displeasure':
                values[6] = -local.valence
            values[13] = local.restraint * abs(local.valence)
            return (replace(local, affect=tuple(map(float, values)), affect_source='style', gaze_seed=gaze_seed,
                            discourse_cues={**local.discourse_cues, **gaze}, speech_blink_scale=blink_scale),
                    encoder.encode(text, local.tts_instruct))
        source = 'text'

    primary = values[:8]
    novelty, valence, restraint, conflict = map(float, values[[8, 9, 11, 13]])
    arousal = min(.95, .20 + .72 * float(max(primary * _ACTIVATION)) + .08 * novelty)
    objective = '带着' + _label(primary) + '说出这句话' if primary.any() else '平静地说出这句话'
    delivery = '克制流露。' if restraint >= .55 else '自然流露。'
    if conflict >= .35:
        delivery += '表面语气和内心感受之间留有分寸。'
    cues = {'question': bool(QUESTION_RE.search(text)), 'exclamation': bool(EXCLAMATION_RE.search(text)),
            'hesitation': bool(HESITATION_RE.search(text)), 'subtext_conflict': conflict >= .35}
    dominant = PLUTCHIK_NAMES[int(np.argmax(primary))] if primary.any() else 'neutral'
    plan = ActionPlan(
        objective=local.objective if local is not None else objective, arousal=arousal, valence=2 * valence - 1,
        restraint=restraint, tts_instruct=objective + '，' + delivery,
        archetype=local.archetype if local is not None else dominant,
        confidence=local.confidence if local is not None else 1., breathing_hz=.22 + .10 * arousal,
        discourse_cues={**cues, **gaze}, affect=tuple(map(float, values)), affect_source=source,
        gaze_seed=gaze_seed, speech_blink_scale=blink_scale)
    return plan, _body_embedding(encoder, text, primary, delivery)
