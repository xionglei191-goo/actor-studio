"""Explicit syllable landmarks and conservative first-person appraisal for Mandarin."""
from functools import lru_cache
import re

import numpy as np

from runtime.phonetics import text_to_pinyin
from runtime.rig import ROOT
from runtime.v9_performance import PLUTCHIK_NAMES, PLUTCHIK_PRESETS

PROFILES = {'reserved': .72, 'balanced': 1., 'animated': 1.22}
NEUTRAL = np.array([0.]*8+[0., .5, .5, .1, .5, 0.], dtype='f')
_WORDS = (
    '开心|高兴|好开心|喜悦|幸福|兴奋|太棒了|太好了|好消息|好极了|乐坏了|欣喜|欢呼|好极啦',
    '相信你|信任|安心|放心|松了?一?口气|踏实|可靠|信得过|有你在|平安回来|如释重负',
    '害怕|恐惧|担心|好怕|好慌|可怕|吓[得坏死]|怕极了|惊恐|提心吊胆|心惊胆战|慌张|紧张|忐忑|我怕|以为.{0,5}出事',
    '惊讶|诧异|居然|意外极了|真没想到|难以置信|没料到|竟然|吃惊|震惊|刚才说什么',
    '难过|伤心|悲伤|悲痛|失落|心酸|委屈|遗憾|舍不得|伤感|失望|沮丧|难受|思念|要分别|痛苦',
    '恶心|厌恶|嫌弃|反胃|作呕|讨厌|恶臭|受不了这味|令人发指',
    '生气|愤怒|气愤|发火|气坏|气死|恼火|火大|别再骗|气炸|气得|怒火|太过分了',
    '期待|盼着|希望能|迫不及待|等不及|盼望|好奇|憧憬|好想知道',
)
_MATCH = re.compile('|'.join('('+x+')' for x in _WORDS))
# Exposition and third-person narration are easy to mistake for a personal reaction.
_EXPOSITION = re.compile(r'(?:我们|大家|咱们).{0,6}(?:介绍|了解|看看|分析|讨论|学习)|'
                         r'(?:把|将)[^，。]{1,12}(?:好|完|到|在|成)[^，。]{0,6}(?:，|。|$)|'
                         r'^(?:听说|据说|假如|如果|他|她|别人|有人|他们|她们)')
_NEGATION = re.compile(r'(?:(?<!特)别|不用|没有|并非|没|无须|不|不要|并不|不再|用不着)(?:再|太|很|那么|怎么|特别|觉得|感到|会|这么|要){0,3}$')
_BREAK = re.compile(r'[。！？，；：、,;!?\n]+|(?=但是|可是|不过|然而|可一想|后来|现在我|终于)')
# Multiple descriptions per direction and a neutral competitor. Only used without explicit targets.
_PROBES = (
    ('心里特别快乐，忍不住笑了。','这下可把我美坏了。','哈哈，这可真是件大喜事。','这一刻我满心欢喜，脸上的笑容停不下来。'),
    ('你在身边让我觉得安全，完全可以依靠你。','这事交给你，我就不用操心了。','有你帮忙肯定没问题。','在我心里你是个值得依赖的人。'),
    ('我很惊慌，心里发毛，手在抖。','好像有什么危险，我不敢动。','我快被吓死了，腿都软了。','我的心一下提到了嗓子眼。'),
    ('出乎意料，我一下子愣住了。','发生了什么？怎么会是这样？','哇，完全想不到还有这种事！','我简直不敢相信自己的眼睛！'),
    ('我很悲痛，眼泪都要出来了。','失去重要的人让我很想哭。','想起从前的日子，心里很不是滋味。','心像被挖走一块，走了就再也见不到了。'),
    ('让我感到恶心，想吐。','这也太脏了，别让我看见。','这个东西令我浑身不舒服，只想离远一点。','太难闻了，赶紧扔出去！'),
    ('我火冒三丈，简直忍无可忍！','我受够你了，够了！','你太不讲道理了，这怎么能怪我！','凭什么这么对我，我要找你算账！'),
    ('我热切地盼着这一天到来。','一想到下次见面，恨不得明天就出发。','我已经开始计划了，真想早点实现。','好想知道接下来会发生什么。'),
    ('我觉得这件事还好，和平常一样。','请看这段材料，我们来分析一下。','这是一段日常情况介绍。','我知道了，我听见你刚才说的话了。'))


def count_syllables(text):
    return sum(not x['is_pause'] for x in text_to_pinyin(text))


def validate_keys(keys, text):
    if keys is None:
        return ()
    if not isinstance(keys, (list,tuple)) or not 1 <= len(keys) <= 32:
        raise ValueError('affect_keys requires 1 to 32 targets')
    n = max(1, count_syllables(text))
    out = []
    for item in keys:
        if isinstance(item, dict):
            i, a = item.get('syllable'), item.get('affect')
        elif isinstance(item, (tuple,list)) and len(item)==2:
            i, a = item  # Allow exact replay of a serialized ActionPlan.
        else:
            raise ValueError('invalid affect key')
        if type(i) is not int or i < 0 or i >= n or (i <= out[-1][0] if out else i != 0):
            raise ValueError('syllable indices must start at zero and increase within the script')
        if not isinstance(a, (list,tuple)) or len(a)!=14 or any(type(x) not in (int,float) or not 0<=x<=1 for x in a):
            raise ValueError('each affect key requires 14 numbers in [0,1]')
        out.append((i,tuple(map(float,a))))
    return tuple(out)


def primary(i, level):
    v = np.array(PLUTCHIK_PRESETS[PLUTCHIK_NAMES[i]], dtype='f')
    v[:8] = 0.
    v[i] = .9
    return NEUTRAL + (v-NEUTRAL)*(level/.9)


@lru_cache(maxsize=2)
def _bank(encoder):
    return np.array([[encoder.encode(s,'') for s in row] for row in _PROBES])


def implicit_direction(encoder, text):
    # Use the whole sentence so an effect and its cause can support one another.
    if len(text.strip())<5 or _EXPOSITION.search(text) or re.search('如果|别让|不要|未必|并非', text):
        return None
    scores = _bank(encoder) @ encoder.encode(text,'')
    votes = .67*scores.max(axis=1) + .33*scores.mean(axis=1)
    best = int(votes.argmax())
    if best < 8 and votes[best] > .67 and votes[best]-np.max(np.delete(votes,best)) > .025:
        return primary(best,.50)
    return None


@lru_cache(maxsize=1)
def transcript_weights():
    with np.load(ROOT/'assets/mandarin-intent.npz',allow_pickle=False) as data:
        names = tuple(data['names'])
        w,b = data['weight'],data['bias']
        if (int(data['version'])!=1 or names!=('neutral','joy','fear','surprise','sadness','disgust','anger')
                or w.shape!=(len(names),512) or b.shape!=(len(names),)
                or not np.isfinite(w).all() or not np.isfinite(b).all()):
            raise ValueError('Invalid Mandarin intent readout')
    return names,w,b


def transcript_direction(encoder, text, implicit=None):
    """Use the text-only model for an unmarked speaker utterance, with a neutral option."""
    vec = encoder.encode(text,'')
    # The readout was fitted on the normalized BGE representation.
    if np.shape(vec) != (512,) or not np.isfinite(vec).all() or abs(np.linalg.norm(vec)-1.) > .005:
        return None
    names,w,b = transcript_weights()
    logits = w@vec+b
    # The readout already includes the class offsets fitted on dev speakers.
    probabilities = np.exp(logits-logits.max())
    probabilities /= probabilities.sum()
    best = int(logits.argmax())
    if implicit is not None and probabilities[best] < .40:
        return implicit
    if best == 0:
        return NEUTRAL.copy()
    # Low margins justify only a trace of the leading interpretation.
    margin = float(probabilities[best]-np.partition(probabilities,-2)[-2])
    return primary(PLUTCHIK_NAMES.index(names[best]), min(.70,.18+.68*margin))


def infer_local(encoder, words):
    # Reported feelings and instructions should not force the speaker to act them out.
    if re.search('他|她|别人|听说|如果|假如|你是不是|你怎么|不要让', words) and '我' not in words:
        return None
    found = list(_MATCH.finditer(words))
    if found:
        m = found[-1]
        prefix = words[:m.start()]
        if _NEGATION.search(prefix):
            if m.lastindex == 3 and re.search('不再|不用|不那么', prefix):
                return primary(1, .46)
            return NEUTRAL.copy()
        level = .42 if re.search('稍|有点|一点|略|有些',prefix) else .82 if re.search('太|极|非常|特别|好|真|很', words) else .68
        return primary(m.lastindex-1,level)
    return None


def route_keys(encoder, text, baseline, confidence, history=''):
    segments = []
    index = 0
    for words in _BREAK.split(text):
        count = count_syllables(words)
        if count:
            segments.append((index, infer_local(encoder,words)))
            index += count
    if not segments or not any(v is not None for _,v in segments):
        implicit = implicit_direction(encoder, text)
        # Trust and anticipation are outside the seven transcript labels.
        # With conversation context, keep the existing contextual path.
        if implicit is not None and (history.strip() or np.argmax(implicit[:8]) in (1, 7)):
            return [(0,implicit)]
        if not history.strip() and not _EXPOSITION.search(text) and encoder is not None:
            learned = transcript_direction(encoder, text, implicit)
            if learned is not None:
                return [(0,learned)]
        if implicit is not None:
            return [(0,implicit)]
        # Avoid projecting strong affect from a low-confidence, informational sentence.
        if not re.search('[!?！？]|嗯|好呀', text):
            # Factual statements without a conversation partner can abstain.
            if not history.strip() and (confidence < .30 or max(baseline[:8]) < .16 or _EXPOSITION.search(text)):
                return [(0, NEUTRAL.copy())]
            if confidence < .30:
                baseline = NEUTRAL + (baseline-NEUTRAL)*.52
        return [(0,baseline)]
    # Carry one appraisal across a cause and its consequence. A new sentence
    # or an explicit reversal can have a neutral lead-in of its own.
    first_cue = next(i for i, v in segments if v is not None)
    boundary = re.search(r'[。！？；;!?\n]|但是|可是|不过|然而|可一想|后来|现在我|终于', text)
    separate = first_cue >= 4 and boundary and 0 < count_syllables(text[:boundary.start()]) <= first_cue
    targets = [(0, NEUTRAL.copy())] if separate else []
    for i,v in segments:
        if v is None:
            continue  # An unmarked phrase carries the current intent. The audio controls its release.
        if targets and targets[-1][1][0] > 0 and v[4] > 0:
            # Let the remembered cause begin the reversal in both V10 and
            # the reaction layer. A named feeling can occur a clause later.
            for match in re.finditer(r'可一想|想到|想起|回想|回忆|可是|但是|然而|却又|可惜', text):
                lead = count_syllables(text[:match.start()])
                if targets[-1][0]+2 <= lead < i:
                    i = lead
                    break
        if targets and max(targets[-1][1][2], targets[-1][1][4]) > 0 and v[1] > 0:
            # "Now I ... finally" can start the release before the named feeling.
            # Do not cross a clause or move an unrelated mention of trust.
            for match in re.finditer(r'(?:现在|这下|如今)(?:我|我们)?(?:才|总算|终于)', text):
                lead = count_syllables(text[:match.start()])
                if targets[-1][0]+2 <= lead < i <= lead+count_syllables(match.group()):
                    i = lead
                    break
        if not targets or np.max(abs(targets[-1][1]-v))>.06:
            targets.append((i if targets else 0,v))
    # Keep compatible cues from the sentence-level reading, e.g. a surprised, happy question.
    if len(targets)==1 and targets[0][1][0] > 0 and baseline[0] > 0:
        targets[0][1][3] = min(.45, baseline[3])
    return targets[:32]
