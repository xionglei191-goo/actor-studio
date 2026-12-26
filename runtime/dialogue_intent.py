"""Conservative interpretation of completed Mandarin turns in a local conversation."""
import re

from runtime.phrase_intent import infer_local, primary


def _actor_manner(note):
    # Resolve a positive idiom before testing for a negated expression.
    # Quoted speech, an instruction to suppress a smile or a description
    # of another person's reaction is not a direction to smile.
    if not note or re.search(r'不要|不能|不是|没有|并不|假装|[“「『"]|如果|假如|让人|逗人|'
                             r'(?:别人|对方|他|她).{0,4}(?:笑|忍不住)|别.{0,5}笑|'
                             r'苦笑|冷笑|嘲笑|假笑|强颜|皮笑肉不笑', note):
        return ''
    return re.sub(r'忍不住(?:地|轻轻地?)?笑(?!话|别人)|忍俊不禁', '笑出声', note)


def delivery_quality(note):
    """Describe the manner in an actor's direction, never infer it from quoted speech."""
    note = _actor_manner(note)
    if not note or re.search(r'(?:不|无).{0,4}笑|无意', note):
        return None
    if re.search(r'害羞|不好意思|腼腆|难为情|含蓄|抹不开', note):
        return 'reserved'
    if re.search(r'逗|调侃|打趣|开玩笑|俏皮|顽皮|调皮|玩笑|戏谑', note):
        return 'playful'
    if re.search(r'笑出声|笑场|轻笑|笑着|带笑', note):
        return 'amused'
    if re.search(r'温柔|轻声|轻柔|低声|低语|小声|放轻|柔声|声音轻|轻轻地说', note):
        return 'quiet'
    return None


def delivery_span(note, text):
    """A clear front/back instruction scopes the acting beat, never the voice."""
    from runtime.phonetics import text_to_pinyin

    parts = re.split(r"后半(?:句|段|部分|截)?|下半(?:句|段|部分|截)", _actor_manner(note))
    if len(parts) != 2:
        return None
    front = re.split(r"前半(?:句|段|部分|截)?|上半(?:句|段|部分|截)|前面|起初|开头", parts[0])
    if len(front) != 2:
        return None
    first, second = (p.strip(" ，,。；;！!") for p in (front[1], parts[1]))
    plain = re.compile(r"(?:语气)?(?:先|保持|稍微|要)?(?:平静|平淡|自然|认真|严肃|中性|正常|正经|平稳)"
                       r"(?:一点|一些)?(?:地?[说讲读](?:话|完)?)?")
    if plain.fullmatch(first) and delivery_affect(second) is not None:
        late = True
    elif plain.fullmatch(second) and delivery_affect(first) is not None:
        late = False
    else:
        return None
    n, breaks = 0, []
    for item in text_to_pinyin(text):
        if item["is_pause"]:
            breaks.append(n)
        else:
            n += 1
    if n < 2:
        return None
    # Prefer a nearby actual break to the middle of a word.
    near = [i for i in breaks if n / 3 <= i <= 2 * n / 3]
    at = min(near, key=lambda i: abs(2 * i - n)) if near else n // 2
    return (at, n) if late else (0, at)


def delivery_affect(note):
    """Resolve a short *actor direction*, never the partner's transcript.

    Allow only a single unambiguous direction here. Requests for a transition,
    mixed feelings or a negation need an explicit score or the normal planner.
    """
    note = _actor_manner(note)
    if not note or re.search(r'(?:不|无).{0,4}笑|然后|转为|先.{1,12}再|但|却', note):
        return None
    choices = set()
    for clause in re.split(r'[，、。；,;！!？?]', note):
        if re.search(r'微笑|带笑|笑意|笑着|笑容|含笑|浅笑|笑出声|轻笑|喜悦|打趣|开玩笑', clause):
            choices.add('smile')
        if '惊喜' in clause:
            choices.add('delight')
        emotion = infer_local(None, clause)
        if emotion is not None and max(emotion[:8]) > 0.:
            k = int(emotion[:8].argmax())
            choices.add('smile' if k == 0 else k)
    if len(choices) != 1:
        return None
    key = choices.pop()
    soft = bool(re.search(r'稍|轻|有点|一点|略|有些|克制|忍住', note))
    if key == 'delight':
        return .62 * primary(0, .52) + .38 * primary(3, .48)
    if key == 'smile':
        return primary(0, .35 if soft else .44)
    return primary(key, .33 if soft else .43)

# A proposal has a different meaning for the addressee than for a narrator.
# Keep these categories narrower than sentiment analysis of arbitrary text.
_REPORTED = re.compile(r'如果|假如|要是|听说|据说|也许|万一|可能|别人|他|她|例如|介绍|假设|开玩笑|举个例|[“「『"]')
_OPPOSE = re.compile(r'可惜|可是|不过|但是|算了|只好|勉强|无奈|不想|不愿|不行|不去|不要|不同意|拒绝|没办法')
_NEGATE = re.compile(r'没|不|别|未|无|假|差点|并非|险些')
_SETBACK = re.compile(r'取消了|延期了|推迟了|错过了|来不及了|弄丢了|失败了|没赶上|没通过|没入选|'
                      r'只(?:剩下?|有)(?:最后)?[一两\d]+(?:张|个|份|位|天|小时)|落在.{1,9}了')
_RELIEF = re.compile(r'恢复了|找回来了|找到了|通过了|赶上了|解决了|成功了|顺利完成|平安到[达家]|好消息|'
                     r'(?:可以|能)(?:继续|正常|如期|[按照]原[定来]?(?:计划|时间|安排))')
_JOINT = re.compile(r'一起|一块儿?|咱俩|咱们|陪你|接你|帮你|我们俩|我也(?:能|可以|来|会|留)')
_OFFER = re.compile(r'要不|不如|我来|我也|可以|好[不么吗]|行不行|吧[。！ ]*$|[吗么？?]')
_ACCEPT = re.compile(r'^(?:嗯[，, ]*)?(?:好[啊呀哇哟嘞]|行[啊呀]|可以[啊呀]|太好啦|当然(?:好|行|可以)|没问题)(?:[！。，、,!\s]|$)')
_ACK = re.compile(r'(?:[嗯哦好行][，,。\s]*)?(?:我?(?:知道了|明白了|收到了?|了解了?)|[嗯哦好行])[。！!\s]*')
_PRAISE = re.compile(r'太(?:好|棒|幸运|走运)了?|真(?:好|棒|走运|幸运)|运气真好|好消息')
_ARRIVED_LATE = re.compile(r'(?:开走|关门|关了|结束|卖完|走了|散场|打烊)了?[，,。 ]*(?:我|我们)(?:就|刚|才)?到')
_STRAIN = re.compile(r'迷茫|沮丧|心里(?:很|挺|有点)?堵|失落|委屈|难过|难受|心累|心里没底|没(?:有)?(?:收到|等到)?(?:回复|回音|回应|答复)')
_RESOLVED = re.compile(r'幸好|好在|后来.{0,8}(?:好了|有了|来了)|(?:没|不|别|未)(?:有|再|是|太|那么|怎么|觉得|感到|用|要|会|算|很|真|一点)*$')
_RECOVERY = re.compile(r'(?:现在|已经|后来|总算|终于|这两天)(?:我|感觉|心情|都|也|又|已经|就){0,3}'
                       r'(?:好(?:多|点)?了|缓过来了|没事了)|(?:被)?录取了')
_NARRATIVE = re.compile(r'电影|故事|歌词|台词|写一句|翻译|转述|引用')
_HEAR_ME = re.compile(r'(?:别|不要|不用|不想听)(?:再|先|急着|着急|你|给我|跟我|帮我|说|讲|什么|那些|提|出)*'
                      r'(?:建议|主意|大?道理|劝我|安慰我)|(?:请|你)?(?:就|只要)听我(?:说|讲)|'
                      r'我(?:就|只)?想(?:跟你|和你)?(?:说说|聊聊|吐槽|抱怨|倾诉)(?:几句|两句)?(?=[。，、！!?,？\s]|$)')


def personal_strain(text):
    """Restrict the extra listening cue to a present, unambiguous disclosure."""
    if (_REPORTED.search(text) or _NARRATIVE.search(text) or _RELIEF.search(text) or _RECOVERY.search(text)
            or re.search(r'[？?吗]|怎么|是不是|你(?:很|也|有点|觉得)', text)):
        return False
    match = _STRAIN.search(text)
    return bool(match and not _RESOLVED.search(text[:match.start()])
                and not re.search(r'但|不过|后来|现在好了|已经好了', text[match.end():]))


def listen_request(text):
    if not _REPORTED.search(text) and not re.search(r'比如|举例|引用|翻译|不是(?:让你)?(?:别|不要|不用)', text):
        found = list(_HEAR_ME.finditer(text))
        if found:
            return found[-1]
    return None


def mixed_outcome(text):
    """A positive appraisal followed by a setback can be ironic. Leave it open."""
    praise = _PRAISE.search(text)
    if not praise or _REPORTED.search(text):
        return False
    event = text[praise.end():]
    adverse = _SETBACK.search(event) or _ARRIVED_LATE.search(event)
    if not adverse or _RELIEF.search(event) or re.search(r'幸好|好在', event):
        return False
    return not re.search(r'(?:差点|险些|没有|没|未|不)(?:就|被|又|再)?$', event[:adverse.start()])


def _invitation(text):
    clean = re.sub('要不|不如|好不好|行不行|能不能|可不可以', '', text)
    return _JOINT.search(text) and _OFFER.search(text) and not (_NEGATE.search(clean) or _OPPOSE.search(text))


def uncertain_event(text):
    """Prevent an older keyword fallback from reversing a declined interpretation."""
    return bool(_REPORTED.search(text) or re.fullmatch(r'可不是[嘛吗么][。！! ]*', text)
                or (_STRAIN.search(text) and not personal_strain(text) and not re.search(r'[？?吗]|是不是|怎么', text))
                or ((_NEGATE.search(text) or _OPPOSE.search(text))
                and (_SETBACK.search(text) or _RELIEF.search(text) or _RECOVERY.search(text))))


def partner_event(text):
    """Acknowledge limitations, relief and invitations with different strengths."""
    if not text or _REPORTED.search(text):
        return None
    if re.fullmatch(r'(?:[哈][、，, ]*){3,}[。！!… ]*', text):
        # A sound, not a response affect. Only the live listener can decide
        # whether it is congruent with the actor's recent performance.
        return "笑声", 0., 0., None
    if _invitation(text):
        # An invitation warrants interest. Only the actor's reply can accept it.
        return "邀约", .39, .30, primary(7, .34)
    if re.search(r'吗|么|[？?]|是不是|能不能', text):
        return None
    if _NARRATIVE.search(text) and _STRAIN.search(text):
        return None
    # A turn can close on relief after describing a difficult stretch. Let
    # only a definite, unnegated resolution override the earlier situation.
    if (recovery := _RECOVERY.search(text)) and not _NARRATIVE.search(text):
        before, after = text[:recovery.start()], text[recovery.end():]
        clause = re.split(r'[，,。！]|但是|不过|可是', before)[-1]
        if (not re.search(r'没|不|别|未|差点|并非|险些|以为', clause)
                and not re.search(r'但|可是|不过|却', after) and not _STRAIN.search(after)
                and not _SETBACK.search(after)):
            return "宽心", .32, .38, primary(1, .32)
    if personal_strain(text):
        return "关切", .35, -.32, primary(4, .28)
    if _SETBACK.search(text) and not _NEGATE.search(re.sub('没赶上|没通过|没入选|来不及了', '', text)):
        return "关切", .43, -.48, primary(2, .36)
    if _RELIEF.search(text) and not _NEGATE.search(text) and not _OPPOSE.search(text):
        return "宽心", .36, .53, primary(0, .37)
    return None


def reply_attitude(history, text):
    """Use only the last known statement and an unambiguous response."""
    statements = re.findall(r'[^。！？!?；;\n]+[。！？!?；;]*', history.strip())
    prior = statements[-1].strip() if statements else ''
    if not prior or _REPORTED.search(prior) or _OPPOSE.search(text) or _REPORTED.search(text):
        return None
    if (_ACCEPT.search(text.strip()) and _invitation(prior)
            and not re.search(r'没(?!问题)|不|别|拒|[？?]', text)):
        return "joy", .42, "欣然接受对方的提议"
    if (personal_strain(prior) and
            re.search(r'我(?:在|听着)|听起来|确实|挺难|不好受|难熬|不容易|有点心疼', text)
            and not re.search(r'恭喜|高兴|太好了|[?？]', text)):
        return "loss", .29, "轻声回应，给对方留出继续说话的空间"
    if _ACK.fullmatch(text.strip()):
        cue = partner_event(prior)
        # A short acknowledgement offers little acoustic contrast. Reuse the
        # gaze-first and release-first phrases, at low drive and without lips.
        if cue and cue[0] == "关切":
            return "loss", .30, "听到变故，略作消化再看向对方"
        if cue and cue[0] == "宽心":
            return "relief", .39, "听到好消息，放松地回应"
    return None


_VOICE_THRESHOLD = .28


def response_targets(encoder, text, partner):
    """Plan the actor's own speech act. A recalled event is not a new emotional cue."""
    from runtime.phrase_intent import NEUTRAL, route_keys
    from runtime.v9_performance import PLUTCHIK_NAMES

    reaction = reply_attitude(partner, text)
    if mixed_outcome(partner):
        targets = [(0, NEUTRAL)]
    elif reaction:
        kind, amount, _ = reaction
        targets = [(0, primary({"loss": 4, "relief": 1, "joy": 0}[kind], amount))]
    elif re.match(r"^(?:哇|真好|好呀|那)?[，！ ]*(?:恭喜|祝贺|真替你高兴|真为你高兴)", text):
        targets = [(0, primary(0, .40))]
    else:
        # Use the Mandarin text readout with a neutral fallback instead of a blend
        # of all previous speakers' archetypes. Preserve genuine phrase changes.
        targets = route_keys(encoder, text, NEUTRAL, 0., "")

    def moderate(v):
        peak = max(v[:8])
        # A plain automatic question can be read as a weak startle, disgust
        # or anger. Don't add a rebuke below the voice's expressive threshold.
        # Preserve small affiliative cues and the contrast of multi-part lines.
        kind = PLUTCHIK_NAMES[int(v[:8].argmax())]
        if peak < .20 or (len(targets) == 1 and peak < _VOICE_THRESHOLD
                          and kind in ("surprise", "disgust", "anger")):
            return NEUTRAL.copy()
        return NEUTRAL + (v - NEUTRAL) * min(1., .43 / float(peak))

    targets = [(i, moderate(v)) for i, v in targets]
    # Both the voice and the character follow the same restrained direction.
    descriptions = ("略带笑意", "放松温和", "稍微有些担心", "有一点惊讶",
                    "轻声关切", "略有迟疑", "认真坚定", "带一点期待")
    tones = []
    for _, v in targets:
        tone = descriptions[int(v[:8].argmax())] if max(v[:8]) >= _VOICE_THRESHOLD else "平静自然"
        if not tones or tones[-1] != tone:
            tones.append(tone)
    delivery = "像面对面聊天一样说普通话，" + "，随后".join(tones[:3]) + "，语气克制。"
    return targets, delivery
