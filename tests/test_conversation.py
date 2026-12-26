"""Closed-loop tests with local PCM. No local LLM, audio device or network needed."""
import asyncio
from contextlib import asynccontextmanager
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from starlette.websockets import WebSocketDisconnect

from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster
from runtime.conversation import BLOCK, Conversation, Endpoint, Exchange, Segment, private_origin
from runtime.local_reply import (DEFAULT_MODEL, LocalReply, _available_devices, _check_stage_memory, _stage_free_mib,
                                 messages, recall, spoken_line, spoken_turn)
from runtime.dialogue_intent import partner_event, personal_strain, reply_attitude, response_targets
from runtime.phrase_intent import NEUTRAL, primary
from runtime.reaction_api import router_for


def audio(voice, silence=0):
    t = np.arange(voice * BLOCK) / 16000
    syllables = .06 * (1 + .52 * np.sin(2 * np.pi * 7 * t)) * np.sin(880 * t)
    return np.r_[syllables, np.zeros(silence * BLOCK)].astype("f")


class EndpointTests(unittest.TestCase):
    def test_background_noise_is_not_a_turn(self):
        rng = np.random.default_rng(172)
        hiss = rng.normal(0, .025, 32000)
        for noise in (hiss, np.convolve(hiss, np.ones(10) / 3.1, "same"),
                      .025 * np.sin(np.arange(32000) * np.pi / 80) + .05 * hiss):
            signal = np.r_[np.zeros(6400), noise, np.zeros(9600)].astype("f")
            for playing in (False, True):
                self.assertEqual(list(Endpoint().feed(signal, playing)), [])

    def test_quiet_syllables_can_interrupt(self):
        import soundfile as sf
        from scipy.signal import resample_poly
        from runtime.rig import ROOT

        speech, rate = sf.read(ROOT / "evidence/response-20261219/audio/00.wav", dtype="float32")
        speech = resample_poly(speech, 16000, rate)
        speech *= .007 / np.sqrt(np.mean(speech**2))
        events = list(Endpoint().feed(np.pad(speech, (0, 16000)), True))
        self.assertEqual(events[0], "start")
        self.assertTrue(events[1].final)

    def test_packet_size_independent_no_false_stop_or_click(self):
        x = np.r_[audio(1, 29), audio(19, 11), audio(7, 37), audio(29, 27)]
        def detect(packet):
            v = Endpoint()
            events = []
            for i in range(0, len(x), packet):
                for event in v.feed(x[i:i+packet], False):
                    events.append(event if event == "start" else (event.end_sample, event.pcm.tobytes()))
            return events
        for size in [137, 320, 1600]:
            events = detect(size)
            self.assertEqual(events, detect(942))
            self.assertEqual(events[::2], ["start", "start"])
            self.assertEqual(events[1][0], BLOCK * (30 + 19 + 11 + 7 + 20))

    def test_long_sentence_does_not_trigger_mid_word_reply(self):
        detector = Endpoint()
        events = list(detector.feed(audio(671, 35), False))
        self.assertEqual(events[0], "start")
        self.assertEqual([e.final for e in events[1:]], [False, True])
        self.assertLessEqual(max(len(e.pcm) for e in events[1:]), 600 * BLOCK)
        state = Exchange()
        state.recognized("今天我想说，", events[1])
        self.assertFalse(state.ready)
        state.recognized("风景真好。", events[2])
        self.assertTrue(state.ready)
        self.assertEqual(state.heard, "今天我想说，风景真好。")

    def test_wait_instruction_and_stale_ack(self):
        e = Exchange()
        end = Segment(16000, audio(1), True)
        e.recognized("等一下，我还没说完。", end)
        self.assertFalse(e.ready)
        self.assertFalse(e.heard)
        e.recognized("外面下雪了。", end)
        proposal = e.propose("我知道了。")
        self.assertFalse(e.finish("stale", played=True))
        self.assertFalse(e.memory)
        self.assertTrue(e.finish(proposal["utterance_id"], played=False))
        self.assertNotIn("我知道了", str(messages("还记得吗？", list(e.memory))))
        self.assertEqual(messages("我们去吃饭吧。", list(e.memory))[-1]["content"], "我们去吃饭吧。")
        self.assertIn("外面下雪了", str(e.memory))
        self.assertFalse(e.finish(proposal["utterance_id"], played=True))

    def test_request_for_time_is_not_a_reply_cue(self):
        for words in ("先等等。","你等一下。","我还没说完。","请听我说完再回答。","等一会儿",
                      "稍等一下，我的话还没说完呢。","请等一下，别插话。"):
            e = Exchange()
            end = Segment(12000, audio(1), True)
            e.recognized(words, end)
            self.assertFalse(e.ready, words)
            e.recognized("明天再来吧。", end)
            self.assertEqual(e.heard, "明天再来吧。")
            self.assertTrue(e.ready)

    def test_silence_finishes_a_thought_but_waiting_keeps_it_open(self):
        end = Segment(16000, audio(1), True)
        for quiet in ("我想静静。", "其实我想一个人安静一会儿。", "先让我静一静吧。"):
            e = Exchange()
            e.recognized("这几天有点累，" + quiet, end)
            self.assertFalse(e.ready)
            self.assertFalse(e.heard)
            self.assertEqual(list(e.memory), [("这几天有点累", "")])
            e.recognized("今天周几？", end)
            self.assertEqual(e.heard, "今天周几？")
            self.assertTrue(e.ready)
        e = Exchange()
        e.recognized("我刚才的意思，听我讲完。", end)
        self.assertFalse(e.ready)
        e.recognized("我想换个办法。", end)
        self.assertEqual(e.heard, "我刚才的意思，我想换个办法。")
        self.assertTrue(e.ready)
        e = Exchange()
        e.recognized("她说，我想静静。", end)
        self.assertTrue(e.ready)

    def test_recall_uses_only_partner_and_keeps_precision(self):
        memory = [("我周四下午五点半出发。","四点吗？"),("车票花了95元。","好的。")]
        self.assertEqual(recall("你记得我几点走吗？",memory),"下午五点半")
        self.assertEqual(recall("刚才说车票多少钱来着？",memory),"95元")
        self.assertIsNone(recall("给我算算总共要多少钱。",memory))
        self.assertEqual(recall("咱们说好几点出发？",memory+[("改到晚上七点吧。","")]),"")
        for unit in ("两周", "三个月", "23分钟", "四十秒", "两个半小时"):
            self.assertEqual(recall("刚才说等了多久来着？",[("我等了"+unit+"。","")]), unit)

    def test_only_explicit_confirmed_changes_replace_the_original_schedule(self):
        memory = [("原先约好周二中午十二点碰面。", "你说周六吗？")]
        def day(heard):
            return recall("我们说好星期几见？", memory + [(heard, "")])
        self.assertEqual(day("周二不行，改在周五了。"), "周五")
        self.assertEqual(day("改到周四上午十点半了。"), "周四")
        for text in ("要不改到周四吧。", "不改到周日。", "谁说改成周日了？",
                     "还在考虑改到周日。", "她说改成周日了。", "也可能换到周六。"):
            self.assertEqual(day(text), "", text)
        self.assertEqual(recall("刚才说几点见来着？", memory + [("改到下午三点半了。", "")]), "下午三点半")
        self.assertIsNone(recall("你觉得应该约在星期几？", memory))

    def test_turn_about_a_personal_setback_shares_a_restrained_cue(self):
        from runtime.listener_response import appraisal
        for words in ("我这两天有点迷茫。", "投出去以后到今天都没回音。", "我挺委屈的。"):
            self.assertEqual(partner_event(words)[0], "关切")
            cues, tone = response_targets(None, "确实挺难熬的。", words)
            self.assertIn("轻声关切", tone)
            self.assertLessEqual(max(cues[0][1][:8]), .31)
        for words in ("我没有觉得难过。", "他有点失落。", "如果我迷茫呢？", "你委屈吗？",
                      "我不再感到迷茫了。", "前面很难受，不过现在好了。", "听说你没收到回复。",
                      "片子里有一句台词是我很失落。", "之前我很失落，后来找到了办法。"):
            self.assertFalse(personal_strain(words), words)
            self.assertIsNone(reply_attitude(words, "确实挺难熬的。"), words)
        for words in ("片子里有一句台词是我很失落。", "我没有那么难过了。", "差点被录取了。"):
            self.assertIsNone(appraisal(words, contextual=True), words)
        for words in ("前面很难受，不过现在好了。", "我之前挺失落的，刚才收到消息说我被录取了。"):
            self.assertEqual(appraisal(words, contextual=True)[0], "宽心", words)
            self.assertEqual(reply_attitude(words, "嗯，我知道了。")[0], "relief")
        self.assertEqual(appraisal("你难过吗？", contextual=True)[0], "询问")

    def test_confirmations_keep_the_actual_time_but_leave_questions_and_reactions_alone(self):
        for said, broken, fact in (
            ("早上5点半。", "早上五点。准备出发吧。", "早上5点半"),
            ("下午两点半。", "好的，下午两点十分。", "下午两点半"),
            ("周五十八点四十五分。", "周五晚上八点半。", "周五十八点四十五分"),
            (" 12:05。", "十二点了。", "12:05"),
            ("早上 9 点。", "是早上9点半吗？", "早上9点"),
        ):
            self.assertEqual(spoken_turn(said, broken), f"嗯，{fact}。")
        for said, reply in (
            ("晚上十点三刻。", "好晚了。"), ("一点。", "好，一点点就行。"),
            ("五点半再加半小时。", "六点。"), ("下午三点吧，或者四点半？", "四点半。"),
            ("明天上午十一点半？", "我记得是十点半。"), ("下午3点15分。", "好的，下午3点15分。"),
        ):
            self.assertEqual(spoken_turn(said, reply), reply)

    def test_armed_visual_lead_does_not_count_as_played_speech(self):
        b = BioFrameBroadcaster(udp_enabled=False)
        settings = dict(performance_session="one", dialogue_profile="generic", seed=42)
        b.open_listener("my-input", **settings)
        self.assertTrue(b.awaiting_playout("my-input", "a"))
        self.assertFalse(b.awaiting_playout("other", "a"))
        clock = AudioPlayoutClock()
        b.start_utterance("a", {}, audio_playout=clock, **{k: v for k, v in settings.items() if k != "seed"})
        cursor = dict(sample=0, rate=24000, buffered=24000, lead_ms=230, moving=True)
        clock.update(cursor)
        self.assertTrue(b.awaiting_playout("my-input", "a"))
        self.assertFalse(b.awaiting_playout("my-input", "b"))
        clock.update({**cursor, "sample": 128})
        self.assertFalse(b.awaiting_playout("my-input", "a"))

    def test_reply_direction_is_coherent_and_bounded(self):
        def check(words, partner, expected, phrase):
            targets, delivery = response_targets(None, words, partner)
            self.assertEqual(int(np.argmax(targets[0][1][:8])), expected)
            self.assertLessEqual(float(max(targets[0][1][:8])), .431)
            self.assertIn(phrase,delivery)
        check("恭喜你！","今天终于顺利完成了。",0,"笑意")
        check("我知道了。","考试没通过。",4,"关切")
        check("我知道了。","问题解决了。",1,"温和")
        with patch("runtime.phrase_intent.route_keys",return_value=[(0,NEUTRAL),(3,primary(4,.75)),(9,primary(0,.82))]):
            targets,voice=response_targets(None,"一个有转折的回答。","")
            self.assertEqual([x for x,_ in targets],[0,3,9])
            self.assertLess(voice.index("关切"),voice.index("笑意"))
            self.assertLessEqual(max(float(max(v[:8])) for _,v in targets),.431)

    def test_automatic_clarification_does_not_project_a_weak_rebuke(self):
        for index in (3, 5, 6):
            with self.subTest(index=index), patch("runtime.phrase_intent.route_keys",
                    return_value=[(0, primary(index, .24))]):
                keys, voice = response_targets(Mock(), "你现在有空吗？", "我正好路过。")
                np.testing.assert_array_equal(keys[0][1], NEUTRAL)
                self.assertIn("平静自然", voice)
        with patch("runtime.phrase_intent.route_keys", return_value=[(0, primary(0, .24))]):
            keys, _ = response_targets(None, "那太好啦。", "已经到了。")
            self.assertAlmostEqual(keys[0][1][0], .24)

    def test_auto_reply_keeps_clear_protest_and_does_not_flatten_a_contrast(self):
        with patch("runtime.phrase_intent.route_keys", return_value=[(0, primary(6, .4))]):
            targets, voice = response_targets(None, "你凭什么替我选？", "我替你做了决定。")
            self.assertAlmostEqual(targets[0][1][6], .4)
            self.assertIn("认真坚定", voice)
        with patch("runtime.phrase_intent.route_keys", return_value=[(0, primary(3, .24)), (5, primary(0, .4))]):
            targets, voice = response_targets(None, "刚才没想到，后来很高兴。", "")
            self.assertAlmostEqual(targets[0][1][3], .24)
            self.assertIn("笑意", voice)
        explicit, voice = response_targets(None, "我很生气！", "我正好路过。")
        self.assertGreater(explicit[0][1][6], .28)
        self.assertIn("认真坚定", voice)

    def test_spoken_output_is_text_not_model_commands(self):
        self.assertEqual(spoken_line("助手：（点头）我听见了。\n用户：还有呢？"), "我听见了。")
        self.assertEqual(spoken_line("🎉 太棒了！🙌🏻"), "太棒了！")
        self.assertEqual(spoken_line("现在是19:05，花了￥85。"), "现在是19:05，花了￥85。")
        for invalid in ["（点头）", "a" * 500, "<speak>回答</speak>", "甲" * 44]:
            with self.assertRaises(ValueError):
                spoken_line(invalid)

    def test_late_resume_does_not_steal_different_session(self):
        b = BioFrameBroadcaster(udp_enabled=False)
        settings = dict(performance_session="a", dialogue_profile="generic", seed=42)
        b.open_listener("first", **settings)
        b.open_listener("other", **{**settings, "performance_session":"b"})
        self.assertFalse(b.resume_listener("first", "old", **settings))
        self.assertTrue(b.append_listener("other", []))

    def test_only_loopback_can_start_local_reply_process(self):
        def check(peer, host, origin):
            ws = SimpleNamespace(client=SimpleNamespace(host=peer), headers={"host":host, "origin":origin})
            return bool(private_origin(ws))
        self.assertTrue(check("127.0.0.1","127.0.0.1:8764","http://127.0.0.1:8764"))
        self.assertFalse(check("192.0.2.1","localhost","http://localhost"))
        self.assertFalse(check("::1","localhost","http://elsewhere"))
        self.assertFalse(check("127.0.0.1","elsewhere","http://elsewhere"))


class ReplyPreparationTests(unittest.TestCase):
    def test_reaction_can_precede_pcm_but_phones_wait_for_playout(self):
        from runtime.attention import attach_to_broadcaster
        from runtime.bioframe_stream import AudioPlayoutClock
        from runtime.rig import FACE
        from runtime.turn_face import ORAL_DYNAMIC_CHANNELS

        def run(affect, mode=True, seconds=1):
            b = BioFrameBroadcaster(udp_enabled=False)
            attach_to_broadcaster(b)
            plan = {"affect": affect, "valence": .36 if affect[0] else -.35 if affect[4] else 0.}
            b.start_utterance("example", plan, audio_playout=AudioPlayoutClock(), auto_reply=mode,
                              performance_session="test", dialogue_profile="generic")
            rows = [b.emit_tick(1/60, b._stream_start_mono + (i+1)/60) for i in range(60 * seconds)]
            for f in rows:
                self.assertEqual(f.clock.stage, "pre_speech")
                self.assertEqual(f.clock.sample_index, 0)
                self.assertEqual(f.l3_organs.bilabial_seal, 0)
            return np.array([f.l2_face for f in rows])

        joy, concern = primary(0, .40), primary(4, .40)
        warm, calm, care = run(joy, seconds=4), run(NEUTRAL), run(concern)
        control = run(joy, False)
        smile = FACE.index("mouthSmileLeft")
        self.assertTrue(.08 < warm[34, smile] < .22)
        self.assertLess(warm[-1, smile], .01)
        self.assertLess(np.abs(np.diff(warm[:, smile])).max(), .025)
        self.assertLess(max(calm[:, smile].max(), control[:, smile].max(), care[:, smile].max()), .01)
        self.assertGreater(care[34, FACE.index("browInnerUp")], .06)
        np.testing.assert_array_equal(control[:, ORAL_DYNAMIC_CHANNELS], warm[:60, ORAL_DYNAMIC_CHANNELS])


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_speaker_can_supply_their_name_and_preference(self):
        planner = LocalReply()
        turns = [("我叫周明远。", "你叫小周吧？"), ("你以后叫我阿远就好。", "")]
        with patch.object(planner, "_complete", AsyncMock()) as llm:
            self.assertIn("叫你阿远", await planner.answer("那下回见，你准备怎么称呼我？", turns))
            self.assertIn("叫你阿远", await planner.answer("下次聊天你打算叫我什么？", turns))
            self.assertIn("叫你小林", await planner.answer("你准备怎么称呼我？", [("你好，我叫小林。", "")]))
            self.assertIn("周明远", await planner.answer("你还记得我叫什么名字吗？", turns))
            self.assertIn("叫你林老师", await planner.answer("叫我林老师吧，你会怎么叫我？", turns))
            self.assertIn("你希望", await planner.answer("你打算叫我什么呀？", []))
            self.assertIn("你希望", await planner.answer("你怎么称呼我？", turns + [("别再叫我阿远。", "")]))
            self.assertNotIn("周明远", await planner.answer("我叫什么？", turns + [("嗯。", "")] * 4))
            llm.assert_not_awaited()

    async def test_address_questions_leave_other_speakers_and_actions_alone(self):
        planner = LocalReply()
        history = [("我叫小张吃饭。", "你叫小张。"), ("我妹叫小桥。", "")]
        with patch.object(planner, "_complete", AsyncMock(return_value="嗯，接着说。")) as llm:
            self.assertIn("不确定", await planner.answer("我叫什么名字？", history))
            self.assertIn("不确定", await planner.answer("我的名字是什么？", [("你就叫我小桥吧。", "")]))
            for text in ("我怎么称呼你？", "她怎么叫我？", "你叫我什么事？", "你打算怎么叫我起床？",
                         "他说，你要怎么称呼我？", "你想让我叫你什么？", "我的猫叫什么名字？"):
                self.assertEqual(await planner.answer(text, history), llm.return_value, text)

    async def test_audio_only_replies_respect_the_available_evidence(self):
        planner = LocalReply()
        for text in ("你看得见我吗？", "你现在能看到我的帽子吗？", "可以看见我吗？"):
            self.assertIn("看不到", await planner.answer(text, []))
        for text in ("你还记得咱们上次见面吗？", "咱俩以前见过吗？"):
            self.assertIn("没法确认", await planner.answer(text, []))
        with patch.object(planner, "_complete", AsyncMock(return_value="你多说一点吧。")) as llm:
            for text in ("他看得见我吗？","你觉得我们周末见面吗？","你记得我上次说的故事吗？"):
                self.assertEqual(await planner.answer(text, []), llm.return_value)

    async def test_explicit_listening_request_yields_to_a_new_question_or_new_exchange(self):
        planner = LocalReply()
        with patch.object(planner, "_complete", AsyncMock(return_value="确实挺难的，你可以再试一次。")) as llm:
            first = "我想抱怨两句，别急着给我建议。"
            response = await planner.answer(first, [])
            self.assertIn("听", response)
            llm.assert_not_awaited()
            turns = [(first, response)]
            self.assertEqual(await planner.answer("等了四个小时，还是没轮到。", turns), "确实挺难的。")
            for words in ("那你觉得我该怎么办？", "换个话题吧。", "你能不能给我一个建议？"):
                self.assertEqual(await planner.answer(words, turns), llm.return_value)
            self.assertEqual(await planner.answer("今天排了很久的队。", []), llm.return_value)
            self.assertEqual(await planner.answer("轮到我就卖光了。", turns + [("你怎么想？", "嗯。")]), llm.return_value)
            self.assertEqual(await planner.answer("轮到我就卖光了。", turns + [("嗯。", "好。")]*4), llm.return_value)
            self.assertEqual(await planner.answer("请翻译‘不用给我建议’。", turns[1:]), llm.return_value)

    async def test_actor_does_not_invent_an_outing_or_promise_to_go_somewhere(self):
        planner = LocalReply()
        with patch.object(planner, "_complete", AsyncMock(return_value="我想想。")) as llm:
            for text in ("你能来车站等我吗？", "你能去机场接我一下吗？", "你能替我取个快递吗？",
                         "你还记得我们昨天一起喝的茶吗？", "你以前去过大连吗？"):
                self.assertNotEqual(await planner.answer(text, []), llm.return_value, text)
            llm.assert_not_awaited()
            for text in ("能帮我想想怎么接我妈吗？", "能不能推荐一部电影？", "你能帮我取个名字吗？",
                         "你可以来接我下一句吗？", "请帮我写一句台词，你能来车站等我吗？"):
                self.assertEqual(await planner.answer(text, []), llm.return_value, text)

    async def test_drop_a_mirrored_title_only_when_it_addresses_the_actor(self):
        self.assertEqual(spoken_turn("老师，你觉得呢？", "挺好的，老师。"), "挺好的。")
        self.assertEqual(spoken_turn("妈妈，你说。", "妈，我听着。"), "我听着。")
        self.assertEqual(spoken_turn("行啊，爸，你说。", "没问题，儿子。"), "没问题。")
        self.assertEqual(spoken_turn("妈妈，你说。", "我听见你说女儿了。"), "我听见你说女儿了。")
        self.assertEqual(spoken_turn("老师，你觉得呢？", "你可以问问老师。"), "你可以问问老师。")
        self.assertEqual(spoken_turn("我爸说，老师，你好。", "您好，老师。"), "您好，老师。")

    async def test_generated_commitments_do_not_change_the_speakers_plans(self):
        planner = LocalReply()
        with patch.object(planner, "_complete", AsyncMock()) as llm:
            for heard, draft, expected in (
                ("我明天下午五点半出发。", "好的，我会准时到达。", "嗯，明天下午五点半。"),
                ("跟朋友约好早上八点去。", "好，我们早上八点见。", "嗯，早上八点。"),
                ("早上5点半。", "好的，早上5点半见。", "嗯，早上5点半。"),
                ("周六下午两点。", "好的，我会准时的。", "嗯，周六下午两点。"),
                ("下午两点半。", "那你还有点时间。", "那你还有点时间。"),
                ("约在周二或者周三。", "我们约在周三上午十点。", "时间还没定下来，对吧？"),
                ("改到周六下午两点半了。", "改成周六下午两点了。", "嗯，改到周六下午两点半了。"),
                ("论文答辩刚结束。", "恭喜你通过了论文答辩。", "现在情况怎么样？"),
                ("答辩通过了。", "恭喜你通过了答辩。", "恭喜你通过了答辩。"),
                ("我爸说，你怎么称呼我？", "您好，我是您的女儿。", "我在这儿陪你聊天呢。"),
                ("来演一段戏。", "爸爸，我是你的女儿。", "爸爸，我是你的女儿。"),
                ("请替我写一句台词。", "我会准时到达。", "我会准时到达。"),
                ("陪陪我吧。", "我会陪你聊的。", "我会陪你聊的。"),
                ("我在内地长大，想去看海。", "确实，我也是内陆长大的。你想去哪片海？", "你想去哪片海？"),
                ("我家以前在北方。", "我从小就住在北方。", "我没有这样的亲身经历。"),
                ("想听听你的意见。", "我也是这么想的。", "我也是这么想的。"),
                ("你听到了吗？", "我在听你说你长大的地方。", "我在听你说你长大的地方。"),
                ("请翻译这句。", "我去过很多地方。", "我去过很多地方。"),
                ("请你扮演渔民。", "我从小就在海边长大。", "我从小就在海边长大。"),
            ):
                llm.return_value = draft
                self.assertEqual(await planner.answer(heard, []), expected)

    async def test_context_can_start_and_stop_a_scene_or_release_an_earlier_request(self):
        planner = LocalReply()
        scene = [("演一段车站等人的对话，我来演乘客。", "好啊。")]
        with patch.object(planner, "_complete", AsyncMock(return_value="好，我马上过去。")) as llm:
            self.assertEqual(await planner.answer("你能来接我吗？", scene), llm.return_value)
            self.assertIn("没法", await planner.answer("你能来接我吗？", scene + [("不演了。", "好。")]))
        recent = [("我想吐槽两句，先别劝我。", "我听着呢。"), ("文档没保存。", "可惜。")]
        new = messages("怎么办？", recent)
        self.assertEqual(new[1:], messages("怎么办？", recent[1:])[1:])
        self.assertIn("先别劝我", str(messages("写了半天。", recent)))
        self.assertIn("我在搬家", str(messages("怎么做？", [("我在搬家，别给我建议。", "嗯。")])))

    async def test_congratulations_keep_the_subject_and_only_one_language(self):
        planner = LocalReply()
        with patch.object(planner, "_complete", AsyncMock(return_value="太厉害了！恭喜你姐姐！")):
            self.assertEqual(await planner.answer("我姐姐拿到证了！", []), "恭喜你姐姐！")
        self.assertEqual(spoken_turn("我得奖了。", "真棒啊！ Congratulations!"), "真棒啊！")
        self.assertEqual(spoken_turn("我们赢了！", "太好了！再接再厉啊！"), "太好了！")
        for heard, line in [
            ("请用英语祝贺我。", "太好了！Congratulations!"),
            ("比赛结束了，再鼓励我一句。", "不错啊！继续加油。"),
            ("刚到家。", "太好了！早点休息吧。"),
            ("我找到了。", "太好了！记得核对一下号码。"),
            ("我得奖了。", "太好了！你准备怎么庆祝？"),
            ("我妹妹毕业了！", "恭喜妹妹！恭喜全家！"),
            ("就快到了。", "太好了！Stay there!"),
            ("我赢啦。", "太好了！还要继续加油，累了就休息。"),
        ]:
            self.assertEqual(spoken_turn(heard, line), line)

    async def test_conflicting_outcome_stays_open_for_clarification(self):
        from runtime.listener_response import appraisal
        planner = LocalReply()
        for text in ("运气真好，店打烊了我才到。","太棒了，活动取消了。","真幸运，又没赶上。"):
            self.assertIsNone(appraisal(text, contextual=True))
            line = await planner.answer(text, [])
            self.assertIn("？", line)
            targets, voice = response_targets(None, line, text)
            np.testing.assert_array_equal(targets[0][1], NEUTRAL)
            self.assertNotIn("笑",voice)
        with patch.object(planner, "_complete", AsyncMock(return_value="是呀。")) as llm:
            for text in ("好消息，比赛恢复了。","太好了，差点就错过了。","真好，这次没有失败。",
                         "真幸运，车还没开走我就到了。","活动取消了，不过现在又恢复了。"):
                self.assertEqual(await planner.answer(text, []), llm.return_value, text)

    async def test_memory_does_not_guess_a_time_from_the_assistant_answer(self):
        planner = LocalReply()
        self.assertIn("没记准", await planner.answer("记得我说几点走吗？", [("明天出门。", "上午三点？")]))
        self.assertIn("十分钟",await planner.answer("你记得我等了多久吗？",[("等了十分钟。","")]))

    def setUp(self):
        self.model = AsyncMock()
        self.model.answer.return_value = "慢慢说。"
        self.listener = Mock()
        self.listener.push.return_value = []
        self.stage = Mock()
        self.call = Conversation(self.model, self.listener, self.stage, "one", {})
        self.addAsyncCleanup(self.call.close)

    async def send(self, x):
        result = []
        for i in range(0, len(x), 5 * BLOCK):
            result.extend(await self.call.push(x[i:i+5*BLOCK]))
        return result

    @patch("runtime.conversation.recognize", return_value="可以开始了。")
    async def test_quiet_preview_does_not_commit_before_real_endpoint(self, rec):
        self.assertEqual(await self.send(audio(25, 10)), [])
        self.assertIsNotNone(self.call.preview)
        await self.call.preview[2]
        self.assertEqual(await self.send(audio(0, 9)), [])
        self.model.answer.assert_not_awaited()
        self.assertEqual(self.call.turn.heard, "")
        after = await self.send(audio(0, 32))
        self.assertEqual([x["type"] for x in after], ["heard", "reply"])
        self.assertIsNone(self.call.preview)
        self.assertEqual(rec.call_count, 1)
        np.testing.assert_array_equal(rec.call_args.args[0], audio(25, 20))

    @patch("runtime.conversation.recognize", side_effect=["只听了前半段。", "这是完整的话。"])
    async def test_continuation_discards_speculation_and_never_replies_twice(self, rec):
        self.assertEqual(await self.send(audio(25, 10)), [])
        await self.call.preview[2]
        self.assertEqual(await self.send(audio(20, 12)), [])
        self.assertEqual(rec.call_count, 1)
        after = await self.send(audio(0, 50))
        self.assertEqual(after[-1]["history"], "这是完整的话。")
        self.model.answer.assert_awaited_once_with("这是完整的话。", [])
        self.assertEqual(rec.call_count, 2)

    @patch("runtime.conversation.recognize", return_value="完整输入。")
    async def test_soft_audio_is_not_replaced_by_the_silent_preview(self, rec):
        await self.send(audio(25, 10))
        await self.call.preview[2]
        end = self.call.preview[0]
        clip = audio(25, 20)
        clip[-BLOCK:] = .003
        task = await self.call.recognize_segment(Segment(end, clip, True))
        self.assertEqual(await task, "完整输入。")
        self.assertEqual(rec.call_count, 2)
        np.testing.assert_array_equal(rec.call_args.args[0], clip)

    @patch("runtime.conversation.recognize", side_effect=["天黑了。", "我先回去。"])
    async def test_barge_in_while_playing_never_commits_unheard_reply(self, rec):
        self.stage.awaiting_playout.return_value = False
        events = await self.send(audio(23, 65))
        first = next(e for e in events if e["type"] == "reply")
        self.assertEqual(await self.send(audio(3, 13)), [])
        events = await self.send(audio(26, 72))
        self.assertEqual([e["type"] for e in events], ["interrupt", "heard", "reply"])
        self.assertEqual(events[0]["utterance_id"],first["utterance_id"])
        self.assertNotIn("慢慢说",events[2]["history"])
        self.assertEqual(events[2]["history"],"我先回去。")
        self.assertIn("天黑了", str(self.model.answer.call_args.args[1]))
        self.call.resume(first["utterance_id"],True)
        self.assertIsNotNone(self.call.turn.proposal)
        self.call.resume(events[2]["utterance_id"],True)
        self.assertEqual(list(self.call.turn.memory),[("天黑了。",""),("我先回去。","慢慢说。")])

    @patch("runtime.conversation.recognize", side_effect=["先不用。", "我想跟你站一会儿。"])
    async def test_brief_continuation_before_playout_keeps_the_first_clause(self, rec):
        self.stage.awaiting_playout.return_value = True
        before = await self.send(audio(23, 44))
        uid = next(e["utterance_id"] for e in before if e["type"] == "reply")
        after = await self.send(audio(26, 62))
        self.assertEqual([e["type"] for e in after], ["interrupt", "heard", "reply"])
        self.assertEqual(after[0]["utterance_id"], uid)
        self.assertEqual(after[-1]["history"], "先不用。我想跟你站一会儿。")
        self.model.answer.assert_awaited_with(after[-1]["history"], [])
        self.call.resume(uid, True)
        self.assertEqual(self.call.turn.proposal["utterance_id"], after[-1]["utterance_id"])
        self.assertFalse(self.call.turn.memory)

    @patch("runtime.conversation.recognize", side_effect=["先不用。", "换个话题。"])
    async def test_later_topic_during_a_long_wait_stays_separate(self, rec):
        self.stage.awaiting_playout.return_value = True
        await self.send(audio(23, 100))
        after = await self.send(audio(26, 62))
        self.assertEqual(after[-1]["history"], "换个话题。")
        self.assertEqual(list(self.call.turn.memory), [("先不用。", "")])

    @patch("runtime.conversation.recognize", side_effect=["我搬家了。", "就在隔壁。"])
    async def test_new_speech_cancels_slow_generation(self, rec):
        async def answer(text, history):
            if text == "我搬家了。":
                await asyncio.Future()
            return "原来你就住在旁边。"
        self.model.answer.side_effect = answer
        self.assertEqual([e["type"] for e in await self.send(audio(20, 55))], ["heard"])
        events = await self.send(audio(26, 70))
        self.assertEqual([e["type"] for e in events], ["heard","reply"])
        self.assertEqual(events[1]["history"],"我搬家了。就在隔壁。")
        self.assertFalse(self.call.turn.memory)

    @patch("runtime.conversation.recognize", return_value="。…")
    async def test_noise_only_transcript_cannot_start_a_reply(self, rec):
        self.assertEqual(await self.send(audio(24, 90)), [])
        self.model.answer.assert_not_awaited()

    @patch("runtime.conversation.recognize", return_value="我想说。")
    async def test_bad_completion_never_becomes_a_spoken_turn(self, rec):
        self.model.answer.side_effect=ValueError("invalid")
        events=await self.send(audio(24, 90))
        self.assertEqual([e["type"] for e in events], ["heard","retry"])
        self.assertFalse(self.call.turn.proposal)
        self.assertFalse(self.call.turn.memory)


class ReplyDeviceTests(unittest.IsolatedAsyncioTestCase):
    def test_automatic_device_needs_free_vram_and_a_known_model(self):
        cuda = Mock()
        cuda.is_initialized.return_value = False
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), patch.dict(os.environ, ACTOR_REPLY_DEVICE="auto"):
            self.assertEqual(_available_devices(DEFAULT_MODEL), ("cpu",))
            cuda.mem_get_info.assert_not_called()
            cuda.is_initialized.return_value = True
            cuda.mem_get_info.return_value = (2 * 1024**3, 12 * 1024**3)
            self.assertEqual(_available_devices(DEFAULT_MODEL), ("cpu",))
            cuda.mem_get_info.return_value = (6 * 1024**3, 12 * 1024**3)
            self.assertEqual(_available_devices(DEFAULT_MODEL), ("cuda", "cpu"))
            self.assertEqual(_available_devices("unknown.gguf"), ("cpu",))
            os.environ["ACTOR_REPLY_DEVICE"] = "stage"
            cuda.mem_get_info.return_value = (3072 * 1024**2, 12 * 1024**3)
            self.assertEqual(_available_devices(DEFAULT_MODEL), ("cuda", "cpu"))
            self.assertEqual(_available_devices("unknown.gguf"), ("cpu",))
            for free in (1503, 1504, 1751, 1832, 3071):
                cuda.mem_get_info.return_value = (free * 1024**2, 12 * 1024**3)
                self.assertEqual(_available_devices(DEFAULT_MODEL), ("cpu",))
            cuda.mem_get_info.side_effect = RuntimeError()
            self.assertEqual(_available_devices(DEFAULT_MODEL), ("cpu",))
            os.environ["ACTOR_REPLY_DEVICE"] = "cpu"
            self.assertEqual(_available_devices(DEFAULT_MODEL), ("cpu",))

    async def test_stage_rejects_fluctuating_or_depleted_vram(self):
        cuda = Mock()
        with (patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), patch("asyncio.sleep", new=AsyncMock()),
              patch("runtime.local_reply._driver_free_mib", return_value=1750) as driver):
            def sample(*values):
                cuda.mem_get_info.side_effect = [(m * 1024**2, 12 * 1024**3) for m in values]
            sample(1690, 1688, 1024)
            await _check_stage_memory(3072)
            for bad in [450, 674, 704, 1023, 7198]:
                sample(1690, bad, 1690)
                with self.assertRaises(RuntimeError):
                    await _check_stage_memory(3072)
            driver.return_value = 1630
            sample(7138)
            with self.assertRaises(RuntimeError):
                await _stage_free_mib()
            sample(1660)
            self.assertEqual(await _stage_free_mib(), 1630)
            driver.return_value = 510
            sample(1705, 1705, 1350)
            with self.assertRaises(RuntimeError):
                await _check_stage_memory(3210)

    async def test_windows_stage_cannot_use_unconfirmed_or_lower_driver_budget(self):
        cuda = Mock()
        cuda.mem_get_info.return_value = (3780 * 1024**2, 12 * 1024**3)
        with (patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), patch.object(sys, 'platform', 'win32'),
              patch("runtime.local_reply._driver_free_mib") as driver,
              patch.dict(os.environ, ACTOR_REPLY_DEVICE="stage"), patch("runtime.local_reply.subprocess.Popen") as spawn):
            for available in (None, 2830, 3071):
                driver.return_value = available
                with self.assertRaises(RuntimeError):
                    async with LocalReply()._start("server", str(DEFAULT_MODEL), "cuda"):
                        self.fail("a GPU session without headroom must not start")
            spawn.assert_not_called()

    async def test_startup_failure_falls_back_but_in_session_error_cannot_retry(self):
        start, fail = [], True

        @asynccontextmanager
        async def run(binary, model, device):
            start.append(device)
            if device == "cuda" and fail:
                raise RuntimeError("busy")
            yield

        model = LocalReply()
        with patch.object(model, 'paths', return_value=('server', 'model')), \
             patch('runtime.local_reply._available_devices', return_value=("cuda", "cpu")), \
             patch.object(model, '_start', run):
            async with model.session() as ready:
                self.assertEqual(ready.device, "cpu")
            self.assertEqual(start, ["cuda", "cpu"])
            start.clear()
            fail = False
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                async with model.session():
                    raise RuntimeError("interrupted")
            self.assertEqual(start, ["cuda"])


class SocketTests(unittest.TestCase):
    def test_opt_in_and_socket_ownership(self):
        app=FastAPI()
        stage=BioFrameBroadcaster(udp_enabled=False)
        app.include_router(router_for(stage))
        path="ws://127.0.0.1/api/reactions/listen?conversation=1&responsive=1&performance_session=audio&dialogue_profile=generic"

        @asynccontextmanager
        async def session():
            yield AsyncMock(device='cpu')

        with TestClient(app,base_url="http://127.0.0.1",client=("127.0.0.1",5100)) as client, \
             patch("runtime.conversation.LocalReply.session",side_effect=session) as start:
            for url in [path.replace("responsive=1","responsive=0"),path.split("&dialogue_profile")[0]]:
                with self.assertRaises(WebSocketDisconnect), client.websocket_connect(url):
                    pass
            start.assert_not_called()
            with client.websocket_connect(path) as first:
                hello=first.receive_json()
                self.assertEqual((hello["rate"],hello["reply_device"]),(16000,'cpu'))
                with self.assertRaises(WebSocketDisconnect),client.websocket_connect(path):
                    pass
                first.send_bytes(b"x")
                with self.assertRaises(WebSocketDisconnect):
                    first.receive_json()
            self.assertEqual(start.call_count,1)
            self.assertIsNone(stage._recording)
