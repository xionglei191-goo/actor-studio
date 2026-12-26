# 声形 · 数字人表演工作台

目标是让同一个人在连续普通话对话中自然地听、想、说和停下。当前发布模型为 [H-dialogue 身体、V10 面部和 small-timing 倾听](assets/models/selection.json)。[当前计划和取舍](研发计划.md) · [验收记录](evidence/response-20261219/本机实测.json) · [来源与哈希](source-manifest.json) · [许可说明](NOTICE)

## 运行

在当前电脑上启动本机三维语音对话，在本目录的 PowerShell 中运行以下命令。

```powershell
.\Start-Actor.cmd --conversation
```

启动器会打开[语音对话页](http://127.0.0.1:8764/?render=ue5&conversation=1)。等画面和声音模型就绪，点击“开始语音对话”，再授权麦克风。停止按钮结束当前对话。在启动窗口按 Ctrl+C 关闭本次带起的工作台、UE 和信令。复用的工作台不会被关闭。

这个入口需要 Node.js、本机 UE 5.8、工程资产和 Epic 已构建的 Pixel Streaming 信令库。ACTOR_UE_EDITOR 可以指定 UnrealEditor.exe。工作台用 8764，网页信令用 8888，引擎信令用 8889，均绑定本机。角色的声音来自浏览器，画面通过 H.264 传输。为和语音模型共用 RTX 4070，实时实景使用 1920×1080 输出、30 帧上限、75% 内部渲染比例和 1100 MB 纹理池。离线录制独立设置。

### 分开使用

1. 在 Windows 上用 [Start-Actor.cmd](Start-Actor.cmd) 启动本机 Python 服务。入口在 [127.0.0.1 的工作台](http://127.0.0.1:8764/)，启动器只负责服务和网页。默认使用已安装的 `.env`。新环境按 [运行依赖](runtime/requirements.txt) 配置，模型、私有扫描和 UE 资产另备。
2. [UE 实景](ue5/ActorStudioUE/README_UE5_SETUP.md) 需要另启 ActorStudioUE 和本机 8888 的 Pixel Streaming 信令。使用 [连续对话](http://127.0.0.1:8764/?render=ue5&dialogue=generic) 时，选择协调笑容、连贯接话。照片预览和 UE 实景使用不同的渲染器。
3. 要自动接话，请打开[语音对话](http://127.0.0.1:8764/?render=ue5&conversation=1)，或在“倾听与回应”里选“本地语音对话 · 自动接话”。点击“开始语音对话”，允许麦克风访问，等到提示“正在倾听”再说话。冷启动会装载模型。建议使用耳机，避免播放声被麦克风重新拾取。点停止即结束会话。原有实时倾听、手动台词、语气与分段导演仍可独立使用。

## 实时对话

[麦克风](web/reaction-microphone.js) → [语音检测与识别](runtime/conversation.py) → [本机短回答](runtime/local_reply.py) → [语气和表演意图](runtime/dialogue_intent.py) → [语音合成](runtime/voice.py) → [按实际播放进度发音和接话](runtime/bioframe_stream.py)。

- 麦克风的语调、停顿和节奏直接参与倾听。停顿约 200 毫秒时可先做一次本机识别，仍需等足 400 毫秒安静时间再确认。重新开口、尾部可能含语音或到达长句分段上限时丢弃预判。未确认文字不会进入语言模型或触发表情。短词、回声和环境声仍可能误判。
- 语言模型只接收文字，保留最近四轮。只有收到播完确认，才把角色的回答写入对话记忆。如果判停后还没发出声音，对方在一秒内继续讲，撤回应答并接上前文。实际播放中仍可打断。“等我讲完”保留未完成的话，“我想静静”结束这一轮且不作答。再次开口询问建议时可以恢复讨论。
- 角色只能听到声音，无法看到用户或到场赴约。称呼、明确更正的日期和时间优先依据当事人的话。情绪来自刚听到的内容、答复及导演设置。手动指令优先。失落、释然等含义明确时，眉眼和嘴角可以先轻微回应。等声音时，头颈延续倾听的细动，大姿态缓慢过渡。语音和表演共用语气计划。小模型仍会复述、误解关系或虚构细节，不适合承担可靠事实查询。
- 启动器为本机三维对话设置 `ACTOR_REPLY_DEVICE=stage`。和单独启动服务的 `auto` 模式一样，默认 1.5B 回答模型在语音预热后至少还有 3 GiB 可用显存时才尝试 CUDA。实景在 Windows 上还要用驱动复核 PyTorch 读数，取两者中较低值。无法复核、试生成后剩余不足 1 GiB、读数异常上升或预热超时，都会在开始收取本轮语音前回退到 CPU。可用 `ACTOR_REPLY_DEVICE=cpu` 指定 CPU。这里只切换回答模型，默认本机声音仍需要显卡。
- [本机语音推理](runtime/voice_step.py)只为匹配的 CustomVoice 1.7B 复用 CUDA 图。预热时对比原推理和新路径的同种子音频，校验失败时沿用原路径。锁定上下文的六句录音逐句核对了音频摘要。自动回答允许语音合成、语音对齐和动作计算交叠，未来的发音位置不会提前作用到当前帧。
- 本地预设音色从只读权重中按需读取文字向量。装载时对照模型逐块核验全部 151,936 行，缺文件、格式不兼容或内容有差异时保留常驻词表。正反顺序各测一次，播完相同六句的进程专用内存少约 614 和 624 MiB。两种方式的显存保留量相同。
- 口型跟随浏览器实际播放的音频样本。浏览器测量实际视频帧间隔。合成和渲染共用显卡时，临时提前动作。若合成前和当前都持续慢帧，合成结束后仍可保留最多 50 毫秒的补偿。两项取较大值。五句同声对照中，合成期间可见口型偏差的绝对值中位数约从 135 毫秒降至 20 毫秒，分辨能力约一帧。个别句首仍会过早。长句和连续慢包会延后起播。打断时立即断开旧声音，清空旧播放节点中的样本，不发送播完回执。
- 如果单独给 `/api/bioframe` 发 `perform` 命令，没有浏览器进度可用。开口前争取备好约 200 毫秒动作，短句全部到齐即可起步。收到首包后若后续数据一直没来，额外等待以约 200 毫秒为限，避免双方互等。此限制不叠加到浏览器对话上。
- 当前版本实景复测共 5 组 26 轮，均由 CPU 回答。从输入录音结束到浏览器首次消费声音样本，中位数 5.97 秒，最慢 13.26 秒，只有 3 轮低于 3 秒。26 轮全部播完，没有重试或音频缓冲耗尽。取与修改前相同的 21 句，起播中位数从 5.43 秒变为 5.69 秒，未验证稳定提速。浏览器静音，未测物理出声。开发期间另有 CPU 和显卡回答超时。录音索引、计时口径、失败和局限见[本机实测](evidence/response-20261219/本机实测.json)的 streaming.current。
- 默认在本机运行，无须云端密钥。可明确设置 ACTOR_TTS_PROVIDER=azure-neural 并在启动前配置 SPEECH_REGION 和 SPEECH_KEY，重启工作台服务后切换到[微软 Azure 神经语音](https://learn.microsoft.com/zh-cn/azure/ai-services/speech-service/rest-text-to-speech)。这会把每句要朗读的文本及语气标记发送给微软，回答可能包含你提到的内容。默认 zh-CN-XiaoxiaoNeural。用 ACTOR_AZURE_VOICE 选择其他普通话音色时使用普通 SSML。密钥只放在服务进程环境。恢复本地声音时将 ACTOR_TTS_PROVIDER 设为 local 并重启服务。此版本只验证了模拟返回的 24 kHz 音频分块、取消和错误处理。

## 本机资源

| 组件 | 位置与作用 |
|---|---|
| 说话 | `assets/models` 内的 H 负责身体，`assets/v9/models` 内的 V10 和共用软组织模型负责脸。目录名 v9 仍指向有效依赖。 |
| 倾听 | `assets/reactions/models` 的 small.pt、listener-timing.json 和 listening-coordination.npz 配套使用。 |
| 语义、识别 | 中文编码器默认读 `.cache/bge-small-zh`。SenseVoice 读相邻目录 `../speech-performance` 的 models/asr 和 .runtime。可用 ACTOR_TEXT_MODEL、ACTOR_SPEECH_TOOLS 覆盖。 |
| 回答 | [Qwen2.5-1.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) 位于 .cache/dialogue。推理由 llama-server 提供，按 ACTOR_LLAMA_SERVER、系统 PATH、本机 F:/LLM/llama.cpp-cuda/llama-server.exe 顺序查找。ACTOR_REPLY_MODEL 可另指本地 GGUF。每次对话单独启动仅在回环地址监听的推理进程。 |
| 声音 | 默认从 `F:/LLM/Qwen3-TTS/models/Qwen3-TTS-12Hz-1.7B-CustomVoice` 读取本机 Qwen3-TTS。可用 ACTOR_TTS 指向其他兼容模型路径。 |
| 角色 | 保留[原始参考图](reference/model.png)、可编辑资产、UE 工程与[私有扫描条款](assets/private/ten24-head/README.md)。.cache 内有训练原始数据和必要资源，不能整体删除。部分重复的原始测量文件共享 NTFS 文件内容，均为只读。派生数据须写到新文件。 |

更换机器时可用 `.\.env\Scripts\python.exe -m training.fetch_models --dialogue-only` 获取锁定版本的回答模型。识别器权重通过 [fetch_assets.py](../speech-performance/fetch_assets.py) 获取，[识别依赖](../speech-performance/requirements-extra.txt) 可装入本机环境或相邻的 .runtime。下载步骤需要联网。

## 演绎与约束

- [实时倾听](runtime/reaction_live.py) 用对方的音量、节奏、停顿与已经听到的内容驱动眼神和身体。安静时保留呼吸、眨眼和姿态变化。
- [接话控制](runtime/turn_continuity.py) 从实际播出的姿态衔接。[表演控制](runtime/acting.py) 合并说话内容和前文，明确指定的语气、情绪或分段有优先权。情绪不应挤掉发音动作。
- [H 与 V10](runtime/serve.py) 按同一音频时钟驱动。H 以 30 Hz 预测，V10 以 60 Hz 输出。动作统一到 60 Hz [BioFrame](runtime/bioframe_stream.py)，头颈稳定后再解算视线。嘴唇、牙齿、舌头的可见效果同时取决于发音、骨骼和光照。小幅动作也需保留自然时差。

## 验收与重放

[《末班车》](evidence/response-20261219/末班车.mp4) 由当前控制器整段录制。使用[剧本](tests/fixtures/expression/last_bus.json)和[29 条本机配音](evidence/response-20261219/audio)，约 114.43 秒，1080p 30 fps。该片验证离线演绎，不能代表实时对话质量。快速视线切换、个别牙齿偏亮和舌面较平仍有改善空间。没有外部盲评。

在本目录的 PowerShell 中运行以下命令。正式录制用 OPENBLAS_NUM_THREADS=2 和 OMP_NUM_THREADS=3，未额外指定 MKL_NUM_THREADS。不同线程配置可能产生浮点差异。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '3'
Remove-Item -LiteralPath Env:MKL_NUM_THREADS -ErrorAction SilentlyContinue
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.env\Scripts\python.exe -B -X utf8 -m tools.validate_release
.\.env\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
node tests/speech_playout.cjs
$dest = New-Item -ItemType Directory -Path (Join-Path '.cache' ('check-' + [guid]::NewGuid()))
Get-ChildItem -LiteralPath 'evidence/response-20261219/audio' -File -Filter '??.wav' | Copy-Item -Destination $dest.FullName
.\.env\Scripts\python.exe -B -X utf8 -m tools.check_performance_session $dest.FullName --scene tests/fixtures/expression/last_bus.json --seed 101 --trials reactive --measure
Get-FileHash -LiteralPath (Join-Path $dest.FullName 'reactive/frames.json')
$env:ACTOR_CONTROL_TRACK = Join-Path $dest.FullName 'reactive/frames.json'
node tools/check-scan-face-v6.mjs (Join-Path $dest.FullName 'scan')
```

最后两行用全部发音帧检查扫描网格的唇缘接触，用抽样帧检查牙舌投影。重训 `training.detail_graph` 时也可指定同一条控制轨，运行工作台本身不需要这份临时数据。

该录制基准含 6,865 个控制帧，SHA-256 为 `50366d2dc17f22d4929a274ea9c1cb07da54f7c28853d23a41fbad23c08b835a`。需要录制时，在退出已有实景进程后，用同一目录运行 `python -m tools.check_performance_session <目录> --render reactive --screen reactive`。修改网页后执行 `node tools/build-web.mjs studio`，锁定依赖按需用 `npm ci` 安装。临时产物只写入独立的 .cache 子目录。验收后仅保留当前结论、必要输入和正式交付。
