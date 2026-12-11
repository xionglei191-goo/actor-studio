# 声形 · 数字人表演工作台

进入本机 UE 实景工作台，填写「对话前文」和台词，选择情绪，点击「开始表演」。首次启动需要等待语音预热。原声、嘴唇和动作共享浏览器音频时钟。[打开实景工作台](http://127.0.0.1:8764/?render=ue5)

实景模式由 Unreal 渲染角色。切到 Three.js 本地视图时，浏览器才为角色分配显存。切回实景会释放这部分显存，保留本地角色与镜头设置。语音预热和后续台词共用同一条推理线程。[实景与语音的同卡复测](优化过程记录.md#同卡运行实景与语音合成)

## 模型与操作

| 工作台入口 | 模型 | 实际用途 |
| --- | --- | --- |
| H-dialogue 身体 + V10 面部 · 60 Hz（默认） | H-dialogue-w128-s23 + V10-DualPath-60Hz | H-dialogue 驱动身体，V10 输出双通路面部和微动作。两者读取同一组情绪指标 |
| H-dialogue · 分层说话 | H-dialogue-w128-s23 | 独立驱动说话时的身体、面部和共用的发音校准 |
| 倾听与回应 | small-timing | 选择麦克风可实时驱动倾听。上传录音时选择对方的单声道 WAV，也可提供角色自己的独立声轨。每轨支持 8–96 kHz、0.1–90 秒 |

文本语义由本机中文编码器与表演导演计算。也可由调用方传入同一份 14 维意图。依次为喜悦、信任、恐惧、惊讶、悲伤、厌恶、愤怒、期待、新奇度、效价、应对能力、克制、亲密度、潜台词冲突。说话时，L0 确定意图，L1 调整身体，L2 调整主要表情，L3 调整细小动作。闭唇、圆唇、牙面和舌位跟随普通话音频时序。[意图接口](runtime/speaking_intent.py) · [BioFrame 定义](runtime/bioframe.py)

两档说话模型和双轨回放里的角色声轨共用普通话舌位模型。它根据语音估计舌尖抬起、舌面拱起、舌背后收和舌背下沉。训练依据是真人舌尖、舌面、舌背和下切牙的同步测点。带台词说话时，模型把实际听到的音节时间和局部声音特征结合起来。遇到“拿”“来”这样的声母，会随语速调整舌尖接近上齿龈及释放的时机。默认 V10 每秒发送 60 个舌位子帧，UE 根据角色的齿弓和下颌姿态限制抬舌幅度。使用现有的说话选项即可看到这些变化。[舌位模型](assets/mandarin-tongue.npz) · [真人测点与实景校核](优化过程记录.md#普通话连读中的抬舌时机)

当前 UE 角色还会调整舌头两侧与上腭之间的通道。“拿”和“拉”都需要抬舌尖，发“拉”时要给气流留出更多侧向空间。接“啊”“衣”“乌”时，开合幅度和释放过程也会变化。这个细节由同一个舌位模型驱动，播放任意台词都走这条路径。[真人测量、实景复核与适用范围](优化过程记录.md#普通话舌侧缘与后接元音)

抬起舌尖时，舌腹会牵起前口底的中线，放松时皱襞回落。仅仅张嘴时，这一区域会跟随下颌。大幅抬舌近景可以看到中线皱襞，日常正面口型往往被下唇和下牙遮住。两档说话模型都使用这副角色绑定。[同机位前后对照](evidence/studio-tongue/floor-lift.png) · [抬舌与放松实景短片](evidence/studio-tongue/floor-lift.mp4) · [原反馈画面的分区](evidence/studio-tongue/floor-attachment.png) · [测量与真人参考](优化过程记录.md#抬舌时的中线皱襞)

说话时，舌位模型还会逐帧估计舌前部相对下切牙升高或降低了多少。角色根据当前下颌、舌尖和舌身的姿态分配这段位移。舌尖接近上齿龈时保留接近姿势，舌面靠近下牙时逐渐减小额外下压，并限制两侧过度增厚。[真人原声与角色连读对照](evidence/studio-tongue/connected-speech.mp4) · [测量结果](优化过程记录.md#连读时舌前部的升降与下牙间隙)

角色大幅缩舌或压低舌尖时，舌腹可能碰到下门牙内侧。当前角色根据最后送入面部骨架的动作估计这个间隙。余量较小时，舌面会略微抬起，并受上腭空间限制。[舌缘、牙齿与中线皱襞的实景分区](evidence/studio-tongue/floor-attachment.png) · [普通话原声与整排牙弓复核](优化过程记录.md#舌腹接近下门牙时的支撑)

情绪路由器给出喜悦后，两个说话入口都会根据角色自己的声音调整嘴角和脸颊。平稳起声时笑意较轻，重音处可以加深。四位未参与调校的普通话说话人中，有三位的嘴角表现更接近真人，眼周仍有偏差。[真人与角色同时间点对照](evidence/emotional-speech-review/speaking-smile-holdout.jpg) · [测量与适用范围](优化过程记录.md#说话时笑意的起伏)

L3 分别控制左右眼的闭合程度。说话带笑时，一侧眨眼只减弱该侧眼周从声音得到的修正。泪膜反光随眨眼更新。[真人原片与角色逐帧对照](evidence/emotional-speech-review/speaking-blinks.jpg) · [眼睑驱动复核](优化过程记录.md#眨眼时左右眼的闭合幅度)

角色说话时，L3 会结合自己的声音和台词调整自发眨眼。面对镜头连续讲解时，睁眼间隔可以拉长。回应别人时，原有节奏得到保留。两种说话模型共用同一项控制。24 位新讲解者的 144 段录像中，真人平均每分钟眨眼 10.6 次，单独测眼睑驱动由 20.5 降至 16.6 次。[两种说话方式的实景有声回放](evidence/emotional-speech-review/speaking-blink-timing.mp4) · [真人对照和完整驱动检验](优化过程记录.md#讲解和对话时的眨眼频率)

说普通话时，下颌会按原声独立运动。发“部、每、们”等音节时，上下唇可以保持接触，下颌则可以提前为后面的元音移动。该动作与情绪共用同一副面孔，模型菜单沿用原来的两个说话入口。[下颌与闭唇的真人对照](优化过程记录.md#说话时的下颌与闭唇)

默认的 H + V10 每秒送出 60 个身体播放姿态。正式 UE 角色会区分短促点头和持续低头，头、颈和锁骨按各自的速度跟随，肩膀随胸椎转动。两段短片都沿用 85 mm 半身机位。前后对照的两侧共用原声，左边为上一版，右边为本版。另有一条未参与调校的台词，可看新版的完整画面。工作台的「照片预览」使用参考人像网格。[同声前后对照](evidence/emotional-speech-review/speaking-head-shoulders-ab.mp4) · [新版单镜头](evidence/emotional-speech-review/speaking-head-shoulders.mp4) · [真人参照与测量](优化过程记录.md#ue-数字人的点头与肩膀)

## 启动与维护

- 双击 Start-Actor.cmd 可启动或进入本机工作台。已有服务只需打开页面。UE 实景使用本机 8888 的 Pixel Streaming 信令，工作台服务在 8764。网页三维可在渲染选项内切换。[启动器](Start-Actor.cmd) · [UE 场景与串流说明](ue5/ActorStudioUE/README_UE5_SETUP.md)
- 本地环境位于 .env，中文编码器默认读取 .cache/bge-small-zh。Qwen3-TTS 默认读取 F:/LLM/Qwen3-TTS/models/Qwen3-TTS-12Hz-1.7B-CustomVoice。语音识别使用相邻 speech-performance 项目的资源。支持的路径覆盖为 ACTOR_TEXT_MODEL、ACTOR_TTS、ACTOR_SPEECH_TOOLS。[语义编码](runtime/semantics.py) · [声音](runtime/voice.py) · [语音识别](runtime/reaction_words.py)
- 新检出的工作台、眼部实验室和两个头部预览可离线读取网页源码，共用 `web/vendor/three` 中的一份 Three.js。运行这些页面只需原有的 Python 环境和角色资源。
- 开发或录制回放时，在本目录执行 `npm ci` 会按锁文件生成四份独立的 `web/*.bundle.js`。修改网页后执行 `npm run build`，同时更新离线依赖和各入口的校验信息。独立包保留原有文件名，供验收、归档和部署使用。
- Python 回归使用 .env/Scripts/python.exe -m unittest discover -s tests，语音播放器回归使用 node tests/speech_playout.cjs。运行服务的模块为 runtime.serve:app。
- H 的 ONNX 与原生检查点放在 assets/models。V10 和共用的软组织资产位于 assets/v9。倾听的 small.pt 与 listener-timing.json 需要配套使用。训练产物须完成单独验证后才进入工作台。[模型选择](assets/models/selection.json) · [权重、数据来源与文件摘要](source-manifest.json)
- 原始人物照片、可编辑角色文件、UE 工程与参考数据保留。Ten24 原始扫描的使用边界见其随附条款。[原始照片](reference/model.png) · [私有扫描说明](assets/private/ten24-head/README.md) · [署名与许可](NOTICE)

## 优化历史与独立实验

单人独白实验用一位表情丰富的普通话讲者、同一条原声和同一副角色，比较实录动作与当前声音驱动。另有只改变左右嘴角发生时机的复验。[观看匿名对照](evidence/solo-performance-20261130/盲评.html) · [实验记录](evidence/solo-performance-20261130/实验记录.md)

历史记录归纳了 A/B/C、早期 H、V9 和倾听容量实验的取舍，以及嘴唇、眼神、情绪和声画同步的实测结果。当前 EmotionTalk 全量研究使用独立的数据清单及 Colab 入口。已发布的模型与研究候选分别验收。[优化过程记录](优化过程记录.md) · [EmotionTalk 全量实验计划](evidence/emotiontalk-v10-20261129/全量实验计划.md)
