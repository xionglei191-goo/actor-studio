const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const source = file => fs.readFileSync('web/' + file, 'utf8')

function testWorklet() {
  let Processor
  const reports = []
  const speaker = {postMessage: data => reports.push(data)}
  const env = {
    AudioWorkletProcessor: class {constructor() {this.port = {postMessage() {}}}},
    registerProcessor: (_, cls) => {Processor = cls}, currentTime: 0, sampleRate: 48000, Int16Array,
  }
  vm.runInNewContext(source('audio-worklet.js'), env)
  const worklet = new Processor({processorOptions: {synchronized: true}})
  worklet.port.onmessage({data: {streamPort: speaker}})
  const feed = hold => speaker.onmessage({data: {
    rate: 24000, startBuffer: .03, hold, pcm: new Int16Array(2400).fill(8192).buffer,
  }})
  function tick() {
    const out = new Float32Array(128)
    worklet.process([], [[out]])
    env.currentTime += out.length / env.sampleRate
    return out
  }
  feed(true)
  for (let i = 0; i < 25; i++) assert.ok(tick().every(v => v === 0))
  assert.equal(reports.length, 0)
  feed(false)
  tick()
  const onset = reports[0].renderTime
  assert.ok(onset > env.currentTime + .3)
  while (env.currentTime + 128 / 48000 < onset) assert.ok(tick().every(v => v === 0))
  while (!worklet.underruns) tick()
  assert.equal(worklet.played, 4800)
  assert.equal(reports.at(-1).moving, false)
  for (let i = 0; i < 50; i++) tick()
  assert.equal(worklet.played, 4800)
  feed(false)
  speaker.onmessage({data: {end: true}})
  tick()
  assert.equal(reports.at(-1).sample, 4800)
  assert.ok(reports.at(-1).renderTime > env.currentTime + .3)
  while (!worklet.finished) tick()
  assert.equal(reports.at(-1).sample, 7200)
  assert.equal(reports.at(-1).finished, true)
  assert.equal(worklet.underruns, 1)
  // A cut line can have a queue even if the delivery worker has already
  // sent EOF. A detached worklet must not drain it or report completion.
  for(const sounding of [false,true]){
    const cut=new Processor({processorOptions:{synchronized:true}})
    const port={postMessage: data=>reports.push(data),close(){this.closed=true}}
    cut.port.onmessage({data:{streamPort:port}})
    const input={data:{rate:24000,pcm:new Int16Array(4800).fill(2400).buffer,startBuffer:.05}}
    port.onmessage(input)
    const render=()=>cut.process([],[[new Float32Array(128)]])
    render()
    if(sounding){env.currentTime+=.37;render();port.onmessage({data:{end:true}})}
    const count=reports.length,played=cut.played
    assert.equal(played>0,sounding)
    assert.ok(cut.queued>0)
    cut.port.onmessage({data:{stop:true}})
    cut.port.onmessage(input)
    assert.equal(render(),false)
    assert.equal(port.closed,true)
    assert.equal(cut.queued,0)
    assert.equal(cut.played,played)
    assert.equal(reports.length,count)
  }
}

function testWorker() {
  let socket, now = 2000
  const sent = [], chunks = []
  const speaker = {postMessage: p => chunks.push(p)}
  const env = {
    performance: {timeOrigin: 50000, now: () => now}, postMessage() {}, self: {close() {}},
    atob, Uint8Array, Float32Array, Int16Array,
    WebSocket: class {static OPEN = 1; constructor() {this.readyState = 1;socket = this}
      send(json) {sent.push(JSON.parse(json))}},
  }
  vm.runInNewContext(source('speech-worker.js'), env)
  env.onmessage({data: {url: 'ws://local', request: {playback_clock: 'browser-audio', text:'妈妈把杯子放好。'},
    speaker, timing: {audioEpoch: 50000, videoLeadMs: 180, stageLeadMs:35}}})
  const pcm = Buffer.from(new Int16Array(7680).buffer).toString('base64')
  const chunk = sample => socket.onmessage({data: JSON.stringify({type:'chunk', sample, frame:0, count:0, rate:24000, pcm, motion:''})})
  chunk(0)
  assert.equal(chunks.at(-1).hold, true)
  now += 550
  chunk(7680)
  assert.equal(chunks.at(-1).hold, true)
  speaker.onmessage({data: {sample: 0, renderTime: 3, moving: true, finished: false}})
  assert.equal(sent.at(-1).lead_ms, -270)
  assert.equal(sent.at(-1).synthesis_lead_ms, 0)
  assert.equal(sent.at(-1).stage_lead_ms, 35)
  assert.equal(sent.at(-1).buffered, 15360)
  const owner = socket
  env.onmessage({data: {timing:{audioEpoch: 50050, videoLeadMs: 185,synthesisLeadMs:84,stageLeadMs:50}}})
  assert.equal(socket, owner)
  speaker.onmessage({data: {sample: 960, renderTime: 2.55, moving: true, finished: false}})
  assert.equal(sent.at(-1).lead_ms, 135)
  assert.equal(sent.at(-1).synthesis_lead_ms, 84)
  assert.equal(sent.at(-1).stage_lead_ms, 35)
  env.onmessage({data: {timing:{audioEpoch:50050,videoLeadMs:185,stageLeadMs:0}}})
  speaker.onmessage({data:{sample:1920,renderTime:2.59,moving:true,finished:false}})
  assert.equal(sent.at(-1).stage_lead_ms, 0)
  socket.onmessage({data: JSON.stringify({type:'end',samples:15360})})
  env.onmessage({data: {playbackFinished:true}})
  const finalCount = sent.length
  speaker.onmessage({data: {sample:15360,moving:false,finished:true}})
  assert.equal(sent.length, finalCount)
  assert.equal(sent.at(-1).sample, 15360)
  assert.equal(sent.at(-1).finished, true)
}

async function testLocalRenderer() {
  const {audibleSeconds, observeStageTiming} = await import('data:text/javascript;base64,' + Buffer.from(source('speech-playout.js')).toString('base64'))
  const history = [{time:1,seconds:0},{time:1.1,seconds:.1},{time:1.2,seconds:.1},{time:1.3,seconds:.2}]
  assert.ok(Math.abs(audibleSeconds(history,1.05)-.05)<1e-9)
  assert.equal(audibleSeconds(history,1.16),.1)
  let callback
  const stageDelay=observeStageTiming({requestVideoFrameCallback: next => {callback=next}})
  callback(200,{expectedDisplayTime:200,receiveTime:200})
  const nativeDelay=stageDelay().videoLeadMs
  for (const received of [180,179,183,90,181]) callback(200,{expectedDisplayTime:200,receiveTime:received})
  assert.equal(stageDelay().videoLeadMs-nativeDelay,20)

  const video={readyState:4,hidden:false,requestVideoFrameCallback:next=>{callback=next},
    addEventListener(type,handler){assert.equal(type,'emptied');this.clear=handler}}
  const timing=observeStageTiming(video)
  const calibrated=()=>timing().videoLeadMs
  const render=(n,rate)=>callback(0,{mediaTime:n/rate,presentedFrames:n,expectedDisplayTime:200,receiveTime:170})
  for(let i=0;i<=20;i+=2)render(i,60)
  assert.equal(calibrated(),171,'skipped callbacks are not a slow stream')
  video.clear()
  for(let i=0;i<=16;i++)render(i,30)
  assert.equal(calibrated(),231)
  assert.equal(timing().synthesisLeadMs,0)
  render(20,30)
  assert.equal(calibrated(),231)
  video.hidden=true
  assert.equal(calibrated(),171)
  video.hidden=false
  render(0,60)
  assert.equal(calibrated(),171,'restarted stream must acquire a new cadence')
  for(let i=1;i<=20;i++)render(i,12)
  assert.equal(calibrated(),231,'a stalled stage must not gain unbounded lead')
  assert.equal(timing().synthesisLeadMs,0)
  assert.equal(timing().stageLeadMs,0)
  video.clear()
  let pts=0
  const frame=(ms,count)=>callback(0,{mediaTime:pts+=ms/1000,presentedFrames:count,expectedDisplayTime:200,receiveTime:170})
  for(let i=0;i<16;i++)frame(33,i)
  frame(52,16)
  assert.equal(timing().synthesisLeadMs,0,'one late frame does not indicate GPU pressure')
  assert.equal(timing().stageLeadMs,0)
  for(let i=17;i<25;i++)frame(46,i)
  assert.equal(calibrated(),231)
  assert.equal(timing().synthesisLeadMs,122)
  video.hidden=true
  assert.equal(timing().synthesisLeadMs,0)
  video.hidden=false
  for(let i=25;i<33;i++)frame(33,i)
  assert.equal(timing().synthesisLeadMs,0,'normal cadence recovers within seven frames')
  for(let i=33;i<51;i++)frame(i%2?42:38,i)
  assert.ok(Math.abs(timing().stageLeadMs-45)<2)
  for(let i=51;i<70;i++)frame(48,i)
  assert.equal(timing().stageLeadMs,50)
  for(let i=70;i<90;i++)frame(33,i)
  assert.equal(timing().stageLeadMs,0)
  video.clear()
  assert.equal(calibrated(),171)
}

function testLongAudiblePauses(){
  function startHold(pauses,arrivalMs,ceiling,observe=()=>{},text='这段普通话用相同的字数测试不同说话节奏。',firstSamples=7680,auto_reply=false){
    let socket,now=0,chunk
    const speaker={postMessage:m=>{chunk=m}}
    const env={performance:{now:()=>now,timeOrigin:0},postMessage(){},atob:s=>Buffer.from(s,'base64').toString('binary'),
      WebSocket:class{constructor(){socket=this}send(){}},Uint8Array,Int16Array,Float32Array}
    vm.runInNewContext(source('speech-worker.js'),env)
    env.onmessage({data:{url:'ws://local',request:{text,auto_reply,playback_clock:'browser-audio'},
      speaker,timing:{audioEpoch:0,videoLeadMs:0}}})
    socket.onmessage({data:JSON.stringify({type:'plan',max_audio_seconds:ceiling})})
    const times=Array.isArray(arrivalMs)?arrivalMs:Array.from({length:15},(_,i)=>i*arrivalMs)
    let sample=0
    for(const [i,arrival] of times.entries()){
      const pcm=new Int16Array(i?7680:firstSamples)
      if(!pauses||i%6<2)pcm.fill(2400)
      now=arrival
      socket.onmessage({data:JSON.stringify({type:'chunk',frame:0,count:0,sample,
        rate:24000,motion:'',pcm:Buffer.from(pcm.buffer).toString('base64')})})
      sample+=pcm.length
      observe(chunk,sample/24000,now)
    }
    return chunk.hold
  }
  assert.equal(startHold(true,600,14.72),true)
  assert.equal(startHold(false,600,14.72),false)
  assert.equal(startHold(true,200,14.72),false)
  assert.equal(startHold(true,600,0),false)
  // A real delivery trace with 320 ms packets and a late synthesis stall.
  const arrivals=[0,583,1136,1800,2252,2968,3437,4157,4585,5416,5847,6586,7050,8614,9070,9804,10252,10993,11450,12176]
  function playbackStart(times){
    let onset
    startHold(false,times,10.88,(packet,buffered,ms)=>{
      if(onset===undefined&&!packet.hold&&buffered>=packet.startBuffer)onset=ms/1000+.36
    },'把门慢慢推开，杯子放在旁边。')
    return onset
  }
  const lateTail=[0,541,957,1527,1940,2566,3028,3752,4196,5040,5450,6228,6645,7460,7891,8662,9097,9838,10270,10861]
  for(const times of [arrivals,lateTail]){
    const onset=playbackStart(times)
    assert.ok(Number.isFinite(onset)&&onset<times.at(-1)/1000)
    assert.ok(times.every((ms,i)=>ms/1000<=onset+i*.32),'Audio queued at onset must cover the late delivery')
  }
  assert.ok(playbackStart(arrivals.map((_,i)=>i*100))<1,'Fast synthesis should still start promptly')
  // The two sources deliver identical PCM per second after the first packet.
  // Only their queued totals differ by the 100 ms retained for lip dynamics.
  const timing=[0,402,697,1205,1496,2036,2268,2809,2968,3534,3670]
  function replay(firstSamples){
    const profile=[]
    let onset
    startHold(false,timing,11.52,(packet,buffered,ms)=>{
      profile.push(packet.startBuffer)
      if(onset===undefined&&!packet.hold&&buffered>=packet.startBuffer)onset=ms/1000+.36
    },'刚才说的那件事，我现在明白了。',firstSamples)
    assert.ok(Number.isFinite(onset))
    for(const [i,t] of timing.entries()){
      const queued=i===0?0:firstSamples/24000+(i-1)*.32
      assert.ok(t/1000<=onset+queued)
    }
    return profile
  }
  assert.deepEqual(replay(5280),replay(7680))

  function replyStart(times,auto=true,text='我们下次再一起去吧。'){
    let onset
    startHold(false,times,11.52,(packet,buffered,ms)=>{
      if(onset===undefined&&!packet.hold&&buffered>=packet.startBuffer)onset=ms/1000+.36
    },text,5280,auto)
    return onset??(times.at(-1)/1000+.36)
  }
  const normal=[0,306,539,842,1085,1410,1695,1940,2212]
  assert.ok(replyStart(normal)<replyStart(normal,false)-.4)
  // Same-device speech and video. The first two intervals look faster than
  // real time, but the last partial deliveries once starved the worklet.
  const drift=[0,356,561,1008,1161,1627,1771,2335,2459,3074,3194,4003,4145,4739,4891,5519,5643,6241,6602,6690]
  const steadyStart=replyStart(drift,true,'我记得小的时候，我们常常这样一起去散步。')
  assert.ok(steadyStart<2.5,'Keep the longer answer streaming')
  for(let i=1;i<drift.length;i++){
    const queued=.22+Math.min(17,i-1)*.32+(i===19 ? .16 : 0)
    assert.ok(drift[i]/1000<=steadyStart+queued,'The tail of the reply must remain audible')
  }
  // 30 Hz local video and synthesis sharing the device. The next deliveries
  // can arrive 20% slower with a further stall after arming the worklet.
  const paced=[0,458,773,1292,1576,2207,2350,2941,3108,3746,4106,4169]
  const onset=replyStart(paced)
  assert.ok(onset<replyStart(paced,false)-.4)
  for(let i=1;i<paced.length;i++){
    const pending=Math.max(0,paced[i]/1000-(onset-.36))
    const when=paced[i]/1000+(pending>0 ? .8+pending*.2 : 0)
    assert.ok(when<=onset+.22+(i-1)*.32)
  }
  for(const times of [normal,arrivals,lateTail,timing,[0,390,630,1055,1490,1950,2277,2671,3010]]){
    const start=replyStart(times)
    for(let i=1;i<times.length;i++)assert.ok(times[i]/1000<=start+.22+(i-1)*.32,'Reply buffer ran out')
  }
  const long='测试更长的回答时不应在数据不足的情况下改变原本的起播策略。'
  assert.equal(replyStart(normal,true,long),replyStart(normal,false,long))
  // A long automatic reply at nearly real time for the first six intervals.
  // Later the decoder alternated slow and fast packets, starving at 7.26 s.
  const uneven=[0,409,633,1067,1239,1759,1936,2464,2590,3337,3483,4287,4470,5286,
    5490,6154,6348,7097,7221,8015,8159,8880,9026,9720,9855,10618,11068,11153]
  const line='换个城市重新开始需要勇气，你已经准备了这么久，先给自己一点时间适应吧。'
  const longStart=replyStart(uneven,true,line)
  assert.ok(longStart<uneven.at(-1)/1000,'The long answer should still stream')
  for(let i=1;i<uneven.length;i++){
    const queued=.22+Math.min(25,i-1)*.32+(i===27 ? .08 : 0)
    assert.ok(uneven[i]/1000<=longStart+queued,'Late alternation drained a long automatic reply')
  }
  // Two independent runs under contention. Neither looks slow at the
  // second delivery. Most of the deficit arrives after the first 2 s.
  const congested=[0,387,538,1061,1270,1952,2166,2814,3006,4177,4367,5818,
    6185,7196,7514,8320,8473,9316,9461,10655,10885,11666,12531,12692]
  const start=replyStart(congested,true,'周末天气挺好的。我们可以一起出去走走呀。')
  assert.ok(start<congested.at(-1)/1000)
  for(let i=1;i<congested.length;i++){
    const queued=.22+Math.min(21,i-1)*.32+(i===23 ? .24 : 0)
    assert.ok(congested[i]/1000<=start+queued)
  }
  const burst=[0,433,603,1171,1365,1891,2152,2458,2702,3794,4181,5146,5351,6400,6663,7221,7433,8228,8380]
  const second=replyStart(burst,true,'我觉得这件事可以慢慢来，咱们再想想办法。')
  for(let i=1;i<burst.length;i++){
    const queued=.22+Math.min(16,i-1)*.32+(i===18 ? .08 : 0)
    assert.ok(burst[i]/1000<=second+queued)
  }
}

testWorklet()
testLongAudiblePauses()
testWorker()
testLocalRenderer().catch(err => {console.error(err);process.exitCode=1})
