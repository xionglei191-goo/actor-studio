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
    speaker, timing: {audioEpoch: 50000, videoLeadMs: 180}}})
  const pcm = Buffer.from(new Int16Array(7680).buffer).toString('base64')
  const chunk = sample => socket.onmessage({data: JSON.stringify({type:'chunk', sample, frame:0, count:0, rate:24000, pcm, motion:''})})
  chunk(0)
  assert.equal(chunks.at(-1).hold, true)
  now += 550
  chunk(7680)
  assert.equal(chunks.at(-1).hold, true)
  speaker.onmessage({data: {sample: 0, renderTime: 3, moving: true, finished: false}})
  assert.equal(sent.at(-1).lead_ms, -270)
  assert.equal(sent.at(-1).buffered, 15360)
  const owner = socket
  env.onmessage({data: {timing:{audioEpoch: 50050, videoLeadMs: 185}}})
  assert.equal(socket, owner)
  speaker.onmessage({data: {sample: 960, renderTime: 2.55, moving: true, finished: false}})
  assert.equal(sent.at(-1).lead_ms, 135)
  socket.onmessage({data: JSON.stringify({type:'end',samples:15360})})
  env.onmessage({data: {playbackFinished:true}})
  const finalCount = sent.length
  speaker.onmessage({data: {sample:15360,moving:false,finished:true}})
  assert.equal(sent.length, finalCount)
  assert.equal(sent.at(-1).sample, 15360)
  assert.equal(sent.at(-1).finished, true)
}

async function testLocalRenderer() {
  const {audibleSeconds, observeStageDelay} = await import('data:text/javascript;base64,' + Buffer.from(source('speech-playout.js')).toString('base64'))
  const history = [{time:1,seconds:0},{time:1.1,seconds:.1},{time:1.2,seconds:.1},{time:1.3,seconds:.2}]
  assert.ok(Math.abs(audibleSeconds(history,1.05)-.05)<1e-9)
  assert.equal(audibleSeconds(history,1.16),.1)
  let callback
  const stageDelay=observeStageDelay({requestVideoFrameCallback: next => {callback=next}})
  callback(200,{expectedDisplayTime:200,receiveTime:200})
  const nativeDelay=stageDelay()
  for (const received of [180,179,183,90,181]) callback(200,{expectedDisplayTime:200,receiveTime:received})
  assert.equal(stageDelay()-nativeDelay,20)
}

function testLongAudiblePauses(){
  function startHold(pauses,arrivalMs,ceiling,observe=()=>{},text='这段普通话用相同的字数测试不同说话节奏。'){
    let socket,now=0,chunk
    const speaker={postMessage:m=>{chunk=m}}
    const env={performance:{now:()=>now,timeOrigin:0},postMessage(){},atob:s=>Buffer.from(s,'base64').toString('binary'),
      WebSocket:class{constructor(){socket=this}send(){}},Uint8Array,Int16Array,Float32Array}
    vm.runInNewContext(source('speech-worker.js'),env)
    env.onmessage({data:{url:'ws://local',request:{text,playback_clock:'browser-audio'},
      speaker,timing:{audioEpoch:0,videoLeadMs:0}}})
    socket.onmessage({data:JSON.stringify({type:'plan',max_audio_seconds:ceiling})})
    const times=Array.isArray(arrivalMs)?arrivalMs:Array.from({length:15},(_,i)=>i*arrivalMs)
    for(const [i,arrival] of times.entries()){
      const pcm=new Int16Array(7680)
      if(!pauses||i%6<2)pcm.fill(2400)
      now=arrival
      socket.onmessage({data:JSON.stringify({type:'chunk',frame:0,count:0,sample:i*pcm.length,
        rate:24000,motion:'',pcm:Buffer.from(pcm.buffer).toString('base64')})})
      observe(chunk,(i+1)*pcm.length/24000,now)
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
}

testWorklet()
testLongAudiblePauses()
testWorker()
testLocalRenderer().catch(err => {console.error(err);process.exitCode=1})
