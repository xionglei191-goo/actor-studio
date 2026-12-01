// Audio remains on its own worklet/worker. Render frames sample that audio clock.
const unpack=(value,Type)=>new Type(Uint8Array.from(atob(value),c=>c.charCodeAt(0)).buffer)
export function createHeadPerformance(meta,{onState=()=>{}}={}){
 const stride=51+4*meta.joints.length,zeroTongue=new Float32Array(4)
 let context,generation=0,run=null,lastPlan=null
 const stats={state:'idle',frames:0,samples:0,seconds:0,underruns:0,painted:0,firstAudioMs:null,plan:null}
 const notify=state=>{stats.state=state;onState({...stats})}
 function stop(reset=true){
  generation++;if(run){run.worker?.postMessage({stop:true});run.worker?.terminate();run.node.port.onmessage=null;run.node.disconnect();run=null}
  if(reset)notify('idle')
 }
 function decodeFrames(packets){
  const frames=[],tongues=[]
  let plan=null
  for(const p of packets){
   if(p.type==='plan'&&p.plan)plan=p.plan
   else if(p.type==='chunk'){
    const values=unpack(p.motion,Float32Array)
    if(values.length!==p.count*stride)throw Error('样片动作通道数量异常')
    const tvals=p.tongue?unpack(p.tongue,Float32Array):null
    for(let i=0;i<p.count;i++){
     frames.push(values.subarray(i*stride,(i+1)*stride))
     tongues.push(tvals&&tvals.length>=4*(i+1)?tvals.subarray(i*4,(i+1)*4):zeroTongue)
    }
   }
  }
  return {frames,tongues,plan}
 }
  function pair(frames,tongues,bioframes,v9Muscles,seconds,plan=null,nativeFaces=null){
   if(!frames.length)return null
   const index=Math.min(frames.length-1,Math.max(0,seconds*30)),i=Math.floor(index),next=Math.min(i+1,frames.length-1)
   const high=Math.min((nativeFaces?.length??0)-1,Math.max(0,seconds*60)),left=Math.floor(high)
   return {faceA:nativeFaces?.[left],faceB:nativeFaces?.[Math.min(left+1,nativeFaces.length-1)],faceT:high-left,
     a:frames[i],b:frames[next],tongueA:tongues?.[i]??zeroTongue,tongueB:tongues?.[next]??zeroTongue,v9A:v9Muscles?.[i]??null,v9B:v9Muscles?.[next]??null,bioframe:bioframes?.[i]??null,t:index-i,seconds,plan}
  }
  async function start({text='',history='',model=meta.default,seed=23,affectPreset=null}={}){
   stop(false);const id=generation,started=performance.now()
   Object.assign(stats,{state:'starting',frames:0,samples:0,seconds:0,underruns:0,painted:0,firstAudioMs:null,plan:null,model});notify('starting')
   if(!context){context=new AudioContext();await context.audioWorklet.addModule('/web/audio-worklet.js')}
   await context.resume();if(id!==generation)return
   const node=new AudioWorkletNode(context,'speech-clock',{numberOfInputs:0,numberOfOutputs:1,outputChannelCount:[1]})
   node.connect(context.destination)
   const active=run={node,worker:null,frames:[],nativeFaces:[],tongues:[],bioframes:[],v9Muscles:[],plan:null,samples:0,clock:0,stamp:performance.now(),playing:false}
   const fail=error=>{if(id!==generation)return;stats.error=String(error.message??error);stop(false);notify('error')}
   node.port.onmessage=({data})=>{
    if(id!==generation)return
    active.clock=data.seconds;active.stamp=performance.now();stats.seconds=data.seconds;stats.underruns=data.underruns
    if(data.seconds>0&&!active.playing){active.playing=true;stats.firstAudioMs=performance.now()-started;notify('playing')}
    if(data.finished){stop(false);notify('done')}
   }
   function packet(p){
    if(id!==generation)return
    if(p.type==='error'){fail(Error(p.message));return}
    if(p.type==='plan'&&p.plan){active.plan=lastPlan=stats.plan=p.plan;if(p.model)stats.model=p.model;onState({...stats});return}
    if(p.type==='chunk'){
     if(p.frame!==active.frames.length||p.sample!==active.samples)throw Error('声音与动作片段不连续')
     const values=p.decoded?new Float32Array(p.decoded):unpack(p.motion,Float32Array)
     if(values.length!==p.count*stride)throw Error('动作通道数量异常')
     const tvals=p.decodedTongue?new Float32Array(p.decodedTongue):p.tongue?unpack(p.tongue,Float32Array):null
     const v9vals=p.decodedV9?new Float32Array(p.decodedV9):p.v9_muscles?unpack(p.v9_muscles,Float32Array):null
     const native=p.decodedFace60?new Float32Array(p.decodedFace60):p.face60?unpack(p.face60,Float32Array):null
     if(native){
      if(native.length!==p.count*2*51)throw Error('面部子帧数量异常')
      for(let i=0;i<p.count*2;i++)active.nativeFaces.push(native.subarray(i*51,(i+1)*51))
     }
     const bfs=Array.isArray(p.bioframe)?p.bioframe:null
     for(let i=0;i<p.count;i++){
      active.frames.push(values.subarray(i*stride,(i+1)*stride))
      active.tongues.push(tvals&&tvals.length>=4*(i+1)?tvals.subarray(i*4,(i+1)*4):zeroTongue)
      active.v9Muscles.push(v9vals&&v9vals.length>=46*(i+1)?v9vals.subarray(i*46,(i+1)*46):null)
      active.bioframes.push(bfs?.[i]??null)
     }
     if(p.decoded)active.samples+=p.samples
     else{const pcm=unpack(p.pcm,Int16Array);active.samples+=pcm.length;node.port.postMessage({rate:p.rate,pcm:pcm.buffer},[pcm.buffer])}
     stats.frames=active.frames.length;stats.samples=active.samples
    }else if(p.type==='end'){
     if(p.plan&&!active.plan)active.plan=lastPlan=stats.plan=p.plan
     if(!active.worker)node.port.postMessage({end:true})
    }
   }
   try{
    {
     const ports=new MessageChannel();node.port.postMessage({streamPort:ports.port1},[ports.port1])
     const worker=active.worker=new Worker('/web/speech-worker.js')
     worker.onmessage=e=>{try{packet(e.data)}catch(error){fail(error)}};worker.onerror=()=>fail(Error('语音接收线程异常'))
     const reqPayload={text,history,model,seed,include_bioframe:true}
     if(affectPreset)reqPayload.affect_preset=affectPreset
     worker.postMessage({speaker:ports.port2,url:(location.protocol==='https:'?'wss://':'ws://')+location.host+'/api/perform',request:reqPayload},[ports.port2])
    }
   }catch(error){fail(error);throw error}
  }
  return {start,stop,decodeFrames:packets=>decodeFrames(packets).frames,decodeFull:decodeFrames,getStats:()=>({...stats}),getPlan:()=>run?.plan??lastPlan,
   step(now=performance.now()){
    if(!run||!run.playing)return null
    const clock=run.clock+Math.max(0,Math.min(.08,(now-run.stamp)/1000)),frame=pair(run.frames,run.tongues,run.bioframes,run.v9Muscles,clock,run.plan,run.nativeFaces)
    if(frame)stats.painted++;return frame
   },get active(){return !!run},get starting(){return !!run&&!run.playing}}
}
