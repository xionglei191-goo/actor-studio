// Keep audio delivery independent of WebGL drawing, resizing and screenshots.
let socket,timing,finishPlayback
const unpack=(text,Type)=>new Type(Uint8Array.from(atob(text),c=>c.charCodeAt(0)).buffer)
// Count quiet 20 ms blocks after the first audible block. A long hesitation
// makes character count a poor duration estimate when synthesis is also slow.
function pauseObserver(){
  const energy=[]
  let sum=0, count=0, found=false, complete=false
  return (pcm,rate)=>{
    if(complete||energy.length>=300)return found
    const block=Math.max(1,Math.round(.020*rate))
    for(const sample of pcm){
      sum+=sample*sample
      if(++count===block){
        energy.push(sum/count)
        sum=0;count=0
        if(energy.length>=300)break
      }
    }
    const threshold=Math.max(48*48,Math.max(0,...energy)*.04**2)
    const first=energy.findIndex(value=>value>threshold)
    if(first<0||energy.length-first<125)return false
    // Decide from the first 2.5 s of delivery. A later sentence-ending pause
    // must not reclassify an otherwise normally paced reading.
    complete=true
    let quiet=0,run=0,longest=0
    for(let i=first;i<first+125;i++){
      if(energy[i]<=threshold){quiet++;run++;longest=Math.max(longest,run)}
      else run=0
    }
    found=longest>=35&&quiet/125>=.40
    return found
  }
}
onmessage=({data})=>{
  if(data.stop){socket?.close();return}
  if(data.timing&&!data.request){timing=data.timing;return}
  if(data.playbackFinished){finishPlayback?.();return}
  const speaker=data.speaker
  const synchronized=data.request.playback_clock==='browser-audio'
  const estimatedSeconds=synchronized?Array.from(data.request.text).length*.30+.6:0
  const observePauses=pauseObserver()
  let durationLimit=0
  timing=data.timing
  let rateHz=24000,reportedEnd=false
  let expectedFrame=0,expectedSample=0,ended=false,firstArrival=null,bufferDebtMs=0,adaptiveBuffer=1.30
  const arrivals=[]
  socket=new WebSocket(data.url)
  if(synchronized){
    const report=clock=>{
      if(socket.readyState!==WebSocket.OPEN||reportedEnd)return
      const sent=performance.now(),now=performance.timeOrigin+sent
      const deviceTime=timing.audioEpoch+1000*clock.renderTime
      const lead=clock.moving?timing.videoLeadMs+(now-deviceTime):0
      socket.send(JSON.stringify({type:'playout',sample:clock.sample,buffered:expectedSample,rate:rateHz,
        moving:clock.moving,finished:clock.finished,sent_ms:sent,lead_ms:Math.max(-1200,Math.min(1200,lead))}))
      reportedEnd=clock.finished
    }
    speaker.onmessage=({data:clock})=>report(clock)
    finishPlayback=()=>{if(ended)report({sample:expectedSample,moving:false,finished:true})}
  }
  socket.onopen=()=>socket.send(JSON.stringify(data.request))
  socket.onmessage=({data:json})=>{
    const message=JSON.parse(json)
    if(message.type==='plan'){
      durationLimit=Number.isFinite(message.max_audio_seconds)?message.max_audio_seconds:0
      postMessage(message)
    }else if(message.type==='chunk'){
      const {frame,sample,rate,count}=message
      if(frame!==expectedFrame||sample!==expectedSample){
        postMessage({type:'error',message:'收到的音频或动作帧不连续'});socket.close();return
      }
      const pcm=unpack(message.pcm,Int16Array),track=unpack(message.motion,Float32Array)
      const tongue=message.tongue?unpack(message.tongue,Float32Array):null
      const nativeFace=message.face60?unpack(message.face60,Float32Array):null
      const tongue60=message.tongue60?unpack(message.tongue60,Float32Array):null
      const v9Muscles=message.v9_muscles?unpack(message.v9_muscles,Float32Array):null
      expectedSample+=pcm.length;expectedFrame+=count
      const samples=pcm.length
      rateHz=rate
      let startBuffer=adaptiveBuffer,hold=synchronized&&!sample
      if(samples){
        const measuredPauses=synchronized&&durationLimit>estimatedSeconds&&observePauses(pcm,rate)
        const arrival=performance.now()
        firstArrival??=arrival
        const elapsed=arrival-firstArrival
        bufferDebtMs=Math.max(bufferDebtMs,elapsed-sample*1000/rate)
        arrivals.push([Math.round(elapsed),sample,samples])
        if(sample){
          const generationRatio=elapsed/(sample*1000/rate)
          const debtSec=bufferDebtMs/1000
          if(generationRatio<.57&&debtSec<.15){
            startBuffer=.38
          }else if(generationRatio>1.03||debtSec>.20){
            const scaled=1.40+Math.max(Math.max(0,generationRatio-1.0)*1.8,Math.max(0,debtSec)*1.4)
            adaptiveBuffer=Math.min(2.40,Math.max(adaptiveBuffer,1.40,scaled))
            startBuffer=adaptiveBuffer
          }else{
            const mid=1.30+Math.max(0,generationRatio-0.65)*1.6
            adaptiveBuffer=Math.min(2.40,Math.max(adaptiveBuffer,mid))
            startBuffer=adaptiveBuffer
          }
          if(synchronized&&generationRatio>1.03){
            // Later chunks can slow down while the running average still reflects fast early audio.
            // The whole-run rate remains the main estimate. Blend in repeated slow deliveries
            // so alternating fast and slow chunks do not charge every chunk the slowest cost.
            const recent=[]
            let deliveryReserve=.48
            for(let i=Math.max(1,arrivals.length-5);i<arrivals.length;i++){
              const [lastTime,lastSample]=arrivals[i-1], [time,sampleIndex]=arrivals[i]
              if(sampleIndex>lastSample){
                const interval=(time-lastTime)/1000
                recent.push(interval*rate/(sampleIndex-lastSample))
                // Playback consumes one second of queued audio per second between deliveries.
                deliveryReserve=Math.max(deliveryReserve,interval)
              }
            }
            recent.sort((a,b)=>a-b)
            const upperQuartile=recent.length>=3?recent[Math.floor(.75*(recent.length-1))]:generationRatio
            const pace=generationRatio+Math.max(0,upperQuartile-generationRatio)/3
            const expectedDuration=measuredPauses?durationLimit:estimatedSeconds
            const mayRunLong=durationLimit>estimatedSeconds
            const reserve=expectedDuration*(1-1/pace)+(mayRunLong?deliveryReserve:.48)
            // When the voice advertises a longer possible reading, keep the current packet
            // in reserve across a late or partial delivery. Other voices use the text estimate.
            const covered=mayRunLong?sample:expectedSample
            hold=covered/rate<reserve
          }
        }
      }
      if(samples)speaker.postMessage({rate,startBuffer,hold,pcm:pcm.buffer},[pcm.buffer])
      const transfers=[track.buffer]
      if(nativeFace)transfers.push(nativeFace.buffer)
      if(tongue60)transfers.push(tongue60.buffer)
      if(tongue)transfers.push(tongue.buffer)
      if(v9Muscles)transfers.push(v9Muscles.buffer)
      postMessage({type:'chunk',frame,sample,rate,count,samples,decoded:track.buffer,decodedFace60:nativeFace?.buffer,decodedTongue:tongue?.buffer,decodedTongue60:tongue60?.buffer,decodedV9:v9Muscles?v9Muscles.buffer:null,bioframe:message.bioframe??null},transfers)
    }else if(message.type==='end'){
      ended=true;speaker.postMessage({end:true});postMessage({...message,bufferDebtMs,arrivals})
    }else postMessage(message)
  }
  socket.onerror=()=>postMessage({type:'error',message:'未能连接本机语音服务'})
  socket.onclose=()=>{
    if(!ended||(synchronized&&!reportedEnd))postMessage({type:'error',message:'语音服务提前结束'})
    if(synchronized)self.close()
  }
}
