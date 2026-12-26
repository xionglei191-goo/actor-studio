class SpeechClock extends AudioWorkletProcessor {
  constructor(options) {
    super()
    this.chunks=[]; this.offset=0; this.phase=0; this.queued=0; this.played=0; this.ticks=0
    this.rate=24000; this.running=false; this.eof=false; this.finished=false;this.underruns=0;this.starved=false
    this.gaps=[];this.startBuffer=.38
    this.synchronized=Boolean(options?.processorOptions?.synchronized)
    this.armedAt=null;this.hold=false;this.speaker=null;this.nextReport=0
    const accept=({data})=>{
      if(this.finished)return
      // Disconnecting a node does not retire a source that keeps returning
      // true. On interruption forget the stream without a "played" receipt.
      if(data.stop){
        this.finished=true;this.running=false;this.armedAt=null
        this.chunks.length=0;this.queued=0
        if(this.speaker){this.speaker.onmessage=null;this.speaker.close();this.speaker=null}
        return
      }
      if(data.streamPort){this.speaker=data.streamPort;this.speaker.onmessage=accept;return}
      if(data.end){this.eof=true;return}
      this.rate=data.rate
      this.hold=Boolean(data.hold)
      if(typeof data.startBuffer==='number'&&Number.isFinite(data.startBuffer)&&data.startBuffer>0){
        this.startBuffer=this.running?Math.max(this.startBuffer,data.startBuffer):data.startBuffer
      }
      const values=new Int16Array(data.pcm)
      if(!values.length)return
      this.chunks.push(values); this.queued+=values.length
    }
    this.port.onmessage=accept
  }
  process(inputs,outputs) {
    const out=outputs[0][0]
    if(!out||this.finished)return !this.finished
    const now=typeof currentTime==='number'?currentTime:0
    const wasRunning=this.running,wasArmed=this.armedAt!==null
    if(!this.running&&this.armedAt===null&&(this.eof||(!this.hold&&this.queued>=this.rate*this.startBuffer))){
      if(!this.queued&&this.eof)this.finished=true
      else if(this.synchronized)this.armedAt=now+.36
      else this.running=true
    }
    let first=0
    if(this.armedAt!==null){
      first=Math.max(0,Math.round((this.armedAt-now)*sampleRate))
      if(first<out.length){this.running=true;this.armedAt=null}
    }
    let written=0
    for(let i=first;i<out.length&&this.running;i++){
      if(!this.queued){
        if(this.eof){this.finished=true;this.running=false;break}
        if(!this.starved){this.underruns++;this.starved=true;this.gaps.push(this.played/this.rate)}
        this.running=false
        break
      }
      this.starved=false
      const chunk=this.chunks[0],current=chunk[this.offset]
      const next=this.offset+1<chunk.length?chunk[this.offset+1]:(this.chunks[1]?.[0]??current)
      out[i]=(current+(next-current)*this.phase)/32768
      written++
      this.phase+=this.rate/sampleRate
      while(this.phase>=1&&this.queued){
        this.phase--;this.offset++;this.queued--;this.played++
        if(this.offset===this.chunks[0].length){this.chunks.shift();this.offset=0}
      }
    }
    const blockEnd=now+out.length/sampleRate
    const renderTime=written?now+(first+written)/sampleRate:now
    const armed=this.armedAt!==null
    if(this.synchronized&&this.speaker&&(this.finished||wasRunning!==this.running||wasArmed!==armed||
        ((this.running||armed)&&now>=this.nextReport))){
      this.speaker.postMessage({sample:this.played,renderTime:this.armedAt??renderTime,
        moving:this.running||armed,finished:this.finished})
      this.nextReport=now+.032
    }
    if(++this.ticks%3===0||this.finished){
      this.port.postMessage({seconds:this.played/this.rate,renderTime:written?renderTime:blockEnd,finished:this.finished,underruns:this.underruns,
        ...(this.finished?{gaps:this.gaps}: {})})
    }
    return !this.finished
  }
}
registerProcessor('speech-clock',SpeechClock)
