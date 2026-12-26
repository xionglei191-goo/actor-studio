// Map an AudioContext render timestamp to the time that sample reaches the output device.
export function audioOutputEpoch(context){
  const stamp=context.getOutputTimestamp?.()
  if(stamp?.performanceTime>0&&stamp.contextTime>0){
    return performance.timeOrigin+stamp.performanceTime-1000*stamp.contextTime
  }
  const latency=context.outputLatency||context.baseLatency||0
  return performance.timeOrigin+performance.now()+1000*(latency-context.currentTime)
}

export function audibleSeconds(history,contextTime){
  if(!history.length)return 0
  for(let i=history.length-1;i>=0;i--){
    const a=history[i]
    if(a.time<=contextTime){
      const b=history[i+1]
      if(!b||b.time<=a.time)return a.seconds
      return a.seconds+(b.seconds-a.seconds)*(contextTime-a.time)/(b.time-a.time)
    }
  }
  return history[0].seconds
}

// Calibrate capture independently of the WebRTC receive-to-display interval.
// At 30 Hz the rig and capture pipeline needed ~60 ms more lead in the
// local 1080p lip/clock check. A slow browser callback can cover several
// presentations, so use media time per presented frame, never callback FPS.
export function observeStageTiming(video){
  const baselineMs=141,receiveDelays=[],intervals=[]
  const middle=values=>[...values].sort((a,b)=>a-b)[Math.floor(values.length/2)]
  let previous=null
  function reset(){previous=null;intervals.length=0;receiveDelays.length=0}
  video?.addEventListener?.('emptied',reset)
  const observe=(_,frame)=>{
    if(previous){
      const count=frame.presentedFrames-previous.presentedFrames
      const elapsed=frame.mediaTime-previous.mediaTime
      if(count<=0||elapsed<=0||elapsed>.5)reset()
      else if(Number.isFinite(count)&&Number.isFinite(elapsed)){
        intervals.push(1000*elapsed/count)
        if(intervals.length>17)intervals.shift()
      }
    }
    previous=frame
    const delay=frame.expectedDisplayTime-frame.receiveTime
    if(Number.isFinite(delay)&&delay>=0&&delay<1000){
      receiveDelays.push(delay)
      if(receiveDelays.length>17)receiveDelays.shift()
    }
    video.requestVideoFrameCallback(observe)
  }
  video?.requestVideoFrameCallback?.(observe)
  return ()=>{
    if(video?.hidden||video?.readyState<2)return {videoLeadMs:baselineMs+30,synthesisLeadMs:0,stageLeadMs:0}
    const delivery=receiveDelays.length?middle(receiveDelays):30
    // Bound the correction between the fast path and the measured 30 Hz
    // setting. A dropped frame or paused stream must not push the rig ahead.
    const fraction=intervals.length<9?0:Math.min(1,Math.max(0,(middle(intervals)-20)/12))
    const videoLeadMs=baselineMs+delivery+60*fraction
    // On the 1080p stage the same five lines lagged by 125–155 ms during
    // shared GPU rendering (~45 ms/frame), then recovered at 30 Hz. Trim
    // isolated spikes. The server knows exactly when the local voice stops.
    const recent=intervals.slice(-7).filter(ms=>ms>=26&&ms<=60).sort((a,b)=>a-b)
    const period=recent.length<4?0:recent.slice(1,-1).reduce((sum,ms)=>sum+ms,0)/(recent.length-2)
    const synthesisLeadMs=Math.min(122,Math.max(0,(period-34)*11))
    // Under sustained load we also see 24–26 Hz before the request and
    // after synthesis ends. Require half a second of actual presentations.
    // Ignore an isolated long callback, a stalled stream and low-rate video.
    const stable=intervals.filter(ms=>ms>=25&&ms<=55).sort((a,b)=>a-b)
    const cadence=stable.length<15?0:stable.slice(2,-2).reduce((sum,ms)=>sum+ms,0)/(stable.length-4)
    const stageLeadMs=Math.min(50,Math.max(0,(cadence-35)*9))
    return {videoLeadMs,synthesisLeadMs,stageLeadMs}
  }
}
