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

// Local UE rig, capture and encode latency measured against visible lip landmarks.
// Add the current receiver's measured delivery-to-display time for each video presentation.
export function observeStageDelay(video){
  const stageToReceiverMs=141
  const receiveDelays=[]
  const observe=(_,frame)=>{
    const delay=frame.expectedDisplayTime-frame.receiveTime
    if(Number.isFinite(delay)&&delay>=0&&delay<1000){
      receiveDelays.push(delay)
      if(receiveDelays.length>17)receiveDelays.shift()
    }
    video.requestVideoFrameCallback(observe)
  }
  video?.requestVideoFrameCallback?.(observe)
  return ()=>{
    if(!receiveDelays.length)return stageToReceiverMs+30
    const sorted=[...receiveDelays].sort((a,b)=>a-b)
    return stageToReceiverMs+sorted[Math.floor(sorted.length/2)]
  }
}
