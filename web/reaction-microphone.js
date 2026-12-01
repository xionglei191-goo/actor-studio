let active = null

export const microphoneActive = () => active !== null

export function stopMicrophone() {
  const state = active
  if (!state) return
  active = null
  state.stream?.getTracks().forEach(track => track.stop())
  state.source?.disconnect()
  state.worklet?.disconnect()
  state.socket?.close()
  if (state.ctx && state.ctx.state !== 'closed') void state.ctx.close().catch(()=>{})
}

export async function startMicrophone(settings, status, ended) {
  if (!navigator.mediaDevices?.getUserMedia) throw Error('请在本机或 HTTPS 工作台开启麦克风')
  stopMicrophone()
  const state = {}
  active = state
  const finish = message => {
    if (active === state) {
      stopMicrophone()
      ended(message)
    }
  }
  try {
    const ctx = state.ctx = new AudioContext()
    await ctx.resume()
    if (active !== state) return
    status('等待麦克风权限…')
    const stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1, echoCancellation:true}})
    if (active !== state) {stream.getTracks().forEach(track=>track.stop());return}
    state.stream = stream
    stream.getAudioTracks()[0].onended = ()=>finish('麦克风已断开')
    await ctx.audioWorklet.addModule('/web/reaction-mic-worklet.js')
    if (active !== state) return
    status('正在连接实时倾听…')
    const scheme = location.protocol === 'https:' ? 'wss://' : 'ws://'
    const socket = state.socket = new WebSocket(scheme + location.host + '/api/reactions/listen?' + new URLSearchParams(settings))
    socket.onclose = ()=>finish('实时倾听已结束')
    socket.onerror = ()=>finish('实时倾听连接中断，请重新开启')
    socket.onmessage = () => {
      if (active !== state || state.worklet) return
      try {
        state.source = ctx.createMediaStreamSource(stream)
        const node = state.worklet = new AudioWorkletNode(ctx, 'listener-microphone', {channelCount:1, channelCountMode:'explicit'})
        node.port.onmessage = e => {
          if (socket.readyState !== WebSocket.OPEN) return
          if (socket.bufferedAmount > 8000) {finish('声音传输延迟，请重新开启倾听');return}
          socket.send(e.data)
        }
        state.source.connect(node)
        // The processor writes silence to the output. Connecting it keeps the render clock running.
        node.connect(ctx.destination)
        status('正在倾听 · 角色会跟随音量、语调和停顿反应')
      } catch (error) {finish(error.message)}
    }
  } catch (error) {
    if (active === state) {
      stopMicrophone()
      throw Error(error.name === 'NotAllowedError' ? '浏览器尚未授予麦克风权限' : error.message)
    }
  }
}

window.addEventListener('pagehide', stopMicrophone)
