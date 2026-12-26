let active = null

export const microphoneActive = () => active !== null

export function stopMicrophone() {
  const state = active
  if (!state) return
  active = null
  state.controller.abort()
  if (state.reply) state.cancelReply(state.reply)
  state.stream?.getTracks().forEach(track => track.stop())
  state.source?.disconnect()
  state.worklet?.disconnect()
  state.socket?.close()
  if (state.ctx && state.ctx.state !== 'closed') void state.ctx.close().catch(()=>{})
}

export async function startMicrophone(settings, status, ended, controls) {
  if (!navigator.mediaDevices?.getUserMedia) throw Error('请在本机或 HTTPS 工作台开启麦克风')
  stopMicrophone()
  const state = {cancelReply: controls?.interrupt, controller: new AbortController()}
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
    await ctx.audioWorklet.addModule('/web/reaction-mic-worklet.js')
    if (active !== state) return
    if (settings.responsive) {
      status('正在加载本地识别，麦克风尚未开启…')
      const ready = await fetch('/api/reactions/listen/prepare' + (settings.conversation ? '?conversation=1' : ''),
                                {method:'POST', signal:state.controller.signal})
      if (active !== state) return
      if (!ready.ok) {
        const cause = await ready.json().catch(()=>({}))
        throw Error(typeof cause.detail==='string' ? cause.detail : '本地识别不可用')
      }
    }
    if (settings.conversation) {
      // A cold voice holds the server's performance lock. Don't take a user's
      // first turn until there is a voice that can actually speak the reply.
      const deadline = performance.now() + 120000
      while (active === state) {
        const response = await fetch('/api/voice', {cache:'no-store',signal:state.controller.signal})
        const voice = response.ok && await response.json()
        if (active !== state) return
        if (voice.state === 'ready') break
        if (voice.state !== 'loading') throw Error('语音加载失败，请检查语音模型或声源设置')
        if (performance.now() >= deadline) throw Error('语音仍在预热，请等工作台就绪后重试')
        status('正在预热语音，麦克风尚未开启…')
        await new Promise(resolve => setTimeout(resolve, 500))
      }
      if (active !== state) return
    }
    status('等待麦克风权限…')
    const stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1, echoCancellation:true}})
    if (active !== state) {stream.getTracks().forEach(track=>track.stop());return}
    state.stream = stream
    stream.getAudioTracks()[0].onended = ()=>finish('麦克风已断开')
    status(settings.conversation ? '正在启动本地回答模型，请稍候…' : '正在连接实时倾听…')
    const scheme = location.protocol === 'https:' ? 'wss://' : 'ws://'
    const socket = state.socket = new WebSocket(scheme + location.host + '/api/reactions/listen?' + new URLSearchParams(settings))
    socket.onclose = e=>finish(e.code===1011?'本地对话中断，请检查语音和回答模型':'实时倾听已结束')
    socket.onerror = ()=>finish('实时倾听连接中断，请重新开启')
    const lead = []
    let ready = false
    state.source = ctx.createMediaStreamSource(stream)
    const node = state.worklet = new AudioWorkletNode(ctx, 'listener-microphone', {channelCount:1, channelCountMode:'explicit'})
    node.port.onmessage = e => {
      if (active !== state) return
      if (!ready) {
        // Keep up to one second of the initial words while the local model loads.
        if (settings.responsive && !settings.conversation) {
          if (lead.length === 50) lead.shift()
          lead.push(e.data)
        }
        return
      }
      if (socket.readyState !== WebSocket.OPEN) return
      if (socket.bufferedAmount > 8000) {finish('声音传输延迟，请重新开启倾听');return}
      socket.send(e.data)
    }
    state.source.connect(node)
    // This processor emits silence. The destination keeps the audio clock running.
    node.connect(ctx.destination)
    socket.onmessage = event => {
      if (active !== state) return
      const response = JSON.parse(event.data)
      if (ready) {
        if (settings.conversation) {
          if (response.type === 'heard') status((response.waiting?'继续听你说 · ':'听到 · ') + response.text)
          if (response.type === 'retry') status('这次没能生成完整回答，请再说一次')
          if (response.type === 'interrupt' && state.reply === response.utterance_id) {
            controls.interrupt(state.reply)
            state.reply = null
            status('已停下，继续听你说')
          }
          if (response.type === 'reply') {
            const id = state.reply = response.utterance_id
            status('正在回应 · ' + response.text)
            controls.play(response, () => {
              if (state !== active || state.reply !== id || socket.readyState !== WebSocket.OPEN) return
              state.reply = null
              socket.send(JSON.stringify({type:'played',utterance_id:id}))
              status('正在倾听 · 可以继续说')
            }).catch(error => {
              if (state.reply === id) finish(error.message || '语音播放中断')
            })
          }
          return
        }
        if (response.type === 'response') status('正在倾听 · 刚才的回应为' + response.label)
        if (response.type === 'acoustic_only') status('本地识别不可用 · 仍在跟随声音节奏')
        return
      }
      if (response.rate !== 16000 || socket.readyState !== WebSocket.OPEN) return
      ready = true
      // Send complete 20 ms blocks, batched within the server's 100 ms limit.
      while (lead.length) socket.send(new Blob(lead.splice(0, 5)))
      if (settings.conversation) status('正在倾听 · 可以说话，开口可打断回答')
      else status(settings.responsive ? '正在倾听 · 单麦回应与本地识别已启用' : '正在倾听 · 角色会跟随音量、语调和停顿反应')
    }
  } catch (error) {
    if (active === state) {
      stopMicrophone()
      throw Error(error.name === 'NotAllowedError' ? '浏览器尚未授予麦克风权限' : error.message)
    }
  }
}

window.addEventListener('pagehide', stopMicrophone)
