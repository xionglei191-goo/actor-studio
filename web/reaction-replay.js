import {microphoneActive, startMicrophone, stopMicrophone} from './reaction-microphone.js'

const field = key => document.getElementById('reaction-' + key)
let generation = 0, token = null, context = null, buffer = null, source = null
let available = false
let performanceSession = null

// One isolated performance per tab. Turning off continuity also forgets the key.
export function sessionOptions() {
  const carry = document.getElementById('carry-performance')
  if (!carry?.checked) return {}
  performanceSession ??= Array.from(crypto.getRandomValues(new Uint32Array(4)), n=>n.toString(16).padStart(8,'0')).join('')
  const profile = carry.dataset.dialogue
  return {performance_session: performanceSession, ...(profile ? {dialogue_profile:profile} : {})}
}

export function resetSession() {
  performanceSession = null
}

async function request(path, options) {
  const response = await fetch('/api/reactions'+path, options)
  if (!response.ok) {
    const error = await response.json().catch(()=>({}))
    throw Error(typeof error.detail==='string' ? error.detail : '录音请求失败（'+response.status+'）')
  }
  return response
}

export function stopReaction() {
  stopMicrophone()
  generation++
  if (token) void request('/'+token+'/stop', {method:'POST'}).catch(()=>{})
  token = null
  if (source) {
    source.onended = null
    source.stop()
    source.disconnect()
  }
  source = null
  buffer = null
  field('stop').disabled = true
  field('play').disabled = !available
}

export function reactionClock(clock) {
  if (!token || !buffer) return
  if (clock.utterance_id!==token) {
    if (source && clock.utterance_id) reactionDisconnected('回放已被另一段表演打断')
    return
  }
  if (source) return
  const offset = Math.max(0,clock.sample_index/clock.sample_rate)
  if (offset>=buffer.duration) return
  const player = context.createBufferSource()
  player.buffer = buffer
  player.connect(context.destination)
  player.onended = () => {
    if (source!==player) return
    source = null
    player.disconnect()
    token = null
    buffer = null
    field('stop').disabled = true
    field('status').textContent = '播放完成'
  }
  source = player
  player.start(0,offset)
  field('status').textContent = '正在播放'
}

export function reactionDisconnected(message) {
  if (!token && !microphoneActive()) return
  stopReaction()
  field('status').textContent=message
}

async function upload(file) {
  return (await (await request('/audio',{method:'POST',body:file,headers:{'Content-Type':'audio/wav'}})).json()).id
}

function updateInput() {
  stopReaction()
  const liveMic = field('recording').value!=='upload'
  const dialogue = field('recording').value==='conversation'
  field('play').textContent = dialogue?'开始语音对话':liveMic?'开始实时倾听':'播放录音'
  field('stop').textContent = liveMic?'关闭麦克风':'停止回放'
  field('uploads').hidden = liveMic
  field('responsive-option').hidden = !liveMic || dialogue
  field('status').textContent = !available?'倾听模型加载失败':dialogue?'本机识别与回答，建议戴耳机防止回声。':''
}

export async function initReactions(stopStudio, controls) {
  const data=await (await request('')).json()
  available=data.conditions.includes('small-timing')
  field('recording').replaceChildren(new Option('实时麦克风 · 我说，角色听','microphone'),
                                     new Option('本地语音对话 · 自动接话','conversation'),
                                     new Option('上传自己的录音','upload'))
  const params=new URLSearchParams(location.search)
  if(params.get('conversation')==='1'){
    field('recording').value='conversation'
    field('panel').open=true
  }
  if(params.get('reaction')==='live'||params.get('input')==='live')field('panel').open=true
  field('recording').onchange=updateInput
  field('stop').onclick=()=>{stopReaction();field('status').textContent='已停止'}
  field('play').onclick=async()=>{
    stopStudio()
    const call=generation
    field('stop').disabled=false
    field('play').disabled=true
    field('status').textContent='正在准备录音与动作…'
    try {
      const choice=field('recording').value
      const args={condition:'small-timing',seed:Number(document.getElementById('seed').value),
                  intent:['arousal','valence','restraint'].map(k=>Number(field(k).value))}
      if (choice!=='upload') {
        const [arousal,valence,restraint]=args.intent
        const conversation = choice==='conversation'
        if(conversation) {
          resetSession()
          const carry=document.getElementById('carry-performance')
          carry.checked=true
          carry.dataset.dialogue ||= 'generic'
          await controls.prime()
          if(call!==generation)return
        }
        const response = conversation ? {responsive:true,conversation:true} : field('responsive').checked ? {responsive:true} : {}
        const session = sessionOptions()
        await startMicrophone({mode:args.condition,seed:args.seed,arousal,valence,restraint,...response,...session},
          message=>{if(call===generation) field('status').textContent=message},
          message=>{if(call===generation) {stopReaction();field('status').textContent=message}},
          conversation ? {...controls,play:(reply,done)=>controls.play({...reply,session,seed:args.seed},done)} : null)
        return
      }
      context ||= new AudioContext()
      await context.resume()
      const a=field('partner').files[0], b=field('own').files[0]
      if (!a) throw Error('请选择对方的单声道 WAV')
      args.partner=await upload(a)
      if (b) args.own=await upload(b)
      if (call!==generation) return
      const result=await (await request('/prepare',{method:'POST',headers:{'Content-Type':'application/json'},
                                                     body:JSON.stringify(args)})).json()
      if (call!==generation) return
      const audioResponse=await request('/'+result.id+'/mix.wav')
      const decoded=await context.decodeAudioData(await audioResponse.arrayBuffer())
      if (call!==generation) return
      buffer=decoded
      token=result.id
      field('status').textContent='等待动作时钟…'
      const query = new URLSearchParams(sessionOptions()).toString()
      await request('/'+token+'/play'+(query ? '?'+query : ''),{method:'POST'})
    } catch (err) {
      if (call===generation) {stopReaction();field('status').textContent=err.message}
    } finally {
      if (call===generation && field('recording').value==='upload') field('play').disabled=false
    }
  }
  updateInput()
}
