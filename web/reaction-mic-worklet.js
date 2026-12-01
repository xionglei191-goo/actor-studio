class ListenerMicrophone extends AudioWorkletProcessor {
  constructor() {
    super()
    this.packet = new Int16Array(320)
    this.length = 0
    this.filled = 0
    this.sum = 0
  }

  process(inputs) {
    const input = inputs[0]?.[0]
    if (!input) return true
    for (const sample of input) {
      // Carry both sides of a fractional sample boundary between render quanta.
      let remaining = 16000
      while (remaining > 0) {
        const width = Math.min(remaining, sampleRate - this.filled)
        this.sum += sample * width
        this.filled += width
        remaining -= width
        if (this.filled === sampleRate) {
          const value = Math.round(this.sum * 32768 / sampleRate)
          this.packet[this.length++] = Math.max(-32768, Math.min(32767, value))
          this.sum = this.filled = 0
          if (this.length === this.packet.length) {
            this.port.postMessage(this.packet.buffer, [this.packet.buffer])
            this.packet = new Int16Array(320)
            this.length = 0
          }
        }
      }
    }
    return true
  }
}
registerProcessor('listener-microphone', ListenerMicrophone)
