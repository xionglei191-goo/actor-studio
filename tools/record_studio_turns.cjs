const fs = require('node:fs/promises');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const poses = [
  ['left', [-0.72, 1.46, 0.98]],
  ['right', [0.72, 1.46, 0.98]],
  ['center', [0, 1.55, 0.92]],
];

async function attention(page, label, target) {
  const response = await page.request.post('http://127.0.0.1:8764/api/attention', {
    data: { space: 'world', target, duration_s: 4.5, salience: 1, label: 'groom-review-' + label },
  });
  if (!response.ok()) throw new Error(await response.text());
  return response.json();
}

async function startRecording() {
  const video = document.querySelector('#ps2-video');
  const [original] = video.srcObject.getVideoTracks();
  const track = original.clone();
  const reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 12 }).readable.getReader();
  const config = { codec: 'vp8', width: video.videoWidth, height: video.videoHeight,
    bitrate: 13000000, framerate: 30, latencyMode: 'realtime' };
  if (!(await VideoEncoder.isConfigSupported(config)).supported) throw new Error('Browser VP8 encoder unavailable');
  const frames = [];
  const incoming = [];
  const arrivals = [];
  let failure;
  const encoder = new VideoEncoder({
    output(chunk) {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      frames.push({ pts: chunk.timestamp, data });
    },
    error(error) { failure = error.message; },
  });
  encoder.configure(config);
  const started = performance.now();
  const presented = video.getVideoPlaybackQuality().totalVideoFrames;
  async function pump() {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      try {
        if (value.displayWidth !== config.width || value.displayHeight !== config.height)
          throw new Error('Received video changed dimensions during the take');
        if (encoder.encodeQueueSize > 35 || failure) throw new Error(failure || 'Browser encoder fell behind');
        encoder.encode(value, {keyFrame: incoming.length % 45 === 0});
        incoming.push(value.timestamp);
        arrivals.push(Math.round((performance.now() - started) * 1000));
      } finally { value.close(); }
    }
  }
  const pumping = pump().catch(error => { failure = String(error); });
  window.finishStudioRecording = async () => {
    await reader.cancel();
    await pumping;
    track.stop();
    await encoder.flush();
    encoder.close();
    if (failure || incoming.length < 90 || frames.length !== incoming.length)
      throw new Error(failure || 'Decoded and encoded frame counts differ');
    const base = frames[0].pts;
    const timestamps = frames.map(frame => frame.pts - base);
    if (timestamps.some((ts, i) => i && ts <= timestamps[i - 1])) throw new Error('Non-monotonic capture');
    // IVF stores the actual timestamp of each encoded frame. Remuxing it
    // requires no interpolation or second encoding pass.
    const header = new Uint8Array(32);
    header.set(new TextEncoder().encode('DKIF'), 0);
    header.set(new TextEncoder().encode('VP80'), 8);
    const view = new DataView(header.buffer);
    view.setUint16(6, 32, true);
    view.setUint16(12, config.width, true);
    view.setUint16(14, config.height, true);
    view.setUint32(16, 1000000, true);
    view.setUint32(20, 1, true);
    view.setUint32(24, frames.length, true);
    const pieces = [header];
    for (const [i, frame] of frames.entries()) {
      const h = new Uint8Array(12);
      const v = new DataView(h.buffer);
      v.setUint32(0, frame.data.length, true);
      v.setBigUint64(4, BigInt(timestamps[i]), true);
      pieces.push(h, frame.data);
    }
    const bytes = await new Promise((resolve, reject) => {
      const f = new FileReader();
      f.onload = () => resolve(f.result.split(',')[1]);
      f.onerror = reject;
      f.readAsDataURL(new Blob(pieces));
    });
    const gaps = timestamps.slice(1).map((ts, i) => ts - timestamps[i]);
    const arrivalGaps = arrivals.slice(1).map((ts, i) => ts - arrivals[i]);
    const seconds = timestamps.at(-1) / 1000000;
    return {bytes, clock: {source_timestamps_us: timestamps, callback_times_us: arrivals},
      metrics: {seconds, frames: frames.length, fps: (frames.length - 1) / seconds, width: config.width,
        height: config.height, presented_frames: video.getVideoPlaybackQuality().totalVideoFrames - presented,
        source_max_gap_ms: Math.max(...gaps) / 1000, callback_max_gap_ms: Math.max(...arrivalGaps) / 1000}};
  };
}

async function record(page, folder) {
  for (const [label, target] of poses) {
    await attention(page, label, target);
    await page.waitForTimeout(label === 'center' ? 2600 : 1800);
  }
  const observations = [];
  await page.evaluate(startRecording);
  await page.waitForTimeout(1150);
  for (const [label, target] of poses) {
    const accepted = await attention(page, label, target);
    await page.waitForTimeout(2750);
    const state = await (await page.request.get('http://127.0.0.1:8764/api/attention')).json();
    observations.push({label, accepted, state});
    await page.waitForTimeout(950);
  }
  const {bytes, clock, metrics} = await page.evaluate(() => window.finishStudioRecording());
  const ivf = path.join(folder, 'received-turns.ivf');
  await fs.writeFile(ivf, Buffer.from(bytes, 'base64'));
  const python = path.resolve(__dirname, '../.env/Scripts/python.exe');
  const ffmpeg = execFileSync(python, ['-c', 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())']).toString().trim();
  execFileSync(ffmpeg, ['-v','error','-xerror','-y','-i',ivf,'-map','0:v:0','-c:v','copy',
    path.join(folder, 'workbench-turns.webm')]);
  await fs.writeFile(path.join(folder,'workbench-turns.json'),JSON.stringify(observations,null,2));
  await fs.writeFile(path.join(folder,'workbench-turns-video.json'),JSON.stringify(metrics,null,2));
  await fs.writeFile(path.join(folder,'frame-clock.json'),JSON.stringify(clock));
  console.log(metrics);
}

module.exports = { record };
