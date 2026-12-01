const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright-core');

const output = process.env.STUDIO_CAPTURE_DIR || path.resolve(__dirname, '../../.cache/workbench-capture');
async function recordTurns(page, frame) {
  await page.evaluate(() => {
    const video = document.querySelector('#ps2-video');
    const rec = new MediaRecorder(new MediaStream(video.srcObject.getVideoTracks()), {
      mimeType:'video/webm', videoBitsPerSecond:video.videoWidth >= 1920 ? 14000000 : 6500000,
    });
    const chunks = [];
    rec.ondataavailable = e => chunks.push(e.data);
    const blob = new Promise(resolve => rec.onstop = () => resolve(new Blob(chunks, {type:'video/webm'})));
    window.turnRecording = {rec, blob, start:performance.now(), frames:video.getVideoPlaybackQuality().totalVideoFrames};
    rec.start(200);
  });
  const observations = [];
  await page.waitForTimeout(700);
  for (const [label, target] of [['left',[-0.72,1.46,0.98]],['right',[0.72,1.46,0.98]],['center',[0,1.55,0.92]]]) {
    const response = await page.request.post('http://127.0.0.1:8764/api/attention', {
      data:{ space:'world', target, duration_s:4.5, salience:1, label:'groom-review-'+label },
    });
    if (!response.ok()) throw new Error('Attention input failed: ' + await response.text());
    await page.waitForTimeout(2550);
    observations.push({ label, accepted:await response.json(), state:await (await page.request.get('http://127.0.0.1:8764/api/attention')).json() });
    await frame('turn-' + label);
    await page.waitForTimeout(350);
  }
  const {bytes, metrics} = await page.evaluate(async () => {
    const capture = window.turnRecording;
    const video = document.querySelector('#ps2-video');
    const seconds = (performance.now() - capture.start) / 1000;
    const frames = video.getVideoPlaybackQuality().totalVideoFrames - capture.frames;
    capture.rec.stop();
    const blob = await capture.blob;
    const bytes = await new Promise(resolve => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.slice(reader.result.lastIndexOf(',') + 1));
      reader.readAsDataURL(blob);
    });
    return {bytes, metrics:{seconds, frames, fps:frames/seconds, width:video.videoWidth, height:video.videoHeight}};
  });
  const recording = Buffer.from(bytes,'base64');
  if (recording.length < 12000 || recording.readUInt32BE() !== 0x1a45dfa3) throw new Error('Invalid head-turn recording');
  await fs.writeFile(path.join(output,'workbench-turns.webm'),recording);
  await fs.writeFile(path.join(output,'workbench-turns.json'),JSON.stringify(observations,null,2));
  await fs.writeFile(path.join(output,'workbench-turns-video.json'),JSON.stringify(metrics,null,2));
  console.log(observations.map(item => [item.label,item.state.head_yaw_deg]));
}

async function main() {
  await fs.mkdir(output, {recursive:true});
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
    args: ['--autoplay-policy=no-user-gesture-required', '--disable-background-timer-throttling'],
  });
  try {
    const viewport = process.argv.includes('--desktop') ? { width: 1920, height: 1080 } : { width: 1280, height: 800 };
    const page = await browser.newPage({ viewport });
    await page.addInitScript(() => {
      const original = AudioNode.prototype.connect;
      AudioNode.prototype.connect = function(target, ...rest) {
        const result = original.call(this, target, ...rest);
        const video = document.querySelector('#ps2-video');
        if (!(target instanceof AudioDestinationNode) || window.captureGroom || !video?.srcObject) return result;
        const dest = this.context.createMediaStreamDestination();
        original.call(this, dest);
        const stream = new MediaStream([...video.srcObject.getVideoTracks(), ...dest.stream.getAudioTracks()]);
        const mimeType = ['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm']
          .find(type => MediaRecorder.isTypeSupported(type));
        const rec = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 7500000 });
        const chunks = [];
        rec.ondataavailable = event => chunks.push(event.data);
        const blob = new Promise(resolve => rec.onstop = () => resolve(new Blob(chunks, { type: mimeType })));
        window.captureGroom = { rec, blob, dest, start: performance.now(), startFrames: video.getVideoPlaybackQuality().totalVideoFrames };
        rec.start(250);
        return result;
      };
    });
    await page.goto('http://127.0.0.1:8764', {waitUntil:'domcontentloaded', timeout:60000});
    await page.waitForFunction(() => document.querySelector('#model')?.options.length > 1, {timeout:60000});
    await page.selectOption('#render-mode', 'ue5-ps2');
    await page.waitForFunction(() => {
      const v = document.querySelector('#ps2-video');
      return v.readyState >= 2 && v.videoWidth > 0 && v.getVideoPlaybackQuality().totalVideoFrames > 18;
    }, null, {timeout:75000});
    const frame = async name => {
      const png = await page.evaluate(() => {
        const v = document.querySelector('#ps2-video'), canvas = document.createElement('canvas');
        canvas.width = v.videoWidth; canvas.height = v.videoHeight;
        canvas.getContext('2d').drawImage(v, 0, 0);
        return canvas.toDataURL('image/png').split(',')[1];
      });
      await fs.writeFile(path.join(output, name + '.png'), Buffer.from(png, 'base64'));
    };
    if (process.argv.includes('--idle')) {
      await page.waitForTimeout(1800);
      await frame('stream-idle');
      return;
    }
    if (process.argv.includes('--turn')) {
      await recordTurns(page, frame);
      return;
    }
    if (process.argv.includes('--clocked-turn')) {
      await require('../record_studio_turns.cjs').record(page, output);
      return;
    }
    await frame('stream-idle');
    const line = '今天的灯光很柔和。说话的时候，可以看一下两侧的发梢。';
    await page.fill('#line', line);
    const model = await page.inputValue('#model');
    await page.click('#play', {timeout:120000});
    await page.waitForFunction(() => window.actorStudio?.stats?.seconds > 0.6, null, {timeout:90000});
    await frame('stream-speaking');
    await page.waitForFunction(() => window.actorStudio?.stats?.state === 'done', null, {timeout:90000});
    await page.waitForTimeout(350);
    const report = await page.evaluate(() => {
      const v = document.querySelector('#ps2-video'), capture = window.captureGroom;
      if (!capture) throw Error('The real studio audio was not attached to the review recorder');
      const duration = (performance.now() - capture.start) / 1000;
      const frames = v.getVideoPlaybackQuality().totalVideoFrames - capture.startFrames;
      capture.rec.stop();
      return { duration, frames, fps: frames / duration, width:v.videoWidth, height:v.videoHeight,
        streamTracks: v.srcObject.getTracks().map(t => t.kind), playback:window.actorStudio.stats };
    });
    const bytes = await page.evaluate(async () => {
      const blob = await window.captureGroom.blob;
      return await new Promise(resolve => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.slice(reader.result.lastIndexOf(',') + 1));
        reader.readAsDataURL(blob);
      });
    });
    const recording = Buffer.from(bytes, 'base64');
    if (recording.length < 12000 || recording.readUInt32BE() !== 0x1a45dfa3)
      throw new Error('The browser recorder did not produce a playable WebM');
    await fs.writeFile(path.join(output, 'workbench-speaking.webm'), recording);
    await fs.writeFile(path.join(output, 'workbench-speaking.json'), JSON.stringify({model,line,...report},null,2));
    console.log(JSON.stringify({model,seconds:report.playback.seconds,frames:report.frames,fps:report.fps,width:report.width,height:report.height}));
  } finally {
    await browser.close();
  }
}

main().catch(e => {console.error(e); process.exitCode = 1;});
