"""Publish and verify an independently rendered third-round holdout in the private training Drive."""

import argparse
import json
from pathlib import Path
import subprocess
import time

import health
import publish
from round2_close import digest, named, read, receipt, sealed_ballot
from round3_watch import fetch


RUN = health.HOME / 'round3'
ROOT = RUN / 'external'
BALLOTS = ROOT / 'ballots'
SUBMIT = RUN / 'handover'
SCORER = Path(__file__).with_name('round3_external_audio.py').resolve()


def artifact(path, name):
    return named(path, name, submit=SUBMIT, prefix='v10-round3-')


def dispatch():
    expected = digest(SCORER)
    code = f'''import hashlib
import importlib.util
import json
from pathlib import Path
source = Path('/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129/round3_external_audio.py')
data = source.read_bytes()
if hashlib.sha256(data).hexdigest() != {expected!r}:
    raise IOError('Private scoring program differs from the submitted version')
directory = Path('/content/emotiontalk-av-review/round3')
directory.mkdir(exist_ok=True)
script = directory / source.name
if not script.exists() or hashlib.sha256(script.read_bytes()).hexdigest() != {expected!r}:
    temporary = script.with_suffix('.partial')
    temporary.write_bytes(data)
    temporary.replace(script)
spec = importlib.util.spec_from_file_location('external_review', script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print('EXTERNAL_REVIEW=' + json.dumps(module.launch()))
'''
    cmd = ['bash', '/mnt/f/colab/colab.sh', 'exec', '-s', 'et-user-l4-20261129', '--timeout', '60']
    result = subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=105)
    for line in result.stdout.splitlines():
        if 'EXTERNAL_REVIEW=' in line:
            return json.loads(line.split('EXTERNAL_REVIEW=', 1)[1])
    raise RuntimeError('The Colab session did not confirm holdout scorer status')


def collect_scores():
    next_probe = 0
    while True:
        with health.drive.session() as client:
            health.drive.check_account(client)
            root = health.contents(client, health.FOLDER)
            second = health.contents(client, root['round2-contrast']['id'])
            controls = health.contents(client, second['audio-review']['id'])
            for name in ('calibration.json', 'sync-controls.json'):
                fetch(client, controls[name], BALLOTS / name)
            stage = health.contents(client, root['round3-supervised']['id'])
            if 'audio-review' in stage:
                audio = health.contents(client, stage['audio-review']['id'])
                for name in ('scores.json', 'sync-movies.json'):
                    if name in audio:
                        fetch(client, audio[name], BALLOTS / name)
                if 'scores.json' in audio and 'sync-movies.json' in audio:
                    return
        if time.monotonic() >= next_probe:
            try:
                print('Holdout scorers', dispatch(), flush=True)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                print('Waiting for the existing L4 session', type(exc).__name__, flush=True)
            next_probe = time.monotonic() + 180
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('archive', 'silent', 'await-audio', 'finish'))
    action = parser.parse_args().action
    selection = read(RUN / 'result.json')
    ready = read(ROOT / 'review-ready.json')
    if (ready['candidate_round'], ready['movies'], ready['recordings'], ready['speakers']) != (3, 168, 12, 6):
        raise ValueError('The verified third-round holdout is incomplete')
    if (not selection['selected'] or selection['selected'] not in selection['passing'] or
            ready['candidate_sha256'] != selection['export']['onnx_sha256'] or
            digest(ROOT / 'voices/voices.json') != ready['voices_sha256']):
        raise ValueError('Holdout media do not match the exported candidate or the independent speakers')
    SUBMIT.mkdir(exist_ok=True)
    archive = ROOT / 'v10-round3-anonymous-animations.zip'
    if action == 'archive':
        publish.publish([archive, SCORER])
        return
    silent = sealed_ballot('silent', BALLOTS)
    order = ROOT / 'review-order.json'
    if (silent['reviewer'] != 'Codex' or digest(archive) != silent['archive_sha256'] or
            digest(order) != silent['blind_order_sha256'] or not read(order)['independent_of_render_ids']):
        raise ValueError('Third-round visual ballot differs from its sealed archive or review order')
    visual = [artifact(BALLOTS / 'silent.csv', 'silent.csv'), artifact(BALLOTS / 'silent.lock.json', 'silent-lock.json')]
    if action == 'silent':
        publish.publish(visual)
        return
    if action == 'await-audio':
        collect_scores()
        return
    sound = sealed_ballot('sound', BALLOTS)
    summary = read(BALLOTS / 'summary.json')
    pcm = read(BALLOTS / 'paired-audio.json')
    if (summary['audio_judge_qualified'] != sound['calibration_qualified'] or
            sum(v['total'] for v in summary['by_edition'].values()) != 168 or
            pcm['archive_sha256'] != silent['archive_sha256'] or (pcm['recordings'], pcm['movies']) != (12, 168)):
        raise ValueError('Incomplete or inconsistent third-round movie or speech evidence')
    replay, visible = [read(RUN / 'phonetics' / (name + '.json')) for name in ('replay', 'visible')]
    if (len(replay['conditions']), visible['images'], replay['candidate_sha256'], visible['candidate_sha256']) != (
            9, 378, ready['candidate_sha256'], ready['candidate_sha256']):
        raise ValueError('The native phonetic evidence differs from the selected candidate')
    files = [artifact(BALLOTS / name, suffix) for name, suffix in (
        ('sound.csv', 'sound.csv'), ('sound.lock.json', 'sound-lock.json'), ('decoded.csv', 'decoded.csv'),
        ('summary.json', 'animation-summary.json'), ('paired-audio.json', 'paired-audio.json'))]
    files.extend([artifact(order, 'blind-order.json'), artifact(ROOT / 'review-ready.json', 'movie-verification.json'),
                  artifact(RUN / 'phonetics/replay.json', 'phonetics.json'), artifact(RUN / 'phonetics/visible.json', 'visible.json')])
    publish.publish(files)
    with health.drive.session() as client:
        health.drive.check_account(client)
        root = health.contents(client, health.FOLDER)
        third = root['round3-supervised']['id']
        stage = health.contents(client, third)
        audio = health.contents(client, stage['audio-review']['id'])
        second = health.contents(client, root['round2-contrast']['id'])
        calibration = health.contents(client, second['audio-review']['id'])
        inputs = {name: audio[name] for name in ('scores.json', 'sync-movies.json')}
        inputs.update({name: calibration[name] for name in ('calibration.json', 'sync-controls.json')})
        if (stage['result.json']['sha256Checksum'] != digest(RUN / 'result.json') or
                any(item['sha256Checksum'] != digest(BALLOTS / name) for name, item in inputs.items())):
            raise IOError('Local holdout inputs differ from the cloud measurements')
        included = files + visual + [archive, SCORER]
        if any(root[p.name]['sha256Checksum'] != digest(p) for p in included):
            raise IOError('Private holdout handover failed checksum verification')
        body = dict(candidate_round=3, candidate_sha256=ready['candidate_sha256'], control_sha256=ready['control_sha256'],
                    speakers=6, recordings=12, silent_ratings=168, sound_ratings=168,
                    pcm_identical_recordings=pcm['identical_across_all_conditions'],
                    audio_judge_qualified=summary['audio_judge_qualified'], animation_gate=summary['passes_animation_gate'],
                    silent_sha256=silent['sha256'], sound_sha256=sound['sha256'], archive_sha256=silent['archive_sha256'],
                    selection_id=stage['result.json']['id'], outputs={p.name:root[p.name]['id'] for p in included},
                    scoring_sources={name:item['id'] for name,item in inputs.items()})
        print('Third-round holdout https://drive.google.com/file/d/' + receipt(client, third, body) + '/view', flush=True)


if __name__ == '__main__':
    main()
