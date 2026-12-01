"""Score the third-round speaker holdout with the previously calibrated audio and timing tools."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


DRIVE = Path('/content/drive/MyDrive/ActorStudio-EmotionTalk/full-20261129')
AV = Path('/content/emotiontalk-av-review')
LOCAL = AV / 'round3'
ARTIFACTS = DRIVE / 'round3-supervised/audio-review'
IDS = [f'A{i:03d}' for i in range(1, 169)]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def sealed_inputs():
    selection = read(DRIVE / 'round3-supervised/result.json')
    arm = selection['selected']
    if not arm or arm not in selection['passing'] or len(selection['evaluations'][arm]) != 3:
        raise ValueError('A qualified third-round candidate is required')
    seal = read(DRIVE / 'v10-round3-silent-lock.json')
    archive = DRIVE / 'v10-round3-anonymous-animations.zip'
    ballot = (DRIVE / 'v10-round3-silent.csv').read_bytes()
    rows = csv.DictReader(io.StringIO(ballot.decode('utf-8-sig')))
    if (seal['reviewer'] != 'Codex' or seal['count'] != len(IDS) or sorted(row['id'] for row in rows) != IDS
            or seal['archive_sha256'] != sha(archive) or seal['sha256'] != hashlib.sha256(ballot).hexdigest()
            or seal['archive_sha256'] == read(DRIVE / 'v10-round2-silent-lock.json')['archive_sha256']):
        raise ValueError('The holdout media and visual ballot do not match the third-round seal')
    media = LOCAL / 'animated'
    media.mkdir(parents=True, exist_ok=True)
    names = [name + '.mp4' for name in IDS]
    with (LOCAL / 'unpack.lock').open('a') as guard, zipfile.ZipFile(archive) as bundle:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if sorted(bundle.namelist()) != sorted(names + ['SOURCES.txt']):
            raise ValueError('Unexpected files or duplicate identities in the holdout archive')
        for name in names:
            info = bundle.getinfo(name)
            if not 0 < info.file_size < 50_000_000:
                raise ValueError('Unexpected movie size in the holdout archive')
            data = bundle.read(info)
            target = media / name
            if target.exists() and sha(target) == hashlib.sha256(data).hexdigest():
                continue
            temp = target.with_suffix('.partial')
            temp.write_bytes(data)
            temp.replace(target)
    if sorted(p.stem for p in media.glob('*.mp4')) != IDS:
        raise ValueError('Unexpected scratch movies in the third-round scorer input')
    return media, seal


def rate(media, seal):
    if sha(AV / 'round2_audiovisual.py') != '4271c7440bf94dad3c000cf2ee7128a10fd143b389eacb50f4e7ad5d5608f398':
        raise IOError('The calibrated audiovisual scorer changed')
    sys.path.insert(0, str(AV))
    import round2_audiovisual as av

    cal = read(DRIVE / 'round2-contrast/audio-review/calibration.json')
    prompt = hashlib.sha256(av.PROMPT.encode()).hexdigest()
    if (cal['model'], cal['revision'], cal['prompt_sha256']) != (av.REPO, av.REV, prompt):
        raise ValueError('Scorer model, revision, or prompt differs from calibration')
    votes = ARTIFACTS / 'vote-checkpoints'
    av.score(media, votes)
    results = [read(votes / (name + '.json')) for name in IDS]
    for name, vote in zip(IDS, results):
        if ((vote['id'], vote['revision'], vote['prompt_sha256']) != (name, av.REV, prompt)
                or vote['media_sha256'] != sha(media / (name + '.mp4'))):
            raise IOError('A holdout rating refers to a different movie or scorer')
    av.save(ARTIFACTS / 'scores.json', dict(model=av.REPO, revision=av.REV, calibration_qualified=cal['qualified'],
            silent_sha256=seal['sha256'], archive_sha256=seal['archive_sha256'], scores=results))


def timing(media):
    clock = LOCAL / 'syncnet'
    clock.mkdir(exist_ok=True)
    cache = ARTIFACTS / 'clock-checkpoints'
    cache.mkdir(exist_ok=True)
    for name in ('syncnet_v2.model', 'SyncNetModel.py', 'example.avi', 'deps', 'movies-results'):
        target = cache if name == 'movies-results' else AV / 'syncnet' / name
        target = target.resolve(strict=True)
        link = clock / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target, target_is_directory=target.is_dir())
        if link.resolve(strict=True) != target:
            raise IOError('Incorrect reference file or checkpoint location for ' + name)
    base = Path('/content/emotiontalk-full')
    code = AV / 'syncnet-code'
    script = code / 'round2_lip_sync.py'
    if sha(script) != '1ccf338eb5b98d49db8762eb6c7cd551a2c92d4be8015886b5e91054331133ea':
        raise IOError('The calibrated timing scorer changed')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(code), str(base / 'project')]),
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    subprocess.run([str(base / 'env/bin/python'), str(script), 'movies', str(clock), '--media', str(media),
                    '--locked-visual', str(DRIVE / 'v10-round3-silent-lock.json'), '--landmarker',
                    str(base / 'project/assets/face_landmarker.task'), '--out', str(ARTIFACTS / 'sync-movies.json')],
                   cwd=code, env=env, check=True)


def launch():
    """Start or resume each holdout scorer on its own durable, cohort-specific outputs."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    if not read(DRIVE / 'round3-supervised/result.json')['selected'] or read(DRIVE / 'v10-round3-silent-lock.json')['count'] != 168:
        raise ValueError('Wait for candidate selection and all sealed silent ballots')
    states = {}
    with (LOCAL / 'dispatch.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for action, output in (('score', 'scores.json'), ('timing', 'sync-movies.json')):
            if (ARTIFACTS / output).is_file():
                states[action] = 'complete'
                continue
            pidfile = LOCAL / (action + '.pid')
            pid = pidfile.read_text().strip() if pidfile.is_file() else ''
            proc = Path('/proc') / pid / 'cmdline'
            if pid.isdecimal() and proc.is_file():
                args = proc.read_bytes().split(b'\0')
                if os.fsencode(script) in args and action.encode() in args:
                    states[action] = 'running'
                    continue
            with (LOCAL / (action + '.log')).open('a') as logfile:
                job = subprocess.Popen([sys.executable, '-u', str(script), action], cwd=LOCAL,
                                       stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True)
            pidfile.write_text(str(job.pid))
            states[action] = 'started'
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('score', 'timing'))
    action = parser.parse_args().action
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / (action + '.lock')).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        media, seal = sealed_inputs()
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        if action == 'score':
            rate(media, seal)
        else:
            timing(media)


if __name__ == '__main__':
    main()
