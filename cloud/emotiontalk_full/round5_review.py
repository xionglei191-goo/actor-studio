"""Prepare re-randomized matched films and decode only a complete, signed ballot."""

from pathlib import Path
import sys
import time

import round4_blind as blind
import round4_blind_waves as waves
import round4_replay_checks as checks


VOICES = "a2e4a46501fa7cf832eec4c11499220447b3b2cfec057521c541a6f5cf1c0da0"


def run(exp):
    root = exp / "external"
    (root / "ballots").mkdir(exist_ok=True)
    while not (exp / "candidate-export.json").is_file() or not (root / "organizer/driver.json").is_file():
        time.sleep(20)
    for wave in (1, 2, 3):
        while not waves.prepare(root, wave, VOICES, "candidate-export.json", "camera"):
            time.sleep(20)
        print("Ready for anonymous scoring", wave, flush=True)
    while not (root / "review-ready.json").is_file():
        time.sleep(10)
    blind.prepare(root, 5, VOICES)
    while sum(len(blind.review.read(p)) for p in (root / "ballots").glob("silent-part-*.json")) < 168:
        time.sleep(12)
    blind.seal(root)
    blind.analyze(root)
    checks.main(root, 5)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
