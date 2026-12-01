"""Stream a single private anonymous contact sheet to the reviewer without writing media to the host."""

import hashlib
import re
import sys

import health


def main():
    name = sys.argv[1]
    if not re.fullmatch(r"(?:page-(?:0[1-9]|[12][0-9]|3[0-5])|detail-V[0-9]{3})\.jpg", name):
        raise ValueError("Invalid anonymous review sheet")
    with health.drive.session() as client:
        health.drive.check_account(client)
        audit = health.contents(client, "1FDaOaQYvpbPXL3UivG-nPo8YYA6fT1c2")
        view = health.contents(client, audit["ai-view"]["id"])
        entry = view[name]
        raw = health.drive.get(client, health.drive.API + "/" + entry["id"], alt="media").content
    if hashlib.sha256(raw).hexdigest() != entry["sha256Checksum"] or not raw.startswith(b"\xff\xd8"):
        raise IOError("Review sheet checksum mismatch")
    sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    main()
