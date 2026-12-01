"""Render the fixed fifth-round comparator on its independent Mandarin panel."""

import sys
from pathlib import Path

from round4_replay import render


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    render(root, round_number=5,
           expected_voices="a2e4a46501fa7cf832eec4c11499220447b3b2cfec057521c541a6f5cf1c0da0",
           arm="camera", seed=8173, export_name="candidate-export.json", prepared_root=root / "external")
