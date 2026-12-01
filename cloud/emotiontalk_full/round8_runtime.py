"""Report the compute hardware of the already-connected Colab VM."""

import json
import subprocess


def inspect_runtime():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=8, check=True,
    )
    return {"gpu": result.stdout.strip()}


if __name__ == "__main__":
    print("ROUND8_RUNTIME=" + json.dumps(inspect_runtime(), ensure_ascii=False))
