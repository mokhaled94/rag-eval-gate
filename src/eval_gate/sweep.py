"""Score every file in experiments/ on both splits. Choose on train, then look at test.

Files already in results.json are skipped, so delete it to start again.
"""

import json
from pathlib import Path

from .run import evaluate

FOLDER = Path("experiments")


def main() -> None:
    results = FOLDER / "results.json"
    out = json.loads(results.read_text()) if results.exists() else {}
    for path in sorted(FOLDER.glob("*.yaml")):
        if path.stem in out:
            continue
        out[path.stem] = {s: evaluate(path, s)["means"] for s in ("train", "test")}
        print(path.stem, out[path.stem], flush=True)
        results.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
