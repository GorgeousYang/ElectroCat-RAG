"""Install the exact ONNX snapshots used in the demo. No private Hub credentials."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def matches(path, expected):
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def prepare():
    for item in json.loads((HERE / "models.json").read_text("utf8")):
        repo, rev = item["repo"], item["revision"]
        cache = HERE / "models" / ("models--" + repo.replace("/", "--"))
        for filename, expected in item["files"].items():
            target = cache / "snapshots" / rev / filename
            if matches(target, expected):
                continue
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise RuntimeError(f"Missing verified model file in offline mode: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"
            print(f"Downloading {repo}/{filename} ...", flush=True)
            tmp = None
            try:
                with urlopen(url, timeout=120) as response, tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False
                ) as f:
                    tmp = Path(f.name)
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        f.write(chunk)
                if not matches(tmp, expected):
                    raise ValueError(f"Unexpected SHA-256 for {filename}")
                os.replace(tmp, target)
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)
        (cache / "refs").mkdir(parents=True, exist_ok=True)
        (cache / "refs/main").write_text(rev, encoding="ascii")
        print(f"Verified {repo} @ {rev[:10]}")


if __name__ == "__main__":
    prepare()
