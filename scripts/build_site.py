"""Build a standalone Pages artifact from a closed list of reviewed assets."""
import argparse
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "docs/patrol.svg", "docs/site.css",
    "media/room4.jpg", "media/ladder-001.png", "media/real-detections.jpg",
    "docs/bag01-heightfield.png", "docs/bag01-trajectories.png",
    "media/B2-room4.mp4", "media/B2-walkthrough.mp4", "media/B2-short.mp4",
    "evidence/seed1-scores.json", "evidence/room-trials.json",
    "evidence/ladder-001.json", "evidence/real-detection.json",
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = set()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.ids.add(value)
            if key in ("href", "poster", "src"):
                self.targets.add(value)


def build(out: Path, repo: str, revision: str) -> None:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[0-9a-f]{6,40}", revision):
        raise ValueError("Expected owner/repository and commit SHA")
    html = (ROOT / "index.html").read_text()
    links = Links()
    links.feed(html)
    for url in links.targets:
        if url in ASSETS or url.startswith("https://"):
            continue
        if url.startswith("#") and url[1:] in links.ids:
            continue
        if url in {"README.md", "NOTICE", "DATA_RIGHTS.md", "LICENSE"} or (
            url.startswith("docs/") and url.endswith(".md")
        ):
            if (ROOT / url).is_file():
                html = html.replace(f'href="{url}"', f'href="https://github.com/{repo}/blob/{revision}/{url}"')
                continue
        raise ValueError(f"Unresolved site reference: {url}")
    out.mkdir(exist_ok=False)
    for name in sorted(ASSETS):
        source = ROOT / name
        if source.resolve() != source:
            raise ValueError(f"Refusing symlink: {name}")
        target = out / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(source.read_bytes())
    (out / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    build(args.out, args.repo, args.revision)
