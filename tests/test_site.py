from pathlib import Path

import pytest


def test_pages_export_is_scoped_and_resolves_source_links(tmp_path):
    from scripts.build_site import build

    site = tmp_path / "site"
    build(site, "owner/repo", "abc123")
    html = (site / "index.html").read_text()
    assert "https://github.com/owner/repo/blob/abc123/README.md" in html
    assert "huggingface.co/datasets/infinity12443/b2-ladder-patrol-rosbags" in html
    assert (site / "media/B2-room4.mp4").is_file()
    assert (site / "docs/patrol.svg").is_file()
    assert not (site / ".github").exists()
    assert not list(site.rglob("*.py"))
    assert not (site / "evidence/public-boxes.json").exists()


def test_pages_build_rejects_stale_destination(tmp_path):
    from scripts.build_site import build

    prior = tmp_path / "unrelated.txt"
    prior.write_text("keep")
    with pytest.raises(FileExistsError):
        build(tmp_path, "owner/repo", "abc123")
    assert prior.read_text() == "keep"


def test_relative_links_in_documentation_resolve():
    import re

    root = Path(__file__).resolve().parents[1]
    for doc in [*root.glob("*.md"), *(root / "docs").rglob("*.md")]:
        for url in re.findall(r"\]\(([^)\s]+)\)", doc.read_text()):
            if not url.startswith(("https://", "#")):
                path = (doc.parent / url.split("#")[0]).resolve()
                assert path.is_relative_to(root) and path.exists(), (doc, url)
