from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _t(n):
    return (ROOT / n).read_text(encoding="utf-8")


def test_license_apache():
    t = _t("LICENSE")
    assert "Apache License" in t and "Version 2.0, January 2004" in t


def test_notice():
    t = _t("NOTICE")
    for w in ("SightHound", "ULTRON", "Unitree"):
        assert w in t
    assert "dashboard is NOT reused" in t


def test_data_rights():
    rights = _t("DATA_RIGHTS.md")
    assert "Recordings from the public hackathon may be published" in rights
    assert "recordings of unknown or other provenance are not covered" in rights
    assert "adapted to this project and credited" in rights


def test_no_private_paths():
    for n in ("LICENSE", "NOTICE", "DATA_RIGHTS.md"):
        t = _t(n)
        assert "/home/" not in t and "/media/" not in t
