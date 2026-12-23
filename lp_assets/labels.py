"""Pruefschild-style (inspection plaque) label: synthetic fields, text lines, numpy raster, PNG.

The raster is 240x360 px for an 80x120 mm plaque (3 px/mm): title, id, last/next dates, max load,
standard, and a QR-*like* module matrix derived from the payload hash. The matrix is NOT a
decodable QR code (no stdlib encoder); the payload string is the ground truth and the text is
OCR-able. A real QR encoder can replace ``qr_like_matrix`` later without changing the API.
Fixed reference date: ``REFERENCE_DATE`` (labels are valid/expired relative to it).
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

REFERENCE_DATE = date(2026, 12, 11)
STANDARD = "DIN EN 131"
LABEL_SIZE_M = (0.08, 0.12)  # width, height


@dataclass
class Label:
    inspection_id: str
    last_check: str  # ISO date
    next_due: str
    max_load_kg: int
    standard: str = STANDARD

    @property
    def qr_payload(self) -> str:
        return (f"PS1;id={self.inspection_id};last={self.last_check};due={self.next_due};"
                f"max={self.max_load_kg};std={self.standard}")

    @property
    def expired(self) -> bool:
        return date.fromisoformat(self.next_due) < REFERENCE_DATE

    def to_dict(self) -> dict:
        return {"inspection_id": self.inspection_id, "last_check": self.last_check,
                "next_due": self.next_due, "max_load_kg": self.max_load_kg,
                "standard": self.standard, "qr_payload": self.qr_payload}


def make_label(rng, expired: bool = False) -> Label:
    if expired:
        last = REFERENCE_DATE - timedelta(days=int(rng.integers(400, 900)))
    else:
        last = REFERENCE_DATE - timedelta(days=int(rng.integers(30, 300)))
    due = last + timedelta(days=365)
    return Label(f"PS-{int(rng.integers(0, 1_000_000)):06d}", last.isoformat(), due.isoformat(),
                 int(rng.choice([100, 150])))


def label_lines(label: Label) -> list[str]:
    return ["PRUEFPLAKETTE", f"ID {label.inspection_id}", f"L:{label.last_check}",
            f"N:{label.next_due}", f"MAX {label.max_load_kg} KG", label.standard]


_FONT_HEX = {
    "0": "0E 11 13 15 19 11 0E", "1": "04 0C 04 04 04 04 0E", "2": "0E 11 01 02 04 08 1F",
    "3": "1F 02 04 02 01 11 0E", "4": "02 06 0A 12 1F 02 02", "5": "1F 10 1E 01 01 11 0E",
    "6": "06 08 10 1E 11 11 0E", "7": "1F 01 02 04 08 08 08", "8": "0E 11 11 0E 11 11 0E",
    "9": "0E 11 11 0F 01 02 0C", "A": "0E 11 11 1F 11 11 11", "B": "1E 11 11 1E 11 11 1E",
    "C": "0E 11 10 10 10 11 0E", "D": "1E 11 11 11 11 11 1E", "E": "1F 10 10 1E 10 10 1F",
    "F": "1F 10 10 1E 10 10 10", "G": "0E 11 10 17 11 11 0F", "H": "11 11 11 1F 11 11 11",
    "I": "0E 04 04 04 04 04 0E", "J": "07 02 02 02 02 12 0C", "K": "11 12 14 18 14 12 11",
    "L": "10 10 10 10 10 10 1F", "M": "11 1B 15 15 11 11 11", "N": "11 11 19 15 13 11 11",
    "O": "0E 11 11 11 11 11 0E", "P": "1E 11 11 1E 10 10 10", "Q": "0E 11 11 11 15 12 0D",
    "R": "1E 11 11 1E 14 12 11", "S": "0F 10 10 0E 01 01 1E", "T": "1F 04 04 04 04 04 04",
    "U": "11 11 11 11 11 11 0E", "V": "11 11 11 11 11 0A 04", "W": "11 11 11 15 15 15 0A",
    "X": "11 11 0A 04 0A 11 11", "Y": "11 11 0A 04 04 04 04", "Z": "1F 01 02 04 08 10 1F",
    "-": "00 00 00 1F 00 00 00", ":": "00 04 00 00 00 04 00", ".": "00 00 00 00 00 0C 0C",
    "/": "01 01 02 04 08 10 10", " ": "00 00 00 00 00 00 00",
}
FONT = {k: [int(h, 16) for h in v.split()] for k, v in _FONT_HEX.items()}


def draw_text(img: np.ndarray, text: str, x: int, y: int, scale: int = 3, color=0) -> int:
    """Draw text with the 5x7 font; returns the x after the last glyph."""
    for ch in text.upper():
        rows = FONT.get(ch, FONT[" "])
        for r, bits in enumerate(rows):
            for c in range(5):
                if bits >> (4 - c) & 1:
                    img[y + r * scale:y + (r + 1) * scale, x + c * scale:x + (c + 1) * scale] = color
        x += 6 * scale
    return x


def qr_like_matrix(payload: str, n: int = 25) -> np.ndarray:
    """Deterministic QR-looking bool matrix (finder squares + hash bits). Not decodable."""
    bits = np.unpackbits(np.frombuffer(hashlib.sha256(payload.encode()).digest() * 20, np.uint8))
    m = bits[: n * n].reshape(n, n).astype(bool)
    for (r, c) in ((0, 0), (0, n - 7), (n - 7, 0)):
        m[r:r + 7, c:c + 7] = True
        m[r + 1:r + 6, c + 1:c + 6] = False
        m[r + 2:r + 5, c + 2:c + 5] = True
    return m


def render_label(label: Label) -> np.ndarray:
    """uint8 HxWx3 raster (360x240)."""
    img = np.full((360, 240, 3), 245, np.uint8)
    img[0:6, :] = img[-6:, :] = img[:, 0:6] = img[:, -6:] = 30
    img[8:34, 8:-8] = (20, 110, 40)
    draw_text(img, label_lines(label)[0], 11, 12, 3, color=255)
    y = 44
    for line in label_lines(label)[1:]:
        draw_text(img, line, 12, y, 3, color=0)
        y += 27
    m = qr_like_matrix(label.qr_payload)
    px = np.kron(m, np.ones((4, 4), bool))  # 100x100
    qr = np.where(px, 0, 255).astype(np.uint8)
    x0, y0 = (240 - 100) // 2, y + 6
    img[y0:y0 + 100, x0:x0 + 100] = qr[..., None]
    return img


def png_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, np.uint8)
    h, w = a.shape[:2]
    ct = 2 if a.ndim == 3 else 0
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def write_png(path, arr: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(png_bytes(arr))
