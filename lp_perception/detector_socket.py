"""Unix-socket detector server and client: only RGB pixels and camera intrinsics cross the socket.

Serve with ``python -m lp_perception.detector_socket serve --socket PATH``; query identity with
``python -m lp_perception.detector_socket identity --socket PATH``.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

from lp_perception.owlv2 import DEFAULT_MODEL, DetectorUnavailable, OWLv2Detector

_HEADER = struct.Struct("!Q")
_MAX_MESSAGE = 256 * 1024 * 1024
_FRAME_KEYS = {"op", "rgb_b64", "rgb_shape", "rgb_dtype", "K"}
_IDENTITY_KEYS = {
    "backend",
    "threshold",
    "weights_sha256",
    "model_repo",
    "revision",
    "licence",
    "device",
    "queries",
    "nms_iou",
    "top_k",
}


class _RequestError(ValueError):
    """The peer sent an invalid protocol message."""


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = connection.recv(min(size - len(chunks), 1024 * 1024))
        if not chunk:
            raise DetectorUnavailable("detector server closed the connection")
        chunks.extend(chunk)
    return bytes(chunks)


def _recv_message(connection: socket.socket) -> Any:
    raw_size = connection.recv(_HEADER.size)
    if not raw_size:
        raise EOFError("peer closed connection")
    while len(raw_size) < _HEADER.size:
        chunk = connection.recv(_HEADER.size - len(raw_size))
        if not chunk:
            raise DetectorUnavailable("detector server sent a truncated header")
        raw_size += chunk
    size = _HEADER.unpack(raw_size)[0]
    if size <= 0 or size > _MAX_MESSAGE:
        raise DetectorUnavailable(f"detector payload size is invalid: {size}")
    return json.loads(_recv_exact(connection, size).decode("utf-8"))


def _send_message(connection: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw) > _MAX_MESSAGE:
        raise DetectorUnavailable(f"detector payload exceeds {_MAX_MESSAGE} bytes")
    connection.sendall(_HEADER.pack(len(raw)) + raw)


def _decode_request(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    if set(payload) != _FRAME_KEYS:
        unexpected = sorted(set(payload) - _FRAME_KEYS)
        missing = sorted(_FRAME_KEYS - set(payload))
        raise _RequestError(f"unexpected payload keys {unexpected}; missing payload keys {missing}")
    if payload["op"] != "detect":
        raise _RequestError("frame payload op must be 'detect'")
    if payload["rgb_dtype"] != "uint8":
        raise _RequestError("rgb_dtype must be uint8")
    try:
        shape = tuple(int(value) for value in payload["rgb_shape"])
        rgb_bytes = base64.b64decode(payload["rgb_b64"], validate=True)
        rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(shape)
        K = None if payload["K"] is None else np.asarray(payload["K"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise _RequestError(f"invalid frame arrays: {exc}") from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise _RequestError("rgb must be HxWx3 uint8")
    if K is not None and (K.shape != (3, 3) or not np.isfinite(K).all()):
        raise _RequestError("K must be null or a finite 3x3 array")
    return rgb.copy(), K


def _handle_connection(connection: socket.socket, detector: Callable, identity: dict) -> None:
    while True:
        try:
            payload = _recv_message(connection)
        except EOFError:
            return
        if not isinstance(payload, dict):
            _send_message(connection, {"ok": False, "error": "payload must be an object"})
            return
        if payload == {"op": "identity"}:
            _send_message(connection, {"ok": True, "identity": identity})
            continue
        try:
            rgb, K = _decode_request(payload)
            detections = detector(rgb, None, K)
            _send_message(connection, {"ok": True, "identity": identity, "detections": detections})
        except Exception as exc:
            _send_message(connection, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def serve(
    socket_path: str | Path,
    detector: Callable,
    identity: dict[str, Any],
    stop_event: threading.Event,
) -> None:
    """Serve one detector; each client connection is handled on its own thread."""
    socket_path = Path(socket_path)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists() and not socket_path.is_socket():
        raise DetectorUnavailable(f"refusing to replace {socket_path}: not a socket")
    socket_path.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    socket_path.chmod(0o600)  # client and server run as the same user
    identity_path = socket_path.with_name("identity.json")
    identity_path.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    server.listen(4)
    server.settimeout(0.25)
    try:
        while not stop_event.is_set():
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            threading.Thread(
                target=_handle_connection, args=(connection, detector, identity), daemon=True
            ).start()
    finally:
        server.close()
        socket_path.unlink(missing_ok=True)
        identity_path.unlink(missing_ok=True)


class RemoteDetector:
    """Detector callback backed by a Unix-socket detector server."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        ready_timeout: float = 30.0,
        request_timeout: float = 120.0,
    ) -> None:
        self.socket_path = str(Path(socket_path))
        self.request_timeout = request_timeout
        self.identity = self._identity_with_wait(ready_timeout)

    def _request(self, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.request_timeout if timeout is None else timeout)
        try:
            connection.connect(self.socket_path)
            _send_message(connection, payload)
            reply = _recv_message(connection)
        except (OSError, EOFError, ValueError) as exc:
            raise DetectorUnavailable(
                f"detector server unavailable at {self.socket_path}: {exc}"
            ) from exc
        finally:
            connection.close()
        if not isinstance(reply, dict) or not reply.get("ok"):
            error = reply.get("error", "invalid reply") if isinstance(reply, dict) else "invalid reply"
            raise DetectorUnavailable(f"detector server rejected request: {error}")
        return reply

    def _identity_with_wait(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last: Exception | None = None
        while time.monotonic() < deadline:
            try:
                remaining = max(0.001, deadline - time.monotonic())
                identity = self._request(
                    {"op": "identity"}, timeout=min(self.request_timeout, remaining)
                ).get("identity")
                if not isinstance(identity, dict):
                    raise DetectorUnavailable("detector server omitted identity")
                if missing := sorted(_IDENTITY_KEYS - set(identity)):
                    raise DetectorUnavailable(f"detector server identity is missing {missing}")
                return identity
            except DetectorUnavailable as exc:
                last = exc
                time.sleep(0.05)
        raise DetectorUnavailable(f"detector server unavailable at {self.socket_path}: {last}")

    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        K: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Send only RGB and K, then annotate detections with the server identity."""
        del depth
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or (
            rgb.ndim != 3 or rgb.shape[2] != 3
        ):
            raise ValueError("rgb must be an HxWx3 uint8 numpy array")
        if K is not None:
            K = np.asarray(K, dtype=np.float64)
            if K.shape != (3, 3) or not np.isfinite(K).all():
                raise ValueError("K must be None or a finite 3x3 numpy array")
        payload = {
            "op": "detect",
            "rgb_b64": base64.b64encode(np.ascontiguousarray(rgb).tobytes()).decode("ascii"),
            "rgb_shape": list(rgb.shape),
            "rgb_dtype": "uint8",
            "K": None if K is None else K.tolist(),
        }
        reply = self._request(payload)
        if reply.get("identity") != self.identity:
            raise DetectorUnavailable("detector server identity changed during detection")
        detections = reply.get("detections")
        if not isinstance(detections, list):
            raise DetectorUnavailable("detector server returned no detections list")
        output = []
        for item in detections:
            detection = dict(item)
            meta = dict(detection.get("meta") or {})
            meta.update(
                {
                    "remote_backend": self.identity["backend"],
                    "remote_socket": self.socket_path,
                    "model_repo": self.identity["model_repo"],
                    "revision": self.identity["revision"],
                    "licence": self.identity["licence"],
                    "weights_sha256": self.identity["weights_sha256"],
                    "threshold": self.identity["threshold"],
                    "device": self.identity["device"],
                    "query": self.identity["queries"],
                    "nms_iou": self.identity["nms_iou"],
                    "top_k": self.identity["top_k"],
                }
            )
            detection["backend"] = f"{self.identity['backend']} (remote)"
            detection["meta"] = meta
            output.append(detection)
        return output

    __call__ = detect


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    serve_parser = sub.add_parser("serve", help="serve the OWLv2 detector on a Unix socket")
    serve_parser.add_argument("--socket", required=True, type=Path)
    serve_parser.add_argument("--model", default=DEFAULT_MODEL, help="HF id or local model dir")
    serve_parser.add_argument("--profile", default=None, help="detector profile in config/")
    serve_parser.add_argument("--device", default="cpu")
    identity_parser = sub.add_parser("identity", help="print the identity of a running server")
    identity_parser.add_argument("--socket", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "identity":
            remote = RemoteDetector(args.socket, ready_timeout=5.0)
            print(json.dumps(remote.identity, indent=2, sort_keys=True))
            return 0
        detector = OWLv2Detector(args.model, profile_name=args.profile, device=args.device)
    except DetectorUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    print(
        f"detector ready device={detector.device} threshold={detector.threshold} "
        f"socket={args.socket}",
        flush=True,
    )
    serve(args.socket, detector.detect, detector.identity, stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
