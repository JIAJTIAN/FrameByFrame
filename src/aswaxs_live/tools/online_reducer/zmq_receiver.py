from __future__ import annotations

import json
from pathlib import Path

import zmq
from aswaxs_live.app.qt import QtCore, Signal, Slot


# Bluesky document types that are always silently ignored.
_SILENT_DOC_TYPES = frozenset({
    "descriptor",
    "datum", "datum_page", "bulk_datum", "bulk_events",
})

# Area Detector HDF5 resource spec strings (case-insensitive check).
_HDF5_SPEC_KEYWORDS = ("HDF5", "HDF")


def _resource_hdf5_path(doc: dict) -> Path | None:
    """Return the HDF5 file path from a Bluesky resource document, or None."""
    spec = str(doc.get("spec", "")).upper()
    if not any(kw in spec for kw in _HDF5_SPEC_KEYWORDS):
        return None
    root = str(doc.get("root", "")).strip()
    resource_path = str(doc.get("resource_path", "")).strip()
    if not resource_path:
        return None
    path_semantics = str(doc.get("path_semantics", "posix"))
    if path_semantics == "absolute" or not root:
        return Path(resource_path)
    return Path(root) / resource_path


def _event_hdf5_path(doc: dict, bluesky_name: str) -> str | None:
    """Extract the HDF5 full file path from a Bluesky event document.

    Area Detector publishes the file path written for each frame as
    ``{detector}_hdf1_full_file_name`` in the event data dict.
    Only the field for the configured detector name is checked — no fallback
    scan, so a WAXS socket never accidentally claims a SAXS file.
    Returns the raw path string (may be a posix server path), or None.
    """
    if not bluesky_name:
        return None
    data = doc.get("data", {})
    key = f"{bluesky_name}_hdf1_full_file_name"
    value = str(data.get(key, "")).strip()
    if value and value.lower().endswith(".h5"):
        return value
    return None


def _detector_matches(hdf5_path: Path, detector: str) -> bool:
    """Return True if the file path appears to belong to this detector.

    An empty detector string is treated as a wildcard (matches everything).
    """
    if not detector:
        return True
    return detector.lower() in hdf5_path.name.lower()


KNOWN_DETECTOR_NAMES = ("Pil300K", "Eig1M")


def _names_other_detector(hdf5_path: Path, own_names: tuple[str, ...]) -> bool:
    """True when the file or its folder is named after another detector than this one.

    With a single detector nothing else is listening, so a resource document is
    accepted unless it plainly belongs to the other beamline detector
    (``.../Pil300K/X_S_0001.h5`` while only Eig1M is reduced).
    """
    own = {name.lower() for name in own_names if name}
    others = [name.lower() for name in KNOWN_DETECTOR_NAMES if name.lower() not in own]
    parts = [hdf5_path.name.lower(), hdf5_path.parent.name.lower()]
    return any(other in part for other in others for part in parts) and not any(
        name in part for name in own for part in parts
    )


def _shares_endpoint(endpoint_for: dict[object, str]) -> bool:
    """True only when two or more detectors listen on the same ZMQ endpoint."""
    return len(endpoint_for) > 1 and len(set(endpoint_for.values())) == 1


def translate_server_path(path_str: str, remote_prefix: str, local_prefix: str) -> Path:
    """Turn the server path of a raw file into the path this PC opens.

    If *path_str* starts with *remote_prefix* (the server's data folder), that
    start is replaced by *local_prefix* (the same folder as this PC sees it);
    the rest of the path is kept. Otherwise the path is used unchanged.
    """
    remote = remote_prefix.rstrip("/\\")
    local = local_prefix.rstrip("/\\")
    if remote and local and path_str.startswith(remote) and path_str[len(remote):len(remote) + 1] in ("", "/", "\\"):
        suffix = path_str[len(remote):].lstrip("/\\")
        return Path(local + ("/" if local.endswith(":") else "")) / suffix
    return Path(path_str)


def parse_zmq_message(raw: bytes | str) -> tuple[str, dict] | None:
    """
    Parse a ZMQ message from either Bluesky or legacy format.

    Returns (doc_type, doc_body) where doc_type is one of:
      "start", "stop", "resource", "image_path"  — caller handles each.
    Returns None for silently-skipped document types.
    Raises ValueError for truly malformed messages.
    """
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    payload = json.loads(text)

    # Bluesky RunEngine format: ["doc_type", {doc_body}]
    if isinstance(payload, list) and len(payload) == 2:
        doc_type, doc_body = payload
        if not isinstance(doc_type, str) or not isinstance(doc_body, dict):
            raise ValueError(
                f"Bluesky list payload must be [str, dict], "
                f"got [{type(doc_type).__name__}, {type(doc_body).__name__}]"
            )
        if doc_type in _SILENT_DOC_TYPES:
            return None
        return doc_type, doc_body

    # Legacy format: {"image_path": "..."}
    if isinstance(payload, dict):
        image_path = str(payload.get("image_path", "")).strip()
        if not image_path:
            raise ValueError("Missing 'image_path' in legacy ZMQ message")
        return "image_path", payload

    raise ValueError(f"Unexpected payload type: {type(payload).__name__}")


class ZmqReceiver(QtCore.QObject):
    image_received = Signal(str, str, object)
    message_stats = Signal(str, int, str)
    plan_started = Signal(str, str)  # detector key, scan_id
    plan_stopped = Signal(str, str)  # detector key, scan_id
    status = Signal(str)
    error = Signal(str)
    stopped = Signal()

    def __init__(
        self,
        endpoints: dict[str, str],
        bluesky_names: dict[str, str] | None = None,
        debug: bool = False,
        remote_path_prefix: str = "",
        local_path_prefix: str = "",
    ) -> None:
        super().__init__()
        self.endpoints = dict(endpoints)
        # Maps canonical detector key → Bluesky stream detector name used in filenames.
        # Defaults to the canonical key itself when not provided.
        self.bluesky_names: dict[str, str] = dict(bluesky_names) if bluesky_names else {}
        self.debug = debug
        self.remote_path_prefix = remote_path_prefix.rstrip("/\\")
        self.local_path_prefix = local_path_prefix.rstrip("/\\")
        self._running = False
        self._current_scan_id: dict[str, str] = {}

    def _apply_path_prefix(self, path_str: str) -> Path:
        """Replace a server-side posix prefix with the local mount path."""
        return translate_server_path(path_str, self.remote_path_prefix, self.local_path_prefix)

    @Slot()
    def run(self) -> None:
        self._running = True
        context = zmq.Context()
        poller = zmq.Poller()
        sockets: dict[object, str] = {}
        endpoint_for: dict[object, str] = {}
        counts: dict[str, int] = {detector: 0 for detector in self.endpoints}
        try:
            for detector, endpoint in self.endpoints.items():
                sock = context.socket(zmq.SUB)
                sock.setsockopt_string(zmq.SUBSCRIBE, "")
                sock.setsockopt(zmq.LINGER, 0)
                sock.connect(endpoint)
                poller.register(sock, zmq.POLLIN)
                sockets[sock] = detector
                endpoint_for[sock] = endpoint
                self.status.emit(f"{detector}: listening on {endpoint}")
            while self._running:
                for sock, event in dict(poller.poll(100)).items():
                    if not event & zmq.POLLIN:
                        continue
                    detector = sockets[sock]
                    raw = b""
                    try:
                        frames = sock.recv_multipart()
                        raw = frames[-1]
                        if self.debug:
                            self.status.emit(f"[ZMQ RAW] {detector}: {raw!r}")
                        result = parse_zmq_message(raw)
                        if result is None:
                            continue  # silently skip (event, descriptor, datum, …)
                        doc_type, doc_body = result

                        if doc_type == "start":
                            scan_id = str(doc_body.get("scan_id", ""))
                            self._current_scan_id[detector] = scan_id
                            plan = doc_body.get("plan_name", "?")
                            dets = doc_body.get("detectors", [])
                            self.status.emit(
                                f"Scan {scan_id} started — plan={plan}, detectors={dets}"
                            )
                            self.plan_started.emit(detector, scan_id)

                        elif doc_type == "stop":
                            exit_status = doc_body.get("exit_status", "?")
                            num_events = doc_body.get("num_events", {})
                            self.status.emit(
                                f"Scan stopped — status={exit_status}, events={num_events}"
                            )
                            scan_id = self._current_scan_id.pop(detector, "")
                            self.plan_stopped.emit(detector, scan_id)

                        elif doc_type in ("event", "event_page"):
                            bluesky_name = self.bluesky_names.get(detector, detector)
                            raw_path = _event_hdf5_path(doc_body, bluesky_name)
                            if raw_path is not None:
                                hdf5_path = self._apply_path_prefix(raw_path)
                                counts[detector] += 1
                                self.image_received.emit(detector, str(hdf5_path), doc_body)
                                self.message_stats.emit(
                                    detector, counts[detector], endpoint_for[sock]
                                )

                        elif doc_type == "resource":
                            hdf5_path = _resource_hdf5_path(doc_body)
                            if hdf5_path is not None:
                                hdf5_path = self._apply_path_prefix(str(hdf5_path))
                                # When both detectors share one ZMQ endpoint, filter by filename
                                # so each resource doc is claimed by at most one detector.
                                # When on separate endpoints, or with a single detector,
                                # trust the endpoint and skip filtering (beamline file names
                                # such as X_S_0140_0001.h5 do not contain the detector name).
                                same_endpoint = _shares_endpoint(endpoint_for)
                                match_name = self.bluesky_names.get(detector, detector)
                                if same_endpoint and not _detector_matches(hdf5_path, match_name):
                                    continue
                                if len(endpoint_for) == 1 and _names_other_detector(
                                    hdf5_path, (detector, match_name)
                                ):
                                    continue
                                counts[detector] += 1
                                self.image_received.emit(detector, str(hdf5_path), doc_body)
                                self.message_stats.emit(
                                    detector, counts[detector], endpoint_for[sock]
                                )

                        elif doc_type == "image_path":
                            # Legacy {"image_path": "..."} contract
                            path = Path(str(doc_body.get("image_path", ""))).expanduser().resolve()
                            counts[detector] += 1
                            self.image_received.emit(detector, str(path), doc_body)
                            self.message_stats.emit(
                                detector, counts[detector], endpoint_for[sock]
                            )

                        # All other doc types (e.g. "datum_page", custom): silently ignore.

                    except Exception as exc:
                        self.error.emit(f"{detector}: rejected ZMQ message: {exc}")
        except Exception as exc:
            self.error.emit(f"ZMQ listener stopped: {exc}")
        finally:
            for sock in sockets:
                sock.close(0)
            context.term()
            self.stopped.emit()

    @Slot()
    def stop(self) -> None:
        self._running = False
