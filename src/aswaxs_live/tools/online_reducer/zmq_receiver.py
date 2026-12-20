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


def _resource_hdf5_text(doc: dict) -> str | None:
    """The HDF5 file path of a Bluesky resource document as the server wrote it, or None.

    Joined as text: on Windows Path("/home/...") / name gives "\\home\\...", which no
    longer starts with the server data folder and so was never translated.
    """
    spec = str(doc.get("spec", "")).upper()
    if not any(kw in spec for kw in _HDF5_SPEC_KEYWORDS):
        return None
    root = str(doc.get("root", "")).strip()
    resource_path = str(doc.get("resource_path", "")).strip()
    if not resource_path:
        return None
    path_semantics = str(doc.get("path_semantics", "posix"))
    if path_semantics == "absolute" or not root:
        return resource_path
    separator = "\\" if path_semantics == "windows" else "/"
    return root.rstrip("/\\") + separator + resource_path.lstrip("/\\")


def _resource_hdf5_path(doc: dict) -> Path | None:
    """Return the HDF5 file path from a Bluesky resource document, or None."""
    text = _resource_hdf5_text(doc)
    return None if text is None else Path(text)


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


def unpack_event_page(page: dict) -> list[dict]:
    """Split a Bluesky ``event_page`` (columns of values) into single event documents.

    A page holds ``data`` / ``timestamps`` / ``filled`` as {key: [value per event]} and
    ``seq_num`` / ``time`` / ``uid`` as lists. Read as one event, its file name field is a
    list ("['...h5']") and the frames were silently dropped.
    """
    columns = ("seq_num", "time", "uid")
    lengths = [len(page[name]) for name in columns if isinstance(page.get(name), list)]
    for name in ("data", "timestamps"):
        lengths += [len(value) for value in dict(page.get(name) or {}).values() if isinstance(value, list)]
    count = max(lengths, default=0)
    events = []
    for number in range(count):
        event: dict = {key: value for key, value in page.items() if key not in (*columns, "data", "timestamps", "filled")}
        for name in columns:
            values = page.get(name)
            if isinstance(values, list) and number < len(values):
                event[name] = values[number]
        for name in ("data", "timestamps", "filled"):
            event[name] = {
                key: values[number]
                for key, values in dict(page.get(name) or {}).items()
                if isinstance(values, list) and number < len(values)
            }
        events.append(event)
    return events


def _detector_matches(hdf5_path: Path, detector: str) -> bool:
    """Return True if the file path appears to belong to this detector.

    An empty detector string is treated as a wildcard (matches everything).
    """
    if not detector:
        return True
    return detector.lower() in hdf5_path.name.lower()


def _shares_endpoint(endpoint_for: dict[object, str]) -> bool:
    """True unless each detector has its own ZMQ endpoint.

    A single detector's socket also carries the whole run's document stream, so
    its resource documents are filtered by name like a shared endpoint's. Frame
    paths come from the events; a resource document of the run (a path that is
    not a finished frame) was otherwise reduced as one extra file and failed.
    """
    return len(set(endpoint_for.values())) == 1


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


def stop_document_info(doc: dict) -> dict:
    """What a Bluesky stop document says about how the run ended (for the plan -> queue handoff)."""
    return {
        "exit_status": str(doc.get("exit_status", "") or ""),
        "run_uid": str(doc.get("run_start", "") or ""),
        "reason": str(doc.get("reason", "") or ""),
        "num_events": dict(doc.get("num_events") or {}),
    }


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
    # The same moments with the run uid / the stop document's status (6.26.0, plan -> queue).
    run_started = Signal(str, str, str)  # detector key, scan_id, run uid
    run_stopped = Signal(str, str, object)  # detector key, scan_id, stop_document_info()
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
        self._current_run_uid: dict[str, str] = {}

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
                # Listed before connect(): a refused endpoint is still closed in finally,
                # otherwise context.term() waits for it forever and the thread never stops.
                sockets[sock] = detector
                endpoint_for[sock] = endpoint
                sock.setsockopt_string(zmq.SUBSCRIBE, "")
                sock.setsockopt(zmq.LINGER, 0)
                sock.connect(endpoint)
                poller.register(sock, zmq.POLLIN)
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
                            run_uid = str(doc_body.get("uid", "") or "")
                            self._current_run_uid[detector] = run_uid
                            self.run_started.emit(detector, scan_id, run_uid)

                        elif doc_type == "stop":
                            exit_status = doc_body.get("exit_status", "?")
                            num_events = doc_body.get("num_events", {})
                            self.status.emit(
                                f"Scan stopped — status={exit_status}, events={num_events}"
                            )
                            scan_id = self._current_scan_id.pop(detector, "")
                            self.plan_stopped.emit(detector, scan_id)
                            info = stop_document_info(doc_body)
                            info["run_uid"] = info["run_uid"] or self._current_run_uid.get(detector, "")
                            self._current_run_uid.pop(detector, None)
                            self.run_stopped.emit(detector, scan_id, info)

                        elif doc_type in ("event", "event_page"):
                            bluesky_name = self.bluesky_names.get(detector, detector)
                            events = unpack_event_page(doc_body) if doc_type == "event_page" else [doc_body]
                            for event in events:
                                raw_path = _event_hdf5_path(event, bluesky_name)
                                if raw_path is None:
                                    continue
                                hdf5_path = self._apply_path_prefix(raw_path)
                                counts[detector] += 1
                                self.image_received.emit(detector, str(hdf5_path), event)
                                self.message_stats.emit(
                                    detector, counts[detector], endpoint_for[sock]
                                )

                        elif doc_type == "resource":
                            resource_text = _resource_hdf5_text(doc_body)
                            if resource_text is not None:
                                hdf5_path = self._apply_path_prefix(resource_text)
                                # On a shared endpoint or a single detector's socket, take a
                                # resource doc only when its file name names this detector;
                                # beamline frames (X_S_0140_0001.h5) arrive through the events.
                                # On separate endpoints, trust the endpoint and skip filtering.
                                same_endpoint = _shares_endpoint(endpoint_for)
                                match_name = self.bluesky_names.get(detector, detector)
                                if same_endpoint and not _detector_matches(hdf5_path, match_name):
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
