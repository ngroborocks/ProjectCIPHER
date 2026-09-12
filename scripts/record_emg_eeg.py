"""Combined EMG + EEG cued recording: one marker, both modalities.

This is the "separate document" asked for in the combine-EEG-and-EMG task. It
does **not** modify `scripts/recorder.py`. It reuses that recorder unchanged as
the EMG engine (cue planning, fullscreen GUI, contact gate, sidecar, BrainFlow
streaming, end-of-session cross-check) and adds one thing on top:

    every marker the EMG recorder inserts is *also* inserted into the EEG stream.

"Use EEG for markers only" (the task's words) is taken literally: we never pull
EEG samples into this program or the analysis pipeline. The EEG headset records
its own continuous data into its own file; all we send it is the marker train,
so the two recordings can be aligned offline on the shared cue timeline. The
EMG marker channel stays the sample-accurate anchor for EMG; the EEG record's
own clock anchors EEG; the markers' wall-clock timestamp is the bridge between
them.

Device
------
Emotiv EPOC X (model 3, Bluetooth, IC A0016): a 14-channel saline headset that
is NOT a BrainFlow board, so it cannot go through `BoardIO`. Emotiv exposes the
local **Cortex API** -- a JSON-RPC 2.0 service over a WebSocket at
`wss://localhost:6868` served by the Emotiv Launcher / EmotivPRO. Its
`injectMarker` call drops a marker into the active recording, which is exactly
the "also add it to the EEG" half of this task. See `eeg_pipeline/config.py`:
its marker codes are already declared identical to the EMG recorder's "so the
codes must match" -- this program is what makes that true at capture time.

How the mirror works (zero edits to recorder.py)
-------------------------------------------------
`recorder.Session` only ever touches its board through a small surface:
`prepare/start/sample_count/insert_marker/current_data/stop/release`. We pass it
a `DualBoard` that wraps the real Cyton `BoardIO` and a `MarkerSink`:

    Session._mark(code)                       # unchanged recorder code
      -> DualBoard.insert_marker(code)
           emg.insert_marker(code)            # the EMG marker (anchor)
           sink.inject(code, label, t_unix)   # the mirrored EEG marker

`sample_count`/`current_data` (the contact check and live monitor) delegate to
the EMG board only -- the EEG side receives markers and nothing else.

Marker sinks
------------
* `CortexMarkerSink` -- the real EPOC X path. Lazily imports `websocket-client`
  (`pip install websocket-client`). Credentials come from the environment
  (`CORTEX_CLIENT_ID`, `CORTEX_CLIENT_SECRET`, optional `CORTEX_LICENSE`) or the
  matching flags. First run pops an approval prompt in the Emotiv app.
* `MockEmotivSink` -- no headset, no Cortex, no extra dependency. Records the
  marker train to the same alignment sidecar a real run would. Used by
  `--selftest` and by `--mock-eeg` for a dry run.

Alongside the usual EMG CSV + `.cues.json`, every run writes
`<csv stem>.eeg_markers.json`: the ordered marker train actually delivered to
the EEG side (code, label, wall-clock time, and the EMG sample it rode with),
plus the Cortex session/record ids, so the two recordings can be merged later.

Usage
-----
    python scripts/record_emg_eeg.py                # GUI session, EMG + EPOC X
    python scripts/record_emg_eeg.py --mock-eeg     # real EMG, mocked EEG marker sink
    python scripts/record_emg_eeg.py --no-eeg       # EMG only (same as recorder.py)
    python scripts/record_emg_eeg.py --selftest      # FakeBoard + MockEmotivSink, no hardware
    python scripts/record_emg_eeg.py --selftest --fast   # same on a virtual clock

Setup for the real EEG path (do this once, then fill the env vars)
------------------------------------------------------------------
 1. Install the Emotiv Launcher and log in; pair the EPOC X over Bluetooth.
 2. Create an app at https://www.emotiv.com/my-account/cortex-apps/ to get a
    client id + secret. Raw-EEG export needs a license; markers/recording on a
    trial seat are usually enough to drive this program.
 3. `pip install websocket-client`
 4. Set CORTEX_CLIENT_ID / CORTEX_CLIENT_SECRET (and CORTEX_LICENSE if you have
    one), then run. Approve the access prompt in the Emotiv app the first time.
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import tempfile
import time
from pathlib import Path

# recorder.py lives next to this file and is the EMG engine we reuse verbatim.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emg_pipeline import config as C
import recorder as R  # noqa: E402  (path set above)


# =========================================================================
# EEG marker sinks
# =========================================================================
class MarkerSink:
    """Surface a DualBoard drives. Methods are no-ops unless overridden.

    Lifecycle mirrors the board's: connect() at prepare, open_record() at
    stream start, inject() per marker, close_record() at stop, disconnect() at
    release. Every method is best-effort on the caller's side so an EEG hiccup
    can never interrupt the EMG recording that is already running.
    """

    name = "none"

    def connect(self) -> None: ...
    def open_record(self, title: str) -> None: ...
    def inject(self, code: float, label: str, t_unix: float) -> dict:
        return {}
    def close_record(self) -> None: ...
    def disconnect(self) -> None: ...

    # Informational fields copied into the alignment sidecar header.
    def info(self) -> dict:
        return {"sink": self.name}


class MockEmotivSink(MarkerSink):
    """Hardware-free stand-in: proves the mirror fires without a headset.

    Holds no EEG data (markers only, by design) -- it just hands back a fake
    marker id per inject so the alignment sidecar and the selftest can assert
    the EMG->EEG fan-out happened for every marker.
    """

    name = "mock"

    def __init__(self, out=print):
        self.out = out
        self.n = 0
        self.record_title = None

    def connect(self):
        self.out("  [eeg] MockEmotivSink: no Cortex, no headset (markers logged only)")

    def open_record(self, title):
        self.record_title = title
        self.out(f"  [eeg] mock record opened: {title!r}")

    def inject(self, code, label, t_unix):
        self.n += 1
        return {"mock": True, "marker_id": f"mock-{self.n:04d}"}

    def close_record(self):
        self.out(f"  [eeg] mock record closed: {self.n} markers mirrored")

    def info(self):
        return {"sink": self.name, "record_title": self.record_title}


class CortexMarkerSink(MarkerSink):
    """Emotiv Cortex client: injects each EMG marker into the EPOC X recording.

    JSON-RPC 2.0 over the local Cortex WebSocket. The call order is the one the
    Cortex docs prescribe: requestAccess -> authorize -> queryHeadsets ->
    (controlDevice connect) -> createSession(active) -> createRecord ->
    injectMarker* -> stopRecord -> updateSession(close).

    Only the markers-only slice of Cortex is used; we never subscribe to the
    `eeg` data stream. The Cortex cert on localhost is self-signed, so TLS
    verification is disabled for the loopback socket (standard for Cortex).
    """

    name = "cortex"

    def __init__(self, client_id, client_secret, *, license=None,
                 headset=None, url="wss://localhost:6868",
                 record_prefix="CIPHER", out=print):
        if not client_id or not client_secret:
            raise ValueError(
                "Cortex needs a client id and secret. Set CORTEX_CLIENT_ID and "
                "CORTEX_CLIENT_SECRET (or pass --client-id/--client-secret), or "
                "run with --mock-eeg / --no-eeg. See this file's docstring.")
        self.client_id = client_id
        self.client_secret = client_secret
        self.license = license
        self.want_headset = headset
        self.url = url
        self.record_prefix = record_prefix
        self.out = out
        self._ws = None
        self._id = 0
        self.token = None
        self.headset_id = None
        self.session_id = None
        self.record_id = None
        self.record_title = None

    # -- JSON-RPC plumbing -------------------------------------------------
    def _rpc(self, method, params=None, *, timeout=30.0):
        """One request/response round-trip, matched on the JSON-RPC id.

        Cortex interleaves unsolicited warning/stream frames with replies, so
        we read until the frame whose `id` matches ours arrives.
        """
        self._id += 1
        req_id = self._id
        self._ws.send(json.dumps({"jsonrpc": "2.0", "method": method,
                                  "params": params or {}, "id": req_id}))
        deadline = time.monotonic() + timeout
        while True:
            self._ws.settimeout(max(0.1, deadline - time.monotonic()))
            try:
                msg = json.loads(self._ws.recv())
            except Exception as e:
                raise RuntimeError(f"Cortex {method}: no reply ({e})")
            if msg.get("id") != req_id:
                continue  # a warning or a data-stream frame; not our reply
            if "error" in msg:
                err = msg["error"]
                raise RuntimeError(
                    f"Cortex {method} failed: {err.get('message')} "
                    f"(code {err.get('code')})")
            return msg.get("result")

    # -- MarkerSink surface ------------------------------------------------
    def connect(self):
        try:
            import websocket  # websocket-client
        except ImportError as e:
            raise RuntimeError(
                "the Cortex EEG path needs websocket-client: "
                "`pip install websocket-client` (or use --mock-eeg / --no-eeg)"
            ) from e
        self.out(f"  [eeg] connecting to Cortex at {self.url} ...")
        self._ws = websocket.create_connection(
            self.url, sslopt={"cert_reqs": ssl.CERT_NONE}, timeout=30.0)

        access = self._rpc("requestAccess",
                           {"clientId": self.client_id,
                            "clientSecret": self.client_secret})
        if not access.get("accessGranted", False):
            raise RuntimeError(
                "Cortex has not granted this app access yet -- approve it in "
                f"the Emotiv app and run again. ({access.get('message')})")

        auth_params = {"clientId": self.client_id,
                       "clientSecret": self.client_secret}
        if self.license:
            auth_params["license"] = self.license
        self.token = self._rpc("authorize", auth_params)["cortexToken"]

        self.headset_id = self._find_headset()
        self.session_id = self._rpc("createSession",
                                    {"cortexToken": self.token,
                                     "headset": self.headset_id,
                                     "status": "active"})["id"]
        self.out(f"  [eeg] Cortex session active on {self.headset_id} "
                 f"(session {self.session_id})")

    def _find_headset(self, *, attempts=20, pause=1.0):
        """Pick the headset and make sure it is connected before we record."""
        for _ in range(attempts):
            heads = self._rpc("queryHeadsets") or []
            if self.want_headset:
                heads = [h for h in heads if h.get("id") == self.want_headset]
            if not heads:
                raise RuntimeError(
                    "no EPOC X found by Cortex -- is the headset on, paired, "
                    "and shown in the Emotiv app?"
                    + (f" (looked for id {self.want_headset!r})"
                       if self.want_headset else ""))
            hs = heads[0]
            status = hs.get("status")
            if status == "connected":
                return hs["id"]
            if status == "discovered":
                # Ask Cortex to open the Bluetooth link, then poll again.
                self._rpc("controlDevice",
                          {"command": "connect", "headset": hs["id"]})
            time.sleep(pause)
        raise RuntimeError(
            f"EPOC X {hs.get('id')!r} never reached 'connected' "
            f"(last status {status!r})")

    def open_record(self, title):
        self.record_title = title
        res = self._rpc("createRecord",
                        {"cortexToken": self.token, "session": self.session_id,
                         "title": title})
        self.record_id = (res.get("record") or {}).get("uuid")
        self.out(f"  [eeg] recording into EPOC X record {title!r} "
                 f"(uuid {self.record_id})")

    def inject(self, code, label, t_unix):
        # Cortex wants epoch milliseconds; `value` carries the exact numeric
        # code so the EEG marker matches the EMG marker channel byte for byte.
        res = self._rpc("injectMarker",
                        {"cortexToken": self.token, "session": self.session_id,
                         "label": label, "value": float(code), "port": "EMG",
                         "time": int(round(t_unix * 1000))})
        return res.get("marker", res)

    def close_record(self):
        if self.session_id is not None and self.record_id is not None:
            self._rpc("stopRecord",
                      {"cortexToken": self.token, "session": self.session_id})
            self.out("  [eeg] EPOC X record stopped")

    def disconnect(self):
        try:
            if self.session_id is not None:
                self._rpc("updateSession",
                          {"cortexToken": self.token,
                           "session": self.session_id, "status": "close"})
        finally:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
                self._ws = None

    def info(self):
        return {"sink": self.name, "cortex_url": self.url,
                "headset": self.headset_id, "session_id": self.session_id,
                "record_id": self.record_id, "record_title": self.record_title}


# =========================================================================
# alignment sidecar -- the EEG marker train, written crash-safe
# =========================================================================
class EegMarkerLog:
    """`<csv stem>.eeg_markers.json`: proof the mirror fired, and the join key.

    Rewritten in full after every marker (write-then-rename, like the EMG
    `Sidecar`) so a crash loses at most the marker in flight. The EMG
    `.cues.json` remains the label source of truth; this file is the EEG-side
    receipt and the wall-clock bridge to it.
    """

    def __init__(self, path, *, sink, classes, emg_csv, started_unix, notes=""):
        self.path = Path(path)
        self.data = {
            "device":        "Emotiv EPOC X (model 3, Bluetooth, IC A0016)",
            "role":          "markers-only mirror of the EMG marker train",
            "eeg_sample_rate_hint": 256,  # EPOC X = 256 Hz (EPOC/EPOC+ = 128)
            "emg_csv":       Path(emg_csv).name,
            "classes":       list(classes),
            "marker_codes":  dict(C.MARKER_CODES),
            "started_unix":  float(started_unix),
            "notes":         notes,
            "markers":       [],
            **sink.info(),
        }

    def add(self, *, emg_sample, code, label, t_unix, response):
        self.data["markers"].append({
            "emg_sample": int(emg_sample),
            "code":       float(code),
            "label":      str(label),
            "t_unix":     float(t_unix),
            "t_ms":       int(round(t_unix * 1000)),
            "eeg_marker": response,
        })
        self.write()

    def refresh_info(self, sink):
        # Cortex ids only exist after connect/open_record; fold them in once.
        self.data.update(sink.info())

    def write(self):
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)


# =========================================================================
# the dual board -- EMG board + EEG marker sink behind one board surface
# =========================================================================
class DualBoard:
    """Wraps the EMG board so each marker also lands in the EEG stream.

    Presents exactly the surface `recorder.Session`/`contact_check` use. Data
    calls (`sample_count`, `current_data`) go to the EMG board alone -- EEG is
    markers-only. Lifecycle calls fan out to both; the EEG side is always the
    one wrapped in try/except so an EEG failure degrades to an EMG-only
    recording rather than killing the session in progress.
    """

    def __init__(self, emg_board, sink, *, classes, started_unix,
                 now=time.time, out=print, notes=""):
        self.emg = emg_board
        self.sink = sink
        self.classes = list(classes)
        self.started_unix = started_unix
        self.now = now
        self.out = out
        self.notes = notes
        self.log = None
        self.eeg_live = False      # becomes False permanently on any EEG error

    # -- EEG label for a raw marker code -----------------------------------
    def _label(self, code):
        code = float(code)
        if R.is_cue_code(code, len(self.classes)):
            k = R.class_from_code(code)
            if 0 <= k < len(self.classes):
                return f"cue:{self.classes[k]}"
        return {R.PAUSE_CODE: "PAUSE", R.RESUME_CODE: "RESUME",
                R.IGNORE_CODE: "IGNORE"}.get(code, f"code:{code:g}")

    def _eeg_try(self, what, fn):
        """Run an EEG call; on failure, log once and drop to EMG-only."""
        if not self.eeg_live:
            return None
        try:
            return fn()
        except Exception as e:
            self.eeg_live = False
            self.out(f"  [eeg] {what} failed -- continuing EMG-only: {e}")
            if self.log is not None:
                self.log.data["eeg_aborted"] = f"{what}: {e}"
                self.log.write()
            return None

    # -- board surface -----------------------------------------------------
    def prepare(self):
        # Bring EEG up first: if Cortex never connects we have not yet told the
        # Cyton to prepare, so there is nothing to unwind.
        self.eeg_live = True
        self._eeg_try("connect", self.sink.connect)
        self.emg.prepare()

    def start(self, csv_path, num_samples=450000):
        self.emg.start(csv_path, num_samples=num_samples)
        self.log = EegMarkerLog(Path(csv_path).with_suffix(".eeg_markers.json"),
                                sink=self.sink, classes=self.classes,
                                emg_csv=csv_path, started_unix=self.started_unix,
                                notes=self.notes)
        title = f"{self.sink.record_prefix if hasattr(self.sink, 'record_prefix') else 'CIPHER'}_{Path(csv_path).stem}"
        self._eeg_try("open_record", lambda: self.sink.open_record(title))
        if self.log is not None:
            self.log.refresh_info(self.sink)
            self.log.write()

    def sample_count(self):
        return self.emg.sample_count()

    def insert_marker(self, code):
        # Sample index first (matches recorder.Session._mark ordering), then the
        # EMG marker -- the sample-accurate anchor -- then mirror to EEG.
        emg_sample = self.emg.sample_count()
        t_unix = self.now()
        self.emg.insert_marker(code)
        label = self._label(code)
        resp = self._eeg_try("injectMarker",
                             lambda: self.sink.inject(code, label, t_unix))
        if self.log is not None:
            self.log.add(emg_sample=emg_sample, code=code, label=label,
                         t_unix=t_unix, response=resp)

    def current_data(self, n):
        return self.emg.current_data(n)

    def stop(self):
        # Stop EMG no matter what EEG does; stop the EEG record best-effort.
        try:
            self.emg.stop()
        finally:
            self._eeg_try("close_record", self.sink.close_record)
            if self.log is not None:
                self.log.refresh_info(self.sink)
                self.log.write()

    def release(self):
        try:
            self.emg.release()
        finally:
            try:
                self.sink.disconnect()
            except Exception as e:
                self.out(f"  [eeg] disconnect: {e}")


# =========================================================================
# sink construction from CLI / env
# =========================================================================
def build_sink(args, *, out=print):
    """Pick the EEG marker sink: --no-eeg -> none, --mock-eeg/selftest -> mock,
    otherwise the real Cortex sink from env/flag credentials."""
    if getattr(args, "no_eeg", False):
        out("EEG disabled (--no-eeg): EMG-only recording, no marker mirror.")
        return MarkerSink()
    if getattr(args, "mock_eeg", False):
        return MockEmotivSink(out=out)
    client_id = args.client_id or os.environ.get("CORTEX_CLIENT_ID")
    client_secret = args.client_secret or os.environ.get("CORTEX_CLIENT_SECRET")
    return CortexMarkerSink(
        client_id, client_secret,
        license=args.license or os.environ.get("CORTEX_LICENSE"),
        headset=args.headset, url=args.cortex_url,
        record_prefix=args.record_prefix, out=out)


def add_eeg_args(ap):
    g = ap.add_argument_group("EEG (Emotiv EPOC X via Cortex)")
    g.add_argument("--no-eeg", action="store_true",
                   help="EMG only -- behaves like scripts/recorder.py")
    g.add_argument("--mock-eeg", action="store_true",
                   help="mirror markers to a mock sink (no headset / no Cortex)")
    g.add_argument("--client-id", default=None,
                   help="Cortex client id (default: $CORTEX_CLIENT_ID)")
    g.add_argument("--client-secret", default=None,
                   help="Cortex client secret (default: $CORTEX_CLIENT_SECRET)")
    g.add_argument("--license", default=None,
                   help="Cortex license id (default: $CORTEX_LICENSE)")
    g.add_argument("--headset", default=None,
                   help="Emotiv headset id (default: first one Cortex reports)")
    g.add_argument("--cortex-url", default="wss://localhost:6868",
                   help="Cortex WebSocket URL (default wss://localhost:6868)")
    g.add_argument("--record-prefix", default="CIPHER",
                   help="title prefix for the EPOC X record (default CIPHER)")


# =========================================================================
# entry points -- mirror recorder.main()/selftest(), but wrap the board
# =========================================================================
def selftest(args, out=print):
    """FakeBoard (EMG) + MockEmotivSink (EEG): exercises the whole mirror with
    no hardware. Cross-checks the EMG CSV and asserts every EMG marker was
    mirrored to the EEG sidecar."""
    outdir = Path(args.outdir) if args.outdir else \
        Path(tempfile.mkdtemp(prefix="emg_eeg_selftest_"))
    if args.fast:
        vc = R.VirtualClock(unix0=time.time())
        clock, sleep, now = vc, vc.sleep, vc.now
    else:
        clock, sleep, now = time.monotonic, time.sleep, time.time
    started = now()
    seed = int(started)
    classes = ([w.strip() for w in args.classes.split(",") if w.strip()]
               if args.classes else ["Zero", "One", "Two"])
    reps = args.reps or 2
    period = args.period or C.CUE_PERIOD_S
    jitter = R.DEFAULT_JITTER_S if args.jitter is None else args.jitter
    cue_on = getattr(args, "cue_on", None)

    plan = R.make_plan("selftest", classes, reps, period, jitter, seed, started,
                       port="FakeBoard", cue_on=cue_on)
    csv_path, sidecar_path = R.paths_for(outdir, plan.subject, started)
    plan.csv_path = csv_path

    emg = R.FakeBoard(clock=clock, now=now, seed=seed)
    sink = MockEmotivSink(out=out)
    board = DualBoard(emg, sink, classes=classes, started_unix=started,
                      now=now, out=out,
                      notes="record_emg_eeg.py --selftest")

    out(f"--selftest: FakeBoard + MockEmotivSink, {plan.describe()}")
    out(f"  output dir: {outdir}")
    # after cue 1: pause, resume 3 s later.  after cue 3: ignore. (as recorder)
    keys = R.ScriptedKeys({1: [("p", 0.2), ("r", 3.0)], 3: [("x", 0.2)]}, clock)
    display = R.NullDisplay() if args.quiet else R.Display(use_rich=not args.no_rich)

    sidecar, ok = R.run_session(plan, board, csv_path, sidecar_path, display, keys,
                                clock=clock, sleep=sleep, now=now, out=out,
                                notes="record_emg_eeg.py --selftest (FakeBoard)")
    if sidecar is None:
        return 1

    # The mirror invariant: one EEG marker per marker the EMG board inserted
    # (every cue + every pause/resume/ignore).
    eeg_log = json.loads(csv_path.with_suffix(".eeg_markers.json").read_text())
    n_eeg = len(eeg_log["markers"])
    n_emg = len(emg.markers)
    out("")
    out(f"  EMG markers inserted: {n_emg}   EEG markers mirrored: {n_eeg}")
    out(f"  eeg sidecar: {csv_path.with_suffix('.eeg_markers.json')}")
    if n_eeg != n_emg:
        out("  MIRROR FAIL: EEG marker count != EMG marker count")
        return 1
    out("  MIRROR OK: every EMG marker was mirrored to the EEG sink")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # --- EMG args (same names/meaning as scripts/recorder.py) ---
    ap.add_argument("--selftest", action="store_true",
                    help="FakeBoard + MockEmotivSink run end to end; no hardware")
    ap.add_argument("--fast", action="store_true",
                    help="--selftest on a virtual clock (instant)")
    ap.add_argument("--quiet", action="store_true", help="no live UI")
    ap.add_argument("--no-rich", action="store_true", help="force plain ANSI UI")
    ap.add_argument("--no-gui", action="store_true",
                    help="use the legacy in-place terminal UI instead of the GUI")
    ap.add_argument("--subject", default=None)
    ap.add_argument("--classes", default=None, help="comma-separated")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--period", type=float, default=None)
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--cue-on", type=float, default=None, dest="cue_on",
                    help=f"seconds the cue word stays on screen (default {C.CUE_ON_S})")
    ap.add_argument("--port", default=None,
                    help=f"Cyton serial port (default {R.DEFAULT_PORT})")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--notes", default="", help="free text stored in the sidecar")
    add_eeg_args(ap)
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(args)

    # --- collect session parameters via the recorder's own GUI/interview ---
    use_gui = not args.no_gui
    cfg = None
    if use_gui:
        try:
            cfg = R.gui_interview(args)
        except Exception as e:
            print(f"GUI dialog unavailable ({e}); falling back to terminal interview.")
            use_gui = False
    if not use_gui:
        cfg = R.interview(args)
    if cfg is None:
        print("cancelled.")
        return 1
    print(f"serial port: {cfg['port']}")

    started = time.time()
    seed = int(started)
    setname = cfg.get("setname") or R.setname_for(cfg["classes"])

    if args.outdir:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        warn = None
    else:
        outdir, warn = R.make_session_dir(cfg["subject"], setname, started)
    notes = args.notes
    if warn:
        print("WARNING: " + warn)
        notes = (notes + "; " if notes else "") + warn

    plan = R.make_plan(cfg["subject"], cfg["classes"], cfg["reps"], cfg["period"],
                       cfg["jitter"], seed, started, port=cfg["port"],
                       cue_on=cfg["cue_on"])
    csv_path, sidecar_path = R.paths_for(outdir, plan.subject, started)
    plan.csv_path = csv_path

    # --- EEG marker sink (built before the UI so a bad config fails fast) ---
    try:
        sink = build_sink(args)
    except Exception as e:
        print(f"EEG sink unavailable: {e}")
        return 1

    # --- build the UI (same as recorder.main) ---
    display = keys = None
    if use_gui:
        try:
            display = R.TkDisplay()
            keys = display.keys
        except Exception as e:
            print(f"GUI unavailable ({e}); falling back to the terminal UI.")
            use_gui = False
    if not use_gui:
        if not R.confirm_start(plan, outdir):
            print("aborted.")
            return 1
        keys = R.KeyReader()
        display = R.Display(use_rich=not args.no_rich)

    try:
        emg = R.BoardIO(cfg["port"])
    except Exception as e:
        print(f"could not open the board on {cfg['port']!r}: {e}")
        keys.close()
        if use_gui:
            display.close()
        return 1

    board = DualBoard(emg, sink, classes=cfg["classes"], started_unix=started,
                      now=time.time, out=print, notes=notes)
    try:
        sc, ok = R.run_session(plan, board, csv_path, sidecar_path, display, keys,
                               out=print, notes=notes)
        print("")
        print(f"OUTPUT: {outdir}")
        print(f"  eeg markers: {csv_path.with_suffix('.eeg_markers.json')}")
        if use_gui and sc is not None:
            display.end_screen(outdir, csv_path, sidecar_path, ok, warn=warn)
    finally:
        keys.close()
        if use_gui:
            try:
                display.close()
            except Exception:
                pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
