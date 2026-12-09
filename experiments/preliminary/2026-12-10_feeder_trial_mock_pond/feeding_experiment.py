#!/usr/bin/env python3
"""Feeding experiment - mock pond, 10 December 2026.

Two experiments:
    1. feeder-test         Can the Pi run the feeder? Runs each level (2 / 4 / 6 s) in turn,
                           waiting for Enter before each one (put a cup under it, weigh).
                           --auger S runs once for S seconds instead.
    2. trial --prawns N    Camera -> prawn detection -> feeding rule -> feeder.
                           Run with N = 0 (control: must not feed), 1, 3, 5.
Extra:
    detect --prawns N      camera + detection only, no feeding
    stop                   send STOP to all motors

Useful options:
    --dry-run              no motors: only log what would happen (test on a laptop)
    --source FILE|NAME|NUM camera (default from experiment_config.yaml) or a video file
    --seconds N            trial length
    --note "text"          free text saved with the run

Camera, model and recording come from live_prawn_detect.py (repository root). Everything
the program prints is also saved in the run folder (console_log.txt). Every run is saved
under runs/<command>/<date_time>/ and gets one line in runs/experiment_log.csv.
While a trial runs, the annotated video can be watched in a browser (live view).
"""
import argparse
import csv
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parent
# repository root = the first folder above this one that has live_prawn_detect.py
REPO_ROOT = next(d for d in EXP_DIR.parents if (d / "live_prawn_detect.py").exists())
RUNS = EXP_DIR / "runs"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EXP_DIR))

from feeder import Feeder   # noqa: E402

LOG_COLUMNS = ["started", "command", "prawns_expected", "dry_run", "seconds", "frames", "fps",
               "count_median", "count_mean", "frames_exact_pct", "frames_any_pct",
               "feedings", "auger_s_total", "result", "folder", "note"]


# ----------------------------------------------------------------------------- output / files

class Tee:
    """Everything printed goes to the screen AND to console_log.txt in the run folder.
    Text printed before the folder exists is kept and written when it is attached."""

    def __init__(self, stream):
        self.stream, self.buffer, self.file = stream, [], None

    def write(self, text):
        self.stream.write(text)
        if self.file:
            self.file.write(text)
            self.file.flush()
        else:
            self.buffer.append(text)

    def flush(self):
        self.stream.flush()

    def attach(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.file.write("".join(self.buffer))
        self.buffer = []

    def __getattr__(self, name):
        return getattr(self.stream, name)


TEE_OUT, TEE_ERR = Tee(sys.stdout), Tee(sys.stderr)
sys.stdout, sys.stderr = TEE_OUT, TEE_ERR


def attach_console_log(folder):
    TEE_OUT.attach(folder / "console_log.txt")
    TEE_ERR.file = TEE_OUT.file
    TEE_ERR.buffer = []


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def banner(lines, char="="):
    w = min(100, max(len(line) for line in lines) + 4)
    print(char * w)
    for line in lines:
        print(f"  {line}")
    print(char * w, flush=True)


def git_version():
    try:
        rev = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (rev + ("+changes" if dirty else "")) or "unknown"
    except Exception:
        return "unknown"


def cpu_temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except Exception:
        return None


def pi_throttled():
    """Raspberry Pi: 0x0 = OK; anything else = under-voltage / overheating happened."""
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                              timeout=3).stdout.strip() or None
    except Exception:
        return None


def my_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))                  # no packet is sent; picks the LAN address
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "<pi-address>"


def append_experiment_log(row):
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "experiment_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def save_run_info(folder, args, cfg, extra=None):
    shutil.copy(args.config, folder / "config_used.yaml")
    info = {"command": args.command, "started": datetime.now().isoformat(timespec="seconds"),
            "prawns_expected": getattr(args, "prawns", None), "dry_run": args.dry_run,
            "note": args.note, "code_version": git_version(),
            "command_line": " ".join(sys.argv), "pi_throttled_at_start": pi_throttled(),
            "cpu_temp_c_at_start": cpu_temp()}
    info.update(extra or {})
    (folder / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def list_files(folder):
    print("Files saved:")
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.parent == folder:
            print(f"  {f.name:28s} {f.stat().st_size / 1e6:8.2f} MB")
    snaps = list((folder / "snapshots").glob("*.jpg")) if (folder / "snapshots").exists() else []
    if snaps:
        print(f"  snapshots/                   {len(snaps)} images")


class MotorEvents:
    """motor_events.csv: every motor start / stop with its time (seconds since start)."""

    def __init__(self, folder):
        self.f = open(folder / "motor_events.csv", "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time_s", "clock", "motor", "action", "signal", "context"])
        self.t0 = time.perf_counter()
        self.context = ""
        self.rows = []

    def __call__(self, motor, action, sig):
        t = time.perf_counter() - self.t0
        self.rows.append((t, motor, action))
        self.w.writerow([f"{t:.3f}", datetime.now().strftime("%H:%M:%S.%f")[:-3], motor, action,
                         sig, self.context])
        self.f.flush()

    def close(self):
        self.f.close()


# ----------------------------------------------------------------------------- live view

class LiveView:
    """Serves the annotated video to a browser: http://<pi-address>:<port>/ (same network)."""

    PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Feeding experiment</title>
<style>body{background:#111;color:#eee;font:16px sans-serif;margin:12px}
img{max-width:100%;border:1px solid #444}#s{font-family:monospace;white-space:pre-wrap;margin:8px 0}</style>
</head><body><div id="s">connecting...</div><img src="/stream">
<script>setInterval(()=>fetch('/status').then(r=>r.text()).then(t=>s.textContent=t).catch(()=>{}),1000)</script>
</body></html>"""

    def __init__(self, port):
        self.jpeg, self.status, self.lock = None, "starting", threading.Lock()
        self.last = 0.0
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/status":
                    body = view.status.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                    self.end_headers()
                    try:
                        while True:
                            with view.lock:
                                jpg = view.jpeg
                            if jpg:
                                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n"
                                                 + jpg + b"\r\n")
                            time.sleep(0.25)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(view.PAGE)

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, img, status):
        import cv2
        self.status = status
        now = time.time()
        if now - self.last < 0.25:                  # 4 images per second is enough
            return
        self.last = now
        h, w = img.shape[:2]
        small = cv2.resize(img, (960, int(h * 960 / w))) if w > 960 else img
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()

    def close(self):
        self.server.shutdown()


def start_live_view(port):
    if not port:
        return None
    try:
        view = LiveView(int(port))
    except OSError as e:
        log(f"Live view not started (port {port}: {e})")
        return None
    log(f"LIVE VIEW: open http://{my_ip()}:{port}  in a browser on a computer on the same network")
    return view


# ----------------------------------------------------------------------------- feeding rule

class FeedingRule:
    """Decides when to feed and for how long, from the prawn count over a time window.
    Writes decisions.csv (one line per second) and feedings.csv (start + end of each feeding)."""

    def __init__(self, cfg, feeder, folder, expected, enabled, events):
        d = cfg["decision"]
        self.window_s = float(d["window_s"])
        self.levels = sorted(((int(k), float(v)) for k, v in d["levels"].items()), reverse=True)
        self.cooldown_s = float(d["cooldown_s"])
        self.max_feedings = int(d["max_feedings_per_session"])
        self.feeder, self.expected, self.enabled, self.events = feeder, expected, enabled, events
        self.window = deque()                       # (t, count)
        self.feedings = []
        self.cooldown_until = 0.0
        self.state, self.med, self.mean, self.level, self.auger_s = "", 0, 0.0, None, 0.0
        self.history = []                           # (t, median) for the timeline
        self.last_decision_log = -1.0
        self.t0 = None
        self.dec_f = open(folder / "decisions.csv", "w", newline="")
        self.dec = csv.writer(self.dec_f)
        self.dec.writerow(["time_s", "clock", "count_now", "confidences", "window_median",
                           "window_mean", "window_frames", "state", "level", "auger_s",
                           "feeder", "fps", "cpu_temp_c"])
        self.feed_f = open(folder / "feedings.csv", "w", newline="")
        self.feed = csv.writer(self.feed_f)
        self.feed.writerow(["feeding", "phase", "time_s", "clock", "window_median", "window_mean",
                            "level", "auger_s_planned", "auger_s_actual", "aborted", "dry_run",
                            "prawns_expected"])

    def level_for(self, count):
        for level, seconds in self.levels:
            if count >= level:
                return level, seconds
        return None, 0.0

    def rule_text(self):
        return ", ".join(f"{lv}+ prawns -> {s:g} s" for lv, s in sorted(self.levels))

    def update(self, t, count, confs, fps):
        self.window.append((t, count))
        while self.window and self.window[0][0] < t - self.window_s:
            self.window.popleft()
        counts = [c for _, c in self.window]
        self.med, self.mean = statistics.median(counts), statistics.fmean(counts)
        self.level, self.auger_s = self.level_for(self.med)
        self.history.append((t, self.med))

        if not self.enabled:
            state = "detect-only"
        elif t < self.window_s:
            state = "collecting"
        elif self.feeder.busy:
            state = "feeding"
        elif self.max_feedings and len(self.feedings) >= self.max_feedings:
            state = "done (max feedings)"
        elif t < self.cooldown_until:
            state = "cooldown"
        elif self.level is None:
            state = "no prawns - no feeding"
        else:
            state = "FEED"
            self._start_feeding(t)
        self.state = state

        if t - self.last_decision_log >= 1.0 or state == "FEED":
            temp = cpu_temp()
            self.dec.writerow([f"{t:.2f}", datetime.now().strftime("%H:%M:%S"), count,
                               " ".join(f"{c:.2f}" for c in confs), f"{self.med:g}",
                               f"{self.mean:.2f}", len(counts), state, self.level or "",
                               f"{self.auger_s:g}", self.feeder_progress(), f"{fps:.1f}",
                               f"{temp:.1f}" if temp else ""])
            self.dec_f.flush()
            self.last_decision_log = t

    def feeder_progress(self):
        return self.feeder.progress() if hasattr(self.feeder, "progress") else ""

    def state_text(self, t):
        if self.state == "collecting":
            return f"collecting {t:.0f}/{self.window_s:.0f} s"
        if self.state == "cooldown":
            return f"cooldown {self.cooldown_until - t:.0f} s"
        if self.state in ("FEED", "feeding"):
            return f"FEEDING  {self.feeder_progress()}"
        return self.state

    def _start_feeding(self, t):
        n = len(self.feedings) + 1
        ev = dict(feeding=n, time_s=t, median=self.med, mean=self.mean, level=self.level,
                  planned=self.auger_s)
        self.feedings.append(ev)
        banner([f"FEEDING #{n}   at {t:.1f} s   ({datetime.now():%H:%M:%S})",
                f"median {self.med:g} prawns over {self.window_s:.0f} s (expected {self.expected})",
                f"-> level {self.level} -> auger {self.auger_s:g} s"
                + ("   [DRY RUN - no motor]" if self.feeder.dry_run else "")], "*")
        self._write_feed(ev, "start", t, "", "")
        self.events.context = f"feeding {n}, level {self.level}"

        def done(_t_wall, actual, aborted):
            t_end = time.perf_counter() - self.t0
            ev.update(actual=actual, aborted=aborted, t_end=t_end)
            self._write_feed(ev, "end", t_end, f"{actual:.2f}", aborted)
            self.cooldown_until = t_end + self.cooldown_s
            self.events.context = ""
            banner([f"FEEDING #{n} finished: auger ran {actual:.2f} s (planned {ev['planned']:g} s)"
                    + (" - ABORTED" if aborted else "")], "*")
        self.feeder.feed(self.auger_s, on_done=done)

    def _write_feed(self, ev, phase, t, actual, aborted):
        self.feed.writerow([ev["feeding"], phase, f"{t:.2f}", datetime.now().strftime("%H:%M:%S"),
                            f"{ev['median']:g}", f"{ev['mean']:.2f}", ev["level"],
                            f"{ev['planned']:g}", actual, aborted, self.feeder.dry_run,
                            self.expected if self.expected is not None else ""])
        self.feed_f.flush()

    def close(self):
        self.dec_f.close()
        self.feed_f.close()


# ----------------------------------------------------------------------------- video panel

def draw_panel(img, lines, feeding, history, levels, window_s):
    """Info panel (bottom left), count graph (bottom right), red frame while feeding."""
    import cv2
    H, W = img.shape[:2]
    scale = max(0.45, W / 2400)
    thick = max(1, round(scale * 2))
    pad = round(8 * scale)
    lh = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][1] + 2 * pad
    box_w = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] for l in lines) + 2 * pad
    y0 = H - lh * len(lines) - pad
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y0 - pad), (box_w, H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    for i, line in enumerate(lines):
        red = feeding and line.startswith("STATE")
        cv2.putText(img, line, (pad, y0 + (i + 1) * lh - pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (60, 60, 255) if red else (255, 255, 255), thick)

    # count graph: last 30 s, prawns per frame (green) and window median (yellow)
    gw, gh = int(W * 0.28), int(H * 0.2)
    gx, gy = W - gw - pad, H - gh - pad
    cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), (0, 0, 0), -1)
    if history:
        t_end = history[-1][0]
        pts = [(t, c, m) for t, c, m in history if t >= t_end - 30]
        ymax = max(6, max(max(c, m) for _, c, m in pts) + 1)

        def xy(t, v):
            return (int(gx + (t - (t_end - 30)) / 30 * gw), int(gy + gh - v / ymax * gh))
        for lv, _ in levels:
            cv2.line(img, xy(t_end - 30, lv), xy(t_end, lv), (90, 90, 90), 1)
            cv2.putText(img, str(lv), (gx + 3, xy(0, lv)[1] - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        scale * 0.7, (150, 150, 150), 1)
        for k in (1, 2):
            col = (0, 200, 0) if k == 1 else (0, 220, 255)
            p = [xy(row[0], row[k]) for row in pts]
            for a, b in zip(p, p[1:]):
                cv2.line(img, a, b, col, max(1, thick - (k == 1)))
    cv2.putText(img, "last 30 s: count (green), median (yellow)", (gx + 3, gy + lh - pad),
                cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, (200, 200, 200), 1)
    if feeding:
        b = max(6, W // 120)
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 0, 255), b)


def save_timeline(folder, title, times, counts, rule, events, expected):
    """timeline.png: the whole run on one picture."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not available - no timeline.png")
        return
    fig, ax = plt.subplots(figsize=(12, 4.5))
    handles = None
    ax.plot(times, counts, ".", ms=2, color="tab:green", alpha=0.5, label="prawns per frame")
    if rule.history:
        ax.plot(*zip(*rule.history), color="orange", lw=2, label=f"median over {rule.window_s:g} s")
    for lv, s in rule.levels:
        ax.axhline(lv, color="gray", ls=":", lw=1)
        ax.text(times[-1] if times else 0, lv, f" level {lv} = {s:g} s", va="bottom", fontsize=8,
                color="gray")
    if expected is not None:
        ax.axhline(expected, color="tab:blue", ls="--", lw=1.2, label=f"placed: {expected}")
    on = {}
    for t, motor, action in events.rows:
        if motor == "auger":
            if action == "RUN":
                on["t"] = t
            elif "t" in on:
                ax.axvspan(on.pop("t"), t, color="red", alpha=0.25)
    if any(m == "auger" for _, m, _ in events.rows):
        from matplotlib.patches import Patch
        handles, _ = ax.get_legend_handles_labels()
        handles.append(Patch(color="red", alpha=0.25, label="auger running"))
    ax.axvline(rule.window_s, color="black", lw=0.8, ls="--")
    ax.set_xlabel("seconds since start")
    ax.set_ylabel("prawns")
    ax.set_title(title)
    ax.set_ylim(bottom=-0.3)
    if handles:
        ax.legend(handles=handles, loc="upper left", fontsize=8)
    else:
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "timeline.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- experiment 1

def wait_enter(msg):
    try:
        input(msg)
        return True
    except EOFError:                                # no keyboard (e.g. started by a script)
        return True


def cmd_feeder_test(args, cfg):
    folder = RUNS / "feeder_test" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    attach_console_log(folder)
    fcfg = cfg["feeder"]
    if args.run_us:
        fcfg["auger"]["run_us"] = args.run_us
    if args.stop_us:
        fcfg["auger"]["stop_us"] = args.stop_us
    if args.no_spinner:
        fcfg.setdefault("spinner", {})["enabled"] = False
    levels = sorted((int(k), float(v)) for k, v in cfg["decision"]["levels"].items())
    plan = ([("spinner only", args.spinner_only)] if args.spinner_only else
            [(f"single run", args.auger)] if args.auger else
            [(f"level {lv}", s) for lv, s in levels])
    info = save_run_info(folder, args, cfg, {"plan": plan})

    banner([f"EXPERIMENT 1 - FEEDER TEST   {datetime.now():%Y-%m-%d %H:%M}"
            + ("   [DRY RUN - no motor moves]" if args.dry_run else ""),
            f"control: {fcfg['control']}   auger GPIO{fcfg['auger']['gpio']} "
            f"(stop {fcfg['auger'].get('stop_us')} / run {fcfg['auger'].get('run_us')} us)",
            f"spinner: " + (f"GPIO{fcfg['spinner']['gpio']}, starts "
                            f"{fcfg['spinner']['start_before_s']} s before, stops "
                            f"{fcfg['spinner']['stop_after_s']} s after the auger"
                            if fcfg.get("spinner", {}).get("enabled") else "not controlled"),
            "plan: " + ", ".join(f"{name} = {s:g} s" for name, s in plan),
            f"saving to: {folder}"])

    events = MotorEvents(folder)
    feeder = Feeder(fcfg, dry_run=args.dry_run, log=log, on_event=events)
    results = []
    try:
        feeder.arm()
        for i, (name, seconds) in enumerate(plan, 1):
            if not args.no_wait:
                wait_enter(f"\n[{i}/{len(plan)}] {name}: {seconds:g} s. Put a cup under the "
                           "feeder and press Enter (Ctrl+C = stop) ... ")
            events.context = name
            log(f"--- {name}: {seconds:g} s ---")
            r = {"step": name, "planned_s": seconds}
            if args.spinner_only:
                feeder.spinner.run()
                time.sleep(seconds)
                feeder.spinner.stop()
                r["actual_s"] = seconds
            else:
                done = {}
                feeder.feed(seconds, on_done=lambda t, a, ab: done.update(actual=a, aborted=ab))
                feeder.wait_until_done()
                r.update(actual_s=round(done.get("actual", 0.0), 3), aborted=done.get("aborted"))
                log(f"{name}: auger ran {r['actual_s']:.2f} s")
            results.append(r)
            if not args.no_wait:
                r["note"] = input_note()
        log("Feeder test done.")
        result = "done"
    except KeyboardInterrupt:
        log("Stopped with Ctrl+C - all motors stopped.")
        result = "stopped by Ctrl+C"
    finally:
        feeder.close()
        events.close()
    (folder / "feeder_test_results.json").write_text(json.dumps(
        {"result": result, "steps": results}, indent=2, ensure_ascii=False))
    print("\nRESULTS")
    for r in results:
        print(f"  {r['step']:14s} planned {r['planned_s']:5.1f} s   ran {r.get('actual_s', 0):5.2f} s"
              + (f"   note: {r['note']}" if r.get("note") else ""))
    list_files(folder)
    append_experiment_log({"started": info["started"], "command": "feeder-test",
                           "dry_run": args.dry_run, "feedings": len(results),
                           "auger_s_total": f"{sum(r.get('actual_s', 0) for r in results):.2f}",
                           "result": result, "folder": str(folder.relative_to(EXP_DIR)),
                           "note": args.note})


def input_note():
    try:
        return input("    What happened? (e.g. 'both turned, 12 g') - Enter to skip: ").strip()
    except EOFError:
        return ""


def cmd_stop(args, cfg):
    feeder = Feeder(cfg["feeder"], dry_run=args.dry_run, log=log)
    feeder.stop_all()
    feeder.close()
    log("STOP sent to all motors.")


# ----------------------------------------------------------------------------- experiment 2

def cmd_camera(args, cfg, feeding):
    """trial (feeding=True) and detect (feeding=False)."""
    import cv2
    import live_prawn_detect as lpd
    import platform_utils

    cam, ses = cfg["camera"], cfg["session"]
    source = str(args.source or cam["source"])
    seconds = float(args.seconds or ses["seconds"])
    kind = f"{'trial' if feeding else 'detect'}_{args.prawns}prawns"
    root = RUNS / kind
    dry = args.dry_run or not feeding

    argv = ["--source", source, "--target", "prawn", "--record", str(root), "--kpts",
            "--conf", str(args.conf or cam["conf"]), "--imgsz", str(cam["imgsz"])]
    if lpd.is_live_camera(source) and cam.get("mode"):
        argv += ["--mode", cam["mode"]]
    headless = args.no_show or (sys.platform.startswith("linux")
                                and not os.environ.get("DISPLAY")
                                and not os.environ.get("WAYLAND_DISPLAY"))
    if headless:
        argv += ["--no-show"]
    sys.argv = [sys.argv[0]] + argv
    largs = lpd.parse_args()
    largs.preprocess_used = None

    model_path = platform_utils.pick_model(str(REPO_ROOT / lpd.TARGETS["prawn"]["model"]))
    log(f"Loading model {Path(model_path).name} ...")
    model = lpd.YOLO(model_path)
    names = model.names
    kpt_names = lpd.TARGETS["prawn"]["kpt_names"] if model.task == "pose" else []

    log(f"Opening camera {source} ...")
    cap = lpd.open_source(source, None, None, largs.mode)
    read = lpd.frame_reader(cap, largs.mode)
    live = lpd.is_live_camera(source)
    rec = lpd.SessionRecorder(str(root), largs, cap, live, names, kpt_names)
    folder = rec.dir
    attach_console_log(folder)
    info = save_run_info(folder, args, cfg, {"seconds": seconds, "source": source,
                                             "model": Path(model_path).name})
    events = MotorEvents(folder)

    class _NoFeeder:                                # detect: the rule never feeds
        busy, dry_run = False, True
    feeder = Feeder(cfg["feeder"], dry_run=dry, log=log, on_event=events) if feeding else _NoFeeder()
    rule = FeedingRule(cfg, feeder, folder, args.prawns, enabled=feeding, events=events)
    view = start_live_view(ses.get("live_view_port"))

    banner([f"EXPERIMENT 2 - {'TRIAL (detection + feeding)' if feeding else 'DETECTION ONLY'}"
            f"   {datetime.now():%Y-%m-%d %H:%M}" + ("   [DRY RUN - no motor moves]" if dry and feeding else ""),
            f"prawns placed: {args.prawns}    length: {seconds:.0f} s    camera: {source} "
            f"({largs.mode or 'file'})    model: {Path(model_path).name}, conf {largs.conf}",
            f"rule: median count over {rule.window_s:.0f} s -> {rule.rule_text()}",
            f"      first decision after {rule.window_s:.0f} s, max {rule.max_feedings or 'no limit'} "
            f"feeding(s), cooldown {rule.cooldown_s:.0f} s",
            f"saving to: {folder}"])

    if feeding and not dry:
        feeder.arm()
    log("Warming up the model on the first image ...")
    ok, frame = read()
    if ok:
        model.predict(frame, imgsz=largs.imgsz, conf=largs.conf, verbose=False)
    countdown = int(ses.get("countdown_s", 0))
    if countdown and live:
        log(f"Place {args.prawns} prawn(s) in view now.")
        for k in range(countdown, 0, -1):
            print(f"  starting in {k} ...", flush=True)
            time.sleep(1)

    times, counts, hist, frames = [], [], [], 0
    print_every = float(ses.get("print_every_s", 2))
    last_print = -print_every
    stopped_by = "time"
    t_start = time.perf_counter()
    rule.t0 = events.t0 = t_start
    log(f"STARTED. Running {seconds:.0f} s - Ctrl+C (or q in the window) stops early.")

    def finish(reason):
        if hasattr(feeder, "close"):
            feeder.close()
        rule.close()
        events.close()
        elapsed = time.perf_counter() - t_start
        rec.close(frames, elapsed, model_path, str(largs.device))
        if view:
            view.close()
        title = (f"{'Trial' if feeding else 'Detection'} - {args.prawns} prawns placed - "
                 f"{datetime.now():%Y-%m-%d %H:%M}" + (" - DRY RUN" if dry and feeding else ""))
        save_timeline(folder, title, times, counts, rule, events, args.prawns)
        summarize(args, info, folder, times, counts, rule, elapsed, frames, reason, feeding, dry)

    def on_stall(waited):
        log(f"ERROR: no image from the camera for {waited:.0f} s - stopping and saving.")
        finish("camera stopped")

    watchdog = lpd.StallWatchdog(largs.frame_timeout, on_stall)
    try:
        while True:
            ok, frame = watchdog.read(read)
            if not ok:
                stopped_by = "end of video"
                break
            t = time.perf_counter() - t_start
            if t >= seconds:
                break
            t0 = time.perf_counter()
            result = model.predict(frame, imgsz=largs.imgsz, conf=largs.conf, verbose=False)[0]
            dt = time.perf_counter() - t0
            fps = 1 / dt
            n = len(result.boxes)
            confs = sorted(result.boxes.conf.cpu().numpy().tolist(), reverse=True) if n else []
            times.append(t)
            counts.append(n)
            rule.update(t, n, confs, fps)
            hist.append((t, n, rule.med))
            feeding_now = rule.state in ("FEED", "feeding")

            temp = cpu_temp()
            state = rule.state_text(t)
            lines = [
                f"{'TRIAL' if feeding else 'DETECT'}  placed {args.prawns}  "
                f"{datetime.now():%H:%M:%S}  t {t:5.1f}/{seconds:.0f} s"
                + ("  DRY RUN" if dry and feeding else ""),
                f"now {n} prawns  conf " + (" ".join(f"{c:.2f}" for c in confs[:6]) or "-"),
                f"median {rule.med:g} / mean {rule.mean:.1f} in {rule.window_s:.0f} s  ->  "
                + (f"level {rule.level} = {rule.auger_s:g} s" if rule.level else "below level 1"),
                f"STATE  {state}" + (f"   feedings {len(rule.feedings)}" if feeding else ""),
                f"{fps:.1f} FPS" + (f"   CPU {temp:.0f} C" if temp else ""),
            ]
            annotated = result.plot()
            lpd.draw_overlay(annotated, lpd.class_counts(result, names), names, "Prawns", fps)
            draw_panel(annotated, lines, feeding_now, hist, rule.levels, rule.window_s)
            rec.add(frames, t, frame, annotated, result, dt * 1000, fps)
            frames += 1

            status = (f"t={t:5.1f}s  {fps:4.1f} FPS  now {n} ({' '.join(f'{c:.2f}' for c in confs[:5])})"
                      f"  median {rule.med:g}/mean {rule.mean:.1f}"
                      + (f" -> level {rule.level}={rule.auger_s:g}s" if rule.level else " -> below level 1")
                      + f"  | {state}" + (f"  | CPU {temp:.0f}C" if temp else ""))
            if view:
                view.update(annotated, status)
            if t - last_print >= print_every:
                print(f"[{datetime.now():%H:%M:%S}] {status}", flush=True)
                last_print = t

            if not largs.no_show:
                cv2.imshow("Feeding experiment", annotated)
                if cv2.waitKey(1) in lpd.QUIT_KEYS:
                    stopped_by = "q pressed"
                    break
    except KeyboardInterrupt:
        stopped_by = "Ctrl+C"
    finally:
        watchdog.timeout = float("inf")
        cap.release()
        cv2.destroyAllWindows()
        if getattr(feeder, "busy", False):
            log("Waiting for the running feeding to finish ...")
            feeder.wait_until_done()
        finish(stopped_by)


def summarize(args, info, folder, times, counts, rule, elapsed, frames, reason, feeding, dry):
    exp, n = args.prawns, len(counts)
    expected_level, expected_s = rule.level_for(exp)
    fed = rule.feedings
    if not feeding:
        verdict = "detection only"
    elif exp == 0:
        verdict = "OK - no feeding (control)" if not fed else "PROBLEM - fed with no prawns placed"
    elif not fed:
        verdict = f"PROBLEM - no feeding (expected level {expected_level} = {expected_s:g} s)"
    elif fed[0]["level"] == expected_level:
        verdict = f"OK - fed at the expected level {expected_level} ({fed[0]['planned']:g} s)"
    else:
        verdict = (f"DIFFERENT LEVEL - fed at level {fed[0]['level']} ({fed[0]['planned']:g} s), "
                   f"expected level {expected_level} ({expected_s:g} s)")

    bins = []
    for b in range(0, int(elapsed) + 1, 10):
        c = [cn for t, cn in zip(times, counts) if b <= t < b + 10]
        if c:
            bins.append({"from_s": b, "to_s": b + 10, "frames": len(c),
                         "mean": round(statistics.fmean(c), 2), "median": statistics.median(c),
                         "min": min(c), "max": max(c)})
    s = {
        "command": args.command, "prawns_expected": exp, "result": verdict, "stopped_by": reason,
        "seconds": round(elapsed, 1), "frames": frames,
        "fps": round(frames / elapsed, 2) if elapsed else None,
        "count_median": statistics.median(counts) if n else None,
        "count_mean": round(statistics.fmean(counts), 2) if n else None,
        "count_min": min(counts) if n else None, "count_max": max(counts) if n else None,
        "frames_exact_pct": round(100 * sum(c == exp for c in counts) / n, 1) if n else None,
        "frames_any_pct": round(100 * sum(c > 0 for c in counts) / n, 1) if n else None,
        "per_10_seconds": bins,
        "feedings": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in ev.items()}
                     for ev in fed],
        "rule": {"window_s": rule.window_s, "levels": {lv: s_ for lv, s_ in sorted(rule.levels)},
                 "cooldown_s": rule.cooldown_s, "max_feedings": rule.max_feedings},
        "dry_run": dry, "note": args.note,
        "pi_throttled_at_end": pi_throttled(), "cpu_temp_c_at_end": cpu_temp(),
    }
    (folder / "experiment_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
    auger_total = sum(ev.get("actual") or 0 for ev in fed)
    append_experiment_log({
        "started": info["started"], "command": args.command, "prawns_expected": exp,
        "dry_run": dry, "seconds": s["seconds"], "frames": frames, "fps": s["fps"],
        "count_median": s["count_median"], "count_mean": s["count_mean"],
        "frames_exact_pct": s["frames_exact_pct"], "frames_any_pct": s["frames_any_pct"],
        "feedings": len(fed), "auger_s_total": f"{auger_total:.2f}", "result": verdict,
        "folder": str(folder.relative_to(EXP_DIR)), "note": args.note})

    print()
    banner([f"{args.command.upper()} FINISHED - {exp} prawns placed - stopped by: {reason}",
            f"RESULT: {verdict}"])
    print(f"Length {s['seconds']} s, {frames} frames, {s['fps']} FPS")
    if n:
        print(f"Prawns detected per frame: median {s['count_median']:g}, mean {s['count_mean']}, "
              f"min {s['count_min']}, max {s['count_max']}")
        print(f"Frames with exactly {exp}: {s['frames_exact_pct']}%    "
              f"frames with at least one: {s['frames_any_pct']}%")
        print("Every 10 seconds:")
        print("   seconds   frames   mean  median  min  max")
        for b in bins:
            print(f"   {b['from_s']:3d}-{b['to_s']:<3d}  {b['frames']:6d}  {b['mean']:5.2f}  "
                  f"{b['median']:6g}  {b['min']:3d}  {b['max']:3d}")
    if feeding:
        for ev in fed:
            print(f"Feeding #{ev['feeding']} at {ev['time_s']:.1f} s: median {ev['median']:g} "
                  f"-> level {ev['level']} -> planned {ev['planned']:g} s, auger ran "
                  f"{ev.get('actual', 0):.2f} s" + (" (dry run)" if dry else ""))
        if not fed:
            print("No feeding happened.")
    if s["pi_throttled_at_end"] not in (None, "throttled=0x0"):
        print(f"WARNING: Raspberry Pi reports {s['pi_throttled_at_end']} "
              "(under-voltage or overheating happened - check the power supply)")
    list_files(folder)
    print(f"Folder: {folder}")


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(EXP_DIR / "experiment_config.yaml"))
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--dry-run", action="store_true",
                        help="Do not move any motor; only log what would happen")
        sp.add_argument("--note", default="", help="Free text saved with this run")

    ft = sub.add_parser("feeder-test", help="Experiment 1: run the feeder, no camera")
    ft.add_argument("--auger", type=float, default=0,
                    help="Run once for this many seconds (default: each level in turn)")
    ft.add_argument("--spinner-only", type=float, default=0, metavar="S",
                    help="Run only the spinner for S seconds")
    ft.add_argument("--no-spinner", action="store_true", help="Do not run the spinner")
    ft.add_argument("--no-wait", action="store_true", help="Do not wait for Enter between steps")
    ft.add_argument("--run-us", type=int, help="Try another auger RUN pulse (servo mode)")
    ft.add_argument("--stop-us", type=int, help="Try another auger STOP pulse (servo mode)")
    common(ft)

    for name, help_ in [("trial", "Experiment 2: camera + detection + feeding rule"),
                        ("detect", "Camera + detection only, no feeding")]:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--prawns", type=int, required=True,
                        help="How many (fake) prawns were placed in view")
        sp.add_argument("--seconds", type=float, help="Length of the run")
        sp.add_argument("--source", help="Camera name / number, or a video file")
        sp.add_argument("--conf", type=float, help="Detection confidence threshold")
        sp.add_argument("--no-show", action="store_true", help="No video window")
        common(sp)

    st = sub.add_parser("stop", help="Send STOP to all motors")
    common(st)

    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    def on_sigterm(*_):                             # a kill is handled like Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_sigterm)

    if args.command == "feeder-test":
        cmd_feeder_test(args, cfg)
    elif args.command == "stop":
        cmd_stop(args, cfg)
    else:
        cmd_camera(args, cfg, feeding=args.command == "trial")


if __name__ == "__main__":
    main()
