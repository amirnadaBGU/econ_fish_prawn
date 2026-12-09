"""Feeder motor control from a Raspberry Pi (auger = food screw, spinner = thrower).

Two ways to drive a motor (experiment_config.yaml, feeder.control):
    servo  RC-style pulses (50 Hz, 1000-2000 us), what the RC receiver used to send
    onoff  plain high / low pin (relay or MOSFET board)

dry_run=True prints what would happen instead of touching any pin, so the whole
experiment can be tested on a laptop.
"""
import atexit
import threading
import time


class _Pins:
    """GPIO access through lgpio (works on Raspberry Pi 4 and 5)."""

    def __init__(self):
        try:
            import lgpio
        except ImportError:
            raise SystemExit("lgpio is not installed. On the Raspberry Pi run:\n"
                             "    .venv/bin/pip install lgpio\n"
                             "(On a laptop use --dry-run.)")
        self.lg = lgpio
        self.h = self._open_header_chip()

    def _open_header_chip(self):
        # The 40-pin header is gpiochip0 on new Pi 5 kernels, gpiochip4 on older ones.
        # Pick it by its label instead of guessing the number.
        for chip in range(6):
            try:
                h = self.lg.gpiochip_open(chip)
            except Exception:
                continue
            label = self.lg.gpio_get_chip_info(h)[2]
            if any(k in label for k in ("rp1", "bcm2711", "bcm2835")):
                return h
            self.lg.gpiochip_close(h)
        raise SystemExit("Could not find the Raspberry Pi GPIO header (is this a Raspberry Pi?)")

    def claim(self, gpio):
        self.lg.gpio_claim_output(self.h, gpio, 0)

    def servo(self, gpio, pulse_us):
        self.lg.tx_servo(self.h, gpio, int(pulse_us), 50)

    def write(self, gpio, on):
        self.lg.gpio_write(self.h, gpio, 1 if on else 0)

    def close(self):
        self.lg.gpiochip_close(self.h)


class Motor:
    def __init__(self, name, cfg, control, pins, log, on_event):
        self.name, self.cfg, self.control, self.pins, self.log = name, cfg, control, pins, log
        self.on_event = on_event
        self.running = False
        if pins:
            pins.claim(cfg["gpio"])

    def _signal(self, run):
        if self.control == "servo":
            return f"{self.cfg['run_us' if run else 'stop_us']} us"
        return "high" if run else "low"

    def _set(self, run, quiet=False):
        if run != self.running and self.on_event:
            self.on_event(self.name, "RUN" if run else "STOP", self._signal(run))
        self.running = run
        if not quiet:
            self.log(f"{self.name}: {'RUN ' if run else 'STOP'} "
                     f"(GPIO{self.cfg['gpio']}, {self._signal(run)})")
        if self.pins is None:                       # dry run
            return
        if self.control == "servo":
            self.pins.servo(self.cfg["gpio"], self.cfg["run_us" if run else "stop_us"])
        else:
            self.pins.write(self.cfg["gpio"], run)

    def run(self):
        self._set(True)

    def stop(self, quiet=False):
        self._set(False, quiet)


class Feeder:
    """feed(seconds) runs one feeding in the background and returns at once, so the
    camera keeps running. The motors are always stopped at the end, on errors and on exit."""

    def __init__(self, cfg, dry_run=False, log=print, on_event=None):
        """on_event(motor, action, signal) is called on every motor start / stop."""
        self.cfg, self.dry_run = cfg, dry_run
        self.phase, self.phase_t0, self.auger_planned = None, 0.0, 0.0
        self.log = (lambda m: log(f"[DRY RUN] {m}")) if dry_run else log
        control = cfg["control"]
        if control not in ("servo", "onoff"):
            raise SystemExit(f"feeder.control must be servo or onoff, not {control!r}")
        self.pins = None if dry_run else _Pins()
        self.auger = Motor("auger", cfg["auger"], control, self.pins, self.log, on_event)
        sp = cfg.get("spinner", {})
        self.spinner = (Motor("spinner", sp, control, self.pins, self.log, on_event)
                        if sp.get("enabled") else None)
        self._thread = None
        self._abort = threading.Event()
        self.stop_all(quiet=True)
        atexit.register(self.close)                 # motors stop even on a crash / Ctrl+C

    def arm(self):
        """Send 'stopped' for a few seconds so motor controllers (ESCs) arm."""
        s = float(self.cfg.get("arm_s", 0))
        if s > 0:
            self.log(f"Arming the motor controllers: sending STOP for {s:.0f} s ...")
            self.stop_all(quiet=True)
            time.sleep(0 if self.dry_run else s)

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def progress(self):
        """Text for the status line, e.g. 'auger 1.5/4.0 s', or '' when idle."""
        if not self.busy or not self.phase:
            return ""
        el = time.time() - self.phase_t0
        if self.phase == "auger":
            return f"auger {min(el, self.auger_planned):.1f}/{self.auger_planned:.1f} s"
        return f"{self.phase} {el:.1f} s"

    def _set_phase(self, phase):
        self.phase, self.phase_t0 = phase, time.time()

    def feed(self, auger_s, on_done=None):
        """Start one feeding in the background: spinner, auger for auger_s seconds, stop.
        on_done(t_start, auger_seconds_actual, aborted) is called when it ends."""
        if self.busy:
            return False
        cap = float(self.cfg["max_auger_s"])
        if auger_s > cap:
            self.log(f"Auger time {auger_s:.1f} s is over the safety cap - using {cap:.1f} s")
            auger_s = cap
        self._abort.clear()
        self._thread = threading.Thread(target=self._run_feeding, args=(auger_s, on_done),
                                        daemon=True)
        self._thread.start()
        return True

    def _run_feeding(self, auger_s, on_done):
        sp = self.cfg.get("spinner", {})
        t_start, auger_actual = time.time(), 0.0
        try:
            self.auger_planned = auger_s
            if self.spinner:
                self._set_phase("spinner start")
                self.spinner.run()
                self._abort.wait(float(sp.get("start_before_s", 0)))
            if not self._abort.is_set():
                self._set_phase("auger")
                self.auger.run()
                t_auger = time.time()
                self._abort.wait(auger_s)
                self.auger.stop()
                auger_actual = time.time() - t_auger
            if self.spinner and not self._abort.is_set():
                self._set_phase("spinner finish")
                self._abort.wait(float(sp.get("stop_after_s", 0)))
        finally:
            self.phase = None
            aborted = self._abort.is_set()
            if aborted:
                self.log("Feeding ABORTED - stopping all motors")
            self.auger.stop(quiet=not aborted)      # normal end: its STOP was logged above
            if self.spinner:
                self.spinner.stop()
            if on_done:
                on_done(t_start, auger_actual, self._abort.is_set())

    def wait_until_done(self):
        if self._thread:
            self._thread.join()

    def stop_all(self, quiet=False):
        for m in (self.auger, self.spinner):
            if m:
                m.stop(quiet=quiet)

    def close(self):
        """Abort any feeding and stop every motor. Always called on exit (safe to repeat)."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._abort.set()
        if self._thread:
            self._thread.join(timeout=5)
        for m in (self.auger, self.spinner):
            if m:
                m.stop(quiet=True)
        if self.pins:
            time.sleep(0.1)                         # let the last STOP pulses go out
            self.pins.close()
