"""SCADA-style Textual Terminal Operator Console for the Column 4 Digital Twin.

Features:
- Dual-mode telemetry: Live ESP32 MQTT (`column4/#`) OR Held-out TEP Replay
- Live 4-channel ESP32 sensor cards (raw vs. Kalman+MAD filtered + node health)
- 30-minute (t+1..t+10) Seq2Seq Quantile GRU forecast with calibrated 80% CQR intervals
- Receding-horizon neural MPC advisory card with hard safety interlocks
- Online EWMA + Two-Sided CUSUM fault monitoring gauges
- Interactive fault/drift/noise injection hotkeys for live demonstrations
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, RichLog, Static

from digital_twin.config import DEFAULT_ARTIFACTS_DIR, DEFAULT_TEP_CSV, FEATURE_COLUMNS, SafetyLimits
from digital_twin.mpc import MPCAdvisoryResult, MultiStepMPCAdvisor
from digital_twin.signal_processing import (
    ChannelHealth,
    SensorConditioner,
    inject_esp32_hardware_noise,
)
from digital_twin.telemetry import (
    LiveMQTTTelemetrySource,
    SensorFrame,
    SQLiteHistorian,
    TEPReplaySource,
)


def render_bar(value: float, limit: float, width: int = 16, warn_frac: float = 0.75) -> Text:
    ratio = min(abs(value) / max(limit, 1e-6), 1.0)
    filled = int(round(ratio * width))
    color = "red" if ratio >= 1.0 else ("yellow" if ratio >= warn_frac else "green")
    bar = "█" * filled + "░" * (width - filled)
    return Text(f"[{bar}] {value:+.2f}/{limit:.2f}", style=color)


def render_forecast_ascii(
    history_c: list[float],
    q10: list[float],
    q50: list[float],
    q90: list[float],
    opt50: list[float],
    setpoint_c: float,
    band_c: tuple[float, float],
) -> Text:
    """Compact Unicode multi-horizon chart showing actuals + 30-min forecast + 80% CQR band."""
    if not q50:
        return Text("Collecting 20-sample lookback window before 30-min forecast...", style="dim")

    lo_band, hi_band = band_c
    all_vals = history_c[-15:] + q10 + q90 + opt50 + [lo_band, hi_band, setpoint_c]
    y_min = min(all_vals) - 0.08
    y_max = max(all_vals) + 0.08
    rows = 9
    hist_slice = history_c[-15:]
    total_cols = len(hist_slice) + len(q50)

    def to_row(val: float) -> int:
        frac = (val - y_min) / max(y_max - y_min, 1e-6)
        return max(0, min(rows - 1, rows - 1 - int(round(frac * (rows - 1)))))

    grid = [[" " for _ in range(total_cols)] for _ in range(rows)]
    sp_row = to_row(setpoint_c)
    for c in range(total_cols):
        grid[sp_row][c] = "·"

    # Plot recent actuals
    for c, val in enumerate(hist_slice):
        grid[to_row(val)][c] = "●"

    # Plot 10-step CQR band, baseline median, and MPC optimized median
    offset = len(hist_slice)
    for h in range(len(q50)):
        c = offset + h
        r_lo = to_row(q10[h])
        r_hi = to_row(q90[h])
        for r in range(min(r_lo, r_hi), max(r_lo, r_hi) + 1):
            if grid[r][c] in (" ", "·"):
                grid[r][c] = "│"
        grid[to_row(q50[h])][c] = "◆"
        if opt50:
            grid[to_row(opt50[h])][c] = "★"

    txt = Text()
    for r in range(rows):
        y_val = y_max - (r / max(rows - 1, 1)) * (y_max - y_min)
        txt.append(f"{y_val:6.2f}°C │", style="dim")
        for c, ch in enumerate(grid[r]):
            if ch == "●":
                txt.append(ch, style="bold cyan")
            elif ch == "★":
                txt.append(ch, style="bold green")
            elif ch == "◆":
                txt.append(ch, style="bold yellow")
            elif ch == "│":
                txt.append(ch, style="magenta")
            elif ch == "·":
                txt.append(ch, style="dim white")
            else:
                txt.append(" ")
        txt.append("\n")

    txt.append("        └" + "─" * len(hist_slice) + "┬" + "─" * len(q50) + "\n", style="dim")
    txt.append("         Past 45m       │ Next 30m (t+1..t+10)\n", style="dim")
    txt.append("  Legend: ", style="dim")
    txt.append("● Actual  ", style="bold cyan")
    txt.append("◆ Baseline  ", style="bold yellow")
    txt.append("★ MPC Plan  ", style="bold green")
    txt.append("│ 80% CQR Band  ", style="magenta")
    txt.append(f"· SP ({setpoint_c:.2f}°C)", style="dim white")
    return txt


class DigitalTwinConsole(App):
    """Industrial SCADA-style Textual TUI for Column 4 Digital Twin."""

    TITLE = "COLUMN 4 DIGITAL TWIN // SCADA OPERATOR CONSOLE"
    SUB_TITLE = "ESP32 IIoT + 10-Step Quantile GRU + EWMA/CUSUM + Receding-Horizon MPC"

    CSS = """
    Screen {
        background: #0b1016;
        color: #d7e2ee;
    }
    #banner {
        height: 3;
        margin: 0 1;
        padding: 0 2;
        content-align: left middle;
        text-style: bold;
        border: solid #2a3a4d;
    }
    .banner-ok { background: #103224; color: #7ef7b2; border: solid #2bc47d; }
    .banner-warn { background: #3b2d0d; color: #ffd666; border: solid #e6a817; }
    .banner-alarm { background: #471217; color: #ff858d; border: solid #ff4d5a; }
    .banner-init { background: #12283d; color: #8cd4ff; border: solid #3b9eff; }

    #main-grid {
        height: 1fr;
        margin: 0 1;
    }
    #left-col {
        width: 44;
        margin-right: 1;
    }
    #right-col {
        width: 1fr;
    }
    #mid-row {
        height: 12;
    }
    #mpc-panel {
        width: 1fr;
        margin-right: 1;
    }
    #spc-panel {
        width: 1fr;
    }
    #log-panel {
        height: 8;
        margin: 0 1;
        border: solid #2a3a4d;
        background: #0e151d;
    }
    """

    BINDINGS = [
        Binding("space", "toggle_pause", "Pause/Resume"),
        Binding("m", "toggle_mode", "Mode: Replay/MQTT"),
        Binding("k", "toggle_kalman", "Kalman Filter"),
        Binding("n", "toggle_noise", "ESP32 Noise"),
        Binding("d", "inject_drift", "+0.75C Drift"),
        Binding("f", "inject_pt100", "PT100 Fault"),
        Binding("p", "inject_pressure", "Press Spike"),
        Binding("r", "reset_all", "Reset"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        mode: str = "replay",
        broker: str = "localhost",
        port: int = 1883,
        tick_sec: float = 0.8,
        artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
        csv_path: Path = DEFAULT_TEP_CSV,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.broker = broker
        self.port = port
        self.tick_sec = tick_sec
        self.artifacts_dir = artifacts_dir
        self.csv_path = csv_path

        self.paused = False
        self.kalman_enabled = True
        self.noise_enabled = False
        self._rng = np.random.default_rng(7)
        self._temp_history: deque[float] = deque(maxlen=40)

        self.safety = SafetyLimits()
        self.advisor = MultiStepMPCAdvisor(artifacts_dir=artifacts_dir, safety=self.safety)
        self.conditioner = SensorConditioner()
        self.replay_source = TEPReplaySource(csv_path=csv_path)
        self.mqtt_source = LiveMQTTTelemetrySource(
            broker_host=broker, broker_port=port, historian=SQLiteHistorian()
        )
        if self.mode == "mqtt":
            self.mqtt_source.start()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("INITIALIZING DIGITAL TWIN...", id="banner", classes="banner-init")
        with Horizontal(id="main-grid"):
            with Vertical(id="left-col"):
                yield Static(id="sensors-panel")
                yield Static(id="actuators-panel")
            with Vertical(id="right-col"):
                yield Static(id="forecast-panel")
                with Horizontal(id="mid-row"):
                    yield Static(id="mpc-panel")
                    yield Static(id="spc-panel")
        yield RichLog(id="log-panel", highlight=True, markup=True)
        yield Footer()

    def on_mount(self) -> None:
        self._log(
            f"[cyan]Console started[/cyan] | mode=[bold]{self.mode.upper()}[/bold] | "
            f"model=Seq2SeqQuantileGRU (10-step CQR) | device={self.advisor.device}"
        )
        self.set_interval(self.tick_sec, self._tick)

    def on_unmount(self) -> None:
        self.mqtt_source.stop()

    def _log(self, msg: str) -> None:
        self.query_one("#log-panel", RichLog).write(msg)

    def _tick(self) -> None:
        if self.paused:
            return

        frame: SensorFrame = (
            self.replay_source.next_frame()
            if self.mode == "replay"
            else self.mqtt_source.next_frame()
        )

        raw_row = dict(frame.row)
        # Optional live ESP32 hardware noise injection for demonstrating Kalman+MAD
        if self.mode == "replay" and self.noise_enabled:
            arr = np.array([[raw_row[c] for c in FEATURE_COLUMNS]], dtype=np.float64)
            noisy = inject_esp32_hardware_noise(arr, self._rng)[0]
            for j, col in enumerate(FEATURE_COLUMNS[:4]):
                if raw_row[col] > -900.0:  # keep explicit PT100 fault intact
                    raw_row[col] = float(noisy[j])

        if self.kalman_enabled:
            used_row, health = self.conditioner.process_row(raw_row)
        else:
            used_row = raw_row
            health = {
                ch: ChannelHealth(ch, "RAW", raw_row[ch], raw_row[ch], 0, 1, 0.0)
                for ch in ("stripper_temp", "stripper_pressure", "stripper_level", "sep_underflow")
            }

        res: MPCAdvisoryResult = self.advisor.update(used_row)
        if used_row["stripper_temp"] > -900.0:
            self._temp_history.append(used_row["stripper_temp"])

        self._render_all(frame, raw_row, used_row, health, res)

        if frame.note:
            self._log(f"[{frame.timestamp}] [yellow]{frame.note}[/yellow]")
        if res.status in ("FAULT", "HOLD"):
            self._log(f"[{frame.timestamp}] [bold red]{res.status}[/bold red]: {res.reason}")
        elif res.fault_alert and res.fault_alert.alarm:
            self._log(
                f"[{frame.timestamp}] [bold red]SPC ALARM[/bold red]: "
                f"EWMA={res.fault_alert.ewma:+.2f} CUSUM+={res.fault_alert.cusum_pos:.2f} "
                f"(resid={res.fault_alert.residual_c:+.3f}°C)"
            )

    def _render_all(
        self,
        frame: SensorFrame,
        raw_row: dict[str, float],
        used_row: dict[str, float],
        health: dict[str, ChannelHealth],
        res: MPCAdvisoryResult,
    ) -> None:
        # 1. Status Banner
        banner = self.query_one("#banner", Static)
        alarm_tag = ""
        if res.fault_alert and res.fault_alert.alarm:
            alarm_tag = "  │  ⚠ EWMA/CUSUM FAULT ALARM"
            cls = "banner-alarm"
        elif res.status == "FAULT":
            cls = "banner-alarm"
        elif res.status == "HOLD":
            cls = "banner-warn"
        elif res.status == "WARMING_UP":
            cls = "banner-init"
        else:
            cls = "banner-ok"

        banner.set_classes(cls)
        banner.update(
            f"MODE: {frame.source}  │  STATUS: {res.status}  │  "
            f"KALMAN: {'ON' if self.kalman_enabled else 'OFF'}  │  "
            f"ESP32 NOISE: {'ON' if self.noise_enabled else 'OFF'}{alarm_tag}"
        )

        # 2. Sensor Telemetry Table
        s_tbl = Table(expand=True, box=None, padding=(0, 1))
        s_tbl.add_column("Node / Channel", style="bold")
        s_tbl.add_column("Raw", justify="right")
        s_tbl.add_column("Filt", justify="right", style="cyan")
        s_tbl.add_column("State", justify="center")

        rows_spec = [
            ("PT100 Temp (°C)", "stripper_temp", "{:.2f}"),
            ("ADS1115 Press", "stripper_pressure", "{:.1f}"),
            ("JSN-SR04T Lvl", "stripper_level", "{:.2f}"),
            ("YF-B10-S Flow", "sep_underflow", "{:.2f}"),
        ]
        for label, key, fmt in rows_spec:
            h = health.get(key)
            st = h.status if h else "OK"
            st_style = "green" if st == "OK" else ("red" if st == "FAULT" else "yellow")
            s_tbl.add_row(
                label,
                fmt.format(raw_row[key]),
                fmt.format(used_row[key]),
                Text(st, style=f"bold {st_style}"),
            )
        self.query_one("#sensors-panel", Static).update(
            Panel(s_tbl, title="ESP32 Field Sensors (column4/#)", border_style="cyan")
        )

        # 3. Actuators & Process Tags
        a_tbl = Table(expand=True, box=None, padding=(0, 1))
        a_tbl.add_column("Process / Actuator Tag", style="bold")
        a_tbl.add_column("Value", justify="right", style="yellow")
        a_tbl.add_row("Steam Valve (%)", f"{used_row['stripper_steam_valve']:.2f}")
        a_tbl.add_row("Liquid Valve (%)", f"{used_row['stripper_liquid_valve']:.2f}")
        a_tbl.add_row("Steam Flow (kg/h)", f"{used_row['stripper_steam_flow']:.2f}")
        a_tbl.add_row("Underflow (m³/h)", f"{used_row['stripper_underflow']:.2f}")
        a_tbl.add_row("Lookback Buffer", f"{res.buffer_fill}/{res.buffer_required}")
        self.query_one("#actuators-panel", Static).update(
            Panel(a_tbl, title="Column 4 Actuators & State", border_style="blue")
        )

        # 4. 30-Minute Forecast Chart
        chart = render_forecast_ascii(
            list(self._temp_history),
            res.baseline_q10_c,
            res.baseline_q50_c,
            res.baseline_q90_c,
            res.optimized_q50_c,
            res.setpoint_c,
            self.safety.temp_target_band_c,
        )
        self.query_one("#forecast-panel", Static).update(
            Panel(chart, title="30-Min Multi-Step Forecast & 80% Conformal Interval", border_style="magenta")
        )

        # 5. MPC Advisory Card
        mpc_txt = Text()
        mpc_txt.append(f"Action: {res.recommendation}\n\n", style="bold green" if res.status == "ADVISORY" else "bold red")
        mpc_txt.append(f"Reason: {res.reason}\n", style="white")
        if res.next_steam_valve is not None:
            mpc_txt.append(
                f"Steam:  {res.current_steam_valve:.2f} -> {res.next_steam_valve:.2f} ({res.steam_delta_pct:+.2f}%)\n",
                style="cyan",
            )
            mpc_txt.append(
                f"Liquid: {res.current_liquid_valve:.2f} -> {res.next_liquid_valve:.2f} ({res.liquid_delta_pct:+.2f}%)",
                style="cyan",
            )
        self.query_one("#mpc-panel", Static).update(
            Panel(mpc_txt, title="Receding-Horizon MPC Advisory (±3% Bounded)", border_style="green")
        )

        # 6. EWMA + CUSUM SPC Card
        spc_txt = Text()
        fa = res.fault_alert
        if fa is None:
            spc_txt.append("Waiting for first 1-step residual...", style="dim")
        else:
            sev_style = "bold red" if fa.severity == "ALARM" else ("bold yellow" if fa.severity == "WARNING" else "bold green")
            spc_txt.append("SPC State: ", style="bold")
            spc_txt.append(f"{fa.severity}  (resid={fa.residual_c:+.3f}°C, z={fa.z_score:+.2f})\n", style=sev_style)
            spc_txt.append("EWMA:   ")
            spc_txt.append_text(render_bar(fa.ewma, fa.ewma_limit))
            spc_txt.append("\nCUSUM+: ")
            spc_txt.append_text(render_bar(fa.cusum_pos, fa.cusum_limit))
            spc_txt.append("\nCUSUM-: ")
            spc_txt.append_text(render_bar(fa.cusum_neg, fa.cusum_limit))
        self.query_one("#spc-panel", Static).update(
            Panel(spc_txt, title="Fault Detection (EWMA + Two-Sided CUSUM)", border_style="yellow")
        )

    def action_toggle_pause(self) -> None:
        self.paused = not self.paused
        self._log(f"[cyan]Stream {'PAUSED' if self.paused else 'RESUMED'}[/cyan]")

    def action_toggle_mode(self) -> None:
        if self.mode == "replay":
            self.mode = "mqtt"
            self.mqtt_source.start()
            self._log(f"[cyan]Switched to LIVE MQTT mode ({self.broker}:{self.port})[/cyan]")
        else:
            self.mqtt_source.stop()
            self.mode = "replay"
            self._log("[cyan]Switched to TEP REPLAY mode[/cyan]")
        self.advisor.reset()
        self.conditioner.reset()
        self._temp_history.clear()

    def action_toggle_kalman(self) -> None:
        self.kalman_enabled = not self.kalman_enabled
        self.conditioner.reset()
        self._log(f"[cyan]Kalman + MAD signal conditioning -> {'ON' if self.kalman_enabled else 'OFF'}[/cyan]")

    def action_toggle_noise(self) -> None:
        self.noise_enabled = not self.noise_enabled
        self._log(f"[yellow]Simulated ESP32 hardware noise -> {'ON' if self.noise_enabled else 'OFF'}[/yellow]")

    def action_inject_drift(self) -> None:
        self.replay_source.adjust_temp_drift(0.75)
        self._log("[yellow]Injected +0.75 °C thermal drift (watch MPC & EWMA/CUSUM)[/yellow]")

    def action_inject_pt100(self) -> None:
        self.replay_source.trigger_pt100_fault()
        self._log("[red]Injected PT100 -999 °C RTD fault sentinel[/red]")

    def action_inject_pressure(self) -> None:
        self.replay_source.trigger_pressure_spike()
        self._log("[red]Injected high-pressure interlock spike (3165 kPa)[/red]")

    def action_reset_all(self) -> None:
        self.replay_source.clear_faults()
        self.advisor.reset()
        self.conditioner.reset()
        self._temp_history.clear()
        self._log("[green]Faults cleared & rolling buffers reset[/green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Column 4 Digital Twin SCADA TUI.")
    parser.add_argument("--mode", choices=["replay", "mqtt"], default="replay")
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--tick", type=float, default=0.8, help="Refresh interval in seconds")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--csv", type=Path, default=DEFAULT_TEP_CSV)
    args = parser.parse_args()

    app = DigitalTwinConsole(
        mode=args.mode,
        broker=args.broker,
        port=args.port,
        tick_sec=args.tick,
        artifacts_dir=args.artifacts_dir,
        csv_path=args.csv,
    )
    app.run()


if __name__ == "__main__":
    main()
