"""
gui.py — Tkinter front-end for the 16-QAM GEO downlink simulation.

Three tabs (Channel / Transmitter / Receiver) expose every SimConfig parameter,
pre-filled with the program's current defaults. "Run" executes one simulation at
the configured noise temperature and displays the constellation + spectrum figure
and link budget (nothing is saved). "BER vs Noise Sweep" runs a temperature sweep
and displays the BER curve.

Run with:  python gui.py
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")   # must be set before pyplot is imported (via main)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import numpy as np

import main
from main import SimConfig


# (attribute, label, type) for each tab. type ∈ {float, int, bool}.
CHANNEL_FIELDS = [
    ("carrier_freq_hz",  "Carrier frequency (Hz)",   float),
    ("distance_m",       "Slant range / distance (m)", float),
    ("doppler_hz",       "Doppler offset (Hz)",      float),
    ("phase_offset_rad", "Phase offset (rad)",       float),
    ("apply_fspl",       "Apply FSPL",               bool),
    ("apply_doppler",    "Apply Doppler",            bool),
    ("apply_phase",      "Apply phase offset",       bool),
]

TX_FIELDS = [
    ("tx_power_dbw",       "Tx power (dBW)",                 float),
    ("tx_antenna_diam_m",  "Tx dish diameter (m)",          float),
    ("tx_aperture_eff",    "Tx aperture efficiency",        float),
    ("samples_per_symbol", "Samples/symbol (Tx↑ = Rx↓)",    int),
    ("tx_rolloff",         "RRC roll-off",                  float),
    ("tx_filter_span",     "RRC filter span (symbols)",     int),
    ("symbol_rate_hz",     "Symbol rate (Hz)",              float),
    ("num_symbols",        "Number of symbols",             int),
    ("num_simulations",    "Number of simulations (avg)",   int),
    ("modulation_order",   "Modulation order (M-QAM)",      int),
    ("hpa_enable",         "HPA enable (Saleh/TWTA)",       bool),
    ("hpa_backoff_db",     "HPA input back-off (dB)",       float),
]

RX_FIELDS = [
    ("rx_antenna_diam_m",     "Rx dish diameter (m)",        float),
    ("rx_aperture_eff",       "Rx aperture efficiency",      float),
    ("sky_noise_temp_k",      "System noise temperature (K)", float),
    ("rx_noise_figure_db",    "LNA noise figure (dB)",       float),
    ("lna_gain_linear",       "LNA gain (linear)",           float),
    ("rx_rolloff",            "RRC roll-off",                float),
    ("rx_filter_span",        "RRC filter span (symbols)",   int),
    ("agc_target_power_db",   "AGC target power (dB)",       float),
    ("agc_max_gain",          "AGC max gain (linear)",       float),
    ("agc_step_size",         "AGC step size",               float),
    ("agc_window",            "AGC window (samples)",        int),
    ("phase_noise_dbc_hz",    "LO phase noise (dBc/Hz)",     float),
    ("phase_noise_offset_hz", "Phase-noise offset (Hz)",     float),
    ("phase_noise_bw_hz",     "Phase-noise bandwidth (Hz)",  float),
]


class SimGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("16-QAM GEO Downlink — Simulation")
        root.geometry("560x620")

        self.defaults = SimConfig()
        self.vars: dict[str, tk.Variable] = {}

        notebook = ttk.Notebook(root)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self._build_tab(notebook, "Channel", CHANNEL_FIELDS)
        self._build_tab(notebook, "Transmitter", TX_FIELDS)
        self._build_tab(notebook, "Receiver", RX_FIELDS)

        # ── Sweep range + action bar ─────────────────────────────────────────
        bar = ttk.Frame(root)
        bar.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(bar, text="Sweep T (K):  start").pack(side="left")
        self.sweep_start = tk.StringVar(value="0")
        self.sweep_stop  = tk.StringVar(value="300")
        self.sweep_step  = tk.StringVar(value="10")
        ttk.Entry(bar, textvariable=self.sweep_start, width=6).pack(side="left", padx=(2, 6))
        ttk.Label(bar, text="stop").pack(side="left")
        ttk.Entry(bar, textvariable=self.sweep_stop, width=6).pack(side="left", padx=(2, 6))
        ttk.Label(bar, text="step").pack(side="left")
        ttk.Entry(bar, textvariable=self.sweep_step, width=6).pack(side="left", padx=(2, 6))

        btns = ttk.Frame(root)
        btns.pack(fill="x", padx=8, pady=(0, 8))
        self.run_btn = ttk.Button(btns, text="Run", command=self.on_run)
        self.run_btn.pack(side="left")
        self.sweep_btn = ttk.Button(btns, text="BER vs Noise Sweep", command=self.on_sweep)
        self.sweep_btn.pack(side="left", padx=6)
        ttk.Button(btns, text="Reset defaults", command=self.reset_defaults).pack(side="left")
        self.status = ttk.Label(btns, text="Ready", foreground="gray")
        self.status.pack(side="right")

    # ── Tab construction ─────────────────────────────────────────────────────
    def _build_tab(self, notebook, title, fields):
        frame = ttk.Frame(notebook, padding=12)
        notebook.add(frame, text=title)
        for row, (attr, label, typ) in enumerate(fields):
            default = getattr(self.defaults, attr)
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=3)
            if typ is bool:
                var = tk.BooleanVar(value=bool(default))
                ttk.Checkbutton(frame, variable=var).grid(row=row, column=1, sticky="w", padx=8)
            else:
                var = tk.StringVar(value=self._fmt(default))
                ttk.Entry(frame, textvariable=var, width=16).grid(row=row, column=1, sticky="w", padx=8)
            self.vars[attr] = var
        frame.columnconfigure(1, weight=1)

    @staticmethod
    def _fmt(value) -> str:
        if isinstance(value, float):
            return repr(value)   # keeps 4e9, 1e16, 0.3 readable and round-trippable
        return str(value)

    # ── Config gathering ─────────────────────────────────────────────────────
    def build_config(self) -> SimConfig:
        kwargs = {}
        for attr, _label, typ in (CHANNEL_FIELDS + TX_FIELDS + RX_FIELDS):
            var = self.vars[attr]
            if typ is bool:
                kwargs[attr] = bool(var.get())
            elif typ is int:
                kwargs[attr] = int(float(var.get()))   # lenient: accepts "1e5"
            else:
                kwargs[attr] = float(var.get())
        return SimConfig(**kwargs)

    def reset_defaults(self):
        for attr, _label, typ in (CHANNEL_FIELDS + TX_FIELDS + RX_FIELDS):
            default = getattr(self.defaults, attr)
            if typ is bool:
                self.vars[attr].set(bool(default))
            else:
                self.vars[attr].set(self._fmt(default))
        self.status.config(text="Defaults restored", foreground="gray")

    # ── Actions ──────────────────────────────────────────────────────────────
    def _set_running(self, running: bool, msg: str = ""):
        state = "disabled" if running else "normal"
        self.run_btn.config(state=state)
        self.sweep_btn.config(state=state)
        self.status.config(text=msg, foreground="darkorange" if running else "gray")

    def _run_async(self, compute_fn, build_fn, busy_msg):
        try:
            cfg = self.build_config()
        except ValueError as e:
            messagebox.showerror("Invalid input", f"Could not parse a parameter:\n{e}")
            return
        self._set_running(True, busy_msg)
        result = {}

        def worker():
            try:
                result["data"] = compute_fn(cfg)
            except Exception as e:        # noqa: BLE001 — surface any engine error
                result["error"] = e

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self._poll(t, result, build_fn)

    def _poll(self, t, result, build_fn):
        if t.is_alive():
            self.root.after(100, lambda: self._poll(t, result, build_fn))
            return
        self._set_running(False, "Done")
        if "error" in result:
            messagebox.showerror("Simulation error", str(result["error"]))
            return
        build_fn(result["data"])

    def on_run(self):
        self._run_async(
            compute_fn=lambda cfg: main.simulate(cfg),
            build_fn=self._show_run,
            busy_msg="Running simulation…",
        )

    def on_sweep(self):
        try:
            start = float(self.sweep_start.get())
            stop = float(self.sweep_stop.get())
            step = float(self.sweep_step.get())
            temps = np.arange(start, stop + step / 2, step)
            if len(temps) == 0:
                raise ValueError("empty temperature range")
        except ValueError as e:
            messagebox.showerror("Invalid sweep range", str(e))
            return
        self._run_async(
            compute_fn=lambda cfg: main.run_sweep(cfg, temps),
            build_fn=self._show_sweep,
            busy_msg=f"Running sweep ({len(temps)} points)…",
        )

    # ── Result windows ───────────────────────────────────────────────────────
    def _show_run(self, res):
        # Received constellation (with link-budget text), spectrum, and HPA before/after
        win = self._figure_window(main.make_constellation_figure(res), "Rx Constellation")
        txt = tk.Text(win, height=14, width=60, font=("Consolas", 9))
        txt.insert("1.0", main.link_budget_str(res))
        txt.config(state="disabled")
        txt.pack(side="bottom", fill="x", padx=4, pady=4)

        self._figure_window(main.make_spectrum_figure(res), "Tx / Rx Spectrum")
        self._figure_window(main.make_hpa_constellation_figure(res), "Constellation Before / After HPA")

    def _show_sweep(self, sweep):
        fig = main.make_sweep_figure(sweep)
        self._figure_window(fig, "BER vs Noise Temperature")

    def _figure_window(self, fig, title) -> tk.Toplevel:
        win = tk.Toplevel(self.root)
        win.title(title)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        NavigationToolbar2Tk(canvas, win)   # packs itself
        # free the matplotlib figure when the window is closed
        win.protocol("WM_DELETE_WINDOW", lambda: self._close_fig(win, fig))
        return win

    @staticmethod
    def _close_fig(win, fig):
        import matplotlib.pyplot as plt
        plt.close(fig)
        win.destroy()


def main_gui():
    root = tk.Tk()
    SimGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main_gui()
