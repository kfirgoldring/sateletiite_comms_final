"""
main.py — GEO satellite C-band downlink simulation (16-QAM baseband).

Signal chain:
  Satellite Tx (bits → 16-QAM → RRC)
  → free-space propagation (FSPL, Doppler, phase offset)
  → Ground Rx (sky noise + LNA noise → RRC MF → downsample → AGC → demod → BER)

SNR is a *result* of the link budget, not an input.

The simulation is driven by a single SimConfig (all tunable parameters). The CLI
entry point (`python main.py`) runs the default config and saves figures; the GUI
(gui.py) builds a SimConfig from the user's inputs and displays the figures.
"""

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from transmitter import Transmitter
from channel import SatelliteChannel
from receiver import Receiver

_C = 2.998e8        # speed of light (m/s)
MAX_PLOT_SYMS = 2_000   # max symbols drawn in a constellation scatter


def dish_gain_db(diameter_m: float, freq_hz: float, efficiency: float) -> float:
    """Parabolic-dish gain (dBi): G = η·(π·D/λ)², λ = c/f."""
    wavelength = _C / freq_hz
    gain_linear = efficiency * (np.pi * diameter_m / wavelength) ** 2
    return 10.0 * np.log10(gain_linear)


# ── Configuration ──────────────────────────────────────────────────────────────
@dataclass
class SimConfig:
    """All tunable simulation parameters. Defaults are the current operating point."""

    # General
    num_symbols: int = 100_000
    num_simulations: int = 10            # independent runs averaged for each BER point
    modulation_order: int = 16

    # Transmitter
    tx_power_dbw: float = 15.0
    tx_antenna_diam_m: float = 0.4
    tx_aperture_eff: float = 0.70
    samples_per_symbol: int = 4          # Tx interpolation = Rx decimation factor
    tx_rolloff: float = 0.3
    tx_filter_span: int = 6
    symbol_rate_hz: float = 1e6
    hpa_enable: bool = True               # Saleh/TWTA high-power amplifier
    hpa_backoff_db: float = 30.0          # input back-off (30 dB ≈ negligible)

    # Channel
    carrier_freq_hz: float = 4e9
    distance_m: float = 35_600e3
    doppler_hz: float = 0.0
    phase_offset_rad: float = 0.0
    apply_fspl: bool = True
    apply_doppler: bool = False
    apply_phase: bool = False

    # Receiver
    rx_antenna_diam_m: float = 0.4
    rx_aperture_eff: float = 0.70
    sky_noise_temp_k: float = 290.0      # single-knob system noise temperature
    rx_noise_figure_db: float = 0.0
    lna_gain_linear: float = 1e6
    rx_rolloff: float = 0.3
    rx_filter_span: int = 6
    agc_target_power_db: float = 0.0     # target output power = 1 (normalized)
    agc_max_gain: float = 1e16           # ≈160 dB, enough to recover ~195 dB FSPL
    agc_step_size: float = 0.01
    agc_window: int = 256
    phase_noise_dbc_hz: float = -100.0
    phase_noise_offset_hz: float = 100.0
    phase_noise_bw_hz: float = 2e5

    def tx_antenna_gain_db(self) -> float:
        return dish_gain_db(self.tx_antenna_diam_m, self.carrier_freq_hz, self.tx_aperture_eff)

    def rx_antenna_gain_db(self) -> float:
        return dish_gain_db(self.rx_antenna_diam_m, self.carrier_freq_hz, self.rx_aperture_eff)

    def sample_rate_hz(self) -> float:
        return self.symbol_rate_hz * self.samples_per_symbol


# ── Chain ──────────────────────────────────────────────────────────────────────
def run_chain(cfg: SimConfig, noise_temp_k: float | None = None,
              seed_tx: int = 42, seed_rx: int = 7) -> dict:
    """
    Build the Tx → channel → Rx chain from a SimConfig and run one block of
    cfg.num_symbols symbols. `noise_temp_k` overrides cfg.sky_noise_temp_k (used
    by the sweep); seed_tx/seed_rx vary the data and noise realizations across
    averaged runs. Returns all intermediate signals plus BER, error/bit counts,
    and link budget.
    """
    if noise_temp_k is None:
        noise_temp_k = cfg.sky_noise_temp_k

    sample_rate = cfg.sample_rate_hz()
    tx_gain = cfg.tx_antenna_gain_db()
    rx_gain = cfg.rx_antenna_gain_db()

    tx = Transmitter(
        modulation_order=cfg.modulation_order,
        samples_per_symbol=cfg.samples_per_symbol,
        rolloff=cfg.tx_rolloff,
        filter_span_symbols=cfg.tx_filter_span,
        tx_power_dbw=cfg.tx_power_dbw,
        tx_antenna_gain_db=tx_gain,
        hpa_enable=cfg.hpa_enable,
        hpa_backoff_db=cfg.hpa_backoff_db,
        random_seed=seed_tx,
    )
    ch = SatelliteChannel(
        carrier_freq_hz=cfg.carrier_freq_hz,
        distance_m=cfg.distance_m,
        doppler_hz=cfg.doppler_hz,
        phase_offset_rad=cfg.phase_offset_rad,
        sample_rate_hz=sample_rate,
        apply_fspl=cfg.apply_fspl,
        apply_doppler=cfg.apply_doppler,
        apply_phase_offset=cfg.apply_phase,
    )
    rx = Receiver(
        modulation_order=cfg.modulation_order,
        samples_per_symbol=cfg.samples_per_symbol,
        rolloff=cfg.rx_rolloff,
        filter_span_symbols=cfg.rx_filter_span,
        tx_filter_span_symbols=cfg.tx_filter_span,   # correct cascade timing
        rx_antenna_gain_db=rx_gain,
        sky_noise_temp_k=noise_temp_k,
        rx_noise_figure_db=cfg.rx_noise_figure_db,
        lna_gain_linear=cfg.lna_gain_linear,
        phase_noise_dbc_hz=cfg.phase_noise_dbc_hz,
        phase_noise_offset_hz=cfg.phase_noise_offset_hz,
        phase_noise_bw_hz=cfg.phase_noise_bw_hz,
        agc_step_size=cfg.agc_step_size,
        agc_target_power_db=cfg.agc_target_power_db,
        agc_window=cfg.agc_window,
        agc_max_gain=cfg.agc_max_gain,
        symbol_rate_hz=cfg.symbol_rate_hz,
        eirp_dbw=tx.eirp_dbw,
        fspl_db=ch.fspl_db,
        random_seed=seed_rx,
    )

    bits, tx_symbols, tx_samples = tx.transmit(cfg.num_symbols)
    rx_samples = ch.transmit(tx_samples)
    rx_symbols, rx_bits = rx.receive(rx_samples, cfg.num_symbols)
    n = min(len(bits), len(rx_bits))
    n_errors = int(np.sum(bits[:n] != rx_bits[:n]))
    n_bits = n
    ber = n_errors / n_bits if n_bits else float("nan")

    return {
        "n_errors": n_errors,
        "n_bits": n_bits,
        "cfg": cfg,
        "noise_temp_k": noise_temp_k,
        "sample_rate_hz": sample_rate,
        "tx_gain_db": tx_gain,
        "rx_gain_db": rx_gain,
        "tx": tx, "ch": ch, "rx": rx,
        "bits": bits, "tx_symbols": tx_symbols, "tx_samples": tx_samples,
        "rx_samples": rx_samples, "rx_symbols": rx_symbols, "rx_bits": rx_bits,
        "ber": ber, "snr_db": rx.snr_db, "nb": rx._noise_budget,
    }


def simulate(cfg: SimConfig, noise_temp_k: float | None = None) -> dict:
    """
    Run cfg.num_simulations independent realizations (different data/noise seeds)
    and aggregate the BER over all of them — total errors / total bits — for a
    statistically reliable estimate of small BERs. Returns the last run's result
    dict with the aggregate BER and cumulative error/bit counts substituted in
    (its signals are kept for the constellation/spectrum plots).
    """
    n_sims = max(1, int(cfg.num_simulations))
    total_err = 0
    total_bits = 0
    last = None
    for i in range(n_sims):
        res = run_chain(cfg, noise_temp_k, seed_tx=42 + i, seed_rx=7 + i)
        total_err += res["n_errors"]
        total_bits += res["n_bits"]
        last = res
    last["n_errors"] = total_err
    last["n_bits"] = total_bits
    last["num_simulations"] = n_sims
    last["ber"] = total_err / total_bits if total_bits else float("nan")
    return last


def link_budget_str(res: dict) -> str:
    """Format the link-budget table for a run_chain result as a string."""
    cfg, nb = res["cfg"], res["nb"]
    snr = res["snr_db"]
    snr_s = "inf (noise-free)" if np.isinf(snr) else f"{snr:+.2f} dB"
    lines = [
        "=" * 48,
        "  SATELLITE DOWNLINK LINK BUDGET",
        "=" * 48,
        f"  Carrier frequency      : {cfg.carrier_freq_hz/1e9:.3f} GHz",
        f"  Slant range            : {cfg.distance_m/1e3:.0f} km",
        f"  Symbol rate            : {cfg.symbol_rate_hz/1e3:.0f} ksym/s",
        f"  Samples per symbol     : {cfg.samples_per_symbol}",
        "-" * 48,
        "  TRANSMITTER (satellite)",
        f"    Tx power             : {cfg.tx_power_dbw:+.2f} dBW",
        f"    Tx dish diameter     : {cfg.tx_antenna_diam_m:.2f} m  (eff={cfg.tx_aperture_eff:.2f})",
        f"    Tx antenna gain      : {res['tx_gain_db']:+.3f} dBi",
        f"    HPA (Saleh)          : {'on' if cfg.hpa_enable else 'off'}, backoff {cfg.hpa_backoff_db:.0f} dB",
        f"    EIRP                 : {res['tx'].eirp_dbw:+.3f} dBW",
        "-" * 48,
        "  PROPAGATION",
        f"    Free-space path loss : -{res['ch'].fspl_db:.2f} dB  (apply={cfg.apply_fspl})",
        f"    Doppler offset       : {cfg.doppler_hz:.1f} Hz  (apply={cfg.apply_doppler})",
        f"    Phase offset         : {np.degrees(cfg.phase_offset_rad):.1f} deg  (apply={cfg.apply_phase})",
        "-" * 48,
        "  RECEIVER (ground station)",
        f"    Rx dish diameter     : {cfg.rx_antenna_diam_m:.2f} m  (eff={cfg.rx_aperture_eff:.2f})",
        f"    Rx antenna gain      : {res['rx_gain_db']:+.2f} dBi",
        f"    LNA gain             : {10*np.log10(cfg.lna_gain_linear):.1f} dB",
        f"    LNA noise figure     : {cfg.rx_noise_figure_db:.1f} dB",
        f"    Received signal power : {nb['p_rx_dbw']:+.2f} dBW",
        f"    System noise temp    : {res['noise_temp_k']:.1f} K  →  {nb['n_total_dbw']:+.2f} dBW",
        "=" * 48,
        f"  Effective SNR          : {snr_s}",
        f"  Simulations averaged   : {res.get('num_simulations', 1)}"
        f"  ({res.get('n_errors', 0)} errors / {res.get('n_bits', 0)} bits)",
        f"  BER                    : {res['ber']:.2e}",
        "=" * 48,
    ]
    return "\n".join(lines)


# ── Figures ────────────────────────────────────────────────────────────────────
def make_run_figure(res: dict):
    """Build (do not save) the 2×2 figure: Tx/Rx constellations + Tx/Rx spectra."""
    tx_symbols, rx_symbols = res["tx_symbols"], res["rx_symbols"]
    tx_samples, rx_samples = res["tx_samples"], res["rx_samples"]
    fs = res["sample_rate_hz"]
    n_tx = min(MAX_PLOT_SYMS, len(tx_symbols))
    n_rx = min(MAX_PLOT_SYMS, len(rx_symbols))

    snr_title = "∞" if np.isinf(res["snr_db"]) else f"{res['snr_db']:.1f} dB"
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"16-QAM GEO Downlink  |  noise temperature = {res['noise_temp_k']:.0f} K  |  "
        f"SNR = {snr_title}  |  BER = {res['ber']:.1e}",
        fontsize=13,
    )

    ax = axes[0, 0]
    ax.scatter(np.real(tx_symbols[:n_tx]), np.imag(tx_symbols[:n_tx]),
               s=8, alpha=0.4, color="steelblue")
    ax.set_title("Tx Constellation (satellite)")
    ax.set_xlabel("In-phase (I)"); ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal"); ax.grid(True, linestyle="--", alpha=0.5)

    ax = axes[0, 1]
    ax.scatter(np.real(rx_symbols[:n_rx]), np.imag(rx_symbols[:n_rx]),
               s=8, alpha=0.4, color="tomato")
    ax.set_title("Rx Constellation (ground station)")
    ax.set_xlabel("In-phase (I)"); ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal"); ax.grid(True, linestyle="--", alpha=0.5)

    nperseg = min(1024, max(64, len(tx_samples) // 4))

    f_tx, psd_tx = welch(tx_samples, fs=fs, nperseg=nperseg, return_onesided=False)
    f_tx = np.fft.fftshift(f_tx) / 1e3
    psd_tx_db = 10.0 * np.log10(np.fft.fftshift(psd_tx) + 1e-30)
    ax = axes[1, 0]
    ax.plot(f_tx, psd_tx_db, color="steelblue", linewidth=0.9)
    ax.set_title("Tx Spectrum")
    ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("PSD (dB/Hz)")
    ax.grid(True, linestyle="--", alpha=0.5)

    f_rx, psd_rx = welch(rx_samples, fs=fs, nperseg=nperseg, return_onesided=False)
    f_rx = np.fft.fftshift(f_rx) / 1e3
    psd_rx_db = 10.0 * np.log10(np.fft.fftshift(psd_rx) + 1e-30)
    ax = axes[1, 1]
    ax.plot(f_rx, psd_rx_db, color="tomato", linewidth=0.9)
    ax.set_title("Rx Spectrum")
    ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("PSD (dB/Hz)")
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig


def run_sweep(cfg: SimConfig, temps_k: np.ndarray) -> dict:
    """Sweep system noise temperature; return temps, BERs and SNRs."""
    bers = np.empty(len(temps_k))
    snrs = np.empty(len(temps_k))
    for i, t in enumerate(temps_k):
        res = simulate(cfg, float(t))
        bers[i] = res["ber"]
        snrs[i] = res["snr_db"]
    return {"temps_k": np.asarray(temps_k, float), "bers": bers, "snrs": snrs}


def make_sweep_figure(sweep: dict):
    """Build (do not save) the BER vs system-noise-temperature figure."""
    temps_k, bers = sweep["temps_k"], sweep["bers"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ber_plot = np.where(bers > 0, bers, np.nan)
    ax.semilogy(temps_k, ber_plot, "o-", color="darkviolet", linewidth=1.4, markersize=5)
    ax.set_title("16-QAM Downlink: BER vs System Noise Temperature")
    ax.set_xlabel("System noise temperature (K)")
    ax.set_ylabel("Bit error rate (BER)")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    zero_mask = bers == 0
    if np.any(zero_mask):
        ymin = np.nanmin(ber_plot) if np.any(np.isfinite(ber_plot)) else 1e-5
        ax.scatter(temps_k[zero_mask], np.full(zero_mask.sum(), ymin),
                   marker="v", color="seagreen", zorder=5,
                   label="0 errors (BER below measurable floor)")
        ax.legend(loc="lower right")

    fig.tight_layout()
    return fig


# ── CLI entry point ─────────────────────────────────────────────────────────────
def main() -> None:
    cfg = SimConfig()

    for temp in (0, 20, 290):
        res = simulate(cfg, float(temp))
        print(link_budget_str(res))
        fig = make_run_figure(res)
        path = f"constellation_T{temp}K.png"
        fig.savefig(path, dpi=120)
        print(f"  saved → {path}")

    sweep = run_sweep(cfg, np.arange(0, 301, 10))
    fig = make_sweep_figure(sweep)
    fig.savefig("ber_vs_noise.png", dpi=120)
    print("  saved → ber_vs_noise.png")

    plt.show()


if __name__ == "__main__":
    main()
