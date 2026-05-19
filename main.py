"""
main.py — GEO satellite C-band downlink simulation (16-QAM baseband).

Signal chain:
  Satellite Tx (bits → 16-QAM → RRC)
  → free-space propagation (FSPL, Doppler, phase offset)
  → Ground Rx (sky noise + LNA noise → RRC MF → downsample → demod → BER)

SNR is a *result* of the link budget, not an input.
"""

import numpy as np
import matplotlib.pyplot as plt

from transmitter import Transmitter
from channel import SatelliteChannel
from receiver import Receiver

# ── Simulation ────────────────────────────────────────────────────────────────
NUM_SYMBOLS        = 10_000
MODULATION_ORDER   = 16
SAMPLES_PER_SYMBOL = 4
ROLLOFF            = 0.25
FILTER_SPAN        = 10
SYMBOL_RATE_HZ     = 1e6       # 1 Msym/s — noise bandwidth proxy
MAX_PLOT_SYMS      = 2_000

# ── Satellite (transmitter) ───────────────────────────────────────────────────
TX_POWER_DBW       = 10.0      # 10 dBW = 10 W transponder output
TX_ANTENNA_GAIN_DB = 12.435    # satellite dish gain (dBi)

# ── Propagation ───────────────────────────────────────────────────────────────
CARRIER_FREQ_HZ    = 4e9       # C-band downlink
DISTANCE_M         = 35_600e3  # GEO slant range
DOPPLER_HZ         = 0.0       # Hz — set non-zero + APPLY_DOPPLER=True to test
PHASE_OFFSET_RAD   = 0.0       # rad — set non-zero + APPLY_PHASE=True to test
APPLY_FSPL         = False     # amplitude scaling deferred until AGC is added
APPLY_DOPPLER      = False
APPLY_PHASE        = False

# ── Ground station (receiver) ─────────────────────────────────────────────────
RX_ANTENNA_GAIN_DB = 45.0      # ground dish gain (dBi), ~3.5 m dish at 4 GHz
SKY_NOISE_TEMP_K   = 50.0      # antenna noise temp: cosmic + atmosphere (K)
RX_NOISE_FIGURE_DB = 1.5       # LNA noise figure (dB)

# ── Optional DC Blocker (Simulink subsystem) ──────────────────────────────────
DC_BLOCK                      = False   # matches Simulink screenshot default
SAMPLE_TIME                   = 0.004   # rfSatSourceSampleTime * samplesPerSymbol
DC_BLOCKER_BANDWIDTH          = 0.0005  # normalized digital cutoff (1.0 = Nyquist)
DC_BLOCKER_ORDER              = 3
DC_BLOCKER_PASSBAND_RIPPLE_DB = 0.1
DC_BLOCKER_STOPBAND_ATTEN_DB  = 60.0
DC_OFFSET                     = 0.05 + 0.03j   # test injection before receiver

# ── Optional Bipolar ADC (Simulink subsystem) ─────────────────────────────────
ADC_ENABLED    = False
ADC_BITS       = 16
ADC_FULL_SCALE = 1.1
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE_HZ = SYMBOL_RATE_HZ * SAMPLES_PER_SYMBOL


def run_simulation() -> None:
    # ── Instantiate blocks ───────────────────────────────────────────────────
    tx = Transmitter(
        modulation_order=MODULATION_ORDER,
        samples_per_symbol=SAMPLES_PER_SYMBOL,
        rolloff=ROLLOFF,
        filter_span_symbols=FILTER_SPAN,
        tx_power_dbw=TX_POWER_DBW,
        tx_antenna_gain_db=TX_ANTENNA_GAIN_DB,
        random_seed=42,
    )

    ch = SatelliteChannel(
        carrier_freq_hz=CARRIER_FREQ_HZ,
        distance_m=DISTANCE_M,
        doppler_hz=DOPPLER_HZ,
        phase_offset_rad=PHASE_OFFSET_RAD,
        sample_rate_hz=SAMPLE_RATE_HZ,
        apply_fspl=APPLY_FSPL,
        apply_doppler=APPLY_DOPPLER,
        apply_phase_offset=APPLY_PHASE,
    )

    rx = Receiver(
        modulation_order=MODULATION_ORDER,
        samples_per_symbol=SAMPLES_PER_SYMBOL,
        rx_antenna_gain_db=RX_ANTENNA_GAIN_DB,
        sky_noise_temp_k=SKY_NOISE_TEMP_K,
        rx_noise_figure_db=RX_NOISE_FIGURE_DB,
        symbol_rate_hz=SYMBOL_RATE_HZ,
        eirp_dbw=tx.eirp_dbw,      # link budget wired from transmitter
        fspl_db=ch.fspl_db,        # link budget wired from channel
        dc_block=DC_BLOCK,
        sample_time=SAMPLE_TIME,
        dc_blocker_bandwidth=DC_BLOCKER_BANDWIDTH,
        dc_blocker_order=DC_BLOCKER_ORDER,
        dc_blocker_passband_ripple_db=DC_BLOCKER_PASSBAND_RIPPLE_DB,
        dc_blocker_stopband_atten_db=DC_BLOCKER_STOPBAND_ATTEN_DB,
        adc_enabled=ADC_ENABLED,
        adc_bits=ADC_BITS,
        adc_full_scale=ADC_FULL_SCALE,
        random_seed=7,
    )

    nb = rx._noise_budget  # noise budget dict for display

    # ── Run chain ────────────────────────────────────────────────────────────
    bits, tx_symbols, tx_samples = tx.transmit(NUM_SYMBOLS)
    rx_samples = ch.transmit(tx_samples)
    rx_samples = rx_samples + DC_OFFSET   # exercise the optional DC Blocker
    rx_symbols, rx_bits = rx.receive(rx_samples, NUM_SYMBOLS)
    ber = rx.calculate_ber(bits, rx_bits)

    if len(rx_bits) < len(bits):
        print(f"WARNING: recovered {len(rx_bits)} bits, expected {len(bits)}.")

    # ── Link budget table ────────────────────────────────────────────────────
    print("=" * 48)
    print("  SATELLITE DOWNLINK LINK BUDGET")
    print("=" * 48)
    print(f"  Carrier frequency      : {CARRIER_FREQ_HZ/1e9:.2f} GHz")
    print(f"  Slant range            : {DISTANCE_M/1e3:.0f} km")
    print(f"  Symbol rate            : {SYMBOL_RATE_HZ/1e3:.0f} ksym/s")
    print("-" * 48)
    print("  TRANSMITTER (satellite)")
    print(f"    Tx power             : {TX_POWER_DBW:+.2f} dBW")
    print(f"    Tx antenna gain      : {TX_ANTENNA_GAIN_DB:+.3f} dBi")
    print(f"    EIRP                 : {tx.eirp_dbw:+.3f} dBW")
    print("-" * 48)
    print("  PROPAGATION")
    print(f"    Free-space path loss : -{ch.fspl_db:.2f} dB")
    print(f"    Doppler offset       : {DOPPLER_HZ:.1f} Hz  (apply={APPLY_DOPPLER})")
    print(f"    Phase offset         : {np.degrees(PHASE_OFFSET_RAD):.1f} deg  (apply={APPLY_PHASE})")
    print("-" * 48)
    print("  RECEIVER (ground station)")
    print(f"    Rx antenna gain      : {RX_ANTENNA_GAIN_DB:+.2f} dBi")
    print(f"    Received signal power: {nb['p_rx_dbw']:+.2f} dBW")
    print(f"    Sky noise temp       : {SKY_NOISE_TEMP_K:.1f} K  →  {nb['n_sky_dbw']:+.2f} dBW")
    print(f"    LNA noise figure     : {RX_NOISE_FIGURE_DB:.1f} dB")
    print(f"    LNA noise temp       : {nb['t_lna_k']:.1f} K  →  {nb['n_lna_dbw']:+.2f} dBW")
    print(f"    System noise temp    : {nb['t_sys_k']:.1f} K")
    print(f"    Total noise power    : {nb['n_total_dbw']:+.2f} dBW")
    print("=" * 48)
    print(f"  Effective SNR          : {rx.snr_db:+.2f} dB")
    print(f"  Transmitted bits       : {len(bits)}")
    print(f"  Recovered bits         : {len(rx_bits)}")
    print(f"  BER                    : {ber:.2e}")
    print("=" * 48)

    # ── Constellation plots ──────────────────────────────────────────────────
    n_tx = min(MAX_PLOT_SYMS, len(tx_symbols))
    n_rx = min(MAX_PLOT_SYMS, len(rx_symbols))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(
        f"16-QAM GEO Downlink  |  SNR = {rx.snr_db:.1f} dB  |  BER = {ber:.1e}",
        fontsize=13,
    )

    ax = axes[0]
    ax.scatter(np.real(tx_symbols[:n_tx]), np.imag(tx_symbols[:n_tx]),
               s=8, alpha=0.4, color="steelblue")
    ax.set_title("Tx Constellation (satellite)")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)

    ax = axes[1]
    ax.scatter(np.real(rx_symbols[:n_rx]), np.imag(rx_symbols[:n_rx]),
               s=8, alpha=0.4, color="tomato")
    ax.set_title("Rx Constellation (ground station)")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("constellation.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    run_simulation()
