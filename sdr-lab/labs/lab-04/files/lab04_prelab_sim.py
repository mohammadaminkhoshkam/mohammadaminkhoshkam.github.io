#!/usr/bin/env python3
"""
SDR Lab - Lab 4 pre-lab (handout: "Experiment 5 - Pulse shaping and matched filter").
Team SDR: Mohammad Amin Khoshkam, Sobhan Yarmohammadi.

The offline flowgraph of the pre-lab (lab05_sim.grc: 1 MS/s, 10 samples per symbol, 100 kBaud) is run here with the
same GNU Radio 3.10 blocks and constants as our GRC file: Chunks to Symbols [-1, 1], Repeat (rectangular pulse),
Root Raised Cosine Filter (TX: interpolating, Interpolation = Gain = sps; RX: decimating 1, Gain 1, Num Taps = span*sps+1),
Vector Source for single pulses, Noise Source for the matched-filter gain. The eye opening uses the algorithm of the
handed-out "SDR Lab Eye Meter" Python block, the PAPR the Max / Integrate definition of the link flowgraph.

Run with the radioconda Python:   python lab04_prelab_sim.py   -> results/*.png, results/lab04_prelab_results.json
"""
import json
import math
import os
import time

import numpy as np
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gnuradio import gr, blocks, digital, analog, filter as grf
from gnuradio.filter import firdes

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

FS = 1e6          # sample rate
SPS = 10          # samples per symbol
RS = FS / SPS     # 100 kBaud
R = {"gnuradio": gr.version(), "fs": FS, "sps": SPS, "Rs": RS}
T0 = time.time()


# ------------------------------------------------------------------ GNU Radio chains
def run(src_vec, blocks_chain):
    """Run vector_source -> blocks... -> vector_sink once and return the output."""
    tb = gr.top_block()
    src = blocks.vector_source_f(list(map(float, src_vec)), False)
    snk = blocks.vector_sink_f()
    prev = src
    for b in blocks_chain:
        tb.connect(prev, b)
        prev = b
    tb.connect(prev, snk)
    tb.run()
    return np.array(snk.data())


def rrc_taps(gain, alpha, span):
    return firdes.root_raised_cosine(gain, FS, RS, alpha, span * SPS + 1)


def tx_rrc(alpha, span):
    return grf.interp_fir_filter_fff(SPS, rrc_taps(SPS, alpha, span))


def rx_rrc(alpha, span):
    return grf.fir_filter_fff(1, rrc_taps(1, alpha, span))


def symbols_gr(nsym, seed=0):
    """Random Source (bytes 0/1) -> Chunks to Symbols [-1, 1], as in the flowgraph."""
    r = np.random.default_rng(seed)
    bits = r.integers(0, 2, nsym).astype(np.uint8)
    tb = gr.top_block()
    src = blocks.vector_source_b(bits.tolist(), False)
    c2s = digital.chunks_to_symbols_bf([-1.0, 1.0], 1)
    snk = blocks.vector_sink_f()
    tb.connect(src, c2s, snk)
    tb.run()
    return np.array(snk.data())


def shaped(sym, alpha, span, rx=True):
    chain = [tx_rrc(alpha, span)] + ([rx_rrc(alpha, span)] if rx else [])
    return run(sym, chain)


def rect(sym):
    return run(sym, [blocks.repeat(gr.sizeof_float, SPS)])


def eye_meter(x, nsym=500, skip_sym=40):
    """Same computation as the handed-out SDR Lab Eye Meter block, applied to blocks of nsym symbols."""
    x = x[skip_sym * SPS:]
    nblk = len(x) // (SPS * nsym)
    op, wd = [], []
    for i in range(nblk):
        a = x[i * SPS * nsym:(i + 1) * SPS * nsym].reshape(nsym, SPS)
        level = np.mean(np.abs(a), axis=0).max() + 1e-12
        high = np.where(a > 0, a, np.inf).min(axis=0)
        low = np.where(a < 0, a, -np.inf).max(axis=0)
        o = (high - low) / (2 * level)
        o = np.where(np.isfinite(o), o, 0.0).clip(min=0.0)
        op.append(o.max())
        wd.append(np.count_nonzero(o > 0.05) / SPS)
    return float(np.mean(op)), float(np.min(op)), float(np.mean(wd))


def papr_db(x):
    return 10 * np.log10(np.max(x ** 2) / np.mean(x ** 2))


def obw(x, frac=0.99):
    f, P = signal.welch(x, FS, nperseg=8192, return_onesided=True)
    c = np.cumsum(P) / np.sum(P)
    return float(2 * f[np.searchsorted(c, frac)])          # two-sided width of the real baseband = RF occupied bandwidth


# ================================================================== 0. design numbers
taps11 = np.array(rrc_taps(SPS, 0.35, 11))
taps11rx = np.array(rrc_taps(1, 0.35, 11))
R["design"] = dict(
    ntaps_span11=len(taps11), delay_span11_samples=(len(taps11) - 1) // 2, delay_span11_us=(len(taps11) - 1) / 2 / FS * 1e6,
    ntaps_span4=4 * SPS + 1, delay_span4_samples=2 * SPS, delay_span4_us=2 * SPS / FS * 1e6,
    total_delay_span11_us=(len(taps11) - 1) / FS * 1e6,
    sum_tx_taps=float(taps11.sum()), sum_rx_taps=float(taps11rx.sum()),
    peak_tx_tap=float(taps11.max()), peak_rx_tap=float(taps11rx.max()),
    energy_rx_taps=float(np.sum(taps11rx ** 2)))

# single pulses through the flowgraph: one 1 in every 64 symbols (handout), alpha 0.35, span 11
one = np.zeros(64 * 4)
one[64::64] = 1.0
p_rect = rect(one)
p_rrc = shaped(one, 0.35, 11, rx=False)
p_rc = shaped(one, 0.35, 11, rx=True)
k0 = 64 * SPS
seg = slice(k0 - 20 * SPS, k0 + 40 * SPS)
pk = int(np.argmax(p_rc[k0:k0 + 30 * SPS])) + k0
R["design"]["rc_peak_after_both_filters"] = float(p_rc[pk])
R["design"]["rc_peak_index_delay_samples"] = pk - k0
R["design"]["rrc_peak_tx_only"] = float(p_rrc.max())
rc_isi = [float(p_rc[pk + n * SPS] / p_rc[pk]) for n in range(-5, 6)]
pk_rrc = int(np.argmax(p_rrc[k0:k0 + 30 * SPS])) + k0
rrc_isi = [float(p_rrc[pk_rrc + n * SPS] / p_rrc[pk_rrc]) for n in range(-5, 6)]
R["isi_rc_span11"] = rc_isi
R["isi_rrc_alone_span11"] = rrc_isi
t_long = np.array(rrc_taps(1, 0.35, 61))
c = len(t_long) // 2
R["isi_rrc_ideal_alpha035"] = [float(t_long[c + n * SPS] / t_long[c]) for n in range(1, 4)]


# ================================================================== 1. figure 1: single pulses, time and spectrum
def spec_db(p, nfft=1 << 16):
    H = np.abs(np.fft.rfft(p, nfft))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    return f, 20 * np.log10(H / H.max() + 1e-12)


fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
tt = (np.arange(len(p_rect)) - k0) / FS * 1e6
ax[0].plot(tt[seg] - 4.5, p_rect[seg], label="rectangular (Repeat ×10), centred", lw=1.4)
ax[0].plot(tt[seg] - (pk - k0) / FS * 1e6, p_rc[seg] / p_rc[pk], label="raised cosine (RRC TX → RRC RX), α = 0.35", lw=1.4)
ax[0].plot(tt[seg] - (pk_rrc - k0) / FS * 1e6, p_rrc[seg] / p_rrc[pk_rrc], "--", label="RRC alone (TX output)", lw=1.0)
for n in range(-6, 7):
    ax[0].axvline(n * 10, color="0.85", lw=0.6, zorder=0)
ax[0].set(xlabel="Time (µs), peak at 0", ylabel="Amplitude (normalised)", title="One symbol: rectangular vs raised-cosine pulse", xlim=(-60, 60))
ax[0].legend(fontsize=8)
for p, lab in ((p_rect[k0 - 5:k0 + 100], "rectangular"), (p_rc[pk - 400:pk + 401], "raised cosine α = 0.35"), (p_rrc[pk_rrc - 400:pk_rrc + 401], "RRC")):
    f, S = spec_db(p)
    ax[1].plot(f / 1e3, S, lw=1.1, label=lab)
ax[1].axvline(50, color="0.6", ls=":", lw=0.8)
ax[1].axvline(67.5, color="0.6", ls=":", lw=0.8)
ax[1].set(xlim=(0, 400), ylim=(-80, 3), xlabel="Frequency (kHz)", ylabel="|H(f)| (dB)", title="Spectrum of one pulse (dotted: 50 and 67.5 kHz)")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_single_pulse.png"), dpi=140)
plt.close(fig)
f, Sr = spec_db(p_rect[k0 - 5:k0 + 100])
R["rect_first_sidelobe_db"] = float(np.max(Sr[(f > 100e3) & (f < 200e3)]))
f, Src = spec_db(p_rc[pk - 400:pk + 401])
R["rc_sidelobe_beyond_80k_db"] = float(np.max(Src[f > 80e3]))
f, Srr = spec_db(p_rrc[pk_rrc - 400:pk_rrc + 401])
R["rrc_sidelobe_beyond_80k_db"] = float(np.max(Srr[f > 80e3]))

# ================================================================== 2. figure 2: three consecutive RC pulses (Delay = 1 symbol)
d1 = run(one, [tx_rrc(0.35, 11), rx_rrc(0.35, 11), blocks.delay(gr.sizeof_float, SPS)])
d2 = run(one, [tx_rrc(0.35, 11), rx_rrc(0.35, 11), blocks.delay(gr.sizeof_float, 2 * SPS)])
three = [p_rc, d1[:len(p_rc)], d2[:len(p_rc)]]
vals = [[float(three[j][pk + m * SPS] / p_rc[pk]) for m in range(3)] for j in range(3)]
R["three_pulses_values_at_peaks"] = vals         # vals[j][m]: pulse j at the peak instant of pulse m
fig, ax = plt.subplots(figsize=(9.5, 4.0))
tt = (np.arange(len(p_rc)) - pk) / FS * 1e6
w = slice(pk - 50, pk + 80)
for j in range(3):
    ax.plot(tt[w], three[j][w] / p_rc[pk], lw=1.4, label="pulse %d (Delay = %d × 10 samples)" % (j + 1, j))
ax.plot(tt[w], sum(three)[w] / p_rc[pk], "k--", lw=1.0, label="sum of the three")
for m in range(3):
    ax.axvline(m * 10, color="0.6", ls=":", lw=0.8)
    for j in range(3):
        ax.plot(m * 10, three[j][pk + m * SPS] / p_rc[pk], "o", color="C%d" % j, ms=6 if j == m else 4)
txt = "\n".join("at t = %2d µs: pulse %d = 1.0000, the other two = %+.5f, %+.5f" % (
    m * 10, m + 1, *[three[j][pk + m * SPS] / p_rc[pk] for j in range(3) if j != m]) for m in range(3))
ax.text(0.99, 0.97, txt, transform=ax.transAxes, fontsize=7.5, ha="right", va="top", family="monospace",
        bbox=dict(boxstyle="round", fc="white", ec="0.7"))
ax.set(xlabel="Time (µs)", ylabel="Amplitude", title="Three raised-cosine pulses one symbol apart (α = 0.35, span 11)", ylim=(-0.35, 1.5))
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_three_pulses.png"), dpi=140)
plt.close(fig)

# ================================================================== 3. random data: decisions, spectra, eyes
NSYM = 40000
sym = symbols_gr(NSYM, seed=1)
y_rect = rect(sym)
y_rrc = shaped(sym, 0.35, 11, rx=False)
y_rc = shaped(sym, 0.35, 11, rx=True)
D = R["design"]["rc_peak_index_delay_samples"]      # total delay of both filters in samples (110)
dec = y_rc[D::SPS][:NSYM]
R["decision_samples"] = dict(mean_abs=float(np.mean(np.abs(dec[20:-20]))), min_abs=float(np.min(np.abs(dec[20:-20]))),
                             max_abs=float(np.max(np.abs(dec[20:-20]))), errors=int(np.sum(np.sign(dec[:NSYM - 20]) != sym[:NSYM - 20])))
fig, ax = plt.subplots(figsize=(11, 3.5))
n0 = 300
tt = np.arange(n0 * SPS, (n0 + 24) * SPS) / FS * 1e6
ax.plot(tt, y_rc[n0 * SPS + D:(n0 + 24) * SPS + D], lw=1.2, label="after the matched filter (raised cosine)")
ax.plot(tt, y_rect[n0 * SPS:(n0 + 24) * SPS], lw=0.9, alpha=0.5, label="transmitted symbols (rectangular, for reference)")
ti = np.arange(n0, n0 + 24) * SPS / FS * 1e6
ax.plot(ti, y_rc[np.arange(n0, n0 + 24) * SPS + D], "o", color="C3", ms=5, label="decision instants t = kTs")
ax.axhline(0, color="0.5", lw=0.6)
ax.set(xlabel="Time (µs)", ylabel="Amplitude", title="Random symbols after RRC TX + RRC RX: the samples at kTs are ±1", ylim=(-1.9, 1.9))
ax.legend(fontsize=8, ncol=3, loc="lower center")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_decisions.png"), dpi=140)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9.5, 3.9))
for y, lab in ((y_rect, "rectangular"), (y_rrc, "RRC (on the cable)"), (y_rc, "raised cosine (after RX filter)")):
    f, P = signal.welch(y[2000:], FS, nperseg=4096)
    ax.plot(f / 1e3, 10 * np.log10(P / P[:5].mean()), lw=1.1, label=lab)
ax.axvline(67.5, color="0.6", ls=":", lw=0.8)
ax.set(xlim=(0, 500), ylim=(-90, 5), xlabel="Frequency (kHz)", ylabel="PSD (dB re DC)", title="Spectrum of random BPSK at 100 kBaud, α = 0.35 (dotted: 67.5 kHz)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_spectra.png"), dpi=140)
plt.close(fig)


def eye_plot(ax, y, title, offset):
    for k in range(60, 460):
        s = y[offset + k * SPS - SPS: offset + k * SPS + SPS + 1]
        ax.plot((np.arange(len(s)) - SPS) / FS * 1e6, s, color="C0", lw=0.5, alpha=0.25)
    ax.set(title=title, xlabel="Time re decision instant (µs)", ylabel="Amplitude", ylim=(-2, 2))
    ax.axvline(0, color="C3", lw=0.8, ls=":")


fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
eye_plot(ax[0], y_rrc, "Before the matched filter (RRC): ISI", D // 2)
eye_plot(ax[1], y_rc, "After the matched filter (RC), span 11", D)
y_rc4 = shaped(sym[:6000], 0.35, 4, rx=True)
eye_plot(ax[2], y_rc4, "After the matched filter, span 4", 2 * 2 * SPS)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_eyes.png"), dpi=140)
plt.close(fig)

# ================================================================== 4. eye opening tables, PAPR, bandwidth
sym_e = symbols_gr(12000, seed=2)
tab_alpha = {}
for a in (0.2, 0.35, 0.5, 1.0):
    y = shaped(sym_e, a, 11, rx=True)
    o_mean, o_min, wdt = eye_meter(y)
    ytx = shaped(sym_e, a, 11, rx=False)
    o_tx = eye_meter(ytx)[0]
    tab_alpha[a] = dict(opening=o_mean, opening_min=o_min, width=wdt, opening_no_rx=o_tx,
                        papr_tx_db=papr_db(ytx[200:]), papr_rc_db=papr_db(y[200:]),
                        obw99_khz=obw(ytx[200:]) / 1e3, theory_bw_khz=(1 + a) * RS / 1e3, efficiency=1 / (1 + a))
R["eye_vs_alpha_span11"] = tab_alpha
tab_span = {}
for sp in (2, 4, 8, 12):
    y = shaped(sym_e, 0.35, sp, rx=True)
    o_mean, o_min, wdt = eye_meter(y)
    ytx = shaped(sym_e, 0.35, sp, rx=False)
    f, P = signal.welch(ytx[200:], FS, nperseg=4096)
    side = 10 * np.log10(np.max(P[f > 80e3]) / P[:5].mean())
    tab_span[sp] = dict(opening=o_mean, opening_min=o_min, width=wdt, sidelobe_db=float(side), ntaps=sp * SPS + 1)
R["eye_vs_span_alpha035"] = tab_span
r_rect = rect(sym_e)
R["papr_rect_db"] = papr_db(r_rect)
R["obw99_rect_khz"] = obw(r_rect) / 1e3
R["obw99_rc_alpha035_khz"] = obw(shaped(sym_e, 0.35, 11, rx=True)[200:]) / 1e3

minspan = {}
for a in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    # span 1 (11 taps) is almost a rectangular/triangular pulse: open eye but no spectral shaping, so it is excluded.
    # The criterion is the smallest span N >= 2 from which every longer filter (up to 24) keeps the opening >= 0.9.
    op = {sp: eye_meter(shaped(sym_e[:6000], a, sp, rx=True))[0] for sp in range(2, 25)}
    found = next(n for n in range(2, 25) if all(op[m] >= 0.9 for m in range(n, 25)))
    minspan[a] = dict(min_span=found, ntaps=found * SPS + 1, bw_khz=(1 + a) * RS / 1e3, opening_at_min=op[found],
                      opening_span_below=op.get(found - 1))
R["min_span_for_0p9"] = minspan

spans = list(range(1, 17))
curves = {a: [eye_meter(shaped(sym_e[:6000], a, sp, rx=True))[0] for sp in spans] for a in (0.2, 0.35, 0.5, 1.0)}
R["opening_curves"] = {str(a): v for a, v in curves.items()}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
for a, v in curves.items():
    ax[0].plot(spans, v, "o-", ms=3.5, label="α = %g" % a)
ax[0].axhline(0.9, color="0.5", ls="--", lw=0.8)
ax[0].set(xlabel="Filter span N_span (symbols)", ylabel="Eye opening (eye meter)", title="Eye opening vs filter length (RRC TX + RRC RX)", ylim=(0, 1.02))
ax[0].legend(fontsize=8)
al = [0.2, 0.35, 0.5, 1.0]
ax[1].bar([str(a) for a in al], [tab_alpha[a]["papr_tx_db"] for a in al], color="C1")
for i, a in enumerate(al):
    ax[1].text(i, tab_alpha[a]["papr_tx_db"] + 0.1, "%.2f dB" % tab_alpha[a]["papr_tx_db"], ha="center", fontsize=8)
ax[1].set(xlabel="Roll-off α", ylabel="PAPR (dB)", title="PAPR of the TX (RRC) signal; rectangular = 0 dB")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig6_span_papr.png"), dpi=140)
plt.close(fig)


# ================================================================== 5. matched-filter gain (Noise Source, Es/N0 = 10 dB)
def snir_run(esn0_db, use_rx):
    y_tx = shaped(sym_e, 0.35, 11, rx=False)
    es = np.mean(y_tx ** 2) * SPS                          # energy per symbol (samples at 1 MS/s, unit sample time)
    n0 = es / 10 ** (esn0_db / 10)
    tb = gr.top_block()
    src = blocks.vector_source_f(y_tx.tolist(), False)
    noise = analog.noise_source_f(analog.GR_GAUSSIAN, math.sqrt(n0 / 2), 7)
    head = blocks.head(gr.sizeof_float, len(y_tx))
    add = blocks.add_ff()
    snk = blocks.vector_sink_f()
    tb.connect(src, (add, 0))
    tb.connect(noise, head, (add, 1))
    if use_rx:
        tb.connect(add, rx_rrc(0.35, 11), snk)
    else:
        tb.connect(add, snk)
    tb.run()
    y = np.array(snk.data())
    d = D if use_rx else D // 2
    s = y[d::SPS][:len(sym_e)][50:-50]
    a = sym_e[50:-50][:len(s)]
    gain = np.mean(s * a)
    err = s - gain * a
    return float(10 * np.log10(gain ** 2 / np.mean(err ** 2)))


R["mf_gain"] = dict(esn0_db=10, snir_with_mf=snir_run(10, True), snir_without=snir_run(10, False))

# ================================================================== 6. RC vs RRC bandwidth (question 5)
f = np.linspace(0, 80e3, 16001)


def H_rc(f, a):
    f1, f2 = (1 - a) * RS / 2, (1 + a) * RS / 2
    return np.where(f <= f1, 1.0, np.where(f <= f2, 0.5 * (1 + np.cos(np.pi / (a * RS) * (f - f1))), 0.0))


q5 = {}
for a in (0.2, 0.35, 0.5):
    for name, H in (("RC", H_rc(f, a)), ("RRC", np.sqrt(H_rc(f, a)))):
        P = H ** 2
        cum = np.cumsum(P) / np.sum(P)
        q5["%s_%g" % (name, a)] = dict(obw99_khz=2 * f[np.searchsorted(cum, 0.99)] / 1e3,
                                       bw3db_khz=2 * f[np.argmax(P < 0.5)] / 1e3, absolute_khz=(1 + a) * RS / 1e3)
R["q5_rc_vs_rrc"] = q5

# ================================================================== 7. link budget
b = dict(P_max_dBm=7.0, tx_atten_dB=70, tx_amp=0.5, cable_dB=0.5)
b["P_rx_dBm"] = 7 - 70 + 20 * math.log10(0.5) - 0.5
b["adc_fs_dBm_at_gain30"] = -48.2 + (40.2 - 30)
b["expected_dBFS_at_gain30"] = b["P_rx_dBm"] - b["adc_fs_dBm_at_gain30"]
b["noise_dBm_in_100kHz_NF9"] = -174 + 50 + 9
b["snr_in_100kHz_dB"] = b["P_rx_dBm"] - b["noise_dBm_in_100kHz_NF9"]
R["budget"] = b

R["runtime_s"] = time.time() - T0
with open(os.path.join(OUT, "lab04_prelab_results.json"), "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ("opening_curves",)}, indent=1, default=float))
