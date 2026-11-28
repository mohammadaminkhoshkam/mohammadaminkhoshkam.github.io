#!/usr/bin/env python3
"""
SDR Lab - Lab 3, part 2 pre-lab (handout: "Experiment 2 - FM radio, stereo and RDS", session 2:
WFM mono and stereo, RDS).  Team SDR: Mohammad Amin Khoshkam, Sobhan Yarmohammadi.

The two flowgraphs handed out for the session (lab02_stereo_rds_tx.grc / lab02_stereo_rds_rx.grc)
are rebuilt here block by block with the same GNU Radio 3.10 + gr-rds blocks and the same
parameters; the Pluto sink/source is replaced by a direct connection with optional AWGN, so the
whole session can be predicted without hardware:

  1. MPX spectrum at the Quadrature Demod output (line list of Task 7.1, pilot level)
  2. stereo separation: carrier phase error, Delay error, L-R gain (Task 7.2, Table 8)
  3. FM Deemphasis 50/75 us (Task 7.3)
  4. RDS decoding with gr-rds: PI, PS, group rate, time to the full name (Task 7.4)
  5. noise density of the detector output vs frequency (Task 7.5)
  6. mono, stereo and RDS against CNR (prediction 6)

Run with the radioconda Python:   python s2_prelab_sim.py  -> results/*.png, results/s2_sim_results.json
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

import pmt
from gnuradio import gr, blocks, analog, digital, filter as grf
from gnuradio.filter import firdes
from gnuradio.fft import window
import rds

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
HAM = window.WIN_HAMMING
R = {}
T0 = time.time()

plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3, C4, C5 = "#0f7bdc", "#e8711a", "#2a9d5c", "#c0392b", "#7d3cb5"

# ---------------------------------------------------------------- parameters of the handed-out flowgraphs
SAMP = 2.4e6          # Pluto rate (TX and RX)
MPX_RATE = 380e3      # TX baseband rate (TX: rational resampler 120/19 -> 2.4 MS/s)
QR = 240e3            # quad_rate of the RX
AR = 48e3             # audio rate
DEV = 75e3
F_OFF = 250e3         # LO offset used by both flowgraphs
PILOT_TAPS = firdes.complex_band_pass(1.0, QR, 18980, 19020, 1000, HAM, 6.76)
N_PILOT = len(PILOT_TAPS)
DELAY = (N_PILOT - 1) // 2
RRC = firdes.root_raised_cosine(1.0, 19000, 19000 / 8, 1.0, 151)
RRC_MAN = [RRC[n] - RRC[n + 8] for n in range(len(RRC) - 8)]


# ---------------------------------------------------------------- TX (lab02_stereo_rds_tx.grc without the Pluto)
class StereoRdsTx(gr.hier_block2):
    """MPX generator + FM modulator, identical to the handed-out TX; output complex at out_rate."""

    def __init__(self, out_rate=SAMP, offset=F_OFF, a_L=0.9, a_R=0.0, f_L=1e3, f_R=2.5e3, input_gain=0.425,
                 pilot_gain=0.1, rds_gain=0.027, ps="TEAM-00"):
        gr.hier_block2.__init__(self, "tx", gr.io_signature(0, 0, 0), gr.io_signature(1, 1, gr.sizeof_gr_complex))
        m = MPX_RATE
        self.left = analog.sig_source_f(m, analog.GR_COS_WAVE, f_L, a_L, 0, 0)
        self.right = analog.sig_source_f(m, analog.GR_COS_WAVE, f_R, a_R, 0, 0)
        self.sum_LR, self.diff_LR = blocks.add_vff(1), blocks.sub_ff(1)
        lp = firdes.low_pass(input_gain, m, 15e3, 2e3, HAM, 6.76)
        self.sum_lpf, self.diff_lpf = grf.interp_fir_filter_fff(1, lp), grf.interp_fir_filter_fff(1, lp)
        self.pilot_osc = analog.sig_source_c(m, analog.GR_COS_WAVE, 19e3, 1, 0, 0)
        self.pilot_imag, self.pilot_level = blocks.complex_to_imag(1), blocks.multiply_const_ff(pilot_gain)
        self.x2, self.x3 = blocks.multiply_vcc(1), blocks.multiply_vcc(1)
        self.c38_imag, self.c57_imag = blocks.complex_to_imag(1), blocks.complex_to_imag(1)
        self.tx_diff_mix, self.rds_mix = blocks.multiply_vff(1), blocks.multiply_vff(1)
        self.rds_level = blocks.multiply_const_ff(rds_gain)
        self.rds_encoder = rds.encoder(0, 14, True, ps, 89.8e6, True, False, 13, 3, 0, 'SDR LAB')
        self.diff_enc = digital.diff_encoder_bb(2, digital.DIFF_DIFFERENTIAL)
        self.manchester_map = digital.map_bb([1, 2])
        self.unpack = blocks.unpack_k_bits_bb(2)
        self.to_symbols = digital.chunks_to_symbols_bf([-1, 1], 1)
        self.rds_rrc = grf.interp_fir_filter_fff(160, firdes.root_raised_cosine(111, m, 2375, 1, 160 * 11))
        self.mpx_sum = blocks.add_vff(1)
        self.fm_mod = analog.frequency_modulator_fc(2 * math.pi * DEV / m)
        if out_rate == SAMP:
            self.resamp = grf.rational_resampler_ccc(interpolation=120, decimation=19, taps=[], fractional_bw=0)
        else:
            assert out_rate == QR
            self.resamp = grf.rational_resampler_ccc(interpolation=12, decimation=19, taps=[], fractional_bw=0)
        self.offset = blocks.rotator_cc(2 * math.pi * offset / out_rate, False)
        c = self.connect
        c(self.left, (self.sum_LR, 0)); c(self.right, (self.sum_LR, 1))
        c(self.left, (self.diff_LR, 0)); c(self.right, (self.diff_LR, 1))
        c(self.sum_LR, self.sum_lpf, (self.mpx_sum, 3))
        c(self.diff_LR, self.diff_lpf, (self.tx_diff_mix, 1))
        c(self.pilot_osc, self.pilot_imag, self.pilot_level, (self.mpx_sum, 1))
        c(self.pilot_osc, (self.x2, 0)); c(self.pilot_osc, (self.x2, 1))
        c(self.x2, self.c38_imag, (self.tx_diff_mix, 0)); c(self.tx_diff_mix, (self.mpx_sum, 2))
        c(self.pilot_osc, (self.x3, 0)); c(self.x2, (self.x3, 1))
        c(self.x3, self.c57_imag, self.rds_level, (self.rds_mix, 1))
        c(self.rds_encoder, self.diff_enc, self.manchester_map, self.unpack, self.to_symbols, self.rds_rrc,
          (self.rds_mix, 0))
        c(self.rds_mix, (self.mpx_sum, 0))
        c(self.mpx_sum, self.fm_mod, self.resamp, self.offset, self)


# ---------------------------------------------------------------- RX (lab02_stereo_rds_rx.grc without the Pluto and GUI)
class StereoRdsRx:
    """Adds the handed-out receiver to top block tb, fed from block src (complex, rate in_rate)."""

    def __init__(self, tb, src, in_rate=SAMP, f_off=F_OFF, tau=50e-6, lr_gain=-2.1, stereo=1, delay=DELAY,
                 keep_mpx=True, keep_rds_syms=True):
        if in_rate == SAMP:
            self.chan = grf.freq_xlating_fir_filter_ccc(10, firdes.low_pass(1, SAMP, 100e3, 20e3), f_off, SAMP)
            tb.connect(src, self.chan)
            det_in = self.chan
        else:
            det_in = src
        self.quad = analog.quadrature_demod_cf(QR / (2 * math.pi * DEV))
        self.pilot_bpf = grf.fir_filter_fcc(1, PILOT_TAPS)
        self.pilot_pll = analog.pll_refout_cc(0.001, 2 * math.pi * 19020 / QR, 2 * math.pi * 18980 / QR)
        self.pilot_x2 = blocks.multiply_vcc(1)
        self.c38 = blocks.complex_to_imag(1)
        self.mpx_delay = blocks.delay(gr.sizeof_float, delay)
        self.diff_mix = blocks.multiply_vff(1)
        self.sum_filter = grf.fir_filter_fff(5, firdes.low_pass(1.0, QR, 15e3, 2e3))
        self.diff_filter = grf.fir_filter_fff(5, firdes.low_pass(lr_gain * stereo, QR, 15e3, 2e3))
        self.left_add, self.right_sub = blocks.add_vff(1), blocks.sub_ff(1)
        self.deemph_L, self.deemph_R = analog.fm_deemph(fs=AR, tau=tau), analog.fm_deemph(fs=AR, tau=tau)
        # RDS branch
        self.rds_xlate = grf.freq_xlating_fir_filter_fcc(10, firdes.low_pass(1.0, QR, 7.5e3, 5e3), 57e3, QR)
        self.rds_resamp = grf.rational_resampler_ccc(interpolation=19, decimation=24, taps=[], fractional_bw=0)
        self.rds_matched = grf.fir_filter_ccc(1, RRC_MAN)
        self.rds_agc = analog.agc_cc(2e-3, 0.585, 53)
        self.rds_agc.set_max_gain(1000)
        self.rds_sync = digital.symbol_sync_cc(digital.TED_ZERO_CROSSING, 16, 0.01, 1.0, 1.0, 0.1, 1,
                                               digital.constellation_bpsk().base(), digital.IR_MMSE_8TAP, 128, [])
        self.rds_bpsk = digital.constellation_receiver_cb(digital.constellation_bpsk().base(), 2 * math.pi / 100,
                                                          -0.002, 0.002)
        self.diff_dec = digital.diff_decoder_bb(2, digital.DIFF_DIFFERENTIAL)
        self.rds_decoder = rds.decoder(False, False)
        self.rds_parser = rds.parser(False, False, 0)
        self.dbg_groups, self.dbg_parser = blocks.message_debug(), blocks.message_debug()
        self.snk_L, self.snk_R = blocks.vector_sink_f(), blocks.vector_sink_f()
        self.snk_sum = blocks.vector_sink_f()
        c = tb.connect
        c(det_in, self.quad)
        c(self.quad, self.mpx_delay); c(self.quad, self.pilot_bpf, self.pilot_pll)
        c(self.pilot_pll, (self.pilot_x2, 0)); c(self.pilot_pll, (self.pilot_x2, 1))
        c(self.pilot_x2, self.c38, (self.diff_mix, 1)); c(self.mpx_delay, (self.diff_mix, 0))
        c(self.mpx_delay, self.sum_filter); c(self.diff_mix, self.diff_filter)
        c(self.sum_filter, (self.left_add, 0)); c(self.diff_filter, (self.left_add, 1))
        c(self.sum_filter, (self.right_sub, 0)); c(self.diff_filter, (self.right_sub, 1))
        c(self.left_add, self.deemph_L, self.snk_L); c(self.right_sub, self.deemph_R, self.snk_R)
        self.sum_de = analog.fm_deemph(fs=AR, tau=tau)
        c(self.sum_filter, self.sum_de, self.snk_sum)
        c(self.quad, self.rds_xlate, self.rds_resamp, self.rds_matched, self.rds_agc, self.rds_sync, self.rds_bpsk,
          self.diff_dec, self.rds_decoder)
        for k in (1, 2, 3):
            c((self.rds_bpsk, k), blocks.null_sink(gr.sizeof_float))
        if keep_rds_syms:
            self.snk_sym = blocks.vector_sink_c()
            c((self.rds_bpsk, 4), self.snk_sym)
            self.snk_mf = blocks.vector_sink_c()
            c(self.rds_agc, self.snk_mf)
        else:
            c((self.rds_bpsk, 4), blocks.null_sink(gr.sizeof_gr_complex))
        if keep_mpx:
            self.snk_mpx = blocks.vector_sink_f()
            c(self.quad, self.snk_mpx)
        tb.msg_connect((self.rds_decoder, 'out'), (self.dbg_groups, 'store'))
        tb.msg_connect((self.rds_decoder, 'out'), (self.rds_parser, 'in'))
        tb.msg_connect((self.rds_parser, 'out'), (self.dbg_parser, 'store'))

    def groups(self):
        out = []
        for i in range(self.dbg_groups.num_messages()):
            msg = self.dbg_groups.get_message(i)
            v = pmt.cdr(msg) if pmt.is_pair(msg) else msg
            b = bytes(pmt.u8vector_elements(v))
            out.append([b[2 * k] << 8 | b[2 * k + 1] for k in range(4)])
        return out

    def parser_msgs(self):
        out = []
        for i in range(self.dbg_parser.num_messages()):
            msg = self.dbg_parser.get_message(i)
            try:
                out.append((pmt.to_long(pmt.tuple_ref(msg, 0)), pmt.symbol_to_string(pmt.tuple_ref(msg, 1))))
            except Exception:
                out.append((-1, str(msg)))
        return out


def run_link(dur, cnr_db=None, tx_kw=None, rx_kw=None, rate=SAMP, seed=1, bt=256e3):
    """TX -> (AWGN at CNR in bt) -> RX for dur seconds.  Returns the RX object (sinks filled)."""
    tb = gr.top_block()
    tx = StereoRdsTx(out_rate=rate, offset=F_OFF if rate == SAMP else 0, **(tx_kw or {}))
    head = blocks.head(gr.sizeof_gr_complex, int(dur * rate))
    tb.connect(tx, head)
    src = head
    if cnr_db is not None:
        sigma2 = rate / (bt * 10 ** (cnr_db / 10))      # carrier power 1
        noise = analog.noise_source_c(analog.GR_GAUSSIAN, math.sqrt(sigma2), seed)
        add = blocks.add_vcc(1)
        tb.connect(head, (add, 0)); tb.connect(noise, (add, 1))
        src = add
    rx = StereoRdsRx(tb, src, in_rate=rate, f_off=F_OFF if rate == SAMP else 0, **(rx_kw or {}))
    tb.run()
    return rx


# ---------------------------------------------------------------- analysis helpers
def tone_amp(y, fs, f0, skip=0.25):
    y = np.asarray(y[int(skip * fs):], float)
    t = np.arange(len(y)) / fs
    return 2 * np.abs(np.mean(y * np.exp(-2j * np.pi * f0 * t)))


def sinad(y, fs, f0, lo=30.0, hi=15e3, skip=0.25):
    y = np.asarray(y[int(skip * fs):], float)
    y = y - y.mean()
    f, P = signal.welch(y, fs, window="blackmanharris", nperseg=8192)
    df = f[1] - f[0]
    band = (f >= lo) & (f <= hi)
    tone = np.abs(f - f0) <= 4 * df
    return 10 * np.log10(P[tone].sum() / P[band & ~tone].sum())


def psd(y, fs, nper=16384):
    return signal.welch(np.asarray(y, float), fs, window="blackmanharris", nperseg=nper)


def group_info(groups):
    types = [((g[1] >> 12) & 0xF, "B" if (g[1] >> 11) & 1 else "A") for g in groups]
    pis = sorted(set(g[0] for g in groups))
    ps = [None] * 8
    full_at = None
    for i, g in enumerate(groups):
        if (g[1] >> 12) & 0xF == 0:
            seg = g[1] & 0x3
            ps[2 * seg] = chr((g[3] >> 8) & 0xFF)
            ps[2 * seg + 1] = chr(g[3] & 0xFF)
            if full_at is None and all(c is not None for c in ps):
                full_at = i
    return types, pis, "".join(c or "_" for c in ps), full_at


# ================================================================ 1. noise-free full chain at 2.4 MS/s
print("1) noise-free TX -> RX at 2.4 MS/s ...", flush=True)
DUR = 6.0
rx0 = run_link(DUR)
mpx = np.array(rx0.snk_mpx.data())
L0, R0, S0 = np.array(rx0.snk_L.data()), np.array(rx0.snk_R.data()), np.array(rx0.snk_sum.data())
groups0 = rx0.groups()
types0, pis0, ps0, full_at0 = group_info(groups0)
pmsgs = rx0.parser_msgs()
print("   groups:", len(groups0), "PI:", [hex(p) for p in pis0], "PS:", ps0, "full at group", full_at0)
print("   parser:", pmsgs[:12])

mm = mpx[int(0.3 * QR):]
lines = {}
for name, f0 in [("L+R 1 kHz", 1e3), ("pilot 19 kHz", 19e3), ("L-R 37 kHz", 37e3), ("L-R 38 kHz (carrier)", 38e3),
                 ("L-R 39 kHz", 39e3)]:
    lines[name] = tone_amp(mm, QR, f0, skip=0)
fR, PR = psd(mm, QR)
df = fR[1] - fR[0]
rds_pow = PR[(fR > 54e3) & (fR < 60e3)].sum() * df
rds_rms = math.sqrt(rds_pow)
bb, ab = signal.butter(6, [54.6e3, 59.4e3], "bandpass", fs=QR)
rds_env = np.abs(signal.hilbert(signal.filtfilt(bb, ab, mm)))
R["mpx_rds_peak"] = float(np.percentile(rds_env, 99.9))
print("   RDS peak (99.9 %%) %.4f -> %.2f kHz" % (R["mpx_rds_peak"], R["mpx_rds_peak"] * 75))
R["mpx"] = dict(lines={k: float(v) for k, v in lines.items()},
                lines_db_re_full_dev={k: float(20 * np.log10(v)) for k, v in lines.items()},
                rds_rms=rds_rms, rds_rms_dev_khz=rds_rms * DEV / 1e3,
                peak_abs=float(np.max(np.abs(mm))), peak_dev_khz=float(np.max(np.abs(mm)) * DEV / 1e3))
print("   MPX lines:", {k: round(v, 4) for k, v in lines.items()}, "RDS rms dev %.2f kHz" % (rds_rms * 75))

aL, aR, aS = tone_amp(L0, AR, 1e3), tone_amp(R0, AR, 1e3), tone_amp(S0, AR, 1e3)
R["stereo_default"] = dict(L_amp=aL, R_amp=aR, sum_amp=aS, separation_db=float(20 * np.log10(aL / aR)),
                           L_sinad_db=float(sinad(L0, AR, 1e3)))
types_count = {}
for t in types0:
    types_count["%d%s" % t] = types_count.get("%d%s" % t, 0) + 1
R["rds_default"] = dict(groups=len(groups0), dur_s=DUR, groups_per_s_nominal=1187.5 / 104,
                        group_types=types_count, pi=[("0x%04X" % p) for p in pis0], ps=ps0,
                        full_ps_after_groups=full_at0, parser=pmsgs[:40])
print("   stereo: sep %.1f dB  L SINAD %.1f dB" % (R["stereo_default"]["separation_db"], R["stereo_default"]["L_sinad_db"]))

# ================================================================ 2. stereo decoder variants on the saved MPX
print("2) stereo separation: phase error, Delay error, L-R gain ...", flush=True)


def stereo_decode(mpx_in, delay=DELAY, lr_gain=-2.1, phase_deg=0.0):
    tb = gr.top_block()
    src = blocks.vector_source_f(mpx_in.astype(np.float32).tolist(), False)
    bpf = grf.fir_filter_fcc(1, PILOT_TAPS)
    pll = analog.pll_refout_cc(0.001, 2 * math.pi * 19020 / QR, 2 * math.pi * 18980 / QR)
    x2 = blocks.multiply_vcc(1)
    rot = blocks.multiply_const_cc(complex(np.exp(1j * np.deg2rad(phase_deg))))
    c38 = blocks.complex_to_imag(1)
    dl = blocks.delay(gr.sizeof_float, delay)
    mix = blocks.multiply_vff(1)
    sf = grf.fir_filter_fff(5, firdes.low_pass(1.0, QR, 15e3, 2e3))
    dfl = grf.fir_filter_fff(5, firdes.low_pass(lr_gain, QR, 15e3, 2e3))
    la, rs = blocks.add_vff(1), blocks.sub_ff(1)
    sL, sR = blocks.vector_sink_f(), blocks.vector_sink_f()
    c = tb.connect
    c(src, bpf, pll); c(pll, (x2, 0)); c(pll, (x2, 1)); c(x2, rot, c38, (mix, 1))
    c(src, dl, (mix, 0)); c(dl, sf); c(mix, dfl)
    c(sf, (la, 0)); c(dfl, (la, 1)); c(sf, (rs, 0)); c(dfl, (rs, 1))
    c(la, sL); c(rs, sR)
    tb.run()
    return np.array(sL.data()), np.array(sR.data())


def sep_db(mpx_in, **kw):
    Lx, Rx = stereo_decode(mpx_in, **kw)
    return float(20 * np.log10(tone_amp(Lx, AR, 1e3) / max(tone_amp(Rx, AR, 1e3), 1e-12)))


mpx_short = mpx[: int(2.0 * QR)]
phases = [0, 2.5, 5, 10, 20, 30, 45, 57, 90]
sep_phase = {p: sep_db(mpx_short, phase_deg=p) for p in phases}


def theory_sep(p):
    c = np.cos(np.deg2rad(p))
    return 20 * np.log10((1 + c) / np.maximum(1 - c, 1e-15))


delays = [-3, -2, -1, 0, 1, 2, 3]
sep_delay = {d: sep_db(mpx_short, delay=DELAY + d) for d in delays}
gains = [round(float(g), 2) for g in np.arange(-3.0, -0.99, 0.05)]
sep_gain = {g: sep_db(mpx_short, lr_gain=g) for g in gains}
g_best = max(sep_gain, key=sep_gain.get)
R["separation"] = dict(delay_nominal=DELAY, n_pilot_taps=N_PILOT,
                       vs_phase_deg={str(k): v for k, v in sep_phase.items()},
                       theory_vs_phase_deg={str(k): (float(theory_sep(k)) if k else None) for k in phases},
                       vs_delay_error={str(k): v for k, v in sep_delay.items()},
                       phase_per_sample_38k_deg=360 * 38e3 / QR,
                       vs_lr_gain={str(k): v for k, v in sep_gain.items()}, best_lr_gain=g_best,
                       best_sep_db=sep_gain[g_best])
print("   phase:", {k: round(v, 1) for k, v in sep_phase.items()})
print("   delay:", {k: round(v, 1) for k, v in sep_delay.items()})
print("   best lr_gain %.2f -> %.1f dB (at -2.1: %.1f dB, -2.0: %.1f dB)" % (g_best, sep_gain[g_best], sep_gain[-2.1],
                                                                          sep_gain[-2.0]))

# ================================================================ 3. de-emphasis
print("3) FM Deemphasis ...", flush=True)


def deemph_resp(tau, fs=AR, n=1 << 15):
    imp = np.zeros(n, np.float32); imp[0] = 1
    tb = gr.top_block()
    s = blocks.vector_source_f(imp.tolist(), False); d = analog.fm_deemph(fs=fs, tau=tau); k = blocks.vector_sink_f()
    tb.connect(s, d, k); tb.run()
    H = np.fft.rfft(np.array(k.data()))
    return np.fft.rfftfreq(n, 1 / fs), 20 * np.log10(np.abs(H) + 1e-15)


de = {}
fz = None
for tau in (50e-6, 75e-6):
    fz, Hg = deemph_resp(tau)
    f1 = 1 / (2 * math.pi * tau)
    Ha = -10 * np.log10(1 + (fz / f1) ** 2)
    at = lambda H, f0: float(np.interp(f0, fz, H))
    de[tau] = dict(f1=f1, gr_db=Hg, an_db=Ha, gr_1k=at(Hg, 1e3), an_1k=at(Ha, 1e3),
                   gr_10k=at(Hg, 10e3), an_10k=at(Ha, 10e3), gr_15k=at(Hg, 15e3), an_15k=at(Ha, 15e3))
mis = 10 * np.log10(1 + (fz / de[50e-6]["f1"]) ** 2) - 10 * np.log10(1 + (fz / de[75e-6]["f1"]) ** 2)
mis_gr = de[75e-6]["gr_db"] - de[50e-6]["gr_db"]
R["deemphasis"] = {("%dus" % round(t * 1e6)): {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}
                   for t, d in de.items()}
R["deemphasis"]["mismatch_tx50_rx75"] = {("at_%dk" % k): float(np.interp(k * 1e3, fz, mis)) for k in (1, 3, 5, 10, 15)}
R["deemphasis"]["mismatch_tx50_rx75_gr"] = {("at_%dk" % k): float(np.interp(k * 1e3, fz, mis_gr)) for k in (1, 3, 5, 10, 15)}
R["deemphasis"]["mismatch_asymptote_db"] = float(20 * np.log10(50 / 75))
print("   ", R["deemphasis"])

# ================================================================ 4. RDS details
print("4) RDS ...", flush=True)
sym = np.array(rx0.snk_sym.data())
mf = np.array(rx0.snk_mf.data())
exp_groups = DUR * 1187.5 / 104
sync_s = (exp_groups - len(groups0)) * 104 / 1187.5
R["rds_default"].update(symbols_out=int(len(sym)), bits_expected=int(DUR * 1187.5),
                        samples_per_bit_19k=19000 / 1187.5, group_ms=104 / 1187.5 * 1e3,
                        ps_min_s=4 * 104 / 1187.5, lost_groups=float(exp_groups - len(groups0)),
                        acquisition_s_est=sync_s)
if full_at0 is not None:
    R["rds_default"]["full_ps_time_s_est"] = sync_s + (full_at0 + 1) * 104 / 1187.5
print("   %d groups in %.0f s, %.2f lost (acquisition ~%.2f s), full PS after %s groups; types %s" %
      (len(groups0), DUR, exp_groups - len(groups0), sync_s, full_at0, types_count))

# ================================================================ 5. noise density at the detector output
print("5) detector-output noise density ...", flush=True)
rxn = run_link(2.0, cnr_db=20, tx_kw=dict(a_L=0.0, a_R=0.0, pilot_gain=0.0, rds_gain=0.0),
               rx_kw=dict(keep_rds_syms=False))
mpx_n = np.array(rxn.snk_mpx.data())[int(0.2 * QR):]
fN, PN = psd(mpx_n, QR, 8192)
pn = lambda f0, bw=1e3: float(np.mean(PN[(fN > f0 - bw / 2) & (fN < f0 + bw / 2)]))
nd = {str(int(f0 / 1e3)): pn(f0) for f0 in (1e3, 5e3, 10e3, 15e3, 19e3, 38e3, 57e3)}
R["noise_density"] = dict(cnr_db=20, psd_db={k: float(10 * np.log10(v)) for k, v in nd.items()},
                          diff_57_vs_1_db=float(10 * np.log10(nd["57"] / nd["1"])),
                          diff_38_vs_1_db=float(10 * np.log10(nd["38"] / nd["1"])),
                          theory_57_vs_1_db=float(20 * np.log10(57)))
print("   57k vs 1k: %.1f dB (theory %.1f)" % (R["noise_density"]["diff_57_vs_1_db"], 20 * np.log10(57)))

# ================================================================ 6. mono / stereo / RDS against CNR
print("6) CNR sweep ...", flush=True)
CNRS = [40, 35, 30, 27, 24, 22, 20, 19, 18, 17, 16, 15, 12, 10, 8, 6, 4, 2]
DUR_S = 20.0
ref = run_link(DUR_S, rx_kw=dict(keep_mpx=False, keep_rds_syms=False))
REF_GROUPS = len(ref.groups())
print("   noise-free reference: %d groups in %.0f s" % (REF_GROUPS, DUR_S))
R["rds_reference_20s"] = REF_GROUPS
sweep = []
for cnr in CNRS:
    t1 = time.time()
    r = run_link(DUR_S, cnr_db=cnr, seed=7 + cnr, rx_kw=dict(keep_mpx=False, keep_rds_syms=False))
    Lc, Rc, Sc = np.array(r.snk_L.data()), np.array(r.snk_R.data()), np.array(r.snk_sum.data())
    g = r.groups()
    _, _, psn, _ = group_info(g)
    expg = REF_GROUPS
    row = dict(cnr_db=cnr, mono_sinad=sinad(Sc, AR, 1e3), stereo_L_sinad=sinad(Lc, AR, 1e3),
               separation=float(20 * np.log10(tone_amp(Lc, AR, 1e3) / max(tone_amp(Rc, AR, 1e3), 1e-9))),
               rds_groups=len(g), rds_success=min(1.0, len(g) / expg), ps=psn)
    sweep.append(row)
    print("   CNR %4.1f dB: mono %.1f  stereo %.1f  sep %.1f  RDS %d groups (%s)  [%.0f s]" %
          (cnr, row["mono_sinad"], row["stereo_L_sinad"], row["separation"], len(g), psn, time.time() - t1), flush=True)
R["cnr_sweep"] = dict(bt_hz=256e3, dur_s=DUR_S, rows=sweep)

# ================================================================ figures
print("figures ...", flush=True)
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.4), gridspec_kw=dict(width_ratios=[2.2, 1]))
ax[0].plot(fR / 1e3, 10 * np.log10(2 * PR * df + 1e-20), color=C1, lw=.8)
for f0, lab in [(1, "L+R"), (19, "pilot"), (37, "L−R"), (57, "RDS")]:
    ax[0].annotate(lab, (f0, 4), ha="center", fontsize=7.5, color="#333")
for x0, x1, cc in [(0, 15, C1), (23, 53, C2), (54.6, 59.4, C3)]:
    ax[0].axvspan(x0, x1, color=cc, alpha=.07)
ax[0].set_xlim(0, 70); ax[0].set_ylim(-110, 12)
ax[0].set_xlabel("frequency (kHz)"); ax[0].set_ylabel("level (dB re full deviation)")
ax[0].set_title("Quadrature Demod output, TX defaults (L = 0.9·cos 1 kHz, R = 0, RDS 'TEAM-00')", fontsize=8.5)
names = ["L+R 1 kHz", "pilot 19 kHz", "L-R 37 kHz", "L-R 39 kHz"]
meas = [R["mpx"]["lines"][k] for k in names]
pred = [0.425 * 0.9, 0.1, 0.425 * 0.9 / 2, 0.425 * 0.9 / 2]
xx = np.arange(len(names))
ax[1].bar(xx - .18, pred, .36, color="#9fb7d4", label="predicted (TX constants)")
ax[1].bar(xx + .18, meas, .36, color=C1, label="simulated")
ax[1].set_xticks(xx); ax[1].set_xticklabels(["1k", "19k", "37k", "39k"])
ax[1].set_ylabel("amplitude (1 = 75 kHz)"); ax[1].legend(fontsize=7); ax[1].set_title("line amplitudes", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s2_fig1_mpx.png")); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.2))
pp = np.linspace(0.5, 90, 300)
ax[0].plot(pp, theory_sep(pp), color="#555", lw=1, label="20log[(1+cosφ)/(1−cosφ)]")
ax[0].plot([p for p in phases if p], [sep_phase[p] for p in phases if p], "o", color=C2, ms=4, label="simulated RX chain")
ax[0].axhline(sep_phase[0], color=C1, ls="--", lw=.8, label=f"φ = 0: {sep_phase[0]:.1f} dB")
ax[0].set_xlabel("38 kHz carrier phase error φ (deg)"); ax[0].set_ylabel("separation (dB)"); ax[0].legend(fontsize=6.5)
ax[1].plot(delays, [sep_delay[d] for d in delays], "o-", color=C4, ms=4)
for d in delays:
    ax[1].annotate(f"{sep_delay[d]:.1f}", (d, sep_delay[d]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5)
ax[1].set_xlabel(f"Delay error (samples; nominal {DELAY})"); ax[1].set_ylabel("separation (dB)")
ax[1].set_title("one sample = 57° of the 38 kHz carrier", fontsize=8)
ax[2].plot(list(sep_gain.keys()), list(sep_gain.values()), color=C3)
ax[2].axvline(-2.1, color="#888", ls=":", lw=.8)
ax[2].set_xlabel("L−R filter gain (lr_gain)"); ax[2].set_ylabel("separation (dB)")
ax[2].set_title(f"best {g_best:.2f} → {sep_gain[g_best]:.1f} dB (dotted: default −2.1)", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s2_fig2_separation.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.0))
for tau, cc in ((50e-6, C1), (75e-6, C2)):
    d = de[tau]
    ax.semilogx(fz[1:], d["an_db"][1:], color=cc, ls="--", lw=.9, label=f"RC {round(tau*1e6)} µs (f₁ = {d['f1']:.0f} Hz)")
    ax.semilogx(fz[1:], d["gr_db"][1:], color=cc, lw=1.3, label=f"GNU Radio FM Deemphasis {round(tau*1e6)} µs, 48 kHz")
ax.semilogx(fz[1:], -mis[1:], color=C4, lw=1.1, label="TX 50 µs, RX 75 µs (net)")
ax.axvline(10e3, color="#999", lw=.6, ls=":")
ax.set_xlim(100, 24e3); ax.set_ylim(-25, 2); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("dB"); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s2_fig3_deemphasis.png")); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.2))
s = sym[len(sym) // 3:]
ax[0].plot(s.real, s.imag, ".", ms=1.5, color=C3, alpha=.5)
ax[0].set_aspect("equal"); ax[0].set_xlim(-2, 2); ax[0].set_ylim(-2, 2)
ax[0].set_title(f"Constellation Receiver output — PI {', '.join(R['rds_default']['pi'])}, PS '{ps0}'", fontsize=8)
seg = mf[int(len(mf) * .5): int(len(mf) * .5) + 16 * 60]
seg = seg * np.exp(-1j * np.angle(np.mean(seg ** 2)) / 2)
seg = seg.real
for k in range(0, len(seg) - 32, 16):
    ax[1].plot(np.arange(32) / 16, seg[k:k + 32], color=C1, lw=.6, alpha=.6)
ax[1].set_xlabel("time (bits)"); ax[1].set_title("biphase matched-filter output at 19 kHz (16 samples per bit)", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s2_fig4_rds.png")); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.3))
ax[0].plot(fN / 1e3, 10 * np.log10(PN), color=C1, lw=.8, label="simulated, CNR 20 dB, unmodulated carrier")
ref = 10 * np.log10(nd["10"]) + 20 * np.log10(np.maximum(fN, 1) / 10e3)
ax[0].plot(fN / 1e3, ref, color=C4, ls="--", lw=.9, label="∝ f² (fitted at 10 kHz)")
for f0 in (1, 19, 38, 57):
    ax[0].axvline(f0, color="#bbb", lw=.5)
ax[0].set_xlim(0, 100); ax[0].set_ylim(10 * np.log10(nd["1"]) - 10, 10 * np.log10(PN.max()) + 5)
ax[0].set_xlabel("frequency (kHz)"); ax[0].set_ylabel("PSD (dB/Hz)"); ax[0].legend(fontsize=7)
ax[0].set_title(f"detector output noise: 57 kHz vs 1 kHz = {R['noise_density']['diff_57_vs_1_db']:.1f} dB", fontsize=8.5)
cn = [r["cnr_db"] for r in sweep]
ax[1].plot(cn, [r["mono_sinad"] for r in sweep], "o-", color=C1, ms=3.5, label="mono (L+R) SINAD")
ax[1].plot(cn, [r["stereo_L_sinad"] for r in sweep], "s-", color=C2, ms=3.5, label="stereo L SINAD")
ax[1].set_xlabel("CNR in 256 kHz (dB)"); ax[1].set_ylabel("SINAD (dB), 50 µs de-emphasis")
a2 = ax[1].twinx()
a2.plot(cn, [100 * r["rds_success"] for r in sweep], "^-", color=C3, ms=3.5, label="RDS groups received (%)")
a2.set_ylabel("RDS groups received (%)"); a2.set_ylim(-5, 110); a2.grid(False)
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
ax[1].set_title("mono, stereo and RDS against CNR (simulated)", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "s2_fig5_noise_cnr.png")); plt.close(fig)

R["filters"] = dict(pilot_bpf=N_PILOT, pilot_delay=DELAY, pilot_delay_ms=DELAY / QR * 1e3,
                    lr_lpf=len(firdes.low_pass(1.0, QR, 15e3, 2e3)), rds_xlate=len(firdes.low_pass(1.0, QR, 7.5e3, 5e3)),
                    chan=len(firdes.low_pass(1, SAMP, 100e3, 20e3)), rrc=len(RRC), rrc_manchester=len(RRC_MAN),
                    pll_max=2 * math.pi * 19020 / QR, pll_min=2 * math.pi * 18980 / QR,
                    pll_center=2 * math.pi * 19000 / QR, pll_bl_hz=1.06 * 0.001 * QR)
R["runtime_s"] = time.time() - T0
R["gnuradio"] = gr.version()


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


with open(os.path.join(OUT, "s2_sim_results.json"), "w") as fh:
    json.dump(clean(R), fh, indent=1)
print("done in %.0f s" % R["runtime_s"])
