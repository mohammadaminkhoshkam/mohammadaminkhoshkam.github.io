#!/usr/bin/env python3
"""
SDR Lab - FM radio session 2 (manual: Experiment 2, parts 6-9: WFM mono, stereo, RDS)
offline analysis of our raw I/Q files, screenshots and RDS counter logs.

Run from the session folder (lab03_part2):
    python analysis/fm2_lab_analysis.py

Inputs
    GRC_File_FM_2/*.cf32   240 kS/s complex64, recorded after the Frequency Xlating FIR Filter
                           90.0 / 88.0 MHz broadcast stations (part 6), 434 MHz cable link (parts 7-9)
    pic/tx70..tx85.txt     console lines of the RDS group counter for the level sweep (part 9)
    LAB dict below         numbers read in the lab (tables of the handout, screenshot markers)
Outputs
    analysis/figures/<name>.png and <name>_dark.png
    analysis/audio/*.wav   demodulated audio (48 kHz; stereo files are true L/R)
    analysis/results.json  every number quoted in the report
Needs numpy, scipy and matplotlib only. The stereo decoder is a sample-exact Python copy of the
handed-out GNU Radio receiver (pilot band-pass 579 taps, pll_refout_cc, Delay 289, L-R filter
with lr_gain), so the live readings can be replayed offline on the same input.
"""
import glob
import json
import math
import os
import re

import numpy as np
from scipy import signal
from scipy.io import wavfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'GRC_File_FM_2')
PIC = os.path.join(ROOT, 'pic')
FIG = os.path.join(ROOT, 'analysis', 'figures')
AUD = os.path.join(ROOT, 'analysis', 'audio')
os.makedirs(FIG, exist_ok=True)
os.makedirs(AUD, exist_ok=True)

FQ = 240e3            # recording / detector rate
FA = 48e3             # audio rate
DEV = 75e3            # Quadrature Demod gain fq/(2*pi*75k): 1.0 == 75 kHz
NAME = re.compile(r'(?P<team>.+?)_lab(?P<lab>\d+)_(?P<fc>\d+)_(?P<fs>\d+)_(?P<gain>[\d.]+)_'
                  r'(?P<stamp>\d{8}T\d{6})(?:[_ -]*(?P<tag>.+?))?\.cf32$')

# ------------------------------------------------------------------ numbers read in the lab
LAB = dict(
    # Table 5 (station 90.0 MHz, gain 49.6 dB), live MPX display (complex sink, FFT 4096)
    t5=dict(sum_edge_khz=11, sum_db=-78.26, pilot_khz=19, pilot_db=-38.34, lr='not observed', lr_db=-65.30,
            rds_khz=57, rds_width_khz=4.5, rds_db=-67, n17_db=-73.88, n65_db=-63.56),
    # Table 6 (cable link, tone 1 kHz left unless stated): (left dB, right dB, separation dB)
    t6={'lr_gain -2.1, correct delay': (-17.57, -67.01, 49.44),
        'tone in right only (2.5 kHz)': (-66.83, -17.77, -49.06),
        'lr_gain -2.0': (-17.32, -51.26, 33.94),
        'best lr_gain = -2.1': (-17.42, -66.61, 49.19),
        'delay +1 sample': (-19.88, -30.83, 10.95),
        'delay +2 samples': (-28.11, -21.05, -7.06),
        'delay +3 samples': (-67.61, -17.77, -49.84),
        'pilot_gain 0': (-23.44, -23.66, 0.22)},
    # extra lr_gain points read from the screenshots lr_gain_-19.png and lr_gain_-2.4.png
    # (right-channel marker / peak read on the grid; left peak read on the grid)
    lr_extra={-1.9: (-17.9, -45.41), -2.4: (-17.4, -40.0)},
    # Table 7 (RDS vs level): tx_atten -> (P_on dBFS, groups/5 s written in the table, name ok, audio)
    t7={70: (-49.38, 58, 'TEAM-02', 'stereo ok'), 75: (-54.36, 56, 'TEAM-02', 'stereo ok'),
        80: (-59.23, 43, 'TEAM-02', 'stereo ok'), 85: (-62.63, 0, 'failed', 'mono ok, stereo noisier')},
    t7_screens={70: -49.39, 75: -54.37, 80: -59.26, 85: -64.06},   # channel power on tx70..tx85.png
    P_off_table=-117.74,
    s1_P_off_434_g207=-88.9, s1_chan_bw=16e3,   # session 1: cable link, transmitter off, gain 20.7, 16 kHz channel
    rds_gain=0.027, ps='TEAM-02', pi='D302',
    prelab_rds={22: 1.0, 20: 0.975, 19: 0.95, 18: 0.75, 17: 0.59, 16: 0.175, 15: 0.08, 12: 0.0},  # CNR in 256 kHz
    prelab_sep_lr21=48.7, prelab_sep_d1=10.6,
)
R = {'lab': LAB}


def load(path, skip=0.2):
    d = NAME.match(os.path.basename(path)).groupdict()
    x = np.fromfile(path, np.complex64).astype(np.complex128)
    return x[int(skip * FQ):], dict(fc=float(d['fc']), gain=float(d['gain']), stamp=d['stamp'],
                                    tag=(d['tag'] or '').strip(), base=os.path.basename(path), n=len(x))


def disc(x):
    """Quadrature Demod, gain fq/(2*pi*75k): output 1.0 == 75 kHz."""
    return np.angle(x[1:] * np.conj(x[:-1])) * FQ / (2 * np.pi * DEV)


def psd_hz(y, nper=1 << 15):
    """One-sided PSD of a discriminator output in (Hz^2)/Hz (y in units of 75 kHz)."""
    f, P = signal.welch(y * DEV, FQ, nperseg=nper, window='hann')
    return f, P


def db(v):
    return 10 * np.log10(np.maximum(v, 1e-300))


# ------------------------------------------------------------------ GNU Radio receiver replica
def gr_hamming_ntaps(fs, tw):
    return int(53 * fs / (22 * tw)) | 1


def gr_low_pass(gain, fs, fc, tw):
    n = gr_hamming_ntaps(fs, tw)
    return gain * signal.firwin(n, fc, fs=fs, window='hamming')


def gr_complex_band_pass(fs, lo, hi, tw):
    n = gr_hamming_ntaps(fs, tw)                       # 579 taps for 240k / 1000 Hz
    m = (n - 1) / 2
    k = np.arange(n) - m
    lp = signal.firwin(n, (hi - lo) / 2, fs=fs, window='hamming')
    return lp * np.exp(2j * np.pi * (hi + lo) / 2 * k / fs)


PILOT_TAPS = gr_complex_band_pass(FQ, 18980, 19020, 1000)
DELAY0 = (len(PILOT_TAPS) - 1) // 2                     # 289
LP15 = gr_low_pass(1.0, FQ, 15e3, 2e3)


def pll_refout(z, bw=0.001, fmax=2 * math.pi * 19020 / FQ, fmin=2 * math.pi * 18980 / FQ):
    """gr::analog::pll_refout_cc (control_loop, zeta = 1/sqrt(2)); returns exp(j*phase)."""
    d = math.sqrt(2) / 2
    den = 1 + 2 * d * bw + bw * bw
    alpha, beta = 4 * d * bw / den, 4 * bw * bw / den
    ph = fr = 0.0
    ang = np.angle(z).tolist()
    out_ph = [0.0] * len(ang)
    frs = [0.0] * len(ang)
    tp = 2 * math.pi
    pi = math.pi
    for i, a in enumerate(ang):
        out_ph[i] = ph
        e = (a - ph + pi) % tp - pi
        fr += beta * e
        ph = (ph + fr + alpha * e + pi) % tp - pi
        if fr > fmax:
            fr = fmax
        elif fr < fmin:
            fr = fmin
        frs[i] = fr
    pll_refout.track = np.array(frs) * FQ / (2 * math.pi)
    return np.exp(1j * np.array(out_ph)), fr


def stereo_front(x):
    """Discriminator, pilot branch and regenerated 38 kHz carrier (computed once per file)."""
    mpx = disc(x)
    z = signal.lfilter(PILOT_TAPS, 1, mpx)
    ref, fr_end = pll_refout(z)
    c38 = np.imag(ref * ref)
    stereo_front.track = pll_refout.track
    return mpx, c38, fr_end * FQ / (2 * math.pi), ref


def stereo_back(mpx, c38, lr_gain=-2.1, delay=DELAY0, stereo=1, tau=50e-6, deemph=False):
    md = np.concatenate([np.zeros(delay), mpx[:len(mpx) - delay]])
    s = signal.lfilter(LP15, 1, md)[::5]
    dlt = signal.lfilter(LP15 * lr_gain * stereo, 1, md * c38)[::5]
    L, Rr = s + dlt, s - dlt
    if deemph:
        p = math.exp(-1 / (FA * tau))
        L, Rr = signal.lfilter([1 - p], [1, -p], L), signal.lfilter([1 - p], [1, -p], Rr)
    k = int(0.6 * FA)                                   # skip filter / PLL start-up
    return L[k:], Rr[k:], s[k:], dlt[k:]


def tone_db(a, f0, fs=FA):
    """Level of a tone in dB re full deviation (peak amplitude 1.0 == 0 dB), Blackman-Harris FFT."""
    n = len(a)
    w = signal.windows.blackmanharris(n)
    X = np.fft.rfft(a * w)
    f = np.fft.rfftfreq(n, 1 / fs)
    s = np.abs(f - f0) < 6 * fs / n
    A2 = 4 * np.sum(np.abs(X[s]) ** 2) / (n * np.sum(w ** 2))
    return 10 * np.log10(A2 + 1e-30)


def sep_db(L, Rr, f0):
    return tone_db(L, f0) - tone_db(Rr, f0)


def sep_theory(k):
    k = np.asarray(k, float)
    return 20 * np.log10(np.abs((1 + k) / (1 - k + 1e-12)))


def wav(name, a, stereo=None):
    k = int(0.1 * FA)
    if stereo is None:
        y = a[k:]
    else:
        y = np.stack([a[k:], stereo[k:]], axis=1)
    y = 0.9 * y / (np.max(np.abs(y)) + 1e-12)
    wavfile.write(os.path.join(AUD, name), int(FA), (y * 32767).astype(np.int16))


files = {os.path.basename(p): p for p in glob.glob(os.path.join(RAW, '*.cf32'))}
info = []
for b, p in sorted(files.items()):
    m = NAME.match(b).groupdict()
    n = os.path.getsize(p) // 8
    info.append(dict(file=b, fc_MHz=float(m['fc']) / 1e6, gain=float(m['gain']), stamp=m['stamp'],
                     tag=(m['tag'] or '').strip(), dur_s=round(n / FQ, 2)))
R['files'] = info


def find(fc, gain=None, stamp=None):
    for b, p in files.items():
        m = NAME.match(b).groupdict()
        if float(m['fc']) == fc and (gain is None or float(m['gain']) == gain) and (stamp is None or stamp in m['stamp']):
            return p
    raise KeyError((fc, gain, stamp))


# ================================================================== 1. calibration of the CNR estimator
# Above threshold the discriminator output noise is S_f(f) = f^2 N0 / (2 A^2) (two-sided, Hz^2/Hz), so the
# CNR in a bandwidth B is A^2/(N0 B) = f^2 / (2 S_f B). Checked on a synthetic MPX through the channel filter.
def cnr_from_mpx(y, a=16e3, b=36e3, B=200e3):
    f, P = psd_hz(y)
    m = (f > a) & (f < b)
    ratio = np.median(P[m] / 2 / f[m] ** 2)               # two-sided S_f / f^2
    return 10 * np.log10(1 / (2 * ratio * B))


rng = np.random.default_rng(1)
tt = np.arange(int(2.0 * FQ)) / FQ
msg = 0.38 * np.cos(2 * np.pi * 1e3 * tt) + 0.1 * np.sin(2 * np.pi * 19e3 * tt) + \
    0.37 * np.cos(2 * np.pi * 1e3 * tt) * np.sin(2 * np.pi * 38e3 * tt)
xs = np.exp(1j * 2 * np.pi * DEV * np.cumsum(msg) / FQ)
chan = signal.firwin(229, 100e3, fs=FQ)
nz0 = (rng.standard_normal(len(xs)) + 1j * rng.standard_normal(len(xs))) / math.sqrt(2)
nz0 = signal.lfilter(chan, 1, nz0)
cal = []
for cnr_true in (40, 30, 25, 20):
    nz = nz0 * math.sqrt(10 ** (-cnr_true / 10) / np.mean(np.abs(nz0) ** 2))
    cal.append((cnr_true, round(cnr_from_mpx(disc(xs + nz)), 2)))
R['cnr_estimator_calibration'] = cal
cal_bias = float(np.mean([e - t for t, e in cal]))
R['cnr_estimator_bias_db'] = round(cal_bias, 2)

# ================================================================== 2. stations (part 6)
st = {}
for fc, key in ((90.0e6, 's90'), (88.0e6, 's88')):
    x, meta = load(find(fc))
    y = disc(x)
    Pch = float(np.mean(np.abs(x) ** 2))
    f, P = psd_hz(y, 1 << 14)
    Pdb = db(P / DEV ** 2)                                       # dB re (75 kHz)^2 per Hz
    n = len(y)
    w = np.hanning(n)
    nfft = 1 << int(math.ceil(math.log2(n)) + 2)
    Y = np.abs(np.fft.rfft(y * w, nfft))
    fy = np.fft.rfftfreq(nfft, 1 / FQ)
    s = (fy > 18900) & (fy < 19100)
    i = np.argmax(Y[s]) + np.where(s)[0][0]
    a_, b_, c_ = np.log(Y[i - 1:i + 2])
    fp = fy[i] + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) * (fy[1] - fy[0])
    res = FQ / n

    def band_pow(f0, hb, ff=f, PP=P):
        m = (ff > f0 - hb) & (ff < f0 + hb)
        return np.sum(PP[m]) * (ff[1] - ff[0]) / DEV ** 2 * 2     # (peak amplitude)^2 of a sine = 2 * power
    pil = 10 * np.log10(band_pow(19e3, 60))

    def floor(a, b):
        m = (f > a) & (f < b)
        return float(np.median(Pdb[m]))
    n17, n65 = floor(16.2e3, 18.4e3), floor(63e3, 67e3)
    lr_excess = floor(24e3, 36e3) - (n17 + 20 * np.log10(30 / 17.3))
    m = (f > 50e3) & (f < 64e3)
    fl = np.interp(f[m], [51.5e3, 62.5e3], [floor(50e3, 53e3), floor(61e3, 64e3)])
    sm = np.convolve(Pdb[m] - fl, np.ones(9) / 9, 'same')
    hi = f[m][sm > 3]
    hi = hi[(hi > 53e3) & (hi < 61e3)]
    rds_w = float(hi.max() - hi.min()) if len(hi) > 2 else float('nan')
    wts = np.maximum(10 ** (sm / 10) - 1, 0)
    rds_c = float(np.sum(f[m] * wts) / np.sum(wts))
    m2 = (f > 2e3) & (f < 17.5e3)
    above = f[m2][np.convolve(Pdb[m2], np.ones(9) / 9, 'same') > n17 + 6]
    edge = float(above.max()) if len(above) else float('nan')
    cnr = cnr_from_mpx(y) - cal_bias
    st[key] = dict(file=meta['base'], gain=meta['gain'], dur_s=round(len(x) / FQ, 2), P_ch_dBFS=round(db(Pch), 2),
                   pilot_hz=round(fp, 3), pilot_res_hz=round(res, 3), pilot_db_re_full_dev=round(pil, 2),
                   pilot_dev_khz=round(75 * 10 ** (pil / 20), 2), noise17_db=round(n17, 2), noise65_db=round(n65, 2),
                   noise_rise_db=round(n65 - n17, 2), f2_rise_db=round(20 * np.log10(65 / 17.3), 2),
                   lr_band_excess_db=round(float(lr_excess), 2), rds_center_khz=round(rds_c / 1e3, 2),
                   rds_width_khz=round(rds_w / 1e3, 2), rds_peak_over_floor_db=round(float(np.max(sm)), 1),
                   sum_edge_khz=round(edge / 1e3, 2), cnr200_db=round(float(cnr), 1))
    st[key]['_psd'] = (f, Pdb)
    st[key]['_y'] = y
    st[key]['_x'] = x
R['stations'] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in st.items()}

f90, P90 = st['s90']['_psd']
m = ((f90 > 16.2e3) & (f90 < 18.5e3)) | ((f90 > 24e3) & (f90 < 52e3)) | ((f90 > 62e3) & (f90 < 70e3))
R['stations']['s90']['noise_slope_db_per_decade'] = round(float(np.polyfit(np.log10(f90[m]), P90[m], 1)[0]), 1)
m = (f90 > 16.2e3) & (f90 < 52e3) & ~((f90 > 18.5e3) & (f90 < 24e3))
R['stations']['s90']['noise_slope_16_52k'] = round(float(np.polyfit(np.log10(f90[m]), P90[m], 1)[0]), 1)
eps = -18.7e-6
R['pilot_expected_from_ppm_hz'] = round(19000 * (1 - eps), 3)

# ================================================================== 3. cable link: stereo separation (part 7)
cab = {}
x_l, meta_l = load(find(434.0e6, 27.1, '032443'))
mpx, c38, fr_end, ref_l = stereo_front(x_l)
trk_l = stereo_front.track
cab['left_file'] = meta_l['base']
cab['pll_end_freq_hz'] = round(fr_end, 3)
L, Rr, S_, D_ = stereo_back(mpx, c38, -2.1)
cab['tone_L_db'], cab['tone_R_db'] = round(tone_db(L, 1e3), 2), round(tone_db(Rr, 1e3), 2)
cab['sep_default'] = round(cab['tone_L_db'] - cab['tone_R_db'], 2)
gains = np.round(np.arange(-2.6, -1.59, 0.025), 3)
cab['sep_vs_lr_gain'] = {float(g): round(sep_db(*stereo_back(mpx, c38, g)[:2], 1e3), 2) for g in gains}
g_best = max(cab['sep_vs_lr_gain'], key=cab['sep_vs_lr_gain'].get)
cab['best_lr_gain_offline'] = g_best
cab['best_sep_offline'] = cab['sep_vs_lr_gain'][g_best]
cab['sep_vs_delay_err'] = {int(dn): round(sep_db(*stereo_back(mpx, c38, -2.1, DELAY0 + dn)[:2], 1e3), 2)
                           for dn in range(-3, 4)}
x_l2, _ = load(find(434.0e6, 27.1, '032001'))
mpx2, c382, _, _ = stereo_front(x_l2)
cab['sep_default_repeat'] = round(sep_db(*stereo_back(mpx2, c382, -2.1)[:2], 1e3), 2)
cab['cnr200_db'] = round(cnr_from_mpx(mpx) - cal_bias, 1)
cab['P_ch_dBFS'] = round(db(np.mean(np.abs(x_l) ** 2)), 2)

live_g = {-2.1: LAB['t6']['lr_gain -2.1, correct delay'][2], -2.0: LAB['t6']['lr_gain -2.0'][2]}
for g, (l, r) in LAB['lr_extra'].items():
    live_g[g] = round(l - r, 2)
cab['live_sep_vs_lr_gain'] = live_g
g0s = np.linspace(-2.2, -1.95, 2501)
err = [sum((min(float(sep_theory(g / g0)), 60) - s) ** 2 for g, s in live_g.items() if g != -2.1) for g0 in g0s]
cab['g0_fit_live'] = round(float(g0s[int(np.argmin(err))]), 4)
cab['g0_each_live'] = {}
for g, s in live_g.items():
    r_ = 10 ** (s / 20)
    cab['g0_each_live'][g] = [round(g / ((r_ - 1) / (r_ + 1)), 4), round(g / ((r_ + 1) / (r_ - 1)), 4)]
g0s_off = np.linspace(-2.25, -1.95, 3001)
off_pts = {g: s for g, s in cab['sep_vs_lr_gain'].items() if abs(g - g_best) > 0.07}
err = [sum((float(sep_theory(g / g0)) - s) ** 2 for g, s in off_pts.items()) for g0 in g0s_off]
cab['g0_fit_offline'] = round(float(g0s_off[int(np.argmin(err))]), 4)

phi = 360 * 38e3 / FQ
cab['deg_per_sample'] = phi
k_amp = 2.1 / abs(cab['g0_fit_live'])
cab['sep_delay_theory'] = {n: round(float(sep_theory(k_amp * math.cos(math.radians(phi * n)))), 2) for n in range(0, 4)}
cab['sep_delay_theory_k1'] = {n: round(float(sep_theory(math.cos(math.radians(phi * n)))), 2) for n in range(1, 4)}

x_p, meta_p = load(find(434.0e6, 34.2))
mpxp, c38p, fr_p, ref_p = stereo_front(x_p)
trk_p = stereo_front.track
Lp, Rp, Sp, Dp = stereo_back(mpxp, c38p, -2.1)
fpil, Ppil = psd_hz(mpxp, 1 << 15)
cab['pilot_off_file'] = meta_p['base']
cab['pilot_off_pilot_db'] = round(10 * np.log10(np.sum(Ppil[(fpil > 18.94e3) & (fpil < 19.06e3)]) * (fpil[1] - fpil[0]) * 2 / DEV ** 2), 1)
fpl, Ppl = psd_hz(mpx, 1 << 15)
cab['pilot_on_pilot_db'] = round(10 * np.log10(np.sum(Ppl[(fpl > 18.94e3) & (fpl < 19.06e3)]) * (fpl[1] - fpl[0]) * 2 / DEV ** 2), 1)
cab['pilot_off_tone_L'] = round(tone_db(Lp, 1e3), 2)
cab['pilot_off_tone_R'] = round(tone_db(Rp, 1e3), 2)
cab['pilot_off_sep'] = round(cab['pilot_off_tone_L'] - cab['pilot_off_tone_R'], 2)
cab['pilot_off_pll_end_freq_hz'] = round(fr_p, 2)
cab['pilot_off_drop_vs_stereo_L_db'] = round(cab['pilot_off_tone_L'] - cab['tone_L_db'], 2)
cab['pilot_off_cnr200_db'] = round(cnr_from_mpx(mpxp) - cal_bias, 1)
cab['pilot_off_P_ch_dBFS'] = round(db(np.mean(np.abs(x_p) ** 2)), 2)
inst_p = np.diff(np.unwrap(np.angle(ref_p))) * FQ / (2 * np.pi)
inst_l = np.diff(np.unwrap(np.angle(ref_l))) * FQ / (2 * np.pi)
avg_p = signal.lfilter(np.ones(2400) / 2400, 1, inst_p)[int(0.3 * FQ):]
cab['pilot_off_pll_freq_range_hz'] = [round(float(avg_p.min() - 19e3), 2), round(float(avg_p.max() - 19e3), 2)]
fcb, Pcb = psd_hz(mpx)
mcb = (fcb > 16.2e3) & (fcb < 52e3) & ~((fcb > 18.5e3) & (fcb < 24e3)) & ~((np.abs(fcb - 37e3) < 400) | (np.abs(fcb - 39e3) < 400))
cab['noise_slope_16_52k'] = round(float(np.polyfit(np.log10(fcb[mcb]), db(Pcb[mcb]), 1)[0]), 1)
cab['pilot_on_pll_freq_mean_hz'] = round(float(np.mean(trk_l[int(1 * FQ):]) - 19e3), 3)
cab['pilot_on_pll_freq_std_hz'] = round(float(np.std(trk_l[int(1 * FQ):])), 3)
cab['pilot_off_loop_freq_range_hz'] = [round(float(trk_p[int(0.3 * FQ):].min() - 19e3), 2), round(float(trk_p[int(0.3 * FQ):].max() - 19e3), 2)]
cab['pilot_off_loop_freq_std_hz'] = round(float(np.std(trk_p[int(0.3 * FQ):])), 2)
# the 38 kHz products of L-R are demodulated with a wandering carrier: L-R energy that leaves the 1 kHz bin
cab['pilot_off_delta_power_db'] = round(10 * np.log10(np.mean(Dp ** 2) * 2), 2)
R['cable'] = cab

nf = dict(g27=round(cab['P_ch_dBFS'] - cab['cnr200_db'], 2),
          g34=round(cab['pilot_off_P_ch_dBFS'] - cab['pilot_off_cnr200_db'], 2),
          s1_g20_7=round(LAB['s1_P_off_434_g207'] + 10 * np.log10(200e3 / LAB['s1_chan_bw']), 2))
nf['mean'] = round(float(np.mean([nf['g27'], nf['g34'], nf['s1_g20_7']])), 2)
nf['spread'] = round(float(np.ptp([nf['g27'], nf['g34'], nf['s1_g20_7']])), 2)
R['noise_floor_dBFS_200k'] = nf

# ================================================================== 4. stereo noise penalty (question 5)
f1 = 1 / (2 * math.pi * 50e-6)
fa = np.linspace(1, 15e3, 15000)
Hd = 1 / (1 + (fa / f1) ** 2)
ns = np.trapezoid(fa ** 2, fa)
nd = np.trapezoid((38e3 - fa) ** 2 + (38e3 + fa) ** 2, fa) * (2.1 / 2) ** 2
ns_d = np.trapezoid(fa ** 2 * Hd, fa)
nd_d = np.trapezoid(((38e3 - fa) ** 2 + (38e3 + fa) ** 2) * Hd, fa) * (2.1 / 2) ** 2
pen = dict(no_deemph_db=round(10 * np.log10((ns + nd) / ns), 2), deemph50_db=round(10 * np.log10((ns_d + nd_d) / ns_d), 2))
x90 = st['s90']['_x']
mpx90, c3890, _, _ = stereo_front(x90)
L90, R90, S90, D90 = stereo_back(mpx90, c3890, -2.1)
p_delta = float(np.mean(D90 ** 2))
S17 = 10 ** (st['s90']['noise17_db'] / 10)
p_sigma = float(np.trapezoid(S17 * (fa / 17.3e3) ** 2, fa))
pen['station90_delta_noise_db'] = round(10 * np.log10(p_delta), 2)
pen['station90_sigma_noise_est_db'] = round(10 * np.log10(p_sigma), 2)
pen['station90_penalty_db'] = round(10 * np.log10((p_sigma + p_delta) / p_sigma), 2)
R['stereo_penalty'] = pen

# ================================================================== 5. RDS group error vs level (part 9)
logs = {}
for att in (70, 75, 80, 85):
    txt = open(os.path.join(PIC, 'tx%d.txt' % att), encoding='utf-8', errors='ignore').read()
    logs[att] = [int(v) for v in re.findall(r'(\d+)\s+groups in 5 s', txt)]
P_N = nf['mean']
rds = []
for att, (pon, n_tab, name_ok, audio) in LAB['t7'].items():
    g = logs[att]
    med = np.median(g[len(g) // 2:])
    k0 = 0
    if med > 5:
        while k0 < len(g) and g[k0] < 0.7 * med:
            k0 += 1
    else:
        k0 = 2
    steady = g[k0:]
    nbar = float(np.mean(steady))
    nsd = float(np.std(steady, ddof=1) / math.sqrt(len(steady)))

    def cnr_of(p):
        sig = 10 ** (p / 10) - 10 ** (P_N / 10)
        return 10 * np.log10(sig / 10 ** (P_N / 10))
    c = [cnr_of(pon), cnr_of(LAB['t7_screens'][att])]
    rds.append(dict(tx_atten=att, P_on_table=pon, P_on_screen=LAB['t7_screens'][att], cnr200=round(float(np.mean(c)), 2),
                    cnr_from_table=round(float(c[0]), 2), cnr_from_screen=round(float(c[1]), 2),
                    groups_table=n_tab, groups_log_steady=round(nbar, 2), groups_log_sem=round(nsd, 2),
                    n_lines=len(g), n_steady=len(steady), first_lines=g[:5],
                    ger_table=round(100 * max(0, 1 - n_tab / 57), 1), ger_log=round(100 * max(0, 1 - nbar / 57), 1),
                    name=name_ok, audio=audio))
R['rds'] = rds
R['rds_level_check'] = {r['tx_atten']: round(rds[0]['P_on_table'] - (r['tx_atten'] - 70), 2) for r in rds}
c_ = np.array([r['cnr200'] for r in rds])
e_ = np.array([r['ger_log'] for r in rds])
order = np.argsort(c_)
c50 = float(np.interp(50, e_[order][::-1], c_[order][::-1]))
R['rds_cnr50_200k'] = round(c50, 2)
R['rds_cnr50_256k'] = round(c50 - 10 * np.log10(256 / 200), 2)
pc = np.array(sorted(LAB['prelab_rds']))
pe = np.array([100 * (1 - LAB['prelab_rds'][k]) for k in pc])
R['prelab_cnr50_256k'] = round(float(np.interp(50, pe[::-1], pc[::-1])), 2)
R['prelab_cnr50_200k'] = round(R['prelab_cnr50_256k'] + 10 * np.log10(256 / 200), 2)
R['rds_cnr50_unc'] = round(math.sqrt((nf['spread'] / 2) ** 2 + 1.0 ** 2 + 0.5 ** 2), 1)
rds_dev_rms = 0.92e3
tone_dev = 0.425 * 75e3
n_rds = (59.4e3 ** 3 - 54.6e3 ** 3) / 3
n_mono = (15e3 ** 3) / 3
R['q8'] = dict(signal_ratio_db=round(10 * np.log10((tone_dev ** 2 / 2) / rds_dev_rms ** 2), 1),
               noise_ratio_db=round(10 * np.log10(n_rds / n_mono), 1))
R['q8']['snr_gap_db'] = round(R['q8']['signal_ratio_db'] + R['q8']['noise_ratio_db'], 1)

# ================================================================== 6. audio
a90 = signal.lfilter(LP15, 1, st['s90']['_y'])[::5]
p_ = math.exp(-1 / (FA * 50e-6))
wav('station90-mono.wav', signal.lfilter([1 - p_], [1, -p_], a90 - a90.mean())[:int(8 * FA)])
x88 = st['s88']['_x'][:int(12 * FQ)]
m88, c88, _, _ = stereo_front(x88)
L88, R88, _, _ = stereo_back(m88, c88, -2.1, deemph=True)
wav('station88-stereo.wav', L88[:int(10 * FA)], R88[:int(10 * FA)])
Ld, Rd, _, _ = stereo_back(mpx, c38, -2.1, deemph=True)
wav('cable-left-only-stereo.wav', Ld, Rd)
Ld3, Rd3, _, _ = stereo_back(mpx, c38, -2.1, DELAY0 + 3, deemph=True)
wav('cable-delay3-swapped.wav', Ld3, Rd3)
wav('cable-pilot-off.wav', *stereo_back(mpxp, c38p, -2.1, deemph=True)[:2])

# ================================================================== figures (same palette as the website)
THEMES = {
    '': dict(bg='#ffffff', fg='#121722', dim='#5a6476', grid='#dde2ea',
             c=['#0f7bdc', '#d64545', '#00a88f', '#c77700', '#7c5cff', '#64748b']),
    '_dark': dict(bg='#0c131f', fg='#e6eaf2', dim='#93a0b5', grid='#22304a',
                  c=['#4cc9ff', '#ff7b7b', '#35e0a1', '#ffb84d', '#b49cff', '#8696ad']),
}


def themed(name, draw, size):
    for suf, t in THEMES.items():
        plt.rcParams.update({
            'figure.facecolor': t['bg'], 'axes.facecolor': t['bg'], 'savefig.facecolor': t['bg'], 'text.color': t['fg'],
            'axes.edgecolor': t['grid'], 'axes.labelcolor': t['fg'], 'xtick.color': t['dim'], 'ytick.color': t['dim'],
            'grid.color': t['grid'], 'axes.grid': True, 'grid.linewidth': 0.7, 'font.size': 9.5, 'axes.titlesize': 10.5,
            'axes.titleweight': 'bold', 'legend.frameon': False, 'legend.fontsize': 8, 'font.family': 'DejaVu Sans',
            'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.2,
            'axes.prop_cycle': plt.cycler(color=t['c'])})
        fig = plt.figure(figsize=size, dpi=150)
        draw(fig, t)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, name + suf + '.png'))
        plt.close(fig)


def fig1(fig, t):
    c = t['c']
    axs = fig.subplots(2, 1)
    for ax, key, title in ((axs[0], 's90', '90.0 MHz (speech), gain 49.4 dB'), (axs[1], 's88', '88.0 MHz (music), gain 49.2 dB')):
        f, P = st[key]['_psd']
        s = R['stations'][key]
        top = P[f > 1e3].max() + 4
        ax.plot(f / 1e3, P, lw=.6, color=c[0])
        ff = np.linspace(5e3, 100e3, 200)
        ax.plot(ff / 1e3, s['noise17_db'] + 20 * np.log10(ff / 17.3e3), color=c[1], ls='--', lw=.9,
                label='f² noise law through the 17 kHz floor')
        ax.axvspan(23, 53, color=c[3], alpha=.08, lw=0)
        for x0, txt, ha in ((s['sum_edge_khz'], 'L+R edge\n≈ %.1f kHz' % s['sum_edge_khz'], 'right'),
                            (s['pilot_hz'] / 1e3, 'pilot %.3f kHz\n%.1f dB re Δf' % (s['pilot_hz'] / 1e3, s['pilot_db_re_full_dev']), 'left'),
                            (38, 'L−R band 23–53 kHz', 'center'),
                            (s['rds_center_khz'], 'RDS %.1f kHz\nwidth ≈ %.1f kHz' % (s['rds_center_khz'], s['rds_width_khz']), 'left')):
            if ha != 'center':
                ax.axvline(x0, color=t['dim'], ls=':', lw=.8)
            ax.text(x0 + (0.8 if ha == 'left' else -0.8 if ha == 'right' else 0), top - 2, txt, fontsize=7.5, va='top', ha=ha)
        ax.set(xlim=(0, 100), ylim=(P[(f > 1e3)].min() - 3, top), xlabel='Frequency (kHz)',
               ylabel='PSD (dB re Δf²/Hz)', title='MPX baseband from our raw file — ' + title)
        ax.legend(loc='lower right')


def fig2(fig, t):
    c = t['c']
    a1, a2 = fig.subplots(1, 2)
    g = np.array(list(cab['sep_vs_lr_gain'].keys()))
    s = np.array(list(cab['sep_vs_lr_gain'].values()))
    gg = np.linspace(-2.6, -1.6, 801)
    a1.plot(gg, np.minimum(sep_theory(gg / cab['g0_fit_live']), 70), color=t['dim'], lw=1, ls='--',
            label='theory 20log|(1+k)/(1−k)|, k = g/g₀, g₀ = %.3f' % cab['g0_fit_live'])
    a1.plot(g, s, color=c[0], lw=1.2, label='offline replay of our raw file')
    lg = sorted(cab['live_sep_vs_lr_gain'].items())
    a1.plot([v[0] for v in lg], [v[1] for v in lg], 'o', color=c[1], ms=6, label='live (table 6 + screenshots)')
    a1.set(xlabel='lr_gain', ylabel='Stereo separation (dB)', title='Separation against the L−R matrix gain', ylim=(10, 66))
    a1.legend(loc='lower center', fontsize=7.5)
    n = np.arange(-3, 4)
    a2.plot(n, [cab['sep_vs_delay_err'][int(v)] for v in n], 's-', color=c[0], label='offline replay')
    nn = np.linspace(-3.2, 3.2, 400)
    a2.plot(nn, np.clip(sep_theory(np.cos(np.radians(phi * nn))), -60, 60), color=t['dim'], ls='--', lw=1,
            label='theory, carrier phase error 57°/sample')
    live = [(0, LAB['t6']['lr_gain -2.1, correct delay'][2]), (1, LAB['t6']['delay +1 sample'][2]),
            (2, LAB['t6']['delay +2 samples'][2]), (3, LAB['t6']['delay +3 samples'][2])]
    a2.plot([v[0] for v in live], [v[1] for v in live], 'o', color=c[1], ms=6, label='live (table 6)')
    a2.axhline(0, color=t['dim'], lw=.6)
    a2.set(xlabel='Delay error (samples at 240 kS/s)', ylabel='Left tone: L − R level (dB)',
           title='Separation against the Delay error', ylim=(-66, 66))
    a2.legend(loc='lower left', fontsize=7.5)


def fig3(fig, t):
    c = t['c']
    a1, a2 = fig.subplots(1, 2)
    k = 60
    a1.plot((np.arange(len(trk_p)) / FQ)[::k], trk_p[::k] - 19e3, color=c[1], lw=.8, label='pilot_gain = 0: loop wanders')
    a1.plot((np.arange(len(trk_l)) / FQ)[::k], trk_l[::k] - 19e3, color=c[0], lw=1.6, label='pilot on (0.1): locked at %+.2f Hz' % cab['pilot_on_pll_freq_mean_hz'])
    for v in (20, -20):
        a1.axhline(v, color=t['dim'], ls=':', lw=.8)
    a1.set(xlabel='Time (s)', ylabel='Loop frequency − 19 kHz (Hz)', title='Pilot PLL: locked vs no pilot (limits ±20 Hz)', ylim=(-26, 26))
    a1.legend(fontsize=7.5, loc='upper right', frameon=True, framealpha=.85, facecolor=t['bg'], edgecolor=t['grid'])
    for a, lab, col, al in ((L, 'L, pilot on', c[2], .8), (Lp, 'L, no pilot', c[0], 1), (Rp, 'R, no pilot', c[1], 1)):
        f, P = signal.welch(a, FA, nperseg=1 << 13, window='blackmanharris', scaling='spectrum')
        a2.plot(f / 1e3, db(2 * P), lw=.7, color=col, alpha=al, label=lab)
    a2.set(xlim=(0, 6), ylim=(-95, 5), xlabel='Frequency (kHz)', ylabel='Level (dB re full deviation)', title='Decoded audio with and without the pilot')
    a2.legend(fontsize=7.5)


def fig4(fig, t):
    c = t['c']
    a1, a2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.25, 1]))
    pc_ = sorted(LAB['prelab_rds'])
    a1.plot(np.array(pc_) + 10 * np.log10(256 / 200), [100 * (1 - LAB['prelab_rds'][k]) for k in pc_], '--', color=t['dim'],
            marker='.', label='pre-lab GNU Radio simulation (CNR moved to 200 kHz)')
    cc = [r['cnr200'] for r in rds]
    a1.errorbar(cc, [r['ger_log'] for r in rds], xerr=[abs(r['cnr_from_table'] - r['cnr_from_screen']) / 2 + 1 for r in rds],
                fmt='o-', color=c[0], ms=6, capsize=3, label='measured: counter log (steady part)')
    a1.plot(cc, [r['ger_table'] for r in rds], 's', color=c[1], ms=5, mfc='none', label='single readings in table 7')
    a1.axhline(50, color=t['dim'], lw=.6)
    a1.axvline(R['rds_cnr50_200k'], color=c[3], lw=.9, ls=':')
    a1.text(R['rds_cnr50_200k'] + 0.3, 40, '50 %% at %.1f dB' % R['rds_cnr50_200k'], fontsize=8, color=c[3])
    for r in rds:
        a1.annotate('tx_atten %d' % r['tx_atten'], (r['cnr200'], r['ger_log']), textcoords='offset points', xytext=(6, 6), fontsize=7.5)
    a1.set(xlabel='CNR in 200 kHz (dB)', ylabel='RDS group error rate (%)', title='RDS against signal level (rds_gain 0.027)',
           ylim=(-5, 105), xlim=(10, 31))
    a1.legend(fontsize=7.2, loc='upper right')
    for i, r in enumerate(rds):
        g = logs[r['tx_atten']]
        a2.plot(np.arange(len(g)) * 5, g, 'o-', ms=3, lw=.9, color=c[i], label='tx_atten %d' % r['tx_atten'])
    a2.axhline(57.1, color=t['dim'], ls='--', lw=.8)
    a2.set(xlabel='Time since start (s)', ylabel='Groups decoded in 5 s', title='Counter log (nominal 57.1 per 5 s)')
    a2.legend(fontsize=7.5)


def fig5(fig, t):
    c = t['c']
    ax = fig.subplots()
    f, P = st['s90']['_psd']
    ax.plot(f / 1e3, P, color=c[0], lw=.6, label='90.0 MHz station, discriminator output (our code)')
    ff = np.linspace(3e3, 100e3, 300)
    ax.plot(ff / 1e3, st['s90']['noise17_db'] + 20 * np.log10(ff / 17.3e3), '--', color=c[1], lw=1, label='f² (20 dB/decade) through 17 kHz')
    for x0 in (17.3, 65):
        ax.axvline(x0, color=t['dim'], ls=':', lw=.8)
    ax.set_xscale('log')
    ax.set(xlim=(3, 110), xlabel='Frequency (kHz, log)', ylabel='PSD (dB re Δf²/Hz)',
           title='MPX noise floor: %.1f dB/decade from 16 to 52 kHz (f² law: 20)' % R['stations']['s90']['noise_slope_16_52k'])
    ax.legend(fontsize=8)


themed('s2_fig1_mpx_stations', fig1, (10.5, 7.6))
themed('s2_fig2_separation', fig2, (11.5, 4.3))
themed('s2_fig3_pilot_off', fig3, (11.5, 4.0))
themed('s2_fig4_rds_vs_cnr', fig4, (11.5, 4.4))
themed('s2_fig5_noise_f2', fig5, (9.0, 3.8))

with open(os.path.join(ROOT, 'analysis', 'results.json'), 'w', encoding='utf-8') as fh:
    json.dump(R, fh, indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ('lab', 'files')}, indent=1, default=float))
