"""Replay the original Session 1 I/Q and run a controlled BPSK symbol-rate sweep.
Requires GNU Radio, SciPy, NumPy and Matplotlib. The default inputs are adjacent.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import blocks, digital, gr
from scipy import signal

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'Lab-05-Part-4-BER'))
import run_part4 as ber
import run_parts2_3 as link


def training_bits(length):
    graph = gr.top_block()
    sink = blocks.vector_sink_b()
    graph.connect(blocks.vector_source_b([0], True), digital.scrambler_bb(0x4001,0x7F,14),
                  blocks.head(gr.sizeof_char, length), sink)
    graph.run()
    return np.asarray(sink.data(), dtype=np.int8)*2-1


def replay(out):
    directory = BASE/'Lab-05-Part-1-BPSK'
    data = json.loads((directory/'measurements.json').read_text(encoding='utf-8'))
    meta = data['iq']
    original = directory/meta['filename']
    with original.open('rb') as file:
        checksum = hashlib.file_digest(file,'sha256').hexdigest()
    assert checksum == meta['sha256']
    samples = np.fromfile(original, dtype='<c8')
    fs, sps = data['sample_rate_hz'], data['samples_per_symbol']
    assert len(samples)==meta['samples'] and meta['skip_samples'] % sps == 0
    alpha, span = data['rolloff'], data['rrc_span_symbols']
    delay = data['channel_delay_samples']
    phase = float(np.rad2deg(np.angle(np.mean(samples**2))/2))
    if np.cos(np.deg2rad(phase-data['channel_phase_deg'])) < 0:
        phase = (phase+360) % 360-180
    rotated = samples * np.exp(-1j*np.deg2rad(phase))
    filtered = signal.lfilter(link.rrc(1),[1.0],rotated)
    original_start = meta['skip_samples']
    refs = training_bits((original_start+len(samples))//sps)
    metrics = {}
    fig, axes = plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for ax, stage, wave, group_delay in zip(axes,('TX RRC only','TX + RX RRC'),(rotated,filtered),
                                            (delay+span*sps//2,delay+span*sps)):
        positions = np.arange(100*sps+(group_delay % sps),len(samples)-100*sps,sps)
        indexes = (original_start+positions-group_delay)//sps
        ideal = refs[indexes]
        points = wave[positions]
        gain = np.vdot(ideal,points)/len(points)
        y = points/gain
        evm = 100*float(np.sqrt(np.mean(abs(y-ideal)**2)))
        errors = int(np.count_nonzero(np.sign(y.real) != ideal))
        metrics[stage] = dict(evm_percent=evm, fitted_gain=float(abs(gain)), symbols=len(points), errors=errors,
                              tau=int(group_delay%sps), delay_samples=group_delay)
        ax.scatter(y[:4500].real,y[:4500].imag,s=6,alpha=.22,color='#0f7bdc',linewidths=0)
        ax.scatter([-1,1],[0,0], marker='+',s=62,color='#ce6b21')
        ax.set(title=f'{stage} Â· EVM {evm:.3f}%',xlabel='I / gain',ylabel='Q / gain',
               xlim=(-1.5,1.5),ylim=(-1.5,1.5),aspect='equal')
        ax.grid(alpha=.22)
    fig.savefig(out/'part1-iq-replay.png',dpi=165)
    plt.close(fig)
    f,power = signal.welch(samples,fs=fs,nperseg=8192,return_onesided=False)
    indices = np.argsort(abs(f))
    edge = abs(f[indices[np.searchsorted(np.cumsum(power[indices]),.99*power.sum())]])
    result = dict(recorded_samples=len(samples), sha256=checksum, phase_deg=phase,
                  power_dbfs=float(10*np.log10(np.mean(abs(samples)**2))),
                  centered_99_percent_width_hz=2*edge, metrics=metrics)
    assert metrics['TX + RX RRC']['errors']==0
    return result


def rate_sweep(out):
    rows = []
    ebn0,n = 6,1_000_000
    for sps, use_best_phase in ((5, False), (5, True), (10, True), (20, True)):
        link.SPS = ber.SPS = sps
        taps = len(link.rrc(1))
        delay = taps - 1 + link.DELAY
        ber.SYMBOL_DELAY = delay//sps
        ber.TAU = delay%sps if use_best_phase else 0
        sig = link.signal_power('BPSK',False)
        with tempfile.TemporaryDirectory(prefix='lab05-rate-') as scratch:
            ref, samples, sigma,seed,measured = ber.simulate_waveform(Path(scratch),'BPSK',ebn0,ber.WARMUP+n,sig)
            windows = ber.count_measurement('BPSK',ebn0,(ref,samples),ber.WARMUP,n,0)
        row = ber.summarize('BPSK',ebn0,0,float(10*np.log10(sig)),sigma,seed,measured,windows)
        row.update(sps=sps,tau=ber.TAU,rrc_taps=taps,kbaud=link.FS/sps/1000,
                   ideal_full_width_khz=(1+link.ALPHA)*link.FS/sps/1000)
        rows.append(row)
    link.csv_save(out/'symbol-rate-sweep.csv',rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    raw=replay(out)
    rate=rate_sweep(out)
    (out/'replay-and-rate.json').write_text(json.dumps(dict(replay=raw,rate=rate),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(replay=raw,rate=[(row['sps'],row['tau'],row['reference_ber']) for row in rate]),indent=2))


if __name__=='__main__':
    main()
