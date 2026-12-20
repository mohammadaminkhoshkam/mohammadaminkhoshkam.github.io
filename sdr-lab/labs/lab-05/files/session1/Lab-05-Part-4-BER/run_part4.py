"""Lab 05 Part 4: GNU Radio waveform BER sweep. Run with the previous output folders adjacent."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import analog, blocks, filter, gr
from scipy import optimize, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Lab-05-Parts-2-3'))
from run_parts2_3 import (FS, PHASE, SPS, SYMBOL_DELAY, TAU, WINDOW, csv_save,
                          power_sink, rrc, signal_power, steady_power, tx_chain)

WARMUP = WINDOW
ASK_TRAINING = 2_000_000
MEASUREMENT_BITS = {'BPSK': {4: 1_000_000, 6: 1_000_000, 8: 2_000_000, 10: 26_000_000},
                    'ASK': {8: 2_000_000, 10: 2_000_000, 12: 2_000_000}}


def envelope_ber(gamma):
    a = 2 * np.sqrt(gamma)
    def log_likelihood(t):
        x = a*t
        return np.log(special.i0e(x)) + x - 2*gamma
    threshold = optimize.brentq(log_likelihood, 0, a + 8)
    return .5 * (np.exp(-threshold**2 / 2) + stats.ncx2.cdf(threshold**2, df=2, nc=a*a))


def theory(scheme, ebn0_db):
    gamma = 10**(ebn0_db / 10)
    if scheme == 'BPSK':
        return special.ndtr(-np.sqrt(2*gamma))
    if scheme == 'ASK coherent':
        return special.ndtr(-np.sqrt(gamma))
    return envelope_ber(gamma)


def theoretical_ebn0(scheme, probability):
    return optimize.brentq(lambda x: theory(scheme, x) - probability, -15, 20)


def simulate_waveform(tmp, mode, ebn0, bits, sig_power):
    graph = gr.top_block()
    count = bits + 10_000
    ref, channel = tx_chain(graph, mode, False, count)
    ref_path = tmp / 'source.u8'
    points_path = tmp / 'symbols.cf32'
    source_file = blocks.file_sink(gr.sizeof_char, str(ref_path))
    graph.connect(ref, source_file)
    sigma = float(np.sqrt(sig_power * SPS / 10**(ebn0 / 10)))
    seed = 50400 + ebn0 + (100 if mode == 'ASK' else 0)
    noise = analog.noise_source_c(analog.GR_GAUSSIAN, sigma, seed)
    bounded_noise = blocks.head(gr.sizeof_gr_complex, count*SPS)
    add = blocks.add_vcc(1)
    graph.connect(channel, (add, 0))
    graph.connect(noise, bounded_noise, (add, 1))
    meter = power_sink(graph, bounded_noise)
    points_file = blocks.file_sink(gr.sizeof_gr_complex, str(points_path))
    graph.connect(add, blocks.multiply_const_cc(np.exp(-1j*np.deg2rad(PHASE))),
                  filter.fir_filter_ccf(1, rrc(1)), blocks.keep_m_in_n(gr.sizeof_gr_complex, 1, SPS, TAU),
                  analog.agc_cc(1e-3, 1, 1, 65536), points_file)
    graph.run()
    source_file.close()
    points_file.close()
    measured = float(10*np.log10(sig_power*SPS / steady_power(meter)))
    assert abs(measured-ebn0) < .02
    return ref_path, points_path, sigma, seed, measured


def read_window(ref_path, points_path, first, n):
    data = np.fromfile(points_path, dtype='<c8', count=n, offset=8*first)
    ref = np.fromfile(ref_path, dtype=np.uint8, count=n, offset=first-SYMBOL_DELAY)
    assert len(data) == len(ref) == n
    history = np.fromfile(points_path, dtype='<c8', count=15, offset=8*(first-15))
    assert len(history) == 15
    return data, ref, history


def detector_metric(scheme, points):
    return abs(points) if scheme == 'ASK envelope' else points.real


def native_checker_bits(decided):
    # GNU Radio descrambler_bb(0x4001, 0x7F, 14), after its startup register is filled.
    return decided[15:] ^ decided[14:-1] ^ decided[:-15]


def tune_threshold(scheme, data, ebn0):
    points, reference, history = data
    metric = detector_metric(scheme, np.concatenate((history, points)))
    candidates = []
    for threshold in np.arange(41)/20:
        decisions = metric > threshold
        ones_fraction = decisions[15:].mean()
        allowed = .35 <= ones_fraction <= .65
        checker = int(np.count_nonzero(native_checker_bits(decisions)))
        direct = int(np.count_nonzero(decisions[15:] != reference))
        candidates.append(dict(scheme=scheme, ebn0_db=ebn0, threshold=float(threshold),
                               admitted=bool(allowed), decided_one_fraction=float(ones_fraction),
                               checker_ones=checker, reference_errors=direct, training_bits=len(reference)))
    valid = [row for row in candidates if row['admitted']]
    assert valid
    winner = min(valid, key=lambda row: (row['checker_ones'], row['reference_errors']))
    for row in candidates:
        row['selected'] = row is winner
    return winner['threshold'], candidates


def count_measurement(scheme, ebn0, data_paths, offset, n, threshold):
    logs = []
    for block, first in enumerate(range(offset, offset+n, WINDOW), 1):
        data, ref, history = read_window(*data_paths, first, WINDOW)
        decisions = detector_metric(scheme, np.concatenate((history, data))) > threshold
        checker_ones = int(np.count_nonzero(native_checker_bits(decisions)))
        reference_errors = int(np.count_nonzero(decisions[15:] != ref))
        logs.append(dict(scheme=scheme, ebn0_db=ebn0, block=block, bits=WINDOW,
                         checker_ones=checker_ones, ber_reading=checker_ones/WINDOW,
                         reference_errors=reference_errors, reference_ber=reference_errors/WINDOW))
    return logs


def summarize(scheme, ebn0, threshold, sig_db, sigma, seed, measured, logs):
    n = sum(row['bits'] for row in logs)
    checker = sum(row['checker_ones'] for row in logs)
    errors = sum(row['reference_errors'] for row in logs)
    direct = errors/n
    ci = stats.binomtest(errors, n).proportion_ci(confidence_level=.95, method='wilson')
    return dict(scheme=scheme, ebn0_db=ebn0, measured_ebn0_db=measured, threshold=threshold, sig_dbfs=sig_db,
                noise_amplitude=sigma, noise_seed=seed, block_count=len(logs), bits=n, checker_ones=checker,
                mean_ber_reading=checker/n, handout_channel_ber_estimate=checker/(3*n), reference_errors=errors,
                reference_ber=direct, ci95_low=ci.low, ci95_high=ci.high, theoretical_ber=float(theory(scheme, ebn0)),
                implementation_gap_db=float(ebn0-theoretical_ebn0(scheme, direct)) if direct else None)


def plots(out, table, clouds):
    colors = {'BPSK': '#0f7bdc', 'ASK coherent': '#16816e', 'ASK envelope': '#ce6b21'}
    fig, ax = plt.subplots(figsize=(8.8, 4.7), layout='constrained')
    x = np.arange(0, 14.01, .1)
    for scheme, color in colors.items():
        ax.semilogy(x, [theory(scheme, value) for value in x], color=color, label=f'{scheme} theory')
        rows = [r for r in table if r['scheme'] == scheme]
        ebn0 = [r['ebn0_db'] for r in rows]
        y = np.asarray([r['reference_ber'] for r in rows])
        ax.errorbar(ebn0, y, yerr=(y-[r['ci95_low'] for r in rows], [r['ci95_high'] for r in rows]-y),
                    color=color, linestyle='none', marker='o', markerfacecolor='white', capsize=3)
        ax.plot(ebn0, [r['handout_channel_ber_estimate'] for r in rows], linestyle='none', marker='+', color=color, markersize=8)
    ax.plot([], [], 'ko', markerfacecolor='white', label='GNU Radio bit comparison (95% interval)')
    ax.plot([], [], 'k+', label='GNU Radio checker reading ÷ 3')
    ax.set(xlabel='$E_b/N_0$ (dB)', ylabel='Bit error rate', xlim=(0, 14), ylim=(1e-7, .5), xticks=np.arange(0, 15, 2))
    ax.grid(which='major', alpha=.3)
    ax.legend(loc='lower left', fontsize=8)
    fig.savefig(out/'part4-ber-curves.png', dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 7.1), layout='constrained')
    for ax, (ebn0, data) in zip(axes.ravel(), sorted(clouds.items())):
        ax.scatter(data.real, data.imag, s=6, alpha=.19, linewidths=0, color=colors['BPSK'])
        ax.axvline(0, color='#ce6b21', linestyle='--')
        ax.set(title=f'BPSK at {ebn0} dB', xlabel='I', ylabel='Q', xlim=(-2.2,2.2), ylim=(-2.2,2.2), aspect='equal')
        ax.grid(alpha=.22)
    fig.suptitle('BPSK after receive RRC, symbol sampling and AGC')
    fig.savefig(out/'part4-bpsk-constellations.png', dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path.cwd())
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    table, logs, tuning, clouds = [], [], [], {}
    with tempfile.TemporaryDirectory(prefix='lab05-part4-') as scratch:
        for mode, schedule in MEASUREMENT_BITS.items():
            sig_power = signal_power(mode, False)
            sig_db = float(10*np.log10(sig_power))
            for ebn0, n in schedule.items():
                training_n = ASK_TRAINING if mode == 'ASK' else 0
                measurement_offset = WARMUP + training_n
                ref_path, points_path, sigma, seed, measured = simulate_waveform(
                    Path(scratch), mode, ebn0, measurement_offset+n, sig_power,
                )
                paths = (ref_path, points_path)
                schemes = ('BPSK',) if mode == 'BPSK' else ('ASK coherent', 'ASK envelope')
                for scheme in schemes:
                    threshold = 0.0
                    if mode == 'ASK':
                        training = read_window(*paths, WARMUP, training_n)
                        threshold, options = tune_threshold(scheme, training, ebn0)
                        tuning.extend(options)
                    windows = count_measurement(scheme, ebn0, paths, measurement_offset, n, threshold)
                    row = summarize(scheme, ebn0, threshold, sig_db, sigma, seed, measured, windows)
                    table.append(row)
                    logs.extend(windows)
                    print(f'{scheme:13} {ebn0:2} dB  thr={threshold:.2f}  BER={row["reference_ber"]:.7g}  '
                          f'{row["reference_errors"]}/{n} bits  gap={row["implementation_gap_db"]:+.3f} dB', flush=True)
                if mode == 'BPSK':
                    data, _, _ = read_window(*paths, measurement_offset, 4096)
                    clouds[ebn0] = data
    order = {'BPSK': 0, 'ASK coherent': 1, 'ASK envelope': 2}
    table.sort(key=lambda row: (order[row['scheme']], row['ebn0_db']))
    csv_save(out/'part4-ber-table.csv', table)
    csv_save(out/'part4-ber-blocks.csv', logs)
    csv_save(out/'part4-ask-threshold-search.csv', tuning)
    plots(out, table, clouds)
    np.savez_compressed(out/'part4-bpsk-decision-samples.npz', **{f'ebn0_{key}_db': val for key,val in clouds.items()})
    at_target = {scheme: float(theoretical_ebn0(scheme,.001)) for scheme in order}
    metadata = dict(gnu_radio=gr.version(), injected_noise=True, differential=False, phase_deg=PHASE, tau=TAU,
                    sample_rate_hz=FS, samples_per_symbol=SPS, reference_symbol_delay=SYMBOL_DELAY,
                    startup_bits_excluded=WARMUP, threshold_training_bits_per_ask_setting=ASK_TRAINING,
                    theory_at_1e_3_db=at_target, points=table)
    (out/'measurements.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
