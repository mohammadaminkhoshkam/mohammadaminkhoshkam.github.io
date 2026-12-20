"""Independent QPSK replay directly from the two archived I/Q streams."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import blocks, digital, gr
from scipy.signal import lfilter

from lab05_qpsk_session import CONST, DELAY, FS, GRAY, SPS, evm, gnu_agc, ideal_indices, rrc


def reference(count):
    graph=gr.top_block()
    points=blocks.vector_sink_b()
    graph.connect(blocks.vector_source_b([0],True),digital.scrambler_bb(0x4001,0x7F,14),blocks.pack_k_bits_bb(2),
                  digital.map_bb(GRAY.tolist()),blocks.head(gr.sizeof_char,count),points)
    graph.run()
    return CONST[np.asarray(points.data(),dtype=np.uint8)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    meta=json.loads((args.data/'measurements.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    replay=[]
    for ax,capture,label in zip(axes,meta['iq'],('Noise off','AWGN at 6 dB')):
        raw_path=args.data/capture['name']
        with raw_path.open('rb') as file:
            digest=hashlib.file_digest(file,'sha256').hexdigest()
        assert digest==capture['sha256']
        raw=np.fromfile(raw_path,dtype='<c8'); assert len(raw)==capture['samples']
        h=rrc(FS,1); combined_delay=DELAY+len(h)-1
        tau=combined_delay%SPS
        matched=lfilter(h,[1.0],raw)[tau::SPS]
        # Estimate phase at the settled symbol centers. Resolve the 90° ambiguity using the known PRBS.
        retained=slice(20_000,-200)
        z=matched[retained]
        estimate=np.angle(-np.mean(z**4))/4
        first=(capture['skip_samples']+tau-combined_delay)//SPS+20_000
        truth=reference(first+len(z))[first:]
        rotations=estimate+np.arange(4)*np.pi/2
        phi=max(rotations,key=lambda t:np.real(np.vdot(truth,z*np.exp(-1j*t))))
        pre_agc=matched*np.exp(-1j*phi)
        normalized=gnu_agc(pre_agc)[retained]
        gain=np.vdot(truth,normalized)/len(truth)
        scaled=normalized/gain
        row=dict(filename=capture['name'],phase_deg=float(np.rad2deg(phi)),tau=tau,symbols=len(truth),
                 decision_evm_percent=evm(normalized,CONST[ideal_indices(normalized)]),reference_evm_percent=evm(normalized,truth),
                 gain_fitted_evm_percent=evm(scaled,truth),symbol_errors=int(np.count_nonzero(ideal_indices(normalized)!=ideal_indices(truth))))
        if 'ebn0_db' not in capture:
            assert row['symbol_errors']==0 and abs(row['decision_evm_percent']-capture['native_decision_evm_percent'])<.01
        replay.append(row)
        ax.scatter(scaled[:4096].real,scaled[:4096].imag,s=6,alpha=.25,linewidths=0,color='#0f7bdc')
        ax.scatter(CONST.real,CONST.imag,marker='+',s=62,color='#ce6b21')
        ax.set(title=f'{label} · EVM {row["gain_fitted_evm_percent"]:.3f}%',xlabel='I / gain',ylabel='Q / gain',aspect='equal',xlim=(-1.8,1.8),ylim=(-1.8,1.8)); ax.grid(alpha=.22)
    args.out.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out/'qpsk-iq-replay.png',dpi=165)
    (args.out/'qpsk-iq-replay.json').write_text(json.dumps(replay,indent=2)+'\n',encoding='utf-8')
    print(replay)


if __name__=='__main__': main()
