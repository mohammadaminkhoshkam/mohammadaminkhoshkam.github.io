"""Run the offline Lab 5 QPSK session with GNU Radio 3.10, NumPy and SciPy.
Usage: python lab05_qpsk_session.py --out OUTPUT_DIRECTORY
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import analog, blocks, digital, filter, gr
from scipy import optimize, signal, special, stats

FS = 1_000_000
SPS = 10
ALPHA = .35
SPAN = 11
DELAY = 20
TX_SCALE = .5
BIT_WINDOW = 100_000
BASE_PHASE = 0
CONST = np.exp(1j*(np.pi/4 + np.arange(4)*np.pi/2))
GRAY = np.asarray([0,1,3,2],dtype=np.uint8)
MODES = (False,True)
PLAN = {0:1_000_000,2:1_000_000,4:1_000_000,6:1_000_000,8:2_000_000,10:16_000_000}
COLORS = ('#0f7bdc','#ce6b21')


def rrc(fs,gain):
    return filter.firdes.root_raised_cosine(gain,fs,fs/SPS,ALPHA,SPAN*SPS+1)


def tx(graph, bit_count, differential, fs):
    raw_bits=blocks.head(gr.sizeof_char,bit_count)
    graph.connect(blocks.vector_source_b([0],True),digital.scrambler_bb(0x4001,0x7F,14),raw_bits)
    pack=blocks.pack_k_bits_bb(2)
    gray=digital.map_bb(GRAY.tolist())
    graph.connect(raw_bits,pack,gray)
    choice=gray
    if differential:
        choice=digital.diff_encoder_bb(4,digital.DIFF_DIFFERENTIAL)
        graph.connect(gray,choice)
    channel=blocks.delay(gr.sizeof_gr_complex,DELAY)
    graph.connect(choice,digital.chunks_to_symbols_bc(CONST.tolist()),
                  filter.interp_fir_filter_ccf(SPS,rrc(fs,SPS)),blocks.multiply_const_cc(TX_SCALE),channel)
    return raw_bits,choice,channel


def power_sink(graph, source):
    sink=blocks.vector_sink_f()
    graph.connect(source,blocks.complex_to_mag_squared(1),blocks.integrate_ff(BIT_WINDOW,1),sink)
    return sink


def power(meter):
    return float(np.mean(meter.data()[1:])/BIT_WINDOW)


def calibration(differential):
    graph=gr.top_block()
    _,_,channel=tx(graph,420_000,differential,FS)
    meter=power_sink(graph,channel)
    graph.run()
    return power(meter)


def rx_branch(graph, entry, fs, phase, tau):
    rotation=blocks.multiply_const_cc(np.exp(-1j*np.deg2rad(phase)))
    rx_rrc=filter.fir_filter_ccf(1,rrc(fs,1))
    sampler=blocks.keep_m_in_n(gr.sizeof_gr_complex,1,SPS,tau)
    agc=analog.agc_cc(1e-3,1,1,65536)
    graph.connect(entry,rotation,rx_rrc,sampler,agc)
    return agc


def decision_branch(graph, agc, differential):
    decisions=digital.constellation_decoder_cb(digital.constellation_dqpsk().base())
    graph.connect(agc,decisions)
    output=decisions
    if differential:
        output=digital.diff_decoder_bb(4,digital.DIFF_DIFFERENTIAL)
        graph.connect(decisions,output)
    bits=blocks.unpack_k_bits_bb(2)
    graph.connect(output,digital.map_bb(GRAY.tolist()),bits)
    return decisions,bits


def make_capture(path, run_path, skip=1_000_000):
    raw=np.fromfile(run_path,dtype='<c8',count=2*FS,offset=8*skip)
    assert len(raw)==2*FS
    raw.tofile(path)
    with path.open('rb') as file:
        checksum=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(name=path.name,samples=len(raw),duration_seconds=2.0,skip_samples=skip,
                sample_rate_hz=FS,bytes=path.stat().st_size,sha256=checksum)


def run(tmp,differential,bit_count,ebn0=None,keep_iq=False,fs=FS):
    graph=gr.top_block()
    raw, indices, channel=tx(graph,bit_count,differential,fs)
    entry=channel
    sigma=0.
    noise_meter=None
    seed=None
    if ebn0 is not None:
        sig=calibration(differential)
        sigma=float(np.sqrt(sig*SPS/(2*10**(ebn0/10))))
        seed=1209+int(ebn0)*10+int(differential)
        noise=analog.noise_source_c(analog.GR_GAUSSIAN,sigma,seed)
        bounded=blocks.head(gr.sizeof_gr_complex,bit_count//2*SPS)
        entry=blocks.add_vcc(1)
        graph.connect(channel,(entry,0))
        graph.connect(noise,bounded,(entry,1))
        noise_meter=power_sink(graph,bounded)
    sinks={}
    for key,source,itemsize in [('ref',raw,gr.sizeof_char),('indices',indices,gr.sizeof_char)]:
        sinks[key]=blocks.file_sink(itemsize,str(tmp/key))
        graph.connect(source,sinks[key])
    if keep_iq:
        sinks['iq']=blocks.file_sink(gr.sizeof_gr_complex,str(tmp/'iq'))
        graph.connect(entry,sinks['iq'])
    agc=rx_branch(graph,entry,fs,BASE_PHASE,0)
    _,rx_bits=decision_branch(graph,agc,differential)
    sinks['points']=blocks.file_sink(gr.sizeof_gr_complex,str(tmp/'points'))
    graph.connect(agc,sinks['points'])
    sinks['decisions']=blocks.file_sink(gr.sizeof_char,str(tmp/'decisions'))
    graph.connect(rx_bits,sinks['decisions'])
    graph.run()
    for sink in sinks.values():
        sink.close()
    actual=None if noise_meter is None else float(10*np.log10(sig*SPS/(2*power(noise_meter))))
    if actual is not None:
        assert abs(actual-ebn0)<.025
    return sigma,seed,actual


def ideal_indices(z):
    return np.where(z.real>=0,np.where(z.imag>=0,0,3),np.where(z.imag>=0,1,2))


def bit_array(indices):
    codes=GRAY[indices]
    return np.column_stack((codes>>1,codes&1)).ravel()


def checker(bits):
    # The installed 0x4001/length=14 descrambler uses delays 1 and 15.
    return bits[15:]^bits[14:-1]^bits[:-15]


def evm(points,ideal):
    return float(100*np.sqrt(np.mean(abs(points-ideal)**2)))


def gnu_agc(samples):
    graph=gr.top_block()
    sink=blocks.vector_sink_c()
    graph.connect(blocks.vector_source_c(samples,False),analog.agc_cc(1e-3,1,1,65536),sink)
    graph.run()
    return np.asarray(sink.data(),dtype=np.complex64)


def baseline_and_replay(out):
    output=out/'qpsk-aligned-2s.cf32'
    with tempfile.TemporaryDirectory(prefix='lab05-qpsk-base-') as name:
        tmp=Path(name)
        run(tmp,False,660_000,keep_iq=True)
        meta=make_capture(output,tmp/'iq')
        sent=np.fromfile(tmp/'indices',dtype=np.uint8)
        raw=np.fromfile(output,dtype='<c8')
        from_flow=np.fromfile(tmp/'points',dtype='<c8',count=len(raw)//SPS,offset=8*meta['skip_samples']//SPS)
    fourth=np.angle(-np.mean(raw**4))/4
    rotated=raw*np.exp(-1j*fourth)
    filtered=signal.lfilter(rrc(FS,1),[1.0],rotated)
    base=(meta['skip_samples']-DELAY-(len(rrc(FS,1))-1))//SPS
    charts={}
    def analyze(tau,phase):
        q=gnu_agc(filtered[tau::SPS] * np.exp(-1j*(np.deg2rad(phase)-fourth)))
        keep=slice(20_000,len(q)-200)
        ref=sent[base:base+len(q)][keep]
        points=q[keep]
        decided=ideal_indices(points)
        bits=bit_array(decided); ideal=bit_array(ref)
        checks=int(np.count_nonzero(checker(bits)))
        errors=int(np.count_nonzero(bits[15:]!=ideal[15:]))
        gain=np.vdot(CONST[ref],points)/len(points)
        stats=dict(tau=tau,phase_deg=phase,scored_bits=len(bits)-15,checker_ones=checks,reference_errors=errors,
                   checker_ber=checks/(len(bits)-15),reference_ber=errors/(len(bits)-15),
                   decision_evm_percent=evm(points,CONST[decided]),reference_evm_percent=evm(points,CONST[ref]),
                   gain_fitted_evm_percent=evm(points/gain,CONST[ref]))
        charts[tau,phase]=points[:4096]
        return stats
    timing=[analyze(t,0) for t in range(SPS)]
    offsets=[analyze(0,p) for p in (10,20,30,40,45)]
    baseline=timing[0]
    assert min(timing,key=lambda row:row['reference_evm_percent'])['tau']==0 and baseline['reference_errors']==0
    native=from_flow[20_000:len(from_flow)-200]
    native_evm=evm(native,CONST[ideal_indices(native)])
    assert abs(native_evm-baseline['decision_evm_percent']) < .005, (native_evm, baseline, float(np.rad2deg(fourth)))
    raw_f,raw_p=signal.welch(raw,fs=FS,nperseg=8192,return_onesided=False)
    order=np.argsort(abs(raw_f)); edge=abs(raw_f[order[np.searchsorted(np.cumsum(raw_p[order]),.99*raw_p.sum())]])
    meta.update(tap='before noise adder; noise disabled',phase_deg=float(np.rad2deg(fourth)),
                level_dbfs=float(10*np.log10(np.mean(abs(raw)**2))),width_99_hz=2*edge,
                native_decision_evm_percent=native_evm,replay_evm_percent=baseline['decision_evm_percent'],replay_agc_warmup_symbols=20_000)
    return timing,[baseline]+offsets,charts,meta


def ambiguity():
    rows=[]
    for diff in MODES:
        with tempfile.TemporaryDirectory(prefix='lab05-qpsk-rot-') as name:
            tmp=Path(name); run(tmp,diff,460_000)
            points=np.fromfile(tmp/'points',dtype='<c8',count=200_000,offset=8*10_000)
            sent=np.fromfile(tmp/'ref',dtype=np.uint8,count=len(points)*2,offset=2*(10_000-13))
        for phase in (0,90,180,270):
            decision=ideal_indices(points*np.exp(-1j*np.deg2rad(phase)))
            if diff:
                decision=np.diff(decision,prepend=decision[0])%4
            bits=bit_array(decision)[16:]
            c=int(np.count_nonzero(checker(bits))); e=int(np.count_nonzero(bits[15:]!=sent[31:]))
            n=len(bits)-15
            rows.append(dict(differential=diff,phase_error_deg=phase,bits=n,checker_ones=c,
                             reference_errors=e,checker_ber=c/n,reference_ber=e/n))
    assert all(r['reference_errors']==0 for r in rows if r['differential'])
    assert next(r for r in rows if r['phase_error_deg']==180 and not r['differential'])['reference_ber']==1
    return rows


def theoretical(ebn0,diff):
    p=special.ndtr(-np.sqrt(2*10**(np.asarray(ebn0)/10)))
    return 2*p*(1-p) if diff else p


def inverse(prob,diff):
    return optimize.brentq(lambda x:theoretical(x,diff)-prob,-20,20)


def ber_sweep(out):
    summaries,logs,clouds=[],[],{}
    capture=None
    for diff in MODES:
        for db,n in PLAN.items():
            with tempfile.TemporaryDirectory(prefix='lab05-qpsk-ber-') as name:
                tmp=Path(name); keep=db==6 and not diff
                sigma,seed,actual=run(tmp,diff,n+BIT_WINDOW+20_000,db,keep_iq=keep)
                if keep:
                    capture=make_capture(out/'qpsk-awgn-6db-2s.cf32',tmp/'iq'); capture.update(tap='after noise adder, before phase compensation and RX RRC',ebn0_db=db,noise_amplitude=sigma)
                start=BIT_WINDOW
                bits=np.fromfile(tmp/'decisions',dtype=np.uint8,count=n+15,offset=start-15)
                ref=np.fromfile(tmp/'ref',dtype=np.uint8,count=n,offset=start-26)
                tx_index=np.fromfile(tmp/'indices',dtype=np.uint8,count=n//2,offset=(start-26)//2)
                points=np.fromfile(tmp/'points',dtype='<c8',count=n//2,offset=8*(start//2))
            assert len(bits)==n+15 and len(ref)==n and len(points)==len(tx_index)==n//2
            err=bits[15:]!=ref
            counts=err.reshape(-1,BIT_WINDOW).sum(1)
            checks=checker(bits).reshape(-1,BIT_WINDOW).sum(1)
            direct=int(counts.sum())/n
            ci=stats.binomtest(int(counts.sum()),n).proportion_ci(.95,method='wilson')
            target=CONST[tx_index]
            fitted=np.vdot(target,points)/len(points)
            approx=evm(points,CONST[ideal_indices(points)])
            measured=evm(points,target)
            summaries.append(dict(differential=diff,ebn0_db=db,measured_ebn0_db=actual,bits=n,blocks=len(counts),
                 checker_ones=int(checks.sum()),checker_ber=float(checks.sum()/n),reference_errors=int(counts.sum()),
                 ber=direct,ci95_low=ci.low,ci95_high=ci.high,theory=float(theoretical(db,diff)),
                 gap_db=float(db-inverse(direct,diff)),decision_evm_percent=approx,reference_evm_percent=measured,
                 gain_fitted_evm_percent=evm(points/fitted,target),theory_evm_percent=float(100/np.sqrt(2*10**(db/10))),
                 noise_amplitude=sigma,noise_seed=seed))
            for i,(c,e) in enumerate(zip(checks,counts),1):
                logs.append(dict(differential=diff,ebn0_db=db,block=i,bits=BIT_WINDOW,checker_ones=int(c),reference_errors=int(e)))
            if not diff:
                clouds[db]=points[:4096]
            print(f'QPSK diff={diff} {db:2} dB Â· {counts.sum()}/{n} Â· EVM {measured:.3f}%',flush=True)
    return summaries,logs,clouds,capture


def mc():
    rng=np.random.default_rng(6254)
    rows=[]
    for db in PLAN:
        total=12_000_000
        p=float(theoretical(db,False))
        errors=rng.choice(4,size=total//2,p=[(1-p)**2,p*(1-p),p*p,p*(1-p)])
        for diff in MODES:
            outcomes=(errors[1:]-errors[:-1])%4 if diff else errors
            count=int(np.minimum(outcomes,4-outcomes).sum())
            rows.append(dict(differential=diff,ebn0_db=db,bits=2*len(outcomes),errors=count,ber=count/(2*len(outcomes))))
    return rows


def rate_benchmark():
    results=[]
    for fs in (1,4,8,16,32,64):
        rate=fs*1_000_000
        timings=[]
        counts=[]
        for _ in range(3):
            graph=gr.top_block()
            goal=rate//SPS*2
            _,_,channel=tx(graph,goal,False,rate)
            agc=rx_branch(graph,channel,rate,0,0)
            _,bits=decision_branch(graph,agc,False)
            # Count actual processed bits without retaining the high-rate stream.
            ending=blocks.integrate_ff(BIT_WINDOW,1)
            chunks=blocks.vector_sink_f()
            graph.connect(bits,blocks.char_to_float(1,1),ending,chunks)
            start=perf_counter(); graph.run(); timings.append(perf_counter()-start)
            counts.append(len(chunks.data())*BIT_WINDOW)
        results.append(dict(fs_msps=fs,ksymbol_s=rate/SPS/1e3,expected_bits=goal,
             counted_whole_block_bits=min(counts),median_wall_seconds=float(np.median(timings)),
             wall_trials_seconds=timings,realtime_pass=max(timings)<=1 and min(counts)>=goal-BIT_WINDOW))
        if not results[-1]['realtime_pass']:
            break
    return results


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)


def figures(out,timing,angles,charts,rows,clouds,ideal):
    fig,ax=plt.subplots(2,2,figsize=(8.5,6.1),layout='constrained')
    for axis,(tau,phase) in zip(ax[0],[(0,0),(2,0)]):
        z=charts[tau,phase]
        axis.scatter(z.real,z.imag,s=6,alpha=.25,color=COLORS[0]); axis.set(aspect='equal',title=f'QPSK Ï„ = {tau}',xlabel='I',ylabel='Q',xlim=(-1.5,1.5),ylim=(-1.5,1.5)); axis.grid(alpha=.22)
    ax[1,0].plot([r['tau'] for r in timing],[r['decision_evm_percent'] for r in timing],'o-',label='Nearest-point EVM'); ax[1,0].set(xlabel='Timing offset Ï„',ylabel='EVM (%)'); ax[1,0].legend(fontsize=8); ax[1,0].grid(alpha=.25)
    deg=np.array([r['phase_deg'] for r in angles]); ax[1,1].plot(deg,[r['reference_evm_percent'] for r in angles],'o-',label='Known-symbol EVM'); ax[1,1].plot(deg,200*np.sin(np.deg2rad(deg)/2),'--',label='Pure rotation'); ax[1,1].set(xlabel='Receiver phase setting (Â°)',ylabel='EVM (%)'); ax[1,1].grid(alpha=.25); ax[1,1].legend(fontsize=8)
    fig.savefig(out/'qpsk-timing-phase.png',dpi=165); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4.0),layout='constrained')
    grid=np.linspace(0,12,121)
    for diff,color in zip(MODES,COLORS):
        subset=[r for r in rows if r['differential']==diff]; x=[r['ebn0_db'] for r in subset]; y=np.array([r['ber'] for r in subset]); mode='Differential' if diff else 'Coherent'
        ax[0].semilogy(grid,theoretical(grid,diff),color=color,label=f'{mode} theory')
        ax[0].errorbar(x,y,yerr=(y-[r['ci95_low'] for r in subset],[r['ci95_high'] for r in subset]-y),fmt='o',color=color,markerfacecolor='white',capsize=3)
        sim=[r for r in ideal if r['differential']==diff and r['errors']]; ax[0].plot([r['ebn0_db'] for r in sim],[r['ber'] for r in sim],'x',color=color)
        ax[1].plot(x,[r['reference_evm_percent'] for r in subset],'o-',color=color,label=f'{mode} known-symbol')
        if not diff:
            ax[1].plot(x,[r['decision_evm_percent'] for r in subset],'s:',color=color,label='Nearest-point EVM')
    ax[0].plot([],[],'ko',markerfacecolor='white',label='GNU Radio (95% interval)'); ax[0].plot([],[],'kx',label='Ideal independent simulation')
    ax[0].set(xlabel='$E_b/N_0$ (dB)',ylabel='BER',ylim=(1e-6,.5)); ax[1].plot(grid,100/np.sqrt(2*10**(grid/10)),'--',color='#16816e',label='Ideal RMS AWGN'); ax[1].set(xlabel='$E_b/N_0$ (dB)',ylabel='EVM (%)');
    for axis in ax: axis.grid(alpha=.22); axis.legend(fontsize=8)
    fig.savefig(out/'qpsk-ber-evm.png',dpi=165); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(9,5.8),layout='constrained')
    for axis,(db,z) in zip(axes.ravel(),clouds.items()):
        axis.scatter(z.real,z.imag,s=4,alpha=.23,color=COLORS[0]); axis.set(title=f'{db} dB',aspect='equal',xlim=(-2,2),ylim=(-2,2),xlabel='I',ylabel='Q'); axis.grid(alpha=.22)
    fig.savefig(out/'qpsk-noise-constellations.png',dpi=165); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',required=True,type=Path); out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    assert all(digital.constellation_dqpsk().decision_maker(complex(z))==i for i,z in enumerate(CONST))
    timing,angles,charts,baseline=baseline_and_replay(out)
    rotation=ambiguity()
    rows,logs,clouds,noisy=ber_sweep(out)
    ideal=mc()
    rates=rate_benchmark()
    figures(out,timing,angles,charts,rows,clouds,ideal)
    for name,q in [('timing',timing),('phase',angles),('ambiguity',rotation),('ber',rows),('ber-blocks',logs),('ideal-awgn',ideal),('virtual-rate',rates)]: write_csv(out/f'qpsk-{name}.csv',q)
    np.savez_compressed(out/'qpsk-decision-samples.npz',**{str(k):v for k,v in clouds.items()})
    target={str(diff):float(inverse(.001,diff)) for diff in MODES}
    data=dict(gnu_radio=gr.version(),sample_rate_hz=FS,sps=SPS,alpha=ALPHA,span=SPAN,tx_amplitude=TX_SCALE,
              delay_samples=DELAY,reported_phase_control_deg=30,effective_channel_phase_deg=BASE_PHASE,
              timing=timing,phase=angles,ambiguity=rotation,ber=rows,ideal_awgn=ideal,virtual_rate=rates,
              iq=[baseline,noisy],ber_1e_3_theory_db=target)
    (out/'measurements.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print('Baseline EVM',baseline['replay_evm_percent'],'rate benchmark',rates,flush=True)


if __name__=='__main__': main()
