"""PCM/PWM pre-lab, using finite GNU Radio flowgraphs and NumPy/SciPy references.
Run in a GNU Radio Python environment:
  python pcm_pwm_prelab.py --voice audio/voice-synth.wav --out path/to/output
"""

import argparse
import json
from math import gcd
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import analog, blocks, digital, filter, gr, vocoder
from scipy import optimize, signal, special
from scipy.io import wavfile

BLUE, TEAL, ORANGE = '#0f7bdc', '#16816e', '#ce6b21'
SEED = 406


def run_chain(data, source, chain, sink):
    graph = gr.top_block()
    graph.connect(source(data.tolist(), False), *chain, sink)
    graph.run()
    return np.asarray(sink.data())


def theory_sqnr(n, peak=1):
    return 10*np.log10(1.5) + 20*n*np.log10(2) + 20*np.log10(peak)


def sqnr(reference, reproduced):
    return float(10*np.log10(np.mean(reference**2)/np.mean((reproduced-reference)**2)))


def tone(freq, fs, peak, duration=1, sine=False):
    phase = 2*np.pi*freq*np.arange(round(fs*duration))/fs
    return peak*(np.sin(phase) if sine else np.cos(phase))


def quantize(x, n):
    half = 1 << (n-1)
    codes = np.clip(np.rint(x*half), -half, half-1).astype(np.int32)
    return codes, codes/half


def encode(codes, n):
    return (((codes + (1 << (n-1)))[:, None] >> np.arange(n-1,-1,-1)) & 1).astype(np.uint8).ravel()


def decode(bits, n):
    if n < 1 or len(bits) % n or not np.isin(bits, [0,1]).all():
        raise ValueError('Expected complete binary PCM words')
    return (np.asarray(bits).reshape(-1,n) @ (1 << np.arange(n-1,-1,-1))) - (1 << (n-1))


def native_quantize(x, n):
    q = 1 << (n-1)
    chain = [blocks.multiply_const_ff(q), blocks.float_to_short(1,1),
             blocks.short_to_float(1,1), blocks.multiply_const_ff(1/q)]
    return run_chain(x, blocks.vector_source_f, chain, blocks.vector_sink_f())


def codec(x, a_law=False):
    encoder, decoder = ((vocoder.alaw_encode_sb(),vocoder.alaw_decode_bs()) if a_law else
                        (vocoder.ulaw_encode_sb(),vocoder.ulaw_decode_bs()))
    chain = [blocks.float_to_short(1,32767), encoder, decoder, blocks.short_to_float(1,32767)]
    return run_chain(x, blocks.vector_source_f, chain, blocks.vector_sink_f())


def spectra_amplitudes(x):
    a = 2*np.abs(np.fft.rfft(x))/len(x)
    a[0] /= 2
    return a


def peak_hz(x, fs):
    magnitude = spectra_amplitudes(x)
    return int(np.argmax(magnitude[1:])+1)*fs/len(x)


def save(fig, target):
    fig.savefig(target,dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def uniform_and_compand(path):
    x = tone(997,8000,.9,sine=True)
    nbits = (2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)
    uniform = []
    for n in nbits:
        codes, result = quantize(x,n)
        assert np.array_equal(decode(encode(codes,n),n),codes)
        native = native_quantize(x,n)
        uniform.append(dict(bits=n,full_scale_theory=float(theory_sqnr(n)),peak_0_9_theory=float(theory_sqnr(n,.9)),
                            native_sqnr_db=sqnr(x,native),python_sqnr_db=sqnr(x,result)))
    companding = []
    for db in range(-60,1,1):
        x = tone(997,8000,.999*10**(db/20),sine=True)
        companding.append(dict(level_dbfs=db,uniform_db=sqnr(x,native_quantize(x,8)),
                              ulaw_db=sqnr(x,codec(x)),alaw_db=sqnr(x,codec(x,True)),
                              uniform_theory_db=float(theory_sqnr(8,10**(db/20)))))
    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    ax = axes[0]
    for key,label,style,color in [('full_scale_theory','Full-scale sine theory','--',ORANGE),
                                 ('peak_0_9_theory','0.9-peak sine theory',':',TEAL),
                                 ('native_sqnr_db','GNU Radio, 0.9 peak','o-',BLUE)]:
        ax.plot(nbits,[r[key] for r in uniform],style,color=color,label=label,markersize=3)
    ax.set(xlabel='Quantizer bits',ylabel='SQNR (dB)',title='Uniform PCM',xticks=[2,4,6,8,10,12,14,16])
    ax = axes[1]
    for key,label,color in [('uniform_db','Uniform 8-bit',BLUE),('ulaw_db','G.711 μ-law',TEAL),('alaw_db','G.711 A-law',ORANGE)]:
        ax.plot([row['level_dbfs'] for row in companding],[row[key] for row in companding],label=label,color=color)
    ax.set(xlabel='Sine peak relative to full scale (dBFS)',ylabel='SQNR (dB)',title='Native companders',ylim=(-1,54))
    for ax in axes: ax.grid(alpha=.22); ax.legend(fontsize=8,loc='best')
    save(fig,path/'pcm-sqnr.png')
    return uniform,companding


def sampling(path):
    source_fs = 48000
    alias = []
    for fs in (8000,6000):
        for input_hz in (3000,5000,7000,9000,13000):
            sig=tone(input_hz,source_fs,.9)
            down=run_chain(sig,blocks.vector_source_f,[blocks.keep_one_in_n(gr.sizeof_float,source_fs//fs)],blocks.vector_sink_f())
            expected=abs((input_hz + fs/2)%fs-fs/2)
            measured=peak_hz(down,fs)
            assert measured==expected
            alias.append(dict(fs_hz=fs,source_hz=input_hz,theory_alias_hz=expected,measured_hz=measured))
    fs = 8000
    sig=tone(1000,fs,.9)
    hold=run_chain(sig,blocks.vector_source_f,[blocks.repeat(gr.sizeof_float,6)],blocks.vector_sink_f())
    demod=signal.filtfilt(signal.firwin(255,3700,fs=source_fs),[1],hold)
    spec=spectra_amplitudes(hold)
    exact=lambda freq: abs(np.sinc(freq/fs)/np.sinc(freq/source_fs))
    cont=20*np.log10(abs(np.sinc(7000/fs)/np.sinc(1000/fs)))
    sampled=20*np.log10(exact(7000)/exact(1000))
    test=dict(first_image_hz=7000,continuous_hold_db=float(cont),discrete_hold_db=float(sampled),
              measured_db=float(20*np.log10(spec[7000]/spec[1000])))
    aa=signal.firwin(409,3700,fs=source_fs,window=('kaiser',7.9))
    f,h=signal.freqz(aa,fs=source_fs,worN=32768)
    passband=20*np.log10(np.maximum(abs(h[f<=3400]),1e-14))
    stop=20*np.log10(np.max(abs(h[f>=4000])))
    design=dict(taps=len(aa),passband_edge_hz=3400,stopband_edge_hz=4000,cutoff_hz=3700,
                max_passband_deviation_db=float(np.max(abs(passband))),worst_stopband_db=float(stop))
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for fs,color in [(8000,BLUE),(6000,ORANGE)]:
        a=[r for r in alias if r['fs_hz']==fs]
        axs[0].plot([r['source_hz']/1000 for r in a],[r['measured_hz']/1000 for r in a],'o--',color=color,label=f'{fs/1000:g} kS/s')
    axs[0].set(xlabel='Original tone (kHz)',ylabel='Observed tone (kHz)',title='Aliasing with AA bypassed')
    grid=np.arange(0,17001,1000)
    for values,color,label in [(spec,BLUE,'ZOH'),(spectra_amplitudes(demod),TEAL,'After LPF')]:
        a=20*np.log10(np.maximum(values[grid]/values[1000],1e-6))
        axs[1].plot(grid/1000,a,'o',color=color,label=label,markersize=4)
    axs[1].set(xlabel='Frequency (kHz)',ylabel='Level relative to 1 kHz (dB)',title='Hold images and reconstruction',ylim=(-85,4))
    for ax in axs: ax.legend(fontsize=8); ax.grid(alpha=.22)
    save(fig,path/'pcm-sampling.png')
    return alias,test,design


def link(path,rng):
    sig=tone(997,8000,.9,sine=True)
    signed,_=quantize(sig,8)
    u=(signed+128).astype(np.uint8)
    bits=run_chain(u,blocks.vector_source_b,[blocks.unpack_k_bits_bb(8)],blocks.vector_sink_b()).astype(np.uint8)
    restored=run_chain(bits,blocks.vector_source_b,[blocks.pack_k_bits_bb(8)],blocks.vector_sink_b()).astype(np.uint8)
    assert np.array_equal(bits,encode(signed,8)) and np.array_equal(u,restored)
    rb,sps=64000,8
    tx=rng.integers(0,2,2_000_000,dtype=np.uint8)
    g=gr.top_block(); src=blocks.vector_source_b(tx.tolist(),False)
    noise=analog.noise_source_f(analog.GR_GAUSSIAN,.35,427)
    add=blocks.add_ff(1); received=blocks.vector_sink_b()
    g.connect(src,blocks.char_to_float(1,1),blocks.multiply_const_ff(2),blocks.add_const_ff(-1),(add,0))
    g.connect(noise,(add,1)); g.connect(add,digital.binary_slicer_fb(),received); g.run()
    errors=int(np.count_nonzero(tx!=np.asarray(received.data(),dtype=np.uint8)))
    reference_ber=float(special.ndtr(-1/.35))
    assert abs(errors-len(tx)*reference_ber)<5*np.sqrt(len(tx)*reference_ber*(1-reference_ber))
    bipolar=2.*tx[:800].astype(float)-1; rectangular=np.repeat(bipolar,sps)
    y=rectangular+rng.normal(0,.35,len(rectangular)); fs=rb*sps
    taps=signal.firwin(65,32e3,fs=fs); limited=signal.lfilter(taps,[1.],y)
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.5),layout='constrained')
    f=np.linspace(0,3*rb,901)
    amp=(np.sinc(f/rb)/np.sinc(f/fs))**2
    axs[0].plot(f/1e3,10*np.log10(np.maximum(amp,1e-6)),color=BLUE); axs[0].axvline(rb/1e3,ls='--',color=ORANGE)
    axs[0].set(title='Rectangular NRZ power',xlabel='Frequency (kHz)',ylabel='Relative PSD (dB)',ylim=(-55,2))
    for ax,stream,delay,title in [(axs[1],y,0,'σ = 0.35'),(axs[2],limited,32,'32 kHz LPF and AWGN')]:
        windows=np.array([stream[i*sps+delay:i*sps+delay+2*sps] for i in range(10,110)])
        ax.plot(np.arange(2*sps)/sps,windows.T,color=BLUE,alpha=.12,lw=.8); ax.axvline(.5,ls='--',color=ORANGE)
        ax.set(title=title,xlabel='Time / bit period',ylabel='Level',ylim=(-2,2))
    for ax in axs: ax.grid(alpha=.22)
    save(fig,path/'pcm-link.png')
    return dict(words=len(u),roundtrip_errors=int(np.count_nonzero(restored!=u)),sample_rate_hz=8000,bits_per_word=8,bit_rate=rb,
                first_null_hz=rb,minimum_nyquist_hz=rb/2,line_clock_hz=fs,noise_sigma=.35,test_bits=len(tx),errors=errors,
                measured_ber=errors/len(tx),theory_ber=reference_ber)


def bessel_line(h, multiple, amplitude):
    # Coefficients of a rising saw, with the carrier fixed at its reset at t=0.
    result=complex(.5 if h==0 else amplitude/4 if abs(h)==1 else 0)
    for n in range(-16,17):
        if n==0: continue
        k=h-n*multiple
        result+=((k==0)-(-1.)**n*(-1j)**k*special.jv(k,n*np.pi*amplitude))/(2j*np.pi*n)
    return abs(result)*(2 if h else 1)


def pulse_edges(multiple, amplitude):
    starts=np.arange(multiple)/multiple
    ends=[optimize.brentq(lambda t: 2*multiple*(t-left)-1-amplitude*np.cos(2*np.pi*t),left,left+1/multiple)
          for left in starts]
    return starts,np.array(ends)


def exact_line(h, edges):
    a,b=edges
    if h==0: return float(np.sum(b-a))
    w=2j*np.pi*h
    return float(2*abs(np.sum((np.exp(-w*a)-np.exp(-w*b))/w)))


def pwm_wave(fin,fc,fs,amplitude,seconds):
    n=np.arange(round(seconds*fs),dtype=np.int64)
    message=amplitude*np.cos(2*np.pi*fin*n/fs)
    carrier=2*((n*fc)%fs)/fs-1
    pulse=run_chain(message-carrier,blocks.vector_source_f,[blocks.threshold_ff(0,0,0)],blocks.vector_sink_f())
    return message,pulse


def reconstruct(fin,fc,fs,amplitude,pass_hz,stop_hz):
    reference,pulse=pwm_wave(fin,fc,fs,amplitude,.08)
    # Anti-image low-pass resampling, then an explicitly specified audio passband.
    target=48000; common=gcd(target,fs)
    clean=signal.resample_poly(pulse,target//common,fs//common)
    fir=signal.firwin(361,(pass_hz+stop_hz)/2,fs=target,window=('kaiser',7.9))
    recovered=2*(signal.filtfilt(fir,[1.],clean)-.5)
    ref=tone(fin,target,amplitude,.08)
    valid=slice(1000,-1000)
    t=np.arange(len(ref))/target
    ab=np.linalg.lstsq(np.column_stack((np.cos(2*np.pi*fin*t),np.sin(2*np.pi*fin*t)))[valid],recovered[valid],rcond=None)[0]
    snr=sqnr(ref[valid],recovered[valid])
    return dict(fc_hz=fc,fs_hz=fs,message_hz=fin,peak=amplitude,recovery_db=snr,recovered_peak=float(np.linalg.norm(ab))), t,ref,recovered


def pwm(path):
    edges=pulse_edges(10,.5)
    fc3=pulse_edges(3,.5)
    lines=[]
    for h in range(13):
        coeff=bessel_line(h,10,.5)
        measured=exact_line(h,edges)
        assert abs(coeff-measured)<2e-8
        lines.append(dict(khz=h,bessel_peak=coeff,exact_edge_peak=measured))
    ex=pulse_edges(16,.8)
    message=exact_line(1,ex)
    relative={str(h*500):float(20*np.log10(exact_line(h,ex)/message)) for h in (15,16,17)}
    _, sampled=pwm_wave(500,8000,480000,.8,.1)
    bins=spectra_amplitudes(sampled)
    sampled_relative={str(h*500):float(20*np.log10(bins[h*50]/bins[50])) for h in (15,16,17)}
    recovery=[reconstruct(500,fc,480000,.8,3000,4000) for fc in (8000,2000)]
    chk=[reconstruct(f,24000,4_800_000,.8,3000,5000)[0] for f in (500,1000,3000)]
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    axs[0].stem([r['khz'] for r in lines],[r['exact_edge_peak'] for r in lines],linefmt=BLUE,markerfmt='o',basefmt=' ')
    axs[0].set(title='Natural PWM spectrum · 10 kHz carrier',xlabel='Frequency (kHz)',ylabel='Peak amplitude (DC shown directly)',xticks=range(0,13,2))
    for (row,t,ref,y),color in zip(recovery,(BLUE,ORANGE)):
        s=slice(1000,1290); axs[1].plot(1000*t[s],y[s],label=f"{row['fc_hz']/1000:g} kHz carrier · {row['recovery_db']:.1f} dB",color=color)
    axs[1].plot(1000*t[s],ref[s],'--',color='#545f6a',label='Message',lw=1)
    axs[1].set(title='Low-pass recovery · 500 Hz message',xlabel='Time (ms)',ylabel='Amplitude'); axs[1].legend(fontsize=8)
    for ax in axs: ax.grid(alpha=.22)
    save(fig,path/'pwm-spectrum.png')
    return dict(lines=lines,example4_levels_dbc=relative,example4_sampled_levels_dbc=sampled_relative,
                overlapping_3khz_case=dict(fundamental_peak=exact_line(1,fc3),second_harmonic_peak=exact_line(2,fc3)),
                recovery_comparison=[x[0] for x in recovery],design_check=chk)


def speech(path,voice,rng):
    fs,x=wavfile.read(voice)
    if fs!=48000 or x.ndim!=1: raise ValueError('Use mono speech sampled at 48 kHz')
    x=x.astype(np.float64); x/=np.max(abs(x))
    dest=path/'audio'; dest.mkdir(parents=True,exist_ok=True)
    def listen_file(name,data): wavfile.write(dest/name,fs,np.rint(np.clip(data*.45,-1,1)*32767).astype('<i2'))
    listen_file('speech-original.wav',x)
    measures=[]
    for n in range(2,17):
        codes,y=quantize(x,n)
        assert np.array_equal(decode(encode(codes,n),n),codes)
        measures.append(dict(bits=n,speech_sqnr_db=sqnr(x,y),full_scale_sine_theory_db=float(theory_sqnr(n)),
                             same_power_uniform_model_db=float(10*np.log10(np.mean(x*x)*12/(2/2**n)**2))))
        if n in (2,4,6,8,12): listen_file(f'speech-pcm-{n}bit.wav',y)
    codes,y=quantize(x,8); payload=encode(codes,8); bit_errors=[]
    for level in (1e-4,1e-3,1e-2):
        mask=rng.random(len(payload))<level; rec=decode(payload^mask,8)/128
        tag=f'{level:.0e}'.replace('e-0','e-')
        listen_file(f'speech-pcm-8bit-errors-{tag}.wav',rec)
        bit_errors.append(dict(p=level,flips=int(mask.sum()),total_bits=len(payload),word_error_count=int(np.count_nonzero(rec!=y)),sqnr_db=sqnr(x,rec)))
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    for key,label,color,style in [('speech_sqnr_db','Synthetic speech measured',BLUE,'o-'),('full_scale_sine_theory_db','Full-scale sine theory',ORANGE,'--'),('same_power_uniform_model_db','Uniform model at the speech RMS',TEAL,':')]:
        ax.plot([r['bits'] for r in measures],[r[key] for r in measures],style,color=color,label=label,markersize=3)
    ax.set(title='PCM word length and speech SQNR',xlabel='Bits per sample',ylabel='SQNR (dB)'); ax.grid(alpha=.22); ax.legend(fontsize=8)
    save(fig,path/'pcm-speech.png')
    return dict(sample_rate=fs,samples=len(x),duration_s=len(x)/fs,power=float(np.mean(x*x)),sqnr=measures,bit_errors=bit_errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--voice',type=Path,required=True); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    uniform,compand=uniform_and_compand(args.out)
    alias,hold,filter_design=sampling(args.out)
    result=dict(gnu_radio=gr.version(),uniform=uniform,companding=compand,alias=alias,hold=hold,filter_design=filter_design,
                link=link(args.out,rng),pwm=pwm(args.out),voice=speech(args.out,args.voice,rng))
    (args.out/'measurements.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('GNU Radio',gr.version(),'PCM, line noise, PWM, and speech results saved.')
    print(result['hold'],result['link'],result['pwm']['recovery_comparison'],result['pwm']['design_check'])


if __name__=='__main__': main()
