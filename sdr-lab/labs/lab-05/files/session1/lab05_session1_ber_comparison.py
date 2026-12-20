"""Independent ideal decision-domain AWGN simulation and Session 1 BER comparison."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'Lab-05-Part-4-BER'))
from run_part4 import theory, csv_save


def trials(points):
    rng=np.random.default_rng(55019)
    results=[]
    for level in sorted({p['ebn0_db'] for p in points}):
        gamma=10**(level/10)
        size,total=250_000,8_000_000
        amplitude=2*np.sqrt(gamma)
        def log_ratio(r):
            x=amplitude*r
            return np.log(special.i0e(x))+x-2*gamma
        threshold=optimize.brentq(log_ratio,0,amplitude+8)
        schemes=['BPSK','ASK coherent','ASK envelope']
        counts=np.zeros(len(schemes),dtype=int)
        for _ in range(total//size):
            bits=rng.integers(0,2,size,dtype=np.int8).astype(bool)
            ni,nq=rng.standard_normal((2,size))
            ask=bits*amplitude+ni
            estimated=(np.where(bits,1,-1)*np.sqrt(2*gamma)+ni>0,
                       ask>amplitude/2,np.hypot(ask,nq)>threshold)
            counts+=np.count_nonzero(np.array(estimated)!=bits,axis=1)
        for scheme,count in zip(schemes,counts):
            if any(row['scheme']==scheme and row['ebn0_db']==level for row in points):
                results.append(dict(scheme=scheme,ebn0_db=level,bits=total,errors=int(count),ber=count/total))
    return results


def make_figure(points, independent, output):
    fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained')
    colors={'BPSK':'#0f7bdc','ASK coherent':'#16816e','ASK envelope':'#ce6b21'}
    x=np.arange(0,14.01,.1)
    for scheme,color in colors.items():
        ax.semilogy(x,[theory(scheme,v) for v in x],color=color,label=f'{scheme} theory')
        subset=[row for row in points if row['scheme']==scheme]
        ebn0=[row['ebn0_db'] for row in subset]
        y=np.array([row['reference_ber'] for row in subset])
        low=y-np.array([row['ci95_low'] for row in subset])
        high=np.array([row['ci95_high'] for row in subset])-y
        ax.errorbar(ebn0,y,yerr=(low,high),linestyle='none',marker='o',markerfacecolor='white',color=color,capsize=3)
        ax.plot(ebn0,[row['handout_channel_ber_estimate'] for row in subset],linestyle='none',marker='+',color=color)
        mc=[row for row in independent if row['scheme']==scheme and row['errors']]
        ax.plot([row['ebn0_db'] for row in mc],[row['ber'] for row in mc],linestyle='none',marker='x',color=color)
    ax.plot([],[],'ko',markerfacecolor='white',label='GNU Radio bit comparison (95% interval)')
    ax.plot([],[],'k+',label='GNU Radio checker / 3')
    ax.plot([],[],'kx',label='Independent ideal AWGN simulation')
    ax.set(xlabel='$E_b/N_0$ (dB)',ylabel='Bit error rate',xlim=(0,14),ylim=(1e-7,.5),xticks=np.arange(0,15,2))
    ax.grid(which='major',alpha=.3)
    ax.legend(loc='lower left',fontsize=8)
    fig.savefig(output,dpi=165)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure',type=Path,required=True)
    parser.add_argument('--csv',type=Path,required=True)
    args=parser.parse_args()
    points=json.loads((BASE/'Lab-05-Part-4-BER/measurements.json').read_text())['points']
    rows=trials(points)
    csv_save(args.csv,rows)
    make_figure(points,rows,args.figure)


if __name__=='__main__':
    main()
