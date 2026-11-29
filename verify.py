"""Independent full-forward verification. Does not import run.py."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import correlation

import numpy as np
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent


def ranks(values):
    counts = Counter(values)
    lookup = {}
    offset = 0
    for value, count in sorted(counts.items()):
        lookup[value] = offset + (count + 1) / 2
        offset += count
    return [lookup[v] for v in values]


def verify(path):
    def read(name):
        with (path/name).open(newline='') as f:
            return list(csv.DictReader(f))
    m, d = np.load(path/'model.npz'), np.load(path/'inputs.npz')
    assert np.array_equal(np.sort(np.concatenate([d['training'], d['calibration'], d['evaluation']])),np.arange(1797))
    A,b,W,v = (m[key] for key in ('A','b','W','v'))
    frozen = W.copy()
    def features(split):
        return np.tanh(d['pixels'][d[split]].astype(float)/16 @ A + b)
    ac, ae = features('calibration'), features('evaluation')
    base = log_softmax(ae @ W + v, axis=1)
    pe, pc = np.exp(base), np.exp(log_softmax(ac @ W + v, axis=1))
    assert np.array_equal(np.rint([-.5,.5,1.5,2.5]),[0,0,2,2])
    assert ranks([1,1,3]) == [1.5,1.5,3]
    errors=[]
    by_bit={}
    for row in read('weights.csv'):
        bit,k,j,idx = (int(row[key]) for key in ('bit','k','j','id'))
        assert (k,j) == divmod(idx,32) and W[j,k] == float(row['w'])
        lim = 2**(bit-1)-1
        M = abs(frozen).max()
        s = M/lim
        code = max(-lim,min(lim,round(float(W[j,k]/s))))
        target = {lim:M,-lim:-M}.get(code, s*code)
        assert code==int(row['code']) and target == float(row['q']) and s == float(row['scale'])
        w = W[j,k]
        S = np.mean(ac[:,j]**2 * pc[:,k] * (1-pc[:,k]))
        entry = dict(id=idx, q=target, e=target-w, S=S,U=w*w,V=(target-w)**2)
        entry.update(P=S*entry['U'],Q=S*entry['V'])
        for field in ('S','U','V','P','Q','e'):
            assert np.isclose(entry[field],float(row[field]),rtol=2e-12,atol=1e-17)
        for field,val in [('DP',0.),('DQ',target)]:
            W[j,k] = val
            assert np.count_nonzero(W != frozen) == int(val != w)
            after = log_softmax(ae @ W + v, axis=1)
            cost = np.sum(pe*(base-after),axis=1).mean()
            errors.append(abs(cost-float(row[field])))
            assert errors[-1] <= 2e-13 and cost >= -1e-12
            W[j,k] = w
            assert np.array_equal(W,frozen) and np.array_equal(log_softmax(ae @ W+v,axis=1),base)
            entry[field]=cost
        if target == 0:
            assert entry['DP']==entry['DQ']
        if target == w:
            assert entry['DQ']==0
        by_bit.setdefault(bit,[]).append(entry)
    assert set(by_bit) == {3,4}
    for entries in by_bit.values():
        assert [e['id'] for e in entries] == list(np.flatnonzero(frozen.T.flatten()))
    def rho(entries,a,b):
        return correlation(ranks([e[a] for e in entries]),ranks([e[b] for e in entries]))
    rank_errors=[]
    for row in read('spearman.csv'):
        entries = by_bit[int(row['bit'])]
        key = row['statistic']
        if key == 'DP:DQ_nonzero_target':
            entries=[e for e in entries if e['q']!=0]
            val=rho(entries,'DP','DQ')
        elif key.startswith('gain'):
            combined,component,damage = ('P','U','DP') if key=='gain_DP' else ('Q','V','DQ')
            val = rho(entries,combined,damage)-rho(entries,component,damage)
        else:
            val = rho(entries,*key.split(':'))
        rank_errors.append(abs(val-float(row['value'])))
        assert len(entries)==int(row['n']) and rank_errors[-1]<1e-12
    for row in read('quality.csv'):
        vals=[e[row['variable']] for e in by_bit[int(row['bit'])]]
        counts=Counter(vals)
        assert int(row['exact_zero'])==counts[0] and int(row['near_inclusive'])==sum(abs(x)<=1e-12 for x in vals)
        assert int(row['tied_members'])==sum(n for n in counts.values() if n>1)
    # Test predictive curvature by central differences on a separate 3-class example.
    z=np.array([.7,-.2,.1]); lp=log_softmax(z); p=np.exp(lp); a=1.3; h=1e-4
    def small(d):
        return p @ (lp-log_softmax(z+[0,a*d,0]))
    theory_err=abs((small(h)+small(-h))/h**2-a*a*p[1]*(1-p[1]))
    assert theory_err<1e-7
    # For the constraint x0=.7, minimize directly over x1 in a 2D quadratic.
    H=np.array([[3.,1.],[1.,2.]])
    dx=np.array([.7,-.35]); obs=dx @ H @ dx/2
    assert np.isclose(obs,.7**2/(2*np.linalg.inv(H)[0,0]))
    output=dict(status='PASS',full_forward_checks=len(errors),restorations=len(errors),
                max_abs_kl_difference=max(errors),rank_checks=len(rank_errors),
                max_abs_rank_difference=max(rank_errors),finite_difference_curvature_error=theory_err,
                constrained_quadratic_cost=obs, independent_correct=int((pe.argmax(1)==d['labels'][d['evaluation']]).sum()))
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=root/'results')
    with threadpool_limits(limits=1):
        verify(parser.parse_args().out)
