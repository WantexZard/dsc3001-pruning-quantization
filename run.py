"""Train and measure the frozen Digits protocol. No network access required."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import scipy
import sklearn
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train(x, y, c):
    rng = np.random.default_rng(c['training_seed'])
    def glorot(n, m):
        bound = np.sqrt(6 / (n + m))
        return rng.uniform(-bound, bound, size=(n, m))
    h = c['hidden']
    A, b, W, v = glorot(x.shape[1], h), np.zeros(h), glorot(h, 10), np.zeros(10)
    params = (A, b, W, v)
    first = [np.zeros_like(z) for z in params]
    second = [np.zeros_like(z) for z in params]
    targets = np.eye(10)[y]
    for step in range(1, c['steps'] + 1):
        a = np.tanh(x @ A + b)
        err = (softmax(a @ W + v, axis=1) - targets) / len(y)
        hidden_err = (err @ W.T) * (1 - a*a)
        grads = (x.T @ hidden_err, hidden_err.sum(0), a.T @ err, err.sum(0))
        for i, (parameter, grad) in enumerate(zip(params, grads)):
            first[i] = c['beta1']*first[i] + (1-c['beta1'])*grad
            second[i] = c['beta2']*second[i] + (1-c['beta2'])*grad**2
            m = first[i] / (1-c['beta1']**step)
            s = second[i] / (1-c['beta2']**step)
            parameter -= c['lr'] * m / (np.sqrt(s) + c['epsilon'])
    return params


def finite_damage(a, p, d):
    t = a * d
    return np.mean(np.log1p(p * np.expm1(t)) - p*t)


def measure(W, a_eval, p_eval, sensitivity, bits):
    rows = []
    maximum = np.max(abs(W))
    for bit in bits:
        limit = 2**(bit-1)-1
        scale = maximum/limit
        for k, j in np.ndindex(W.T.shape):
            w = W[j,k]
            if w == 0:
                continue
            code = int(np.clip(np.rint(w/scale), -limit, limit))
            q = np.sign(code)*maximum if abs(code) == limit else code*scale
            e, s = q-w, sensitivity[j,k]
            rows.append(dict(bit=bit, id=W.shape[0]*k+j, k=k, j=j, w=w, code=code,
                             scale=scale, q=q, e=e, S=s, U=w*w, V=e*e, P=s*(w*w), Q=s*(e*e),
                             DP=finite_damage(a_eval[:,j], p_eval[:,k], -w),
                             DQ=finite_damage(a_eval[:,j], p_eval[:,k], e)))
    return rows


def summaries(rows, c):
    results, quality = [], []
    for bit in c['bits']:
        selected = [r for r in rows if r['bit'] == bit]
        cols = {key:np.array([r[key] for r in selected]) for key in selected[0]}
        def rho(x, y, mask=slice(None)):
            a, b = cols[x][mask], cols[y][mask]
            if min(len(np.unique(a)), len(np.unique(b))) < 2:
                return None
            return float(spearmanr(a,b).statistic)
        pairs = [(s,d) for s in ('S','U','V','P','Q') for d in ('DP','DQ')]
        pairs += [('P','Q'), ('DP','DQ'), ('U','V')]
        values = {(s,d):rho(s,d) for s,d in pairs}
        n = len(selected)
        for (s,d),v in values.items():
            results.append(dict(bit=bit, statistic=f'{s}:{d}', n=n, value=v))
        for s, base, damage in [('P','U','DP'),('Q','V','DQ')]:
            a,b = values[s,damage],values[base,damage]
            results.append(dict(bit=bit, statistic=f'gain_{damage}', n=n,
                                value=None if a is None or b is None else a-b))
        active = cols['q'] != 0
        results.append(dict(bit=bit, statistic='DP:DQ_nonzero_target', n=int(active.sum()),
                            value=rho('DP','DQ',active)))
        for name in ('q','e','S','U','V','P','Q','DP','DQ'):
            v = cols[name]
            assert np.isfinite(v).all()
            counts = np.unique(v, return_counts=True)[1]
            exact = int((v == 0).sum())
            near = int((abs(v) <= c['zero_atol']).sum())
            quality.append(dict(bit=bit, variable=name, n=n, exact_zero=exact,
                                near_inclusive=near, near_only=near-exact,
                                tied_members=int(counts[counts>1].sum()), min=float(v.min()), max=float(v.max())))
        assert np.all(cols['DP'] >= -c['zero_atol']) and np.all(cols['DQ'] >= -c['zero_atol'])
        assert np.array_equal(cols['DP'][~active], cols['DQ'][~active])
    return results, quality


def main(out):
    c = json.loads((ROOT/'config.json').read_text())
    out.mkdir(parents=True, exist_ok=False)
    pixels, labels = load_digits(return_X_y=True)
    x = pixels / c['pixel_divisor']
    remaining, evaluation = train_test_split(np.arange(len(x)), test_size=c['eval_size'],
                                             random_state=c['eval_seed'], stratify=labels)
    training, calibration = train_test_split(remaining, test_size=c['cal_size'],
                                             random_state=c['cal_seed'], stratify=labels[remaining])
    np.savez_compressed(out/'inputs.npz', pixels=pixels.astype('uint8'), labels=labels.astype('uint8'),
                        training=training, calibration=calibration, evaluation=evaluation)
    A,b,W,v = train(x[training],labels[training],c)
    np.savez(out/'model.npz', A=A,b=b,W=W,v=v)
    def baseline(ids):
        a = np.tanh(x[ids] @ A + b)
        return a, softmax(a @ W + v, axis=1)
    a_cal,p_cal = baseline(calibration)
    a_eval,p_eval = baseline(evaluation)
    S = (a_cal**2).T @ (p_cal*(1-p_cal)) / len(calibration)
    rows = measure(W,a_eval,p_eval,S,c['bits'])
    write_rows(out/'weights.csv', rows)
    stats, quality = summaries(rows,c)
    write_rows(out/'spearman.csv', stats)
    write_rows(out/'quality.csv', quality)
    meta = dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__,
                blas=[{k:v for k,v in lib.items() if k != 'filepath'} for lib in threadpool_info()],
                input_pixels_sha256=hashlib.sha256(pixels.astype('uint8').tobytes()).hexdigest(),
                original=W.size, excluded=int((W==0).sum()), eligible=int((W!=0).sum()),
                eval_correct=int((p_eval.argmax(1)==labels[evaluation]).sum()), eval_n=len(evaluation),
                max_abs=float(abs(W).max()), cal_n=len(calibration), train_n=len(training),
                protocol_sha256=hashlib.sha256((ROOT/'protocol.md').read_bytes()).hexdigest(),
                config_sha256=hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest())
    (out/'run.json').write_text(json.dumps(meta, indent=2),encoding='utf-8')
    print('Finished training and writing', len(rows), 'matched bit/coordinate rows to',out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'rerun')
    with threadpool_limits(limits=1):
        main(parser.parse_args().out)
