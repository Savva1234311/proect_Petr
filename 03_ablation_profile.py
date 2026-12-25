# -*- coding: utf-8 -*-
"""Этап 4: абляции (устойчивость решения) + профили классов."""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import os, json

OUT = r'C:\Users\Volter\Desktop\проект\work'
g = pd.read_pickle(os.path.join(OUT, 'clean.pkl')).set_index('Time')
lab = pd.read_pickle(os.path.join(OUT, 'labels.pkl'))
final = lab['cluster_smooth'].values
spb = 12

def build_features(g, spb, wedge_thr=0.85, win_mult=1.0, with_pressure=False,
                   use_load=False, use_raw_rop=False):
    m = int(10 * spb * win_mult)
    feat = pd.DataFrame(index=g.index)
    if use_raw_rop:
        feat['rop_proxy'] = g['ROP'].rolling(m, min_periods=spb).mean()
    else:
        feat['rop_proxy'] = g['Depth'].diff().clip(lower=0).rolling(m, min_periods=spb).sum() * 12
    feat['tool_speed'] = g['BitDepth'].diff().rolling(int(15*spb*win_mult), min_periods=spb).mean() * 12
    feat['log_bitpos'] = np.log10(g['BitPosition'] + 1.0)
    feat['log_bitdepth'] = np.log10(g['BitDepth'].clip(lower=0) + 1.0)
    feat['flow'] = g['InletFlow'].rolling(int(2*spb*win_mult), min_periods=spb).mean()
    feat['rotor'] = g['Turn_rotor'].rolling(int(2*spb*win_mult), min_periods=spb).mean()
    feat['block_speed'] = g['TravelingBlockPosition'].diff().abs().rolling(int(2*spb*win_mult), min_periods=spb).mean() * 12
    feat['block_std'] = g['TravelingBlockPosition'].rolling(int(5*spb*win_mult), min_periods=spb).std()
    feat['wedge_open_frac'] = (g['WedgePosition'] > wedge_thr).astype(float).rolling(int(5*spb*win_mult), min_periods=spb).mean()
    if use_load:
        feat['load'] = g['Load'].rolling(int(2*spb*win_mult), min_periods=spb).mean()
    else:
        feat['hook_empty_frac'] = (g['HL'] < 20).astype(float).rolling(int(2*spb*win_mult), min_periods=spb).mean()
    if with_pressure:
        feat['pressure'] = g['ManifoldPressure'].rolling(int(2*spb*win_mult), min_periods=spb).mean()
    feat['gap'] = g['gap']
    feat = feat.dropna(subset=[c for c in feat.columns if c != 'gap'])
    fv = feat[~feat['gap']].drop(columns='gap')
    X = fv.values.copy()
    for i, name in enumerate(fv.columns):
        if name in ('rop_proxy', 'tool_speed', 'block_speed', 'block_std', 'load', 'pressure'):
            X[:, i] = np.sign(X[:, i]) * np.log1p(np.abs(X[:, i]))
    X = (X - X.mean(0)) / X.std(0)
    return fv, X

def run(fv, X):
    km = KMeans(n_clusters=9, n_init=20, random_state=1).fit(X)
    return km.labels_

def smooth(labels, w=12, min_seg=24):
    s = pd.Series(labels)
    s = s.rolling(w, center=True, min_periods=1).apply(lambda x: np.bincount(x.astype(int)).argmax(), raw=True).astype(int)
    s = s.copy(); changed = True
    while changed:
        changed = False
        b = np.where(np.diff(s.values) != 0)[0]
        bounds = np.concatenate([[0], b+1, [len(s)]])
        for i in range(len(bounds)-1):
            a0, a1 = bounds[i], bounds[i+1]
            if a1-a0 < min_seg:
                left = s.values[a0-1] if a0 > 0 else None
                right = s.values[a1] if a1 < len(s) else None
                s.iloc[a0:a1] = left if left is not None else right
                changed = True; break
    return s.values

base_fv, base_X = build_features(g, spb)
base_lab = run(base_fv, base_X)
base_fin = smooth(base_lab)
print('базовая разметка == сохранённая:', np.array_equal(base_fin, final))
print('ARI(база, финал):', adjusted_rand_score(base_fin, final))

abl = {}
tests = {
    'wedge_thr_0.5':  dict(wedge_thr=0.5),
    'wedge_thr_0.95': dict(wedge_thr=0.95),
    'windows_x0.5':   dict(win_mult=0.5),
    'windows_x2':     dict(win_mult=2.0),
    'plus_pressure':  dict(with_pressure=True),
    'use_load':       dict(use_load=True),
    'raw_rop':        dict(use_raw_rop=True),
}
for name, kw in tests.items():
    fv, X = build_features(g, spb, **kw)
    l = smooth(run(fv, X))
    a = adjusted_rand_score(final, l)
    abl[name] = round(float(a), 3)
    print(f'{name}: ARI с итоговой = {a:.3f}')

json.dump(abl, open(os.path.join(OUT, 'ablations.json'), 'w'), indent=1)

# ---------- Профили классов ----------
prof = base_fv.copy()
prof['cluster'] = final
med = prof.groupby('cluster').median()
med.to_pickle(os.path.join(OUT, 'medians.pkl'))

# длительности классов в часах (валидные точки, 5 с на точку)
hours = pd.Series(final).value_counts().sort_index() * 5 / 3600
print('\nЧасы на класс:\n', hours.round(1))

# прирост глубины на класс (м бурения внутри класса)
gd = g['Depth'].diff().clip(lower=0).reindex(base_fv.index).fillna(0)
gd.groupby(final).sum().to_pickle(os.path.join(OUT, 'depth_gain.pkl'))
print('\nПрирост глубины по классам, м:\n', gd.groupby(final).sum().round(1))
print('\nМедианы признаков по классам:\n', med.round(2))
