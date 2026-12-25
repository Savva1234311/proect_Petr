# -*- coding: utf-8 -*-
"""Этап 3-4: кластеризация, сравнение моделей, сглаживание, стабильность."""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
import os, time, json

OUT = r'C:\Users\Volter\Desktop\проект\work'
feat = pd.read_pickle(os.path.join(OUT, 'features.pkl'))
X = np.load(os.path.join(OUT, 'X_scaled.npy'))
t = feat.index
print('X:', X.shape)

rng = np.random.default_rng(42)
sub_idx = rng.choice(len(X), 20000, replace=False)

# ---------- KMeans, несколько seed для стабильности ----------
km_runs = []
for seed in [0, 1, 2]:
    t0 = time.time()
    km = KMeans(n_clusters=9, n_init=20, random_state=seed).fit(X)
    lab = km.labels_
    sil = silhouette_score(X[sub_idx], lab[sub_idx])
    db = davies_bouldin_score(X[sub_idx], lab[sub_idx])
    km_runs.append(dict(seed=seed, inertia=km.inertia_, silhouette=sil, db=db,
                        labels=lab, time=time.time()-t0))
    print(f'KMeans seed={seed}: inertia={km.inertia_:.1f} sil={sil:.3f} db={db:.3f} {time.time()-t0:.0f}с')

best = min(km_runs, key=lambda r: r['inertia'])
lab_km = best['labels']

# стабильность: ARI между seed
aris = [adjusted_rand_score(km_runs[i]['labels'], km_runs[j]['labels'])
        for i in range(3) for j in range(i+1, 3)]
print('ARI между seed (пары 0-1, 0-2, 1-2):', [round(a, 4) for a in aris])

# ---------- GMM для сравнения ----------
t0 = time.time()
gmm = GaussianMixture(n_components=9, covariance_type='full', random_state=0, n_init=3).fit(X)
lab_gmm = gmm.predict(X)
sil_gmm = silhouette_score(X[sub_idx], lab_gmm[sub_idx])
db_gmm = davies_bouldin_score(X[sub_idx], lab_gmm[sub_idx])
print(f'GMM: sil={sil_gmm:.3f} db={db_gmm:.3f} {time.time()-t0:.0f}с')

def n_segments(labels, index):
    s = pd.Series(labels, index=index)
    return int((s != s.shift()).sum())

print('Сегментов KMeans:', n_segments(lab_km, t), ' GMM:', n_segments(lab_gmm, t))

# ---------- Сглаживание: скользящая мода 60 с + слияние коротких сегментов ----------
W = 12  # 60 с на сетке 5 с
s_raw = pd.Series(lab_km, index=np.arange(len(lab_km)))
def mode_smooth(s, w):
    return s.rolling(w, center=True, min_periods=1).apply(lambda x: np.bincount(x.astype(int)).argmax(), raw=True).astype(int)
s_sm = mode_smooth(s_raw, W)

MIN_SEG = 24  # 2 минуты = 24 сэмпла
def merge_short(s, min_seg):
    s = s.copy()
    changed = True
    while changed:
        changed = False
        # границы сегментов
        b = np.where(np.diff(s.values) != 0)[0]
        bounds = np.concatenate([[0], b + 1, [len(s)]])
        for i in range(len(bounds) - 1):
            a0, a1 = bounds[i], bounds[i+1]
            if a1 - a0 < min_seg:
                left = s.values[a0 - 1] if a0 > 0 else None
                right = s.values[a1] if a1 < len(s) else None
                if left is None:
                    s.iloc[a0:a1] = right
                elif right is None:
                    s.iloc[a0:a1] = left
                else:
                    # отдаём соседу с более длинным соседним сегментом
                    s.iloc[a0:a1] = left
                changed = True
                break
    return s

s_fin = merge_short(s_sm, MIN_SEG)
lab_fin = s_fin.values

n_before = n_segments(lab_km, t); n_mid = n_segments(s_sm.values, t); n_after = n_segments(lab_fin, t)
changed_pts = int((lab_fin != lab_km).sum())
print(f'Сегментов: сырой={n_before}, мода60с={n_mid}, после слияния={n_after}')
print(f'Поменяли метку: {changed_pts} точек ({changed_pts/len(lab_km)*100:.1f}%)')

# короткие сегменты до сглаживания
b = np.where(np.diff(lab_km) != 0)[0]; bounds = np.concatenate([[0], b+1, [len(lab_km)]])
lens = np.diff(bounds)
short = lens[(lens < MIN_SEG)]
print(f'Сегментов короче 2 мин до сглаживания: {len(short)} из {len(lens)}')

sil_fin = silhouette_score(X[sub_idx], lab_fin[sub_idx])
db_fin = davies_bouldin_score(X[sub_idx], lab_fin[sub_idx])
print(f'После сглаживания: sil={sil_fin:.3f} db={db_fin:.3f}')

# ---------- Сохранение ----------
res = pd.DataFrame({'Time': t, 'cluster': lab_km, 'cluster_smooth': lab_fin})
res.to_pickle(os.path.join(OUT, 'labels.pkl'))
json.dump(dict(km=[{k: v for k, v in r.items() if k != 'labels'} for r in km_runs],
               gmm=dict(silhouette=float(sil_gmm), db=float(db_gmm), segments=n_segments(lab_gmm, t)),
               seg_before=n_before, seg_mid=n_mid, seg_after=n_after,
               changed_pct=changed_pts/len(lab_km)*100,
               sil_after=float(sil_fin), db_after=float(db_fin),
               aris=[float(a) for a in aris]),
          open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1)
print('Сохранено: labels.pkl, metrics.json')
print('Размеры кластеров (гладкая разметка):', np.bincount(lab_fin))
