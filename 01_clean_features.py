# -*- coding: utf-8 -*-
"""Этап 1-2: очистка данных и признаки. Сохраняет clean.parquet и features.csv."""
import pandas as pd
import numpy as np
import os

DATA = r'C:\Users\Volter\Desktop\проект\hakhathon_data.xlsx'
OUT = r'C:\Users\Volter\Desktop\проект\work'
os.makedirs(OUT, exist_ok=True)

df = pd.read_excel(DATA)

# ---------- 1. Восстановление чисел, которые Excel превратил в даты ----------
# У каждого "год.месяц"/"месяц.год" два прочтения: a = year+month/10000, b = month+year/10000
fixed_log = {}
for col in ['Depth', 'HL', 'TravelingBlockPosition', 'BitPosition']:
    s = df[col]
    vals = pd.to_numeric(s, errors='coerce')
    mask = vals.isna()
    n_fixed = 0
    for idx in df.index[mask]:
        d = s[idx]  # datetime
        y, m = d.year, d.month
        a = y + m / 10000.0   # "год.месяц"
        b = m + y / 10000.0   # "месяц.год"
        # берём ближайшее к соседям (по числовому ряду вокруг)
        lo = vals[:idx].dropna()
        hi = vals[idx:].dropna()
        lo_v = lo.iloc[-1] if len(lo) else np.nan
        hi_v = hi.iloc[1] if len(hi) > 1 else np.nan
        ref = np.nanmean([lo_v, hi_v])
        best = a if abs(a - ref) <= abs(b - ref) else b
        vals[idx] = best
        n_fixed += 1
    df[col] = vals.astype(float)
    fixed_log[col] = n_fixed
print('Исправлено значений-дат:', fixed_log, 'всего', sum(fixed_log.values()))

# ---------- 2. Датчики ----------
# Ротор: отрицательные значения -> 0 (зависший датчик на -39.4)
rot_neg = (df['Turn_rotor'] < 0).sum()
df.loc[df['Turn_rotor'] < 0, 'Turn_rotor'] = 0.0
print('Отрицательных оборотов ротора обнулено:', rot_neg)

# Клинья: порог 0.85 -> бинарный признак открыто/закрыто
df['WedgeOpen'] = (df['WedgePosition'] > 0.85).astype(float)

# Реальная глубина долота от устья
df['BitDepth'] = df['Depth'] - df['BitPosition']

# ---------- 3. Время: дубли и разрывы ----------
dt = df['Time'].diff().dt.total_seconds()
dups = df.index[dt == 0].tolist()
print('Дубли времени (индексы):', dups)
# сдвигаем дубли на +1 секунду
for i in dups:
    df.loc[i, 'Time'] = df.loc[i, 'Time'] + pd.Timedelta(seconds=1)
gaps = df.index[(df['Time'].diff().dt.total_seconds() > 3600)].tolist()
print('Крупные разрывы (>1ч), индексы:', gaps)
for g in gaps:
    print('  разрыв перед строкой', g, ':', df.loc[g-1, 'Time'], '->', df.loc[g, 'Time'])

# ---------- 4. Регулярная сетка 5 с ----------
# переводим на равномерную сетку: интерполируем по времени (разрывы НЕ перескакиваем)
df = df.set_index('Time').sort_index()
grid = pd.date_range(df.index.min(), df.index.max(), freq='5s')
g = df.reindex(df.index.union(grid)).interpolate(method='index').reindex(grid)
# в разрывах интерполяция протягивает значения через пустоту -> помечаем
gap_mask = pd.Series(False, index=grid)
for gi in gaps:
    t0, t1 = df.index[gi-1], df.index[gi]
    gap_mask |= (grid > t0) & (grid < t1)
g['gap'] = gap_mask
print('Строк на сетке 5с:', len(g), 'в разрывах:', gap_mask.sum())

# ---------- 5. Признаки (скользящие окна в минутах, на сетке 5с) ----------
spb = 12  # сэмплов в минуту (5 с)
gb = g  # alias

# скорость приращения глубины забоя, м/ч (окно 10 мин) — вместо "залипшего" ROP
depth_gain = gb['Depth'].diff().clip(lower=0)
feat = pd.DataFrame(index=gb.index)
feat['rop_proxy'] = depth_gain.rolling(10*spb, min_periods=spb).sum() * 12  # м/ч

# вертикальная скорость долота, м/мин (окно 15 мин), со знаком (спуск/подъём)
tool_speed = gb['BitDepth'].diff()
feat['tool_speed'] = tool_speed.rolling(15*spb, min_periods=spb).mean() * 12  # м/мин

feat['log_bitpos'] = np.log10(gb['BitPosition'] + 1.0)
feat['log_bitdepth'] = np.log10(gb['BitDepth'].clip(lower=0) + 1.0)
feat['flow'] = gb['InletFlow'].rolling(2*spb, min_periods=spb).mean()
feat['rotor'] = gb['Turn_rotor'].rolling(2*spb, min_periods=spb).mean()
feat['block_speed'] = gb['TravelingBlockPosition'].diff().abs().rolling(2*spb, min_periods=spb).mean() * 12
feat['block_std'] = gb['TravelingBlockPosition'].rolling(5*spb, min_periods=spb).std()
feat['wedge_open_frac'] = gb['WedgeOpen'].rolling(5*spb, min_periods=spb).mean()
feat['hook_empty_frac'] = (gb['HL'] < 20).astype(float).rolling(2*spb, min_periods=spb).mean()

feat['gap'] = gb['gap']
feat = feat.dropna(subset=[c for c in feat.columns if c != 'gap'])
# в разрывах признаки недостоверны (интерполяция) — исключаем из кластеризации
feat_valid = feat[~feat['gap']].drop(columns='gap')
print('Точек с валидными признаками:', len(feat_valid), 'из', len(gb))

# ---------- 6. Масштаб ----------
X = feat_valid.values.copy()
# лог-модуль для скоростей с длинными хвостами
for i, name in enumerate(feat_valid.columns):
    if name in ('rop_proxy', 'tool_speed', 'block_speed', 'block_std'):
        X[:, i] = np.sign(X[:, i]) * np.log1p(np.abs(X[:, i]))
mu, sd = X.mean(0), X.std(0)
Xs = (X - mu) / sd
np.save(os.path.join(OUT, 'X_scaled.npy'), Xs)
feat_valid.to_pickle(os.path.join(OUT, 'features.pkl'))
g.reset_index(names='Time').to_pickle(os.path.join(OUT, 'clean.pkl'))
print('Сохранено: clean.pkl, features.pkl, X_scaled.npy')
print('Признаки:', list(feat_valid.columns))
