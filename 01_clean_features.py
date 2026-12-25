import pandas as pd
import numpy as np
import os

DATA = 'hakhathon_data.xlsx'
OUT = 'work'
os.makedirs(OUT, exist_ok=True)

df = pd.read_excel(DATA)

fixed_log = {}
for col in ['Depth', 'HL', 'TravelingBlockPosition', 'BitPosition']:
    s = df[col]
    vals = pd.to_numeric(s, errors='coerce')
    mask = vals.isna()
    n_fixed = 0
    for idx in df.index[mask]:
        d = s[idx]
        y, m = d.year, d.month
        a = y + m / 10000.0
        b = m + y / 10000.0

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

rot_neg = (df['Turn_rotor'] < 0).sum()
df.loc[df['Turn_rotor'] < 0, 'Turn_rotor'] = 0.0
print('Отрицательных оборотов ротора обнулено:', rot_neg)

df['WedgeOpen'] = (df['WedgePosition'] > 0.85).astype(float)

df['BitDepth'] = df['Depth'] - df['BitPosition']

dt = df['Time'].diff().dt.total_seconds()
dups = df.index[dt == 0].tolist()
print('Дубли времени (индексы):', dups)

for i in dups:
    df.loc[i, 'Time'] = df.loc[i, 'Time'] + pd.Timedelta(seconds=1)
gaps = df.index[(df['Time'].diff().dt.total_seconds() > 3600)].tolist()
print('Крупные разрывы (>1ч), индексы:', gaps)
for g in gaps:
    print('  разрыв перед строкой', g, ':', df.loc[g-1, 'Time'], '->', df.loc[g, 'Time'])

df = df.set_index('Time').sort_index()
grid = pd.date_range(df.index.min(), df.index.max(), freq='5s')
g = df.reindex(df.index.union(grid)).interpolate(method='index').reindex(grid)

gap_mask = pd.Series(False, index=grid)
for gi in gaps:
    t0, t1 = df.index[gi-1], df.index[gi]
    gap_mask |= (grid > t0) & (grid < t1)
g['gap'] = gap_mask
print('Строк на сетке 5с:', len(g), 'в разрывах:', gap_mask.sum())

spb = 12
gb = g

depth_gain = gb['Depth'].diff().clip(lower=0)
feat = pd.DataFrame(index=gb.index)
feat['rop_proxy'] = depth_gain.rolling(10*spb, min_periods=spb).sum() * 12

tool_speed = gb['BitDepth'].diff()
feat['tool_speed'] = tool_speed.rolling(15*spb, min_periods=spb).mean() * 12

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

feat_valid = feat[~feat['gap']].drop(columns='gap')
print('Точек с валидными признаками:', len(feat_valid), 'из', len(gb))

X = feat_valid.values.copy()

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
