# -*- coding: utf-8 -*-
"""Этап 5: графики - общий вид сигналов, таймлайн разметки, зумы."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

OUT = r'C:\Users\Volter\Desktop\проект\work'
FIG = os.path.join(OUT, 'figs'); os.makedirs(FIG, exist_ok=True)
g = pd.read_pickle(os.path.join(OUT, 'clean.pkl')).set_index('Time')
lab = pd.read_pickle(os.path.join(OUT, 'labels.pkl'))
final = lab['cluster_smooth'].values
t = lab['Time'].values

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 110})

# палитра классов
PAL = ['#2166ac', '#762a83', '#b2182b', '#1b7837', '#e08214',
       '#f4a582', '#5aae61', '#4393c3', '#c51b7d']

# ---------- 1. Пять основных сигналов, до очистки (как в примере) ----------
fig, axes = plt.subplots(5, 1, figsize=(12, 5.2), sharex=True)
sig = [('Depth', 'Depth'), ('TravelingBlockPosition', 'TBlock'),
       ('InletFlow', 'InletFlow'), ('Turn_rotor', 'Rotor'), ('WedgePosition', 'Wedge')]
for ax, (col, ttl) in zip(axes, sig):
    ax.plot(g.index, g[col], lw=0.3, color='#333333')
    ax.set_ylabel(ttl, fontsize=8)
axes[0].set_title('Сырые сигналы (на сетке 5 с), белая полоса - разрыв записи 10-11 мая', fontsize=11)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'raw_signals.png')); plt.close(fig)

# ---------- 2. Таймлайн разметки + глубина ----------
fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True,
                         gridspec_kw={'height_ratios': [2.2, 1]})
for c in range(9):
    m = final == c
    axes[0].scatter(t[m], np.ones(m.sum()), s=0.3, color=PAL[c], label=str(c+1))
axes[0].set_yticks([]); axes[0].set_title('Итоговая разметка: 9 классов (сверху) и глубина долота (снизу)', fontsize=11)
axes[0].legend(markerscale=8, ncol=9, loc='upper center', fontsize=8, frameon=False)
axes[1].plot(g.index, g['BitDepth'], lw=0.4, color='black')
axes[1].set_ylabel('BitDepth, м')
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'timeline.png')); plt.close(fig)

# ---------- 3. Зумы для проверки глазами ----------
def zoom(t0, t1, name, title):
    m = (g.index >= t0) & (g.index <= t1)
    mm = (lab['Time'] >= np.datetime64(t0)) & (lab['Time'] <= np.datetime64(t1))
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for c in range(9):
        sel = mm & (final == c)
        axes[0].scatter(lab['Time'].values[sel], np.ones(sel.sum()), s=2, color=PAL[c])
    axes[0].set_yticks([]); axes[0].set_title('Классы', fontsize=9)
    axes[1].plot(g.index[m], g['BitDepth'][m], lw=0.6, color='black'); axes[1].set_ylabel('Долото от устья, м')
    axes[2].plot(g.index[m], g['BitPosition'][m], lw=0.6, color='darkgreen'); axes[2].set_ylabel('Над забоем, м')
    ax3 = axes[3]
    ax3.plot(g.index[m], g['InletFlow'][m], lw=0.5, color='steelblue', label='Flow')
    ax3.plot(g.index[m], g['Turn_rotor'][m], lw=0.5, color='darkorange', label='Rotor')
    ax3.plot(g.index[m], g['TravelingBlockPosition'][m], lw=0.5, color='purple', label='TBlock')
    ax3.legend(fontsize=7, ncol=3)
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m %H:%M'))
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name)); plt.close(fig)

zoom(pd.Timestamp('2026-05-09 06:00'), pd.Timestamp('2026-05-09 09:00'),
     'zoom_drilling.png', '9 мая 06:00-09:00 - бурение и проработка')
zoom(pd.Timestamp('2026-05-13 05:30'), pd.Timestamp('2026-05-13 08:30'),
     'zoom_tripping.png', '13 мая 05:30-08:30 - СПО, подъём инструмента')
zoom(pd.Timestamp('2026-05-06 11:00'), pd.Timestamp('2026-05-07 11:00'),
     'zoom_start.png', '6-7 мая - работы до спуска')

# ---------- 4. Тепловая карта медиан признаков ----------
med = pd.read_pickle(os.path.join(OUT, 'medians.pkl'))
fig, ax = plt.subplots(figsize=(9, 4.5))
M = med.copy()
for c in ['rop_proxy', 'tool_speed', 'block_speed']:  # по модулю для скоростей
    M[c] = M[c].abs()
Mn = (M - M.min()) / (M.max() - M.min())
im = ax.imshow(Mn.T.values, aspect='auto', cmap='viridis')
ax.set_xticks(range(9)); ax.set_xticklabels([f'{i+1}' for i in range(9)])
ax.set_yticks(range(len(Mn.columns))); ax.set_yticklabels(Mn.columns, fontsize=8)
for i in range(9):
    for j, col in enumerate(Mn.columns):
        ax.text(i, j, f'{M[col].iloc[i]:.1f}', ha='center', va='center',
                color='white' if Mn[col].iloc[i] > 0.5 else 'black', fontsize=6)
ax.set_title('Медианы признаков по классам (по модулю для скоростей)', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'heatmap.png')); plt.close(fig)

# ---------- 5. Длительности классов ----------
hours = pd.Series(final).value_counts().sort_index() * 5 / 3600
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar([f'{i+1}' for i in range(9)], hours.values, color=PAL)
for i, v in enumerate(hours.values):
    ax.text(i, v + 0.5, f'{v:.0f} ч', ha='center', fontsize=9)
ax.set_ylabel('Часы'); ax.set_xlabel('Класс')
ax.set_title('Суммарная длительность классов (валидные точки)', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'durations.png')); plt.close(fig)
print('hours:', hours.round(1).tolist())
print('фигуры сохранены в', FIG)
