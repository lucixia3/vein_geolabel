# -*- coding: utf-8 -*-
"""Publication-quality figures for the geometric vein-labelling model (English)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, 'figuras_geolabel')
os.makedirs(FIGDIR, exist_ok=True)

# --- paper style ---
plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.25, 'axes.axisbelow': True,
    'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.labelsize': 12,
})
C_AFTER, C_BEFORE, C_CASE = '#2A9D8F', '#B0B0B0', '#264653'

# class label -> anatomical name (validated by geometry; 6-9 R/L confirmed)
NAMES = {1: 'Vein of Galen', 2: 'Straight sinus', 3: 'Internal cerebral v.',
         4: 'Basal v. of Rosenthal', 5: 'Sup. sagittal sinus',
         6: 'Transv.-sigmoid (R)', 7: 'Transv.-sigmoid (L)',
         8: 'Cortical veins (R)', 9: 'Cortical veins (L)'}

# v1 = modelo limpio con linea media por eje X (baseline para comparar con v2)
_v1 = json.load(open(os.path.join(HERE, 'geolabel_metrics_v1.json')))
BEFORE = {'per_class': {int(k): v for k, v in _v1['per_class'].items()},
          'per_case': {k: v['mean'] for k, v in _v1['per_case'].items()},
          'global': _v1['global']}
LBL_BEFORE, LBL_AFTER = 'v1 (X-axis midline)', 'v2 (mid-sagittal plane)'

m = json.load(open(os.path.join(HERE, 'geolabel_metrics.json')))
after_pc = {int(k): v for k, v in m['per_class'].items()}
after_case = {k: v['mean'] for k, v in m['per_case'].items()}
GA, GB = m['global'], BEFORE['global']
classes = sorted(after_pc)
xlabels = [f'{c}. {NAMES.get(c, str(c))}' for c in classes]


def _bar_labels(ax, bars, vals):
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.2f}', ha='center', va='bottom', fontsize=8)


# --- Fig 1: Dice per class (clean model) ---
fig, ax = plt.subplots(figsize=(9, 5.2))
vals = [after_pc[c] for c in classes]
bars = ax.bar(range(len(classes)), vals, color=C_AFTER, edgecolor='white')
ax.axhline(GA, ls='--', color='#333', lw=1, label=f'Global mean = {GA:.3f}')
_bar_labels(ax, bars, vals)
ax.set_xticks(range(len(classes))); ax.set_xticklabels(xlabels, rotation=35, ha='right', fontsize=9)
ax.set_ylim(0, 1.08); ax.set_ylabel('Dice score'); ax.set_xlabel('Vein class')
ax.set_title('Per-class Dice on the test set (model v2)')
ax.legend(frameon=False)
fig.savefig(os.path.join(FIGDIR, '1_dice_per_class.png')); plt.close(fig)

# --- Fig 2: Dice per test case ---
cids = sorted(after_case); cv = [after_case[c] for c in cids]
fig, ax = plt.subplots(figsize=(9, 5.2))
bars = ax.bar(cids, cv, color=C_CASE, edgecolor='white')
ax.axhline(GA, ls='--', color='#333', lw=1, label=f'Global mean = {GA:.3f}')
_bar_labels(ax, bars, cv)
ax.set_ylim(0, 1.08); ax.set_ylabel('Mean Dice score'); ax.set_xlabel('Test case')
ax.set_title('Mean Dice per test case (model v2)')
ax.legend(frameon=False)
fig.savefig(os.path.join(FIGDIR, '2_dice_per_case.png')); plt.close(fig)

# --- Fig 3: per-class before vs after ---
x = np.arange(len(classes)); w = 0.4
fig, ax = plt.subplots(figsize=(10.5, 5.4))
ax.bar(x-w/2, [BEFORE['per_class'].get(c, np.nan) for c in classes], w,
       label=f'{LBL_BEFORE} (global {GB:.3f})', color=C_BEFORE, edgecolor='white')
ax.bar(x+w/2, vals, w, label=f'{LBL_AFTER} (global {GA:.3f})', color=C_AFTER, edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=35, ha='right', fontsize=9)
ax.set_ylim(0, 1.08); ax.set_ylabel('Dice score'); ax.set_xlabel('Vein class')
ax.set_title('Per-class Dice: v1 vs v2 (mid-sagittal plane feature)')
ax.legend(frameon=False)
fig.savefig(os.path.join(FIGDIR, '3_per_class_before_after.png')); plt.close(fig)

# --- Fig 4: per-case before vs after ---
common = [c for c in cids if c in BEFORE['per_case']]
xb = np.arange(len(common))
fig, ax = plt.subplots(figsize=(10.5, 5.4))
ax.bar(xb-w/2, [BEFORE['per_case'][c] for c in common], w, label=LBL_BEFORE, color=C_BEFORE, edgecolor='white')
ax.bar(xb+w/2, [after_case[c] for c in common], w, label=LBL_AFTER, color=C_CASE, edgecolor='white')
ax.set_xticks(xb); ax.set_xticklabels(common)
ax.set_ylim(0, 1.08); ax.set_ylabel('Mean Dice score'); ax.set_xlabel('Test case')
ax.set_title('Per-case Dice: v1 vs v2')
ax.legend(frameon=False, loc='lower left')
fig.savefig(os.path.join(FIGDIR, '4_per_case_before_after.png')); plt.close(fig)

# remove old spanish-named figures if present
for old in ['1_dice_por_clase.png', '2_dice_por_caso.png',
            '3_comparacion_por_clase.png', '4_comparacion_por_caso.png']:
    p = os.path.join(FIGDIR, old)
    if os.path.exists(p):
        os.remove(p)

print('Global before:', GB, '| after:', round(GA, 3))
print('Figures saved in', FIGDIR)
for f in sorted(os.listdir(FIGDIR)):
    print('  ', f)
