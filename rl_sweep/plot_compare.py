"""Learning curves of the reward candidates (eval success on 60 fixed cubes)."""
import csv
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = {'staged': 'ManiSkill PullCube staged', 'staged_k20': 'Staged, rescaled slopes',
         'pbrs': 'Potential-based shaping', 'sparse': 'Sparse success',
         'pbrs_smooth': 'PBRS + action-rate penalty (fine-tune)'}
COLORS = {'staged': '#6E6862', 'staged_k20': '#F7A541', 'pbrs': '#F26B21', 'sparse': '#000000',
          'pbrs_smooth': '#7A1515'}
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
for k in NAMES:
    p = os.path.join('runs', k, 'eval.csv')
    if not os.path.exists(p):
        continue
    rows = list(csv.DictReader(open(p)))
    if not rows:
        continue
    off = int(sys.argv[1]) if (k == 'pbrs_smooth' and len(sys.argv) > 1) else 0
    ax.plot([(int(r['steps']) + off) / 1e6 for r in rows], [100 * float(r['success']) for r in rows],
            '-o', ms=3, color=COLORS[k], label=NAMES[k], lw=2)
ax.set_xlabel('environment steps (millions)')
ax.set_ylabel('success on 60 held-out cubes (%)')
ax.set_ylim(-3, 103)
ax.grid(alpha=.3)
ax.legend(frameon=False, fontsize=8)
ax.set_title('PPO, sweep the cube to the base')
fig.tight_layout()
fig.savefig('reward_comparison.png')
print('saved')
