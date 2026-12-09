#!/usr/bin/env python3
# Workflow figure for the report (fig_workflow.pdf / .png).
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})

fig, ax = plt.subplots(figsize=(5.5, 2.9))
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.85)
ax.set_aspect('equal')
ax.axis('off')

SHADE = '#e3ebf3'   # parts of the VAE
FS = 5.2


def box(x, y, w, h, text='', fill='white', size=FS):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor='black', lw=0.5))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', mutation_scale=5, lw=0.5, color='black',
                                shrinkA=0, shrinkB=0))


def line(xs, ys):
    ax.plot(xs, ys, color='black', lw=0.5, solid_capstyle='butt')


# data and hold-out
box(0.1, 4.6, 2.0, 1.6, 'HCD subset\n54,035 cells\n14 cell types\nPBS + 6 cytokines')
box(0.1, 2.5, 2.0, 1.4, 'hold out treated\ncells of type $k$\n(each of 14)')
arrow(1.1, 4.6, 1.1, 3.9)

# VAE outline
ax.add_patch(Rectangle((2.75, 3.3), 6.65, 3.4, facecolor='none', edgecolor='0.55', lw=0.5, ls=(0, (4, 3))))
ax.text(2.9, 6.48, 'gene-space VAE', fontsize=FS, color='0.35', va='center')

box(2.95, 4.1, 1.8, 1.9, 'encoder\n\n7000-800\n-800-100\n\nMLP, or\nMLP + attention', SHADE)
box(5.0, 3.5, 2.5, 2.8, fill=SHADE)
ax.text(6.25, 5.98, 'latent shift for $(k, c)$', ha='center', va='center', fontsize=FS)
for i, s in enumerate(['uniform (scGen)', 'cosine attention', 'learned attention',
                       'learned head $h_\\theta(z, c)$']):
    box(5.15, 5.2 - i * 0.55, 2.2, 0.42, s, size=4.9)
box(7.9, 4.1, 1.3, 1.9, 'decoder\n\n100-800\n-800-7000\n\nmean over\ncells', SHADE)
arrow(4.75, 5.05, 5.0, 5.05)
arrow(7.5, 5.05, 7.9, 5.05)

# blend and naive baseline
box(7.85, 2.0, 1.55, 0.9, 'blend of head\nand cosine')
arrow(8.55, 4.1, 8.55, 2.9)
box(2.95, 2.0, 1.65, 0.9, 'naive\nbaseline')

# hold-out feeds the VAE and the naive baseline
line([2.1, 2.45], [3.2, 3.2])
line([2.45, 2.45], [2.45, 5.05])
arrow(2.45, 5.05, 2.95, 5.05)
arrow(2.45, 2.45, 2.95, 2.45)

# gene evaluation
box(10.0, 2.0, 2.9, 4.0, 'gene evaluation\n\n$\\Delta$ = prediction $-$ PBS\n(real PBS; decoded\nPBS as a check)\n\n$r_\\Delta$, top-100 $r_\\Delta$,\nMSE$_\\Delta$')
arrow(9.2, 5.05, 10.0, 5.05)
arrow(9.4, 2.45, 10.0, 2.45)
line([4.6, 4.8], [2.25, 2.25])
line([4.8, 4.8], [2.25, 1.75])
line([4.8, 7.6], [1.75, 1.75])
line([7.8, 9.6], [1.75, 1.75])
line([9.6, 9.6], [1.75, 2.2])
arrow(9.6, 2.2, 10.0, 2.2)

# TF route (scGen predictions)
line([7.7, 7.7], [4.3, 1.4])
line([7.7, 6.25], [1.4, 1.4])
line([7.7, 7.9], [4.3, 4.3])
arrow(6.25, 1.4, 6.25, 1.15)
ax.text(7.8, 1.25, 'scGen', fontsize=5, color='0.3', ha='left', va='center')
box(5.0, 0.1, 2.5, 1.05, 'TF activity\n(ULM + CollecTRI)')
box(10.0, 0.1, 2.9, 1.05, 'TF evaluation\nscGen vs. naive')
arrow(7.5, 0.62, 10.0, 0.62)

fig.savefig('fig_workflow.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig('fig_workflow.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
