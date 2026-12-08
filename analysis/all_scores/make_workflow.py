#!/usr/bin/env python3
"""Workflow diagram for the report (fig_workflow.pdf): data and hold-out, Model A with its four
latent shifts and the blend, Model B, the naive baseline, and the gene and TF evaluation."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
                     'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.02})

INK, MUTED = '#222222', '#555555'
GRAY = ('#f3f3f3', '#8a8a8a')
BLUE = ('#e6f0f8', '#0072B2')
ORANGE = ('#fbeee4', '#D55E00')
GREEN = ('#e7f4ef', '#009E73')

W, H = 5.5, 3.05
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')


def box(x, y, w, h, title, body='', style=GRAY, fs=7.2, title_fs=7.8, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05',
                                facecolor=style[0], edgecolor=style[1], lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 0.07, title, ha='center', va='top', fontsize=title_fs, color=INK,
                fontweight='bold')
        ax.text(x + w / 2, y + h - 0.24, body, ha='center', va='top', fontsize=fs, color=INK, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=title_fs, color=INK,
                fontweight='bold', linespacing=1.2)
    return (x, y, w, h)


def arrow(p, q, color=MUTED, lw=0.8, style='-|>', ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls,
                                 shrinkA=1, shrinkB=1, connectionstyle=f'arc3,rad={rad}'))


def r(b):  # right-middle
    return (b[0] + b[2], b[1] + b[3] / 2)


def l(b):
    return (b[0], b[1] + b[3] / 2)


def label(x, y, s, color=MUTED, fs=7.4, ha='left'):
    ax.text(x, y, s, ha=ha, va='center', fontsize=fs, color=color, style='italic')


# ---- data ----
data = box(0.02, 1.98, 1.0, 0.8, 'HCD subset', '54,035 cells, 14 cell types\nPBS + 6 cytokines\n7,000 genes', GRAY, fs=6.6)
hold = box(0.02, 1.08, 1.0, 0.62, 'Hold out type $k$', 'remove its treated cells,\nkeep its control cells;\nrepeat for all 14 types', GRAY, fs=6.4)
arrow((0.52, 1.98), (0.52, 1.7))
# ---- Model A ----
label(1.22, 2.93, 'Gene-space VAE (Model A)', BLUE[1], fs=7.6)
enc = box(1.22, 1.92, 0.88, 0.86, 'Encoder', '$7{,}000\\to800\\to800$\n$\\to z\\in\\mathbb{R}^{100}$\nMLP, or MLP +\nattention encoder',
          BLUE, fs=6.6)
shift = box(2.24, 1.62, 1.22, 1.16, 'Latent shift for $(k,c)$', '', BLUE)
ax.texts[-1].set_position((2.24 + 0.61, 1.62 + 1.16 - 0.1))
ax.texts[-1].set_va('top')
opts = ['Uniform weights (scGen)', 'Cosine attention over $t$',
        'Learned attention over $t$', 'Learned head $h_\\theta(z,c)$']
for i, s in enumerate(opts):
    yy = 2.44 - i * 0.235
    ax.add_patch(FancyBboxPatch((2.31, yy - 0.095), 1.08, 0.19, boxstyle='round,pad=0,rounding_size=0.03',
                                facecolor='white', edgecolor=BLUE[1], lw=0.5))
    ax.text(2.85, yy, s, ha='center', va='center', fontsize=6.4, color=INK)
dec = box(3.6, 1.92, 0.78, 0.86, 'Decoder', '$z\\to800\\to800$\n$\\to7{,}000$\nmean over\ncells of $k$', BLUE, fs=6.6)
blend = box(3.6, 1.3, 0.78, 0.52, 'Blend', '$\\alpha\\cdot$head $+$\n$(1{-}\\alpha)\\cdot$cosine att.', BLUE, fs=6.0, title_fs=7)
arrow(r(enc), l(shift))
arrow(r(shift), l(dec))
arrow((3.99, 1.92), (3.99, 1.82))
ax.text(1.66, 1.82, 'VAE frozen for the head', ha='center', va='center', fontsize=6.2, color=MUTED, style='italic')

# ---- TF inference (Model B only as a side note) ----
ulm = box(2.24, 0.14, 1.22, 0.62, 'ULM + CollecTRI', 'predicted expression $\\to$\n526 TF activity scores', GREEN, fs=6.4, title_fs=7)
modelB = box(1.22, 0.14, 0.88, 0.62, 'Model B (early)', 'VAE on TF scores;\nbelow scGen + ULM,\nnot pursued', GRAY, fs=6.2, title_fs=7)
modelB_patch = ax.patches[-1]
modelB_patch.set_linestyle((0, (3, 2)))
# ---- naive ----
naive = box(1.22, 1.0, 0.88, 0.42, 'Naive baseline', 'mean gene shift', GRAY, fs=6.6)

# ---- evaluation ----
evg = box(4.52, 1.0, 0.96, 1.78, 'Gene evaluation',
          '$\\Delta=\\bar{x}^{\\mathrm{pred}}_{k,c}-\\bar{x}_{k,\\mathrm{PBS}}$\nvs. real PBS\n(decoded PBS:\ndiagnostic)\n\n$r_\\Delta$, top-100 $r_\\Delta$,\nMSE$_\\Delta$', GREEN, fs=6.5)
evt = box(4.52, 0.14, 0.96, 0.62, 'TF evaluation',
          '$\\Delta_{\\mathrm{TF}}$: Pearson, Spearman,\ntop-10, sign agreement', GREEN, fs=6.0)
arrow((4.38, 2.35), (4.52, 2.35))
arrow(r(blend), (4.52, 1.56))
arrow(r(naive), (4.52, 1.21))
ax.plot([3.99, 3.99], [1.3, 0.98], color=MUTED, lw=0.8)
ax.plot([3.99, 2.85], [0.98, 0.98], color=MUTED, lw=0.8)
arrow((2.85, 0.98), (2.85, 0.76))
ax.text(3.05, 0.87, 'scGen predictions', ha='left', va='center', fontsize=6.0, color=MUTED, style='italic')
arrow(r(ulm), l(evt))
ax.plot([3.46 + 0.0, 3.46], [0.45, 0.45], color=MUTED, lw=0.8)
arrow((3.6, 0.45), (4.52, 0.45))
# hold-out feeds every model
bus = 1.12
ax.plot([1.02, bus], [1.39, 1.39], color=MUTED, lw=0.8)
ax.plot([bus, bus], [1.21, 2.35], color=MUTED, lw=0.8)
for yy in (2.35, 1.21):
    arrow((bus, yy), (1.22, yy))

fig.savefig('fig_workflow.pdf')
fig.savefig('fig_workflow.png', dpi=300)
