#!/usr/bin/env python3
"""LaTeX (booktabs) tables for the report, written from final_results.csv only.

tab_main.tex       all 84 tasks, delta vs real PBS
tab_ablation.tex   (i) VAE architecture on 84 tasks, (ii) shift-model design on CD14 Mono + NK
tab_cd14_nk.tex    appendix: CD14 Mono + NK, every model, real and decoded PBS
tab_width.tex      appendix: width sweep, its own 12 tasks
"""
import math

import pandas as pd

F = pd.read_csv('final_results.csv')


def row(task_set, mid, ref='real_pbs'):
    r = F[F.task_set.eq(task_set) & F.id.eq(mid) & F.reference.eq(ref)]
    return None if r.empty else r.iloc[0]


def pm(r, m, scale=1., dig=3):
    if r is None or pd.isna(r[f'{m}_mean']):
        return '--'
    return f"{r[f'{m}_mean'] * scale:.{dig}f} $\\pm$ {r[f'{m}_sd'] * scale:.{dig - 1 if dig > 1 else 1}f}"


def num(v, dig=3):
    return '--' if v is None or pd.isna(v) else f'{v:.{dig}f}'


def pval(p):
    if pd.isna(p):
        return ''
    if p < 1e-4:
        return '$<10^{-4}$'
    if p < 0.001:
        return f'${p:.1e}'.replace('e-0', '\\times10^{-') + '}$'
    return f'{p:.3f}' if p < 0.1 else f'{p:.2f}'


def signed(v, dig=3):
    if pd.isna(v):
        return ''
    if abs(v) < 0.5 * 10 ** -dig:
        return f'{0:.{dig}f}'
    return f'{v:+.{dig}f}'.replace('-', '$-$')


def table_main():
    names = {'R02': 'Naive mean shift', 'R03': 'scGen', 'S1': 'Shared scGen',
             'S2': 'Uniform weights', 'S3': 'Cosine attention', 'S4': 'Learned shift head', 'S7': 'Blend'}
    vsname = {'R02': 'naive', 'R03': 'scGen', 'S1': 'shared scGen', 'S2': 'uniform', 'S4': 'head'}
    lines = []
    for mid, name in names.items():
        r = row('all_84', mid)
        comp = '' if pd.isna(r['vs']) else vsname[r['vs']]
        lines.append(f"{name} & {pm(r, 'r_all')} & {num(r['r_top100_mean'])} & {pm(r, 'mse', 1e3, 2)} & {comp} & "
                     f"{signed(r['r_all_diff'])} & {r['cell_types_won_r_all'] if comp else ''} & {pval(r['r_all_p'])} \\\\")
        if mid in ('R03', 'S2'):
            lines.append('\\addlinespace')
    body = '\n'.join(lines)
    return r"""\begin{table}[t]
  \centering
  \small
  \setlength{\tabcolsep}{2.4pt}
  \begin{tabular}{lccc lccc}
    \toprule
    & & & & \multicolumn{4}{c}{Paired comparison ($r_\Delta$)} \\
    \cmidrule(l){5-8}
    Method & $r_\Delta$ & $r_\Delta$ (top 100) & $\mathrm{MSE}_\Delta$ ($\times10^{-3}$) & vs. & Diff. & Cell types & $p$ \\
    \midrule
""" + body + r"""
    \bottomrule
  \end{tabular}
  \caption{Prediction of the cytokine response in held-out cell types (14 cell types $\times$ 6 cytokines = 84 tasks).
  $\Delta$ is taken against the real PBS mean of the held-out cell type; metrics use all 7{,}000 genes.
  Values are mean $\pm$ s.d. over tasks (top-100 $r_\Delta$: mean); the learned head and blend are averaged over 3 seeds within each task first.
  Each method is compared with the method it builds on: mean difference in $r_\Delta$, number of held-out cell types
  in which it has the higher mean $r_\Delta$, and a paired Wilcoxon signed-rank test over the 84 tasks.
  The bottom five rows share one VAE per held-out cell type.}
  \label{tab:main}
\end{table}
"""


def table_ablation():
    arch = [('R03', '2 layers $\\times$ 800 (default)'), ('R04', '4 $\\times$ 800'), ('R04b', '2 $\\times$ 1024$^{a}$'),
            ('R04c', '2 $\\times$ 2048'), ('R04d', '4 $\\times$ 1024'), ('R04e', '4 $\\times$ 2048')]
    shared = [('S1', 'Shared VAE, latent 100'), ('R07b', 'Shared VAE, latent 200$^{b}$')]
    head = [('R10_global', 'Global (cytokine only)'), ('R10_affine', 'Affine in $z$'),
            ('R10_nonlinear', 'Nonlinear MLP'), ('R08', 'Hybrid (global + MLP)')]
    anchor = [('S4', 'Head alone'), ('S5', 'Head + uniform-weight shift'), ('S6', 'Head + cosine-attention shift')]
    blend = [('S7', '$\\alpha$ by leave-one-source-out'), ('S8', '$\\alpha = 0.5$ fixed'),
             ('S4e', 'Head, 3-seed ensemble'), ('S7e', 'Blend, 3-seed ensemble')]

    def block(title, items, ts):
        out = [f'    \\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}} \\\\']
        for mid, name in items:
            r = row(ts, mid)
            out.append(f"    \\quad {name} & {num(r['r_all_mean'])} & {num(r['r_top100_mean'])} & "
                       f"{num(r['mse_mean'] * 1e3, 2)} \\\\")
        return '\n'.join(out)

    body = '\n    \\addlinespace\n'.join([
        block('(i) scGen encoder/decoder size, one VAE per cytokine (84 tasks)', arch, 'all_84'),
        block('(ii) Shared VAE latent size (84 tasks)', shared, 'all_84'),
        block('(iii) Learned head form, team runs$^{c}$ (CD14 Mono + NK, 12 tasks)', head, 'CD14+NK'),
        block('(iv) Similarity-weighted shift inside the head (CD14 Mono + NK)', anchor, 'CD14+NK'),
    ])
    return r"""\begin{table}[t]
  \centering
  \small
  \begin{tabular}{lccc}
    \toprule
    Variant & $r_\Delta$ & $r_\Delta$ (top 100) & $\mathrm{MSE}_\Delta$ ($\times10^{-3}$) \\
    \midrule
""" + body + r"""
    \bottomrule
  \end{tabular}
  \caption{Ablations, $\Delta$ against real PBS, mean over tasks. Blocks (i)--(ii) use all 84 tasks; blocks
  (iii)--(iv) use the 12 CD14 Mono and NK tasks. $^{a}$83 of 84 tasks finished. $^{b}$3 seeds (a different run from
  the latent-100 VAE). $^{c}$Heads trained on an earlier shared VAE; CD14 Mono has 3 head seeds, NK one.}
  \label{tab:ablation}
\end{table}
"""


def table_cd14_nk():
    items = [('R03', 'scGen'), ('S1', 'Shared scGen'), ('S2', 'Uniform weights (shared VAE)'),
             ('S3', 'Cosine attention (shared VAE)'), ('R11b', 'Attention encoder + cosine attention'),
             ('R12', 'Attention encoder + learned attention$^{*}$'),
             ('R13', 'MLP encoder + uniform weights$^{*}$'), ('S4', 'Learned shift head'), ('S7', 'Blend')]
    lines = []
    for mid, name in items:
        a, b = row('CD14+NK', mid, 'real_pbs'), row('CD14+NK', mid, 'decoded_pbs')
        lines.append(f"{name} & {pm(a, 'r_all')} & {pm(a, 'mse', 1e3, 2)} & {pm(b, 'r_all')} & "
                     f"{pm(b, 'mse', 1e3, 2)} \\\\")
        if mid in ('S1', 'R13'):
            lines.append('\\addlinespace')
    return r"""\begin{table}[t]
  \centering
  \small
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{$\Delta$ vs real PBS} & \multicolumn{2}{c}{$\Delta$ vs decoded PBS} \\
    \cmidrule(lr){2-3}\cmidrule(l){4-5}
    Method & $r_\Delta$ & $\mathrm{MSE}_\Delta$ ($\times10^{-3}$) & $r_\Delta$ & $\mathrm{MSE}_\Delta$ ($\times10^{-3}$) \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
  \end{tabular}
  \caption{Attention components on the CD14 Mono and NK tasks (12 tasks, one held-out cell type per model), the
  setting in which the attention encoder was run. Mean $\pm$ s.d. over tasks. Cosine attention on the shared VAE is
  the attention model's similarity shift without its attention encoder. The MLP-encoder row is the attention model's
  own training pipeline with scGen's encoder and uniform weights. $^{*}$CD14 Mono and NK held out together in one
  model; decoded controls were not saved for these runs.}
  \label{tab:cd14nk}
\end{table}
"""


def table_width():
    items = [('R02', 'Naive mean shift'), ('R03', 'scGen default (84-task run)'), ('R05_h256', 'Width 256'),
             ('R05_h512', 'Width 512'), ('R05_h800', 'Width 800'), ('R05_h1024', 'Width 1024'),
             ('R05_h1536', 'Width 1536')]
    lines = [f"{name} & {pm(row('width_sweep_12', mid), 'r_all')} & {pm(row('width_sweep_12', mid), 'r_top100')} & "
             f"{pm(row('width_sweep_12', mid), 'mse', 1e3, 2)} \\\\" for mid, name in items]
    return r"""\begin{table}[h]
  \centering
  \small
  \begin{tabular}{lccc}
    \toprule
    Model & $r_\Delta$ & $r_\Delta$ (top 100) & $\mathrm{MSE}_\Delta$ ($\times10^{-3}$) \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
  \end{tabular}
  \caption{Hidden-layer width sweep (2 layers, latent 100, one VAE per cytokine) on its own task set: CD14 Mono,
  CD4 Naive, NK and Treg held out, IFN-$\beta$, IL-1$\beta$ and IL-4 (12 tasks); $\Delta$ against real PBS.}
  \label{tab:width}
\end{table}
"""


def caption_above(tex):
    # NeurIPS style: table captions go above the table
    i, j = tex.index('  \\caption{'), tex.index('\\label{')
    j = tex.index('\n', j) + 1
    cap = tex[i:j]
    tex = tex[:i] + tex[j:]
    return tex.replace('  \\centering\n', '  \\centering\n' + cap, 1)


if __name__ == '__main__':
    for name, fn in [('tab_main', table_main), ('tab_ablation', table_ablation), ('tab_cd14_nk', table_cd14_nk),
                     ('tab_width', table_width)]:
        open(f'{name}.tex', 'w').write(caption_above(fn()))
        print(f'{name}.tex')
