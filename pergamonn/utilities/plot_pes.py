"""Plots of ``--calc pes`` results (the pickle written by calc_pes.py).

    python plot_pes.py pergamonn_pes_results.pkl [--outdir plots] [--dpi 300]

1D scans: one figure per molecule, relative energy (kcal/mol, to each model's
lowest converged point) against the scan value; one line per model. Filled
markers are converged points, open markers did not converge; failed points
leave a gap. With do_qbc the std of the 4 models is drawn as a band around
their mean.
2D scans: one filled-contour map per molecule and model, multicoloured ('jet',
15 levels) as in the original PERGAMONN plots; complete grids are interpolated
(bicubic, periodic for full dihedral circles), failed points are left blank,
unconverged points are crossed. The lowest point is not marked: the results carry it as
`minimum` of each model.
    --emax 20     cap the colour scale at 20 kcal/mol (strained regions saturate)
"""
import argparse
import os
import pickle
import re

import numpy as np

# categorical order (fixed, never cycled) and the text inks
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e5e5e5'
AXIS_NAME = {'dihedral': 'Dihedral', 'angle': 'Angle', 'bond': 'Bond length'}


def _safe(name):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(name)).strip('_') or 'mol'


def _arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def _label(scan, c):
    unit = '°' if scan['unit'] == 'deg' else 'Å'
    t = '-'.join(str(i) for i in scan['indices'][c])
    return f"{AXIS_NAME[scan['kind']]} {t} ({unit})"


def plot_1d(block, title, png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scan = block['scan']
    x = np.array(scan['values'][0], dtype=float)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = list(block['results'])
    for n, label in enumerate(labels):
        r = block['results'][label]
        col = SERIES[n % len(SERIES)] if len(labels) <= len(SERIES) else TEXT2
        y = _arr(r['dE_kcal'])
        conv = np.array(r['Converged'], dtype=bool)
        ax.plot(x, y, color=col, lw=2, label=label, zorder=2)
        ax.scatter(x[conv], y[conv], s=22, color=col, edgecolor='white', linewidth=1, zorder=3)
        bad = ~conv & np.isfinite(y)
        if bad.any():
            ax.scatter(x[bad], y[bad], s=30, facecolor='white', edgecolor=col, linewidth=1.5, zorder=4,
                       label=f'{label}: not converged')
    q = block.get('qbc')
    if q and len(labels) > 1:
        qb = [_arr(block['results'][l]['dE_kcal']) for l in q['models'] if l in block['results']]
        if qb:
            mean = np.nanmean(np.vstack(qb), axis=0)
            std = _arr(q['E_std_kcal'])
            ax.fill_between(x, mean - std, mean + std, color=TEXT2, alpha=0.15, lw=0,
                            label='QBC mean ± std', zorder=1)
    if scan['periodic'][0]:
        ax.set_xticks(np.arange(x[0], x[0] + 361, 60))
    ax.set_xlabel(_label(scan, 0), fontsize=9)
    ax.set_ylabel('Relative energy (kcal/mol)', fontsize=9)
    ax.set_title(title, fontsize=10, loc='left')
    ax.grid(axis='y', color=GRID, lw=0.8)
    _style(ax)
    if len(labels) > 1 or any(not all(block['results'][l]['Converged']) for l in labels):
        ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    n_fail = sum(1 for l in labels for e in block['results'][l]['E_hartrees'] if e is None)
    if n_fail:
        ax.text(0.0, -0.28, f'{n_fail} failed point(s) not shown (see errors in the results)',
                transform=ax.transAxes, fontsize=7, color=TEXT2)
    fig.savefig(png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return png


def _smooth_grid(xv, yv, z, periodic, n=241):
    """Bicubic interpolation of a complete grid onto n x n points (scipy), wrapping
    periodic axes; returns (x, y, z) or None when scipy is missing or points failed."""
    if not np.isfinite(z).all() or min(len(xv), len(yv)) < 4:
        return None
    try:
        from scipy.interpolate import RectBivariateSpline
    except ImportError:
        return None
    xs, ys, zz = np.asarray(xv, float), np.asarray(yv, float), np.asarray(z, float)
    pad = 3
    if periodic[0]:                       # wrap 3 points on each side so the spline is periodic
        xs = np.concatenate([xs[-pad:] - 360.0, xs, xs[:pad] + 360.0])
        zz = np.concatenate([zz[-pad:], zz, zz[:pad]], axis=0)
    if periodic[1]:
        ys = np.concatenate([ys[-pad:] - 360.0, ys, ys[:pad] + 360.0])
        zz = np.concatenate([zz[:, -pad:], zz, zz[:, :pad]], axis=1)
    spl = RectBivariateSpline(xs, ys, zz, kx=3, ky=3)
    x1 = np.linspace(xv[0], xv[0] + 360.0 if periodic[0] else xv[-1], n)
    y1 = np.linspace(yv[0], yv[0] + 360.0 if periodic[1] else yv[-1], n)
    return x1, y1, spl(x1, y1)


def plot_2d(block, label, title, png, emax=None, cmap='jet', levels=15):
    """Filled-contour map of a 2D scan, in the style of the original PERGAMONN plots
    (multicoloured 'jet' map, 15 levels). Complete grids are interpolated (bicubic,
    periodic for full dihedral circles) for a smooth map; grids with failed points are
    drawn as computed, with the failed points left blank. Unconverged points are
    crossed; the lowest point is not marked. emax caps the colour scale
    (kcal/mol); higher energies get the top colour."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scan = block['scan']
    xv, yv = (np.array(v, dtype=float) for v in scan['values'])
    n1, n2 = scan['shape']
    periodic = list(scan.get('periodic', [False, False]))
    r = block['results'][label]
    z = _arr(r['dE_kcal']).reshape(n1, n2)          # [first coordinate, second coordinate]
    conv = np.array(r['Converged'], dtype=bool).reshape(n1, n2)
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        return None
    top = float(emax) if emax else float(finite.max())
    top = top if top > 0 else 1.0
    lv = np.linspace(0.0, top, levels + 1)
    ext = 'max' if emax and float(finite.max()) > top else 'neither'
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sm = _smooth_grid(xv, yv, z, periodic)
    if sm is not None:
        x1, y1, zs = sm
        cs = ax.contourf(x1, y1, np.clip(zs, 0.0, None).T, levels=lv, cmap=cmap, extend=ext)
    else:                                           # failed points: draw the grid as it is
        xp, yp, zp = xv, yv, z
        if periodic[0]:
            xp, zp = np.append(xp, xp[0] + 360.0), np.vstack([zp, zp[:1]])
        if periodic[1]:
            yp, zp = np.append(yp, yp[0] + 360.0), np.hstack([zp, zp[:, :1]])
        cs = ax.contourf(xp, yp, np.ma.masked_invalid(zp).T, levels=lv, cmap=cmap, extend=ext)
    bad = ~conv & np.isfinite(z)
    if bad.any():
        i, j = np.where(bad)
        ax.scatter(xv[i], yv[j], marker='x', s=22, color='black', lw=1.2, label='not converged', zorder=4)
        ax.legend(fontsize=7, frameon=False, loc='upper right', bbox_to_anchor=(1.0, -0.16))
    cb = fig.colorbar(cs, ax=ax, pad=0.03, shrink=0.9)
    from matplotlib.ticker import MaxNLocator
    cb.set_ticks([t for t in MaxNLocator(7).tick_values(0.0, top) if 0.0 <= t <= top + 1e-9])
    cb.set_label('Relative energy (kcal/mol)', fontsize=9)
    cb.ax.tick_params(labelsize=8)
    for c, (axis, vals) in enumerate(((ax.xaxis, xv), (ax.yaxis, yv))):
        if scan['unit'] == 'deg':
            lo, hi = vals[0], (vals[0] + 360.0 if periodic[c] else vals[-1])
            step = 30 if hi - lo > 120 else 15
            axis.set_ticks(np.arange(lo, hi + 1e-6, step))
    ax.tick_params(axis='x', labelrotation=90 if scan['unit'] == 'deg' else 0)
    ax.tick_params(labelsize=8)
    ax.set_xlabel(_label(scan, 0), fontsize=10)
    ax.set_ylabel(_label(scan, 1), fontsize=10)
    ax.set_title(f'{title}  [{label}]', fontsize=10)
    n_fail = int((~np.isfinite(z)).sum())
    if n_fail:
        ax.text(0.0, -0.24, f'{n_fail} failed point(s) left blank', transform=ax.transAxes, fontsize=7)
    fig.savefig(png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return png


def plot_results(results, outdir, emax=None, cmap='jet'):
    """Plot every molecule of a results dict {file stem: {molecule: block}}; returns PNG paths."""
    from pergamonn.utilities.benchmark import results_only
    results = results_only(results)   # the timings block is not an input file

    os.makedirs(outdir, exist_ok=True)
    files = []
    for stem, mols in results.items():
        for key, block in mols.items():
            if not isinstance(block, dict) or 'scan' not in block or not block.get('results'):
                continue
            base = os.path.join(outdir, f'{stem}_{_safe(key)}_pes')
            title = f'{stem}: {key}'
            if len(block['scan']['shape']) == 1:
                files.append(plot_1d(block, title, base + '.png'))
            else:
                for label in block['results']:
                    f = plot_2d(block, label, title, f'{base}_{_safe(label)}.png', emax=emax, cmap=cmap)
                    if f:
                        files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser(description='Plot --calc pes results.')
    ap.add_argument('results', help='results pickle written by --calc pes')
    ap.add_argument('--outdir', default=None,
                    help='output folder (default: next to the results file)')
    ap.add_argument('--emax', type=float, default=None,
                    help='2D maps: top of the colour scale in kcal/mol (default: highest energy)')
    ap.add_argument('--cmap', default='jet', help="2D maps: matplotlib colour map (default 'jet')")
    a = ap.parse_args()
    with open(a.results, 'rb') as fh:
        results = pickle.load(fh)
    outdir = a.outdir or os.path.join(os.path.dirname(os.path.abspath(a.results)), 'pes_plots')
    for f in plot_results(results, outdir, emax=a.emax, cmap=a.cmap):
        print(f)


if __name__ == '__main__':
    main()
