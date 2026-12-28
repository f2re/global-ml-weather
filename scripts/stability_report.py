"""Compare 25 issued frames to AV20 and plot sealed diagnostic results."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.vertical import PROFILE_VARIABLES
from scripts.aviation_assimilation import ARMS, WP, validate_receipt
from scripts.check_real_fields import native
from scripts.issue_real_fields import LEADS, PRESSURE
from scripts.prepare_qc_retraining import pinned
from scripts.r1_replay import ASSIM_RECEIPT, TOL
from scripts.score_wind_extremes import verified


def difference(x, y):
    """Per-lead differences. Numbers above first-step tolerance are diagnostic only."""
    expected = (len(LEADS), 2562, 37, 6)
    if x.shape != expected or y.shape != expected:
        raise ValueError("Invalid replay dimensions")
    result = []
    for i, lead in enumerate(LEADS):
        row = dict(lead=int(lead))
        for j, name in enumerate(PROFILE_VARIABLES[:5]):
            a, b = x[i, ..., j], y[i, ..., j]
            good = np.isfinite(a) & np.isfinite(b)
            if not good.any() or np.isinf(a).any() or np.isinf(b).any():
                raise ValueError("Invalid coverage")
            diff = np.abs(a[good].astype(float) - b[good])
            row[name] = dict(n=int(good.sum()), mask_changes=int((np.isfinite(a) != np.isfinite(b)).sum()),
                             maximum=float(diff.max()), above_first_step_tolerance=int((diff > TOL[name]).sum()))
        result.append(row)
    return result


def verify(folder, wp, assim, output):
    wm = pinned(wp/'manifest.json', WP)
    old = pinned(assim/'issued.json', ASSIM_RECEIPT)
    validate_receipt(old, wm['checkpoint_sha256'], ARMS)
    issued = read_json(folder/'issued.json')
    if (issued['checkpoint_sha256'] != wm['checkpoint_sha256'] or issued['wp_sha256'] != WP
            or issued['hours'] != 72 or issued['target_windows_read'] is not False):
        raise ValueError('Wrong run')
    grid = build_grid(4)
    ll = latlon(grid.xyz)
    if grid.fingerprint != wm['grid_fingerprint']:
        raise ValueError('Wrong grid')
    diffs = {}
    for arm in ARMS:
        def get(mode):
            filename = f'{arm}_{mode}.npz'
            return read_arrays(verified(folder/filename, issued['files'][filename]))['profiles']
        if arm == 'both':
            with netcdf_file(verified(wp/'fields.nc', wm['files']['fields.nc']), 'r', mmap=False) as nc:
                for key, axis in [('pressure', PRESSURE), ('time', LEADS),
                                  ('latitude', ll[:, 0]), ('longitude', ll[:, 1])]:
                    if not np.array_equal(nc.variables[key][:], axis):
                        raise ValueError('Axis mismatch')
                archive = np.stack([native(nc, k, (25, grid.n_cells, 37))
                                    for k in PROFILE_VARIABLES], -1)
        else:
            archive = read_arrays(verified(assim/(arm+'.npz'), old['arms'][arm]['sha256']))['profiles']
        base = get('base')
        diffs[arm] = dict(archive=difference(base, archive), instrumented=difference(base, get('M11')))
    atomic_json(output, dict(issued_sha256=sha256(folder/'issued.json'), arms=diffs))


def plot(folder, scores, output):
    receipt = read_json(folder/'issued.json')
    results = read_json(scores)
    if sha256(folder/'issued.json') != results['issued_sha256']:
        raise ValueError('Wrong scores')
    summary = pinned(folder/'summary.json', receipt['summary_sha256'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = [('base', 'Исходная', '#393857'), ('localized', 'Локализация GRU', '#d57728'),
              ('balanced', 'Учёт начального дисбаланса', '#087b87'), ('combined', 'Обе поправки', '#833dad')]
    fig, panels = plt.subplots(2, 2, figsize=(13, 8.5))
    for panel, arm, title in zip(panels[0], ['cold', 'both'], ['Без усвоения', 'Станции и IGRA']):
        for index, (mode, label, color) in enumerate(styles):
            panel.plot(LEADS, summary[arm+'_'+mode]['peak'], color=color, lw=2, label=label,
                       linestyle='--' if index % 2 else '-')
        panel.set_title(title, loc='left')
        panel.set_xlabel('Срок, ч')
        panel.set_xticks(LEADS[::4])
        panel.set_ylabel('Максимум скорости, м/с')
    bands = results['height_bands_upper_inclusive_m']
    order = ['2000', '5000', '10000', '15000', '20000', '25000', 'gt25']
    for panel, component in zip(panels[1], ['u', 'v']):
        points = [bands[key][component].get('climate', {}) for key in order]
        for mode, label, color in styles + [('climate', 'NOAA', '#63744d')]:
            name = 'climate' if mode == 'climate' else 'both_' + mode
            xs = [row.get('rmse', {}).get(name, np.nan) for row in points]
            panel.plot(xs, range(7), color=color, marker='o', label=label, ms=4)
        labels = ['≤2', '2–5', '5–10', '10–15', '15–20', '20–25', '>25']
        panel.set_yticks(range(7), [f"{label}   ({row.get('n', 0)})" for label, row in zip(labels, points)])
        panel.set_xlabel('RMSE, м/с')
        panel.set_ylabel('Высота, км (число пар)')
        panel.set_title(component.upper() + ' на общей выборке с NOAA', loc='left')
    for ax in panels.flat:
        ax.grid(alpha=.16)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Прогноз ветра на 72 часа  ·  выпуск 20.01.2026 06 UTC', y=.975, fontsize=17)
    fig.legend(*panels[1, 1].get_legend_handles_labels(), ncol=5, loc='upper center', bbox_to_anchor=(.5, .94))
    fig.text(.5, .018, 'Один архивный выпуск  ·  нижние панели с усвоением  ·  вне покрытия NOAA пары исключены',
             ha='center', color='#555555')
    fig.tight_layout(rect=[0, .045, 1, .89], h_pad=2)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser()
    tasks = parser.add_subparsers(required=True)
    for action, f, args in [('verify', verify, ('folder', 'wp', 'assim', 'output')),
                            ('plot', plot, ('folder', 'scores', 'output'))]:
        task = tasks.add_parser(action)
        for key in args:
            task.add_argument(key, type=Path)
        task.set_defaults(action=f)
    options = vars(parser.parse_args())
    function = options.pop('action')
    if options['output'].exists():
        raise FileExistsError(options['output'])
    function(**options)
