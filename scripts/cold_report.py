"""Verify a paired cold run. Count gained/lost terrain support, then plot."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from scripts.cold_replay import REFERENCE, MODES
from scripts.issue_real_fields import LEADS
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_report import difference
from scripts.stability_score import inventory


def changes(x, y):
    """Use both components at each frame, keeping gains separate from losses."""
    a, b = (np.isfinite(t[..., 2:4]).all(-1) for t in (x, y))
    if a.shape != b.shape or not (a & b).any(axis=(1, 2)).all():
        raise ValueError("Empty or incompatible mask")
    return dict(gained=(b & ~a).sum((1, 2)).tolist(), lost=(a & ~b).sum((1, 2)).tolist())


def screen(peak, common, error):
    arrays = np.asarray([peak, common, error], float)
    if arrays.shape != (3, len(LEADS)) or not np.isfinite(arrays).all() or (arrays < 0).any():
        raise ValueError("Invalid verification series")
    if (arrays[1] > arrays[0]+.0001).any():
        raise ValueError("Invalid common maximum")
    return bool(arrays[:2].max() <= 150 and arrays[2].max() < .2)


def step_sensitivity(coarse, fine):
    """Per-frame common support; wind changes are vector norms, not IGRA errors."""
    masks = changes(coarse, fine)
    a, b = (f[..., 2:4].astype(float) for f in (coarse, fine))
    good = (np.isfinite(a) & np.isfinite(b)).all(-1)
    d2 = ((a-b)**2).sum(-1)
    wind = [np.nanmax(np.linalg.norm(x, axis=-1), axis=(1, 2)) for x in (a, b)]
    return dict(n=good.sum((1, 2)).tolist(), masks=masks,
                rms_ms=np.sqrt(np.where(good, d2, 0.).sum((1, 2))/good.sum((1, 2))).tolist(),
                maximum_ms=np.sqrt(np.where(good, d2, 0.).max((1, 2))).tolist(),
                peak_difference_ms=np.abs(wind[0]-wind[1]).tolist())


def report(folder, archive, audit, output, receipt, scores_sha, audit_sha, modes=MODES):
    forecasts = folder/'forecasts'
    old = pinned(archive/'issued.json', REFERENCE)
    new = pinned(forecasts/'issued.json', receipt)
    attr = pinned(audit, audit_sha)
    scores = pinned(folder/'scores.json', scores_sha)
    files = inventory(new, old['checkpoint_sha256'], modes)
    if (scores['issued_sha256'] != receipt or attr['receipt'] != receipt
            or scores['files'] != files or scores['forecast_hours'] != LEADS.tolist()):
        raise ValueError("Mismatched forecasts and scores")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(receipt=receipt, scores_sha256=scores_sha, attribution_sha256=audit_sha,
                  scientific_acceptance=False, engineering={}, archive={}, masks={})
    for arm in ('cold', 'both'):
        def get(name, historical=False):
            fname = arm+'_'+name+'.npz'
            path, source = (archive, old) if historical else (forecasts, new)
            return read_arrays(verified(path/fname, source['files'][fname]))['profiles']
        base = get('base')
        result['archive'][arm] = difference(base, get('base', True))
        terrain = get('terrain') if 'terrain' in modes else None
        if 'wave96' in modes:
            result.setdefault('sensitivity', {})[arm] = step_sensitivity(get('wave48'), get('wave96'))
        for name in modes:
            k = arm+'_'+name
            field = get(name)
            mask = changes(base, field)
            if name == 'terrain_column' and terrain is not None:
                mask['relative_to_terrain'] = changes(terrain, field)
            result['masks'][k] = mask
            speed = np.hypot(field[..., 2], field[..., 3])
            wind = scores['wind'][k]
            peak = np.nanmax(speed, axis=(1, 2))
            np.testing.assert_allclose(peak, wind['peak_ms'], atol=1e-5, rtol=0)
            hydro = attr['modes'][k]['own_max_layer_hydro_error_m2_s2']
            passed = screen(peak, wind['common_peak_ms'], hydro)
            result['engineering'][k] = dict(passed=passed, max_ms=float(peak.max()),
                hour=int(LEADS[peak.argmax()]), h72_ms=float(peak[-1]),
                late_change_ms=float(peak[-1]-peak[16]),
                min_temperature_k=float(np.nanmin(field[..., 0])),
                max_temperature_k=float(np.nanmax(field[..., 0])),
                max_hydro_m2_s2=max(hydro), above150=(speed > 150).sum((1, 2)).tolist())
    atomic_json(output/'screen.json', result)
    plot(scores, modes, output/'wind.png')
    print(sha256(output/'screen.json'), sha256(output/'wind.png'))


def plot(scores, modes, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = {'base': ('Исходная', '#32384f'), 'localized': ('Станции', '#d4872d'),
              'terrain': ('Рельеф', '#009484'), 'column': ('Столб', '#9557a5'),
              'terrain_column': ('Рельеф и столб', '#2e6fc0'), 'joint': ('Все три', '#bd2846'),
              'wave48': ('225 с', '#2e6fc0'), 'wave96': ('112,5 с', '#009484')}
    waves = 'wave96' in modes
    if waves:
        styles['joint'] = ('До связи', '#bd2846')
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey='row')
    for col, (arm, title) in enumerate([('cold', 'Без усвоения'), ('both', 'Станции и IGRA')]):
        top, bottom = axes[:, col]
        top.axhline(150, lw=1, color='#707070', ls=':')
        for i, name in enumerate(styles):
            if name not in modes or (not waves and arm == 'cold' and name in ('localized', 'joint')):
                continue
            label, color = styles[name]
            top.plot(LEADS, scores['wind'][arm+'_'+name]['peak_ms'], color=color,
                     label=label, lw=2, ls='--' if i % 2 else '-')
        top.set_title(title, loc='left')
        top.set_xticks(LEADS[::4])
        top.set_xlabel('Срок, ч')
        groups = [scores[g][c]['climate'] for g in ('profiles', 'gt25') for c in ('u', 'v')]
        pos = np.arange(4)
        bars = (['base', 'joint', 'wave48', 'wave96'] if waves
                else ['base', 'terrain', 'terrain_column', 'joint'])
        for i, name in enumerate(bars + ['climate']):
            if name != 'climate' and name not in modes:
                continue
            lab, color = styles.get(name, ('NOAA', '#759240'))
            key = 'climate' if name == 'climate' else arm+'_'+name
            bottom.bar(pos + (i-2)*.16, [r['rmse'][key] for r in groups],
                       .155, color=color, label=lab)
        bottom.set_xticks(pos, [f"{s}\n{r['n']} пар" for s, r in zip(
            ('U', 'V', 'U > 25 км', 'V > 25 км'), groups)])
    axes[0, 0].set_ylabel('Максимум скорости, м/с')
    axes[1, 0].set_ylabel('RMSE по IGRA, м/с')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    h, lab = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles+[h[-1]], labels+[lab[-1]], loc='upper center', ncol=7, bbox_to_anchor=(.5,.94))
    fig.suptitle('Ветер до +72 ч   ·   20 января 2026 года, 06 UTC', fontsize=17)
    fig.text(.5, .014, 'Вверху показан максимум каждого прогноза. Внизу объединены сроки с измерениями на общей маске NOAA.',
             ha='center')
    fig.tight_layout(rect=(0, .045, 1, .89), h_pad=2)
    fig.savefig(target, dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('folder', 'archive', 'audit', 'output'):
        parser.add_argument(name, type=Path)
    for name in ('receipt', 'scores_sha', 'audit_sha'):
        parser.add_argument(name)
    parser.add_argument('--modes', nargs='+', default=MODES)
    report(**vars(parser.parse_args()))
