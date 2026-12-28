"""Build the compact audit and plot, using the three independently pinned result files."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, sha256
from scripts.energy_issuance import CASES, LEADS, stamp
from scripts.prepare_qc_retraining import pinned

TARGETS = ('temperature', 'specific_humidity', 'u', 'v', 'geopotential')


def energy(rows):
    if [x['lead'] for x in rows] != LEADS[1:].tolist() or not all(
            r['top_complete'] and r['cell'] == 877 and len(r['top_path_jkg']) == 96 for r in rows):
        raise ValueError('Incomplete substep history')
    focus = rows[22]
    path = np.array(focus['top_path_jkg'])
    return dict(top69=focus['top_jkg'], neighborhood69=focus['neighborhood_top_jkg'],
                max_internal_speed=float(np.sqrt(2*path[:, 0].max())), substep=int(path[:, 0].argmax()+1),
                removed_global=sum(r['global_jkg']['removed'] for r in rows),
                max_abs_global={k:max(abs(r['global_jkg'][k]) for r in rows)
                                for k in ('kinetic_residual', 'split_residual', 'mask_change',
                                          'mask_kinetic_gain', 'mask_kinetic_loss')})


def condense(result):
    details = {}
    for mode, d in result['stability'].items():
        x = d['peak_ms']
        passed = (not any(d['over150']) and abs(d['delta48_72']) < 10 and d['max_hydro'] < .2)
        details[mode] = dict(peak=max(x), lead=3*x.index(max(x)), at48=x[16], at69=x[23], at72=x[24],
                             delta=d['delta48_72'], hydro=d['max_hydro'], over150=sum(d['over150']),
                             passed=passed, peak_index=d['peak_index'], min_support=min(d['support']))
    matched = {k:v['full'] for k,v in result['matched'].items() if 'full' in v}
    upper = {k:v['full'] for k,v in result['upper'].items() if k in ('u', 'v') and 'full' in v}
    stations = {k:v['full'] for k,v in result['stations'].items() if 'full' in v}
    return dict(stability=details, matched=matched, upper=upper, stations=stations)


def beats_noaa(case, mode, required_issues=1):
    return all(
        k in case[group] and case[group][k]['n'] > 0
        and case[group][k].get('issues', 1) == required_issues
        and case[group][k]['rmse'][mode] < case[group][k]['rmse']['noaa']
        for group, keys in [('matched', TARGETS), ('upper', ('u', 'v'))] for k in keys
    )


def plot(cases, paths, pooled, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    orange, blue, green, dark = '#c35218', '#225ba6', '#00816c', '#384255'
    for ax, (key, case) in zip(axes[0], list(cases.items())[:2], strict=True):
        for mode, title, color in [('joint','До обратной связи', dark), ('wave','Связь давления', orange),
                                   ('energy','С контролем энергии', blue)]:
            ax.plot(LEADS, case['stability'][mode]['peak_ms'], color=color, lw=2, label=title)
        ax.axhline(150, lw=1, ls=':', color=dark)
        ax.set(title='20 января, без наблюдений' if key.endswith('cold') else '20 января, станции и зонды',
               xticks=LEADS[::4], xlabel='Срок прогноза, ч', ylabel='Максимум скорости, м/с', ylim=(0, 170))
        ax.legend(frameon=False, loc='upper left', fontsize=9)
    left, right = axes[1]
    for name, label, color in [('wave','Связь давления',orange),('energy','С контролем энергии',blue)]:
        r = paths[name]
        speed = np.sqrt(2*np.r_[r['top_jkg']['k_start'], np.array(r['top_path_jkg'])[:,0]])
        left.plot(np.linspace(66, 69, 97), speed, color=color, label=label, lw=2)
    left.set(title='Ячейка 877 без наблюдений, 1 гПа', xlabel='Срок внутри шага, ч', ylabel='Скорость, м/с')
    left.legend(frameon=False, loc='upper left', fontsize=9)
    for i, (key, label, color) in enumerate([('energy','Контроль энергии', blue),
                                             ('projected','Аномалии с гидростатикой', green),
                                             ('noaa','Климатология NOAA',dark)]):
        values = [pooled[group].get(c, {}).get('rmse', {}).get(key, np.nan) for group in ('matched','upper') for c in ('u','v')]
        right.bar(np.arange(4)+(i-1)*.25, values, .24, color=color, label=label)
    right.set(title='Четыре выпуска с наблюдениями', ylabel='RMSE, м/с')
    right.set_xticks(range(4), ['U','V','U >25 км','V >25 км'])
    right.legend(frameon=False, fontsize=9)
    right.set_ylim(0, right.get_ylim()[1]*1.42)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def report(root, output, scores_sha, strong_sha):
    folder = root/'scores'
    scores = pinned(folder/'summary.json', scores_sha)
    strong = pinned(root/'strong.json', strong_sha)
    if strong['sealed_sha256'] != scores['sealed_sha256']:
        raise ValueError("Changed cohort")
    sealed = pinned(folder/'sealed.json', scores['sealed_sha256'])
    issued = pinned(root/'issued/issued.json', sealed['parent'])
    results, compact, paths = {}, {}, {}
    for t, arm in CASES:
        key = stamp(t, arm)
        results[key] = pinned(folder/(key+'.json'), scores['results'][key])
        compact[key] = condense(results[key])
        for mode in ('wave', 'energy'):
            name = mode+'.json'
            trace = pinned(root/'issued'/key/name, issued['cases'][key][name])
            compact[key][mode] = energy(trace)
            if arm == 'cold':
                paths[mode] = trace[22]
    verdict = {}
    for mode in ('base','joint','wave','energy','anomaly','projected'):
        verdict[mode] = dict(stable=sum(x['stability'][mode]['passed'] for x in compact.values()),
                             noaa_wins=sum(beats_noaa(x, mode) for k,x in compact.items() if k.endswith('_both')),
                             pooled=beats_noaa(scores['pooled'], mode, len(CASES)-1))
    output.mkdir(exist_ok=False)
    pooled = {k:v for k,v in scores['pooled'].items() if k != 'by_lead'}
    atomic_json(output/'results.json', dict(issued_sha256=sealed['parent'], sealed=sealed, scores_sha256=scores_sha,
                strong_sha256=strong_sha, cases=compact, pooled=pooled, verdict=verdict, strong=strong,
                scientific_acceptance=False))
    plot(results, paths, scores['pooled'], output/'wind.png')
    print(verdict, sha256(output/'results.json'))


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('root', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('scores_sha')
    parser.add_argument('strong_sha')
    report(**vars(parser.parse_args()))
