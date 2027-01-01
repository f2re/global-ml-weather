"""Post-hoc limits on threshold-only corrections. No threshold is returned or saved."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from scripts.alert_metrics import counts
from scripts.cross72_rollback import COUNTS
from scripts.flow72_validate import revision
from scripts.gs5_score import gate
from scripts.guard72_fit import ARMS, PRIMARY
from scripts.guard72_loss import LEADS
from scripts.guard72_plan import PLAN
from scripts.guard72_score import eligibility, write_csv
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def attainable(y, base, scores):
    """Can *any* nonempty top set retain hits and gain five points? Keep ties whole."""
    if eligibility(y, base) != 'eligible':
        return None
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError('Incomplete probabilities')
    order = np.argsort(-scores, kind='stable')
    end = np.r_[scores[order][:-1] != scores[order][1:], True]
    n = np.flatnonzero(end).astype(np.int64)+1
    hits = y[order].cumsum(dtype=np.int64)[end]
    old = counts(y, base)
    if len(y) > 100_000_000:
        raise OverflowError('Check cross-product precision')
    gain = hits*old['alerts'] - n*old['hits']
    possible = (hits >= old['hits']) & (20*gain >= n*old['alerts'])
    return bool(possible.any())


def link(log, audit, issued):
    lines = log.read_text().splitlines()
    sealed = [r for r in lines if r.startswith('Issued GUARD72 ')]
    end = [r.split()[1] for r in lines if r.startswith('Retrospective ')]
    keys = {row.split()[1] for row in lines if row.startswith('Matched ')}
    if (sealed != ['Issued GUARD72 '+audit['issued']] or end != [audit['retrospective']]
            or log.with_suffix('.rc').read_text().strip() != '0'
            or issued['commit'] not in lines or issued['heads'] != audit['heads']
            or len(keys) != 22 or keys != set(issued['cases'])
            or len([r for r in lines if r.startswith('Matched ')]) != 22
            or any('Issued '+key+' '+case['maps'][PRIMARY] not in lines
                   for key, case in issued['cases'].items())):
        raise ValueError('Missing or inconsistent seal and comparison log')


def bounds(data, heads, folder):
    output = []
    for c in COUNTS:
        for h in LEADS:
            mask = (data['cohort'] == c) & (data['lead'] == h)
            y, base = data['event'][mask], data['base'][mask]
            control = counts(y, base)
            for k in ARMS:
                p = data[k][mask]
                feasible = attainable(y, base, p)
                alerts = p >= heads['models'][k]['threshold']
                result = gate(control, counts(y, alerts))
                passed = result['status'] == 'pass'
                if passed and not feasible:
                    raise ValueError('Inconsistent threshold bound')
                output.append(dict(cohort=c, lead=h, model=k, n=len(y), events=int(y.sum()),
                                   support=eligibility(y, base), attainable=feasible, passed=passed))
    write_csv(folder/'ranking.csv', output)
    return {k: {c: dict(passed=sum(r['passed'] for r in output if r['model'] == k and r['cohort'] == c),
                        possible=sum(r['attainable'] is True for r in output if r['model'] == k and r['cohort'] == c),
                        eligible=sum(r['support'] == 'eligible' for r in output if r['model'] == k and r['cohort'] == c))
                for c in COUNTS} for k in ARMS}


def wind_csv(folder, zero):
    rows = []
    for case in zero['summaries']:
        for method in ('stable', 'off', 'zero', 'flow', 'persistence', 'noaa', 'gfs'):
            if method in case:
                rows.append(dict(cohort=case['cohort'], slice=case['slice'], lead=case['lead'], n=case['n'],
                                 events=case['events'], model=method, **case[method]))
    write_csv(folder/'wind.csv', rows)


def chart(folder):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cohorts = dict(reserve='Резерв · 36', short='09/21 UTC · 72',
                   exchange='Exchange · 8', high='High · 8', late='Late · 6')
    with (folder/'metrics.csv').open() as f:
        selected = {(r['cohort'], int(r['label'])): r for r in csv.DictReader(f)
                    if r['model'] == PRIMARY and r['policy'] == 'validation' and r['axis'] == 'lead'}
    palette = ['#d8dee4', '#f2c88c', '#a43244', '#35729b', '#087652']
    captions = ['Нет оценки', 'FAR контроля < 5%', 'Потеря полноты', 'Выигрыш FAR < 5 п.п.', 'Оба условия']
    values, labels = [], []
    for cohort in cohorts:
        row, names = [], []
        for h in LEADS:
            r = selected[cohort, h]
            group = 0 if r['status'] == 'undefined' else 1 if r['eligibility'] != 'eligible' else (
                2 if float(r['change']) < 0 else 3 if r['status'] == 'fail' else 4)
            row.append(group)
            names.append('—' if not r['reduction'] else f"{float(r['reduction']):+.1f}".replace('.', ','))
        values.append(row)
        labels.append(names)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'text.color': '#14283b', 'axes.edgecolor': 'white'}):
        fig, ax = plt.subplots(figsize=(16, 5))
        fig.subplots_adjust(left=.12, top=.75, right=.99, bottom=.29)
        fig.text(.02, .89, 'Сильный ветер от 30 м/с   ·   Выигрыш по FAR на каждом сроке',
                 size=19, weight='bold')
        fig.text(.02, .81, 'В ячейках указана разность FAR контроля и GUARD72 в п.п.    '
                 'Положительное значение означает меньше ложных тревог среди всех предупреждений.', size=11)
        ax.imshow(values, cmap=ListedColormap(palette), vmin=0, vmax=4, aspect='auto')
        ax.set_yticks(range(len(values)), labels=list(cohorts.values()), fontsize=11)
        ax.set_xticks(range(24), labels=[f'+{h}' for h in LEADS], fontsize=10)
        ax.set_xticks(np.arange(.5, 24), minor=True)
        ax.set_yticks(np.arange(.5, len(values)), minor=True)
        ax.tick_params(which='both', length=0, pad=7)
        ax.grid(which='minor', color='white', lw=1.8)
        for i, row in enumerate(values):
            for j, col in enumerate(row):
                ax.text(j, i, labels[i][j], va='center', ha='center', fontsize=8.5,
                        color='white' if col > 1 else '#14283b')
        fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(palette, captions)],
                   loc='lower center', bbox_to_anchor=(.5, .08), ncol=5, frameon=False, fontsize=11)
        fig.text(.02, .035, 'Общие пары IGRA по срокам, ч. Первые две строки — контрольный ветер ядра за '
                 '2005–2022 гг., остальные — FLOW72 за 2026 г. Справа от названия — число выпусков.', size=10)
        fig.savefig(folder/'leads.png', dpi=145)
        plt.close(fig)


def run(root, decision_sha):
    folder = root/'tables'
    audit = pinned(folder/'decision.json', decision_sha)
    issued = pinned(root/'issued.json', audit['issued'])
    log = PLAN.parent/'guard72/logs/issue.log'
    link(log, audit, issued)
    heads = pinned(root/'heads.json', audit['heads'])
    data = read_arrays(verified(root/'retrospective.npz', audit['retrospective']), limit=256*1024**2)
    result = bounds(data, heads, folder)
    for c in COUNTS:
        if result[PRIMARY][c]['passed'] != len(audit['groups'][c]['passed']):
            raise ValueError('Different number of successful leads')
    wind_csv(folder, pinned(root/'zero.json', audit['zero']))
    chart(folder)
    atomic_json(folder/'limits.json', dict(commit=revision(), decision=decision_sha,
                                           verification_log=sha256(log), diagnostic_only=True, bounds=result))
    print(result, sha256(folder/'limits.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('decision_sha')
    run(**vars(parser.parse_args()))
