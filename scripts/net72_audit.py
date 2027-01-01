"""Check the two NET72 panels and separate network, integration and data-support effects."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.bal72_report import acceptance
from scripts.energy_issuance import HOUR
from scripts.net72_calendar import PLAN, calendar
from scripts.net72_issue import METHODS
from scripts.net72_sync import SYNC, origins
from scripts.prepare_qc_retraining import pinned
from scripts.season72_verify import _pool

ALERT = PLAN.with_name('alert-season-stations.json')


def overlaps(dates, previous):
    """Compare complete 12h+72h windows. Only measures proximity, not station identity."""
    return {t.isoformat(): min(abs(t-u)/HOUR for u in previous) for t in dates}


def check_network(stats, held, additions):
    sets = {k: set(stats[k]['sites']) for k in ['base', 'dense', 'wide', 'cold']}
    if (sets['cold'] or not sets['base'] <= sets['dense'] <= sets['wide']
            or held & sets['wide'] or not (sets['wide'] - sets['dense']) & additions):
        raise ValueError('Non-nested, unexpanded or leaking network')
    return {k: len(v) for k, v in sets.items()}


def profile_slice(analysis, axis):
    rows = analysis[axis]
    r = {k: dict(n=rows[k]['n'], rmse=rows[k]['rmse']) for k in
         ('u', 'v', 'temperature', 'specific_humidity', 'height')}
    if r['u']['n'] != r['v']['n']:
        raise ValueError('Unpaired wind components')
    passed = None
    if r['u']['n']:
        passed = all(r[v]['rmse']['wide'] < r[v]['rmse'][k] for v in ('u', 'v') for k in ('base', 'dense'))
    return dict(rows=r, both_improved=passed)


def check_time_filter(original, timed):
    if not original or original.keys() != timed.keys():
        raise ValueError('Changed time diagnostic calendar')
    for issue, previous in original.items():
        current = timed[issue]
        count = current.get('unknown_level_time')
        if ('unknown_level_time' in previous or type(count) is not int or count < 0
                or current['raw'] + count != previous['raw']
                or any(current[k] != previous[k] for k in ('measured_ps', 'humidity_excluded', 'by_site'))):
            raise ValueError('Missing or inconsistent measured-time exclusion')


def check_panel(folder, issued, sync, holdout, gaps):
    d = read_json(folder/'report/decision.json')
    receipts = d['receipts']
    if (receipts['issued'] != issued or receipts['plan'] != sha256(PLAN)
            or receipts['holdout'] != holdout):
        raise ValueError('Mismatched verification panel')
    initial = pinned(folder/'analysis/summary.json', receipts['analysis'])
    syn = read_json(folder/'sync/analysis/summary.json')
    for row, expected in ((initial, issued), (syn, sync)):
        if row['issued'] != expected or row['holdout'] != holdout or row['plan'] != sha256(PLAN):
            raise ValueError('Mismatched initial analysis')
    scores = {}
    for sub in ('wind', 'wind_timed'):
        summary = folder/sub/'summary.json'
        meta = read_json(summary)
        if meta['issued'] != issued or meta['holdout'] != holdout:
            raise ValueError('Unexpected wind targets')
        if sub == 'wind':
            if sha256(summary) != receipts['verification']['wind']:
                raise ValueError('Unmatched main decision')
            original = meta
        elif any(meta[k] != original[k] for k in ('choice', 'policy', 'gfs', 'thermo', 'plan')):
            raise ValueError('Time diagnostic changed method')
        else:
            check_time_filter(original['coverage'], meta['coverage'])
        report = pinned(folder/sub/'wind.json', meta['files']['wind.json'])
        check = acceptance(report)
        if (set(report['by_issue']) != gaps.keys() or (sub == 'wind' and check != d['decisions'])
                or sha256(folder/sub/'wind.csv') != report['csv_sha256']):
            raise ValueError('Unmatched wind result')
        other = [row for t, row in report['by_issue'].items() if gaps[t] > 84]
        scores[sub] = dict(summary=sha256(summary), scores=meta['files']['wind.json'],
                           csv=report['csv_sha256'], total=report['total'], upper=report['upper'],
                           decisions=check, outside_alert=_pool(other, METHODS) if other else None)
    slices = {k: {a: profile_slice(data, a) for a in ('exact_with_surface', 'within_30min_with_surface')}
              for k, data in [('forecast', initial), ('synoptic', syn)]}
    return d, dict(scores=scores, analysis=slices, sync_summary=sha256(folder/'sync/analysis/summary.json'),
                   decision=sha256(folder/'report/decision.json'))


def plot(out, decisions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    comparisons = [('dense_minus_base', 'Лимит входов'), ('wide_minus_dense', 'Новые станции'),
                   ('new_minus_wide', 'Замена весов'), ('new_minus_base', 'Общий эффект'),
                   ('new_minus_wide_fixed', 'Против инерции')]
    for ax, decision, title in zip(axes, decisions, ['Основная группа', 'Внешняя группа'], strict=True):
        ax.axvline(0, color='#484f5d', lw=1)
        for k, offset, color in [('u', .1, '#126baf'), ('v', -.1, '#be5525')]:
            for i, (key, _) in enumerate(comparisons):
                m = decision['paired'][key][k]
                if not m:
                    continue
                y = -i + offset
                if m['interval95']:
                    ax.plot(m['interval95'], [y, y], color=color, lw=2)
                ax.plot(m['delta'], y, 'o', color=color, label=k.upper() if i == 0 else None)
        ax.set_title(title+'  ·  n = '+format(decision['wind']['n'], ',').replace(',', ' '), loc='left')
        ax.set_xlabel('Разность RMSE, м/с')
        ax.set_yticks([-i for i in range(len(comparisons))], [b for _, b in comparisons])
        ax.margins(x=.1, y=.12)
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.subplots_adjust(left=.18, right=.97, top=.78, bottom=.22, wspace=.13)
    fig.suptitle('Вклад изменений в ошибку прогноза ветра до +72 ч', x=.03, ha='left', fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncol=2, frameon=False)
    fig.text(.03,.035,'Слева от нуля ошибка ниже. Отрезки показывают 95%-е интервалы по 2 000 парных выборок из восьми выпусков.', fontsize=10)
    fig.savefig(out/'effects.png', dpi=145)
    plt.close(fig)


def run(root, issued, sync, external):
    cfg = read_json(PLAN)
    groups = [set(cfg['holdout']), set(read_json(PLAN.with_name('net72-external.json'))['holdout'])]
    if groups[0] & groups[1] or cfg['holdout_sha'] == external:
        raise ValueError('Overlapping stations')
    syn = pinned(root/'sync/issued/issued.json', sync)
    main = pinned(root/'issued/issued.json', issued)
    if syn['sync'] != sha256(SYNC) or syn['cache'] != main['cache'] or syn['plan'] != main['plan']:
        raise ValueError('Mismatched network analyses')
    calendars = (calendar(cfg), origins())
    networks = {}
    for dates, receipt in zip(calendars, (main, syn), strict=True):
        if {t.strftime('%Y%m%dT%H_both') for t in dates} != set(receipt['cases']):
            raise ValueError('Shifted dates')
        for k, c in receipt['cases'].items():
            networks[k] = check_network(c['stats'], groups[0] | groups[1], set(cfg['new_sites']))
    gaps = overlaps(calendars[0], [utc(x) for x in read_json(ALERT)['by_issue']])
    decisions, panels = [], {}
    for key, folder, sha in [('main', root, cfg['holdout_sha']), ('external', root/'external', external)]:
        d, panel = check_panel(folder, issued, sync, sha, gaps)
        decisions.append(d)
        panels[key] = panel
    out = root/'audit'
    out.mkdir()
    plot(out, decisions)
    atomic_json(out/'summary.json', dict(networks=networks, panels=panels, issued=issued, sync=sync,
                gap_hours_to_alert=gaps, alert=sha256(ALERT), plot=sha256(out/'effects.png'),
                note='Outside ALERT is an overlap sensitivity only. No new independent episodes.',
                scientific_acceptance=False))
    print('Audit', sha256(out/'summary.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    for arg in ('issued', 'sync', 'external'):
        parser.add_argument(arg)
    run(**vars(parser.parse_args()))
