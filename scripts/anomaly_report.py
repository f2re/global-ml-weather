"""Audit the sealed archive, extract the paired comparisons and draw validation diagnostics."""
from argparse import ArgumentParser
import csv
from itertools import product
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_prepare import PLAN
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

VARIABLES = ('temperature','specific_humidity','u','v','geopotential')
BANDS = ('2000','5000','10000','15000','20000','25000','gt25')


def wins(d, candidate, ref):
    return sum(d[g][k]['rmse'][candidate] < d[g][k]['rmse'][ref]
               for g,keys in [('matched',VARIABLES), ('upper',('u','v'))] for k in keys)


def tail_gate(event, candidate):
    a, b = event[candidate], event['interface']
    if any(x[k] is None for x in (a,b) for k in ('pod','far')):
        return None
    return b['far']-a['far'] >= .02-1.e-12 and a['pod'] >= b['pod']


def compact(case):
    result = dict(arm=case['arm'], issue=case['issue'])
    for group in ('matched','upper','stations'):
        result[group] = {k:v['full'] for k,v in case[group].items() if 'full' in v}
    for group in ('strong','strong_upper'):
        result[group] = {k:v for k,v in case[group].items() if k != 'by_lead'}
    result['stability'] = {
        k:dict(peak=max(v['peak_ms']), lead=3*v['peak_ms'].index(max(v['peak_ms'])),
               at69=v['peak_ms'][23], at72=v['peak_ms'][24], hydro=v['max_hydro'],
               delta=v['delta48_72'], passed=v['passed'], count=sum(v['over150']))
        for k,v in case['stability'].items()}
    return result


def sensitivity(cases, candidate, ref):
    """Enumerate resampling of whole issues and report three-issue sensitivity.

    Percentiles for four dates are descriptive only. Never treat neighbouring
    heights of one balloon as independent replications.
    """
    out = {}
    count = len(cases)
    if count < 2:
        raise ValueError('Need multiple forecast dates')
    indices = np.array(list(product(range(count), repeat=count)))
    omit = np.array([[i for i in range(count) if i!=j] for j in range(count)])
    for group,keys in [('matched',VARIABLES),('upper',('u','v'))]:
        out[group] = {}
        for k in keys:
            scores = [x[group][k] for x in cases]
            n = np.array([x['n'] for x in scores])

            def rms(name, index):
                sse = n*np.array([x['rmse'][name]**2 for x in scores])
                return np.sqrt(sse[index].sum(-1)/n[index].sum(-1))

            leave = rms(candidate,omit)-rms(ref,omit)
            bootstrap = rms(candidate,indices)-rms(ref,indices)
            out[group][k] = dict(leave_one_out=leave.tolist(),
                                 percentiles=np.percentile(bootstrap,[2.5,97.5]).tolist())
    return out


def tables(pooled, output):
    names = ['noaa','interface','free','budget','tail']
    with (output/'leads.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['lead_end_h','wind_pairs','observed_ge30']+
                   [k+'_'+m for k in names for m in ('rmse_u','rmse_v','hits','misses','false','far','pod')])
        for lead,b in pooled['by_lead'].items():
            event = b['strong']
            row = [lead, event['n'], event['observed']]
            for k in names:
                row.extend(b['matched'].get(c,{}).get('rmse',{}).get(k) for c in ('u','v'))
                row.extend(event[k][field] for field in ('hits','misses','false','far','pod'))
            w.writerow(row)
    with (output/'bands.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['upper_bound_m','pairs']+[k+'_'+m for k in names for m in ('rmse_u','rmse_v')])
        for band in BANDS:
            b = pooled['bands'][band]
            w.writerow([band,b['n']]+[x for k in names for x in b[k].get('rmse_uv',[None,None])])


def draw(history, pooled, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = dict(free=('Без ограничения','#3f596d'),budget=('Контроль энергии','#008177'),
                  tail=('Контроль и экстремумы','#be501c'))
    fig,axes = plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,field,title in zip(axes[0],('objective','tail'),('Общие потери','Потери на сильном ветре'),strict=True):
        for k,(name,color) in styles.items():
            ax.plot([x['epoch'] for x in history[k]], [x['validation'][field] for x in history[k]],
                    color=color,label=name,linewidth=2,marker='o',markersize=4)
        ax.set_title(title+' • валидация 2025',loc='left')
        ax.set_xlabel('Эпоха')
        ax.ticklabel_format(useOffset=False)
    axes[0,0].legend(frameon=False,fontsize=9)
    for ax,c in zip(axes[1],('u','v'),strict=True):
        ax.set_title(c.upper()+' • четыре выпуска 2026 года',loc='left')
        seq = list(pooled['by_lead'].items())
        for k,(name,color) in styles.items():
            def contrast(b):
                errors = b['matched'].get(c,{}).get('rmse')
                return errors[k]-errors['interface'] if errors else np.nan
            ax.plot([int(h) for h,_ in seq],[contrast(b) for _,b in seq],color=color,linewidth=1.7)
        ax.axhline(0,color='#272f41',linewidth=.9,ls='--')
        ax.set_xticks(range(0,73,12))
        ax.set_xlabel('Конец трёхчасового интервала, ч')
        ax.set_ylabel('Разность RMSE с прежней моделью, м/с')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'validation.png',dpi=135)
    plt.close(fig)


def run(root, archive, digest, output):
    report = pinned(archive/'summary.json',digest)
    issued = pinned(archive/'issued.json',report['receipt'])
    choice = pinned(root/'train/selected.json',issued['selected'])
    meta = pinned(root/'cache/manifest.json',choice['identity']['manifest'])
    if (choice['identity']['plan'] != sha256(PLAN) or meta['config'] != sha256(PLAN)
            or choice['test_targets_read'] is not False or issued['targets_read'] is not False):
        raise ValueError('Broken training or issuance barrier')
    cases = {k:compact(pinned(archive/k/'score.json',v)) for k,v in report['scores'].items()}
    paired = [v for v in cases.values() if v['arm']=='both']
    pooled = report['pooled']
    if len(paired)!=4 or len(cases)!=5 or len(pooled['by_lead'])!=24:
        raise ValueError('Incomplete replay')
    history, decision = {}, {}
    for g,keys in [('matched',VARIABLES),('upper',('u','v'))]:
        for channel in keys:
            stats = pooled[g][channel]
            n = sum(d[g][channel]['n'] for d in paired)
            if n!=stats['n'] or stats['issues']!=4:
                raise ValueError('Inconsistent support')
            for name,x in stats['rmse'].items():
                expected = np.sqrt(sum(d[g][channel]['n']*d[g][channel]['rmse'][name]**2 for d in paired)/n)
                if abs(x-expected) > 1.e-9:
                    raise ValueError('Unpaired score')
    for name, entry in choice['selected'].items():
        folder = root/'train'/name
        history[name] = read_json(folder/'history.json')
        if entry != min(history[name],key=lambda v:v['validation']['objective']):
            raise ValueError('Selection changed')
        for checkpoint in history[name]:
            verified(folder/checkpoint['file'],checkpoint['sha256'])
        for key,cs in issued['cases'].items():
            verified(archive/key/(name+'.npz'),cs[name]['sha256'])
        gates = [tail_gate(b['strong'],name) for b in pooled['by_lead'].values()]
        decision[name] = dict(epoch=entry['epoch'], stable=sum(c['stability'][name]['passed'] for c in cases.values()),
                              wins_noaa=wins(pooled,name,'noaa'), wins_interface=wins(pooled,name,'interface'),
                              by_issue_noaa=[wins(c,name,'noaa') for c in paired],
                              by_issue_interface=[wins(c,name,'interface') for c in paired],
                              station_wins=sum(c['rmse'][name]<c['rmse']['analysis'] for c in pooled['stations'].values()),
                              far_pass=gates.count(True),far_unknown=gates.count(None),far_fail=gates.count(False))
    output.mkdir(exist_ok=False)
    tables(pooled, output)
    atomic_json(output/'results.json',dict(summary_sha256=digest,selection=choice,history=history,cases=cases,
                pooled={k:v for k,v in pooled.items() if k!='by_lead'},verdict=decision,
                sensitivity={r:sensitivity(paired,'tail',r) for r in ('noaa','interface')},
                scientific_acceptance=False))
    print(decision,sha256(output/'results.json'),flush=True)
    draw(history,pooled,output)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('digest')
    parser.add_argument('output',type=Path)
    run(**vars(parser.parse_args()))
