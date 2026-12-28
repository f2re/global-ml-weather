"""Rebuild only the signed 2023–25 warning training and calibration rows."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_season import (FEATURES, HOUR, PLAN, background, batch, checked_load,
                                  history_winds, join)
from scripts.prepare_qc_retraining import pinned

SPEC = Path('experiments/measured-profile-scale/gs5.json')


def prepare(train, wp, add, previous, root):
    out = root/'cache'
    out.mkdir(exist_ok=False)
    spec = read_json(SPEC)
    source = pinned(previous/'fit/selected.json', spec['selection'])
    if source['plan']!=sha256(PLAN) or source['features']!=FEATURES or source['test_opened'] is not False:
        raise ValueError('Wrong feature source')
    model,data,climate,_=checked_load(train,wp,add)
    print('Verified source',flush=True)
    result = dict(plan=sha256(SPEC), source=spec['selection'], features=FEATURES, files={},
                  data=data.fingerprint,checkpoint=model.frozen_checkpoint_sha256,climate=model.climatology.fingerprint)
    for split in ('train','validation'):
        lo,hi = data.boundaries[split]
        parts=[]
        for item in source['windows']:
            if item['split']!=split or item.get('missing'):
                continue
            issue=utc(item['issue'])
            if issue-54*HOUR<lo or issue+114*HOUR>=hi:
                raise ValueError('Split guard')
            _,mask,hist=data.forecast_history(issue,limit=2000,policy=model.physical_policy)
            if not mask.any() or not hist:
                raise ValueError('Missing history')
            norms=background(model,issue)
            winds=history_winds(model,issue,hist,norms)
            part,total=batch(model,data,issue,split,hist,norms,winds)
            if total!=item['total'] or len(part['uv'])!=item['pairs']:
                raise ValueError('Coverage changed')
            parts.append({k:part[k] for k in ('x','uv','lead','coords','month','issue','obs')})
            print(split,len(parts),item['issue'],item['pairs'],flush=True)
        values=join(parts)
        dest=out/(split+'.npz')
        np.savez(dest,**values)
        result['files'][split]=dict(sha256=sha256(dest),pairs=len(values['uv']),issues=len(parts))
    data.verify()
    model.climatology.verify_sources()
    atomic_json(out/'manifest.json',result)
    print('Cache',sha256(out/'manifest.json'),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ('train','wp','add','previous','root'):
        parser.add_argument(key,type=Path)
    prepare(**vars(parser.parse_args()))
