"""Independent checks using linear HDR arrays. No GPU or network required."""
from pathlib import Path
import json,numpy as np
out=Path(__file__).resolve().parent/'solver_run'
metrics=json.loads((out/'eval.json').read_text())
train=json.loads((out/'train.json').read_text())
rows=[metrics[str(i)] for i in [*range(2000,2012),*range(4000,4012)]]
assert train['scenes']==512 and train['steps']==4800
assert max(metrics['sparse_difference'].values())<2e-4
def uniform(row):
    return .75*row['base']['mae']+.25*row['full']['mae']
def stats(rows):
    m=np.array([[r[key]['mae'] for key in ('learn','edge','uniform')]+[uniform(r)] for r in rows])
    return {k:dict(mae=float(m[:,i].mean()),learn_wins=int((m[:,0]<m[:,i]).sum()),
                   learned_reduction=float(1-m[:,0].mean()/m[:,i].mean()))
            for i,k in enumerate(('learn','edge','uniform','expected_random'))}
report={'held_24':stats(rows),'galleries':stats([metrics[k] for k in ['101','102']])}
for s in ['101','102','103']:
    r=metrics[s]
    with np.load(out/f'eval_{s}.npz') as a:
        ref=a['ref']
        mask=a['mask']
        assert mask.sum()==mask.size//4
        for name in ('direct','base','full','learn','sparse','oracle','edge','uniform','learn0.5'):
            assert a[name].min()>=0 and np.isfinite(a[name]).all()
            assert abs(np.abs(a[name]-ref).mean()-r[name]['mae'])<1e-6
        g=a['gain']
        order=np.argsort(a['score'].ravel())
        assert a['score'].ravel()[order[-mask.size//4]]>=a['score'][mask==0].max()
        assert a['score'][mask==1].min()>=a['score'][mask==0].max()
        assert abs(r['base']['mae']-(g*mask).mean()-r['learn']['mae'])<1e-6
        oracle=r['base']['mae']-np.sort(g.ravel())[-mask.size//4:].sum()/mask.size
        assert abs(oracle-r['oracle']['mae'])<1e-6
        assert r['oracle']['mae']<=min(r[k]['mae'] for k in ('learn','edge','uniform'))
        report[s]=dict(negative_selected=int(((mask==1)&(g<0)).sum()),selected=int(mask.sum()),
                       fraction_of_oracle_gain=(r['base']['mae']-r['learn']['mae'])/(r['base']['mae']-r['oracle']['mae']))
print(json.dumps(report,indent=2))
(out/'checks.json').write_text(json.dumps(report,indent=2))
