"""Separate random inputs. Keep splits and weights fixed and toggle checks."""
import json
from train_proxy_route import t, ROOT, DEV, Model, dataset, gen, teacher, BUDGETS


@t.no_grad()
def run():
    data=dataset(16384,gen(31881))
    target=teacher(data)
    results={}
    for key in ('toy','calibrated','joint'):
        net=Model().to(DEV)
        net.load_state_dict(t.load(ROOT/f'route_{key}.pt',map_location=DEV,weights_only=True))
        logp,q,allowed=net.policy(data)
        chosen=logp.argmax(1)
        no_check=chosen & 10   # each action encoded by two bits, drop both check bits
        assert t.equal(net.choice[chosen]>=2,net.choice[no_check]>=2)
        assert (net.cost[chosen]<=data[-1]).all()
        y,_,stats=net(data,chosen,target)
        y0=net(data,no_check,target)[0]
        diff=y0-y
        result=dict(n=len(chosen),mse=y.mean().item(),same_splits_no_check=y0.mean().item(),
                    mean_gain=diff.mean().item(),se_gain=(diff.std()/len(diff)**.5).item(),
                    better=int((diff>1.e-8).sum()),worse=int((diff< -1.e-8).sum()),
                    split_fraction=stats[:,0].mean().item(),check_fraction=stats[:,1].mean().item(),
                    mean_work_units=net.cost[chosen].float().mean().item(),
                    by_budget={str(b):y[data[-1]==b].mean().item() for b in BUDGETS})
        print(key,result,flush=True)
        results[key]=result
    return results


if __name__=="__main__":
    (ROOT/'route_ablation.json').write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n',encoding='utf8')
