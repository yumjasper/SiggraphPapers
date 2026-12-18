"""CPU-only diagnostics for solver_v1_diag_capture.py tables."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, eye, kron, vstack
from scipy.stats import spearmanr

VEC = np.asarray([[0,0,0],[1,0,0],[0,1,0],[1,1,1]])
LABELS = ["legacy","joint","independent","corrected"]


def table(g):
    return np.column_stack((np.zeros(len(g),g.dtype),g[:,0],g[:,1],g.sum(1)))


def contrasts(e):
    a,b,c,d=e.T
    return np.column_stack((a-b,a-c,b+c-a-d))


def values(e,a):
    return e[np.arange(len(a)),a]


def best(scores,k,valid):
    result=np.zeros(len(scores),bool)
    order=np.argsort(-np.where(valid,scores,-np.inf),kind="stable")[:k]
    result[order]=valid[order] & (scores[order]>0)
    return result


def solve(g,k,valid,steps=1):
    c,s,i=g.T
    ac,ass=best(c,k,valid),best(s,k,valid)
    to=lambda c,s:c+2*s
    initial=to(ac,ass)
    if steps==0:return initial
    both=best(c+s+i,k,valid)
    use=[np.zeros(len(g),int),initial,to(both,both)]
    for flip in (False,True):
        x,y=ac.copy(),ass.copy()
        for _ in range(steps):
            if flip:
                y=best(s+x*i,k,valid)
                x=best(c+y*i,k,valid)
            else:
                x=best(c+y*i,k,valid)
                y=best(s+x*i,k,valid)
            use.append(to(x,y))
    gt=table(g)
    return max(use,key=lambda a:(values(gt,a).sum(),-int(VEC[a,:2].sum())))


def exact(g,k,valid):
    n=len(g)
    a=vstack((kron(eye(n),np.ones((1,3))),
              csc_matrix(np.tile([[1,0,1],[0,1,1]],(1,n)))),format="csc")
    b=np.r_[np.ones(n),k,k]
    fit=milp((-table(g)[:,1:]*1e5).ravel(),integrality=1,
        bounds=Bounds(0.,np.repeat(valid.astype(float),3)),
        constraints=LinearConstraint(a,-np.inf,b),options=dict(mip_rel_gap=1e-9,time_limit=8))
    if not fit.success or fit.mip_gap>1e-7:
        raise RuntimeError(str(fit))
    x=np.rint(fit.x).reshape(n,3)
    assert np.all(a@x.ravel()<=b)
    return (x@np.arange(1,4)).astype(int)


def rnk(x,y):
    r=float(spearmanr(x,y).statistic)
    return r if np.isfinite(r) else None


def float_map(d):
    return {k:float(v) for k,v in d.items()}


def calibration(pred,true,sigma,valid,changed):
    p,q=pred[valid],true[valid]
    sig=sigma[valid]
    report={}
    for j,k in enumerate(["C","S","I"]):
        p0,q0=p[:,j],q[:,j]
        large=np.abs(q0)>1.e-4
        quart=np.abs(p0)>=np.quantile(np.abs(p0),.75)
        report[k] = dict(pred_mean=float(p0.mean()), true_mean=float(q0.mean()),
            pred_rms=float(np.sqrt(np.mean(p0**2))), true_rms=float(np.sqrt(np.mean(q0**2))),
            pred_abs=float(np.abs(p0).mean()), true_abs=float(np.abs(q0).mean()),
            mae=float(np.abs(p0-q0).mean()), spearman=rnk(p0,q0),
            correct_sign=float((np.sign(p0[large])==np.sign(q0[large])).mean()) if large.any() else None,
            sign_pred_positive=float((p0>0).mean()), sign_true_positive=float((q0>0).mean()),
            truth_when_pred_top_abs_q=float(q0[quart].mean()),
            changed_mae=float(np.abs(pred[changed,j]-true[changed,j]).mean()) if changed.any() else None)
    p=np.column_stack((p[:,:2],p.sum(1)));q=np.column_stack((q[:,:2],q.sum(1)))
    for j,k in enumerate(["C","S","J"]):
        err=np.abs(p[:,j]-q[:,j])
        if k not in report:report[k]={}
        report[k].update(coverage_1std=float((err<=sig[:,j]).mean()),
                         coverage_2std=float((err<=2*sig[:,j]).mean()),sigma_mean=float(sig[:,j].mean()),
                         spread_error_rank=rnk(sig[:,j],err))
    return report


def diagnose(m, data, feats, regions):
    e_old,e=data["mae"].astype(float)
    true=contrasts(e)
    to=contrasts(e_old)
    pred=data["pred"].astype(float)
    valid=data["valid"]
    k=m["k"]
    aa=dict(zip(LABELS,data["actions"].astype(int)))
    a,b=aa["independent"],aa["corrected"]
    if not np.array_equal(solve(pred,k,valid,0),a):
        raise ArithmeticError(f"independent parity failed {m['key']}")
    if not np.array_equal(solve(pred,k,valid,1),b):
        # GPU reduction can break exact numerical ties differently; require
        # predicted objective parity rather than forcing a different route.
        assert abs(values(table(pred),solve(pred,k,valid,1)).mean()-values(table(pred),b).mean()) < 1.e-7
    routes=dict(**aa,base=np.zeros(len(e),int))
    istrain=m["group"]=="train_probe"
    if not istrain:
        routes["pred_4cycles"]=solve(pred,k,valid,4)
        routes["pred_exact"]=exact(pred,k,valid)
        routes["I_0.25"]=solve(pred*np.array([1,1,.25]),k,valid,1)
        routes["I_0.5"]=solve(pred*np.array([1,1,.5]),k,valid,1)
        routes["correct_only_I"]=solve(np.column_stack((pred[:,:2],true[:,2])),k,valid,1)
        routes["correct_only_CS"]=solve(np.column_stack((true[:,:2],pred[:,2])),k,valid,1)
        routes["true_independent"]=solve(true,k,valid,0)
        routes["true_corrected"]=solve(true,k,valid,1)
        routes["true_exact"]=exact(true,k,valid)
        routes["true_diagonal"]=3*best(true.sum(1),k,valid)
        routes["old_exact"]=exact(to,k,valid)
        routes["old_true_diagonal"]=3*best(to.sum(1),k,valid)
    scores={}
    for key,r in routes.items():
        scores[key]=float_map(dict(new=values(e,r).mean(),old=values(e_old,r).mean(),
            predicted_gain=values(table(pred),r).mean()))
        scores[key]["counts"]=np.bincount(r,minlength=4).tolist()
        if "maeB" in data:
            eb0,eb=data["maeB"]
            scores[key].update(float_map(dict(newB=values(eb,r).mean(),oldB=values(eb0,r).mean())))
    nn=VEC[b]-VEC[a]
    exactE=values(e,b)-values(e,a)
    realE=-nn*true
    predE=-nn*pred
    assert np.max(np.abs(exactE-realE.sum(1)))<1e-7
    changes=a!=b
    transitions=np.zeros((4,4),int)
    frac_diff=np.zeros((4,4),float)
    np.add.at(transitions,(a,b),1)
    np.add.at(frac_diff,(a,b),exactE/len(e))
    diag=dict(changed=int(changes.sum()),better=int((exactE<-1.e-8).sum()),worse=int((exactE>1.e-8).sum()),
        same=int((changes & (np.abs(exactE)<=1.e-8)).sum()), delta=float(exactE.mean()),
        benefit_blocks=float(exactE[exactE<0].sum()/len(e)),harm_blocks=float(exactE[exactE>0].sum()/len(e)),
        predicted_delta=float(predE.sum(1).mean()),true_terms=realE.mean(0).tolist(),
        predicted_terms=predE.mean(0).tolist(),transitions=transitions.tolist(),
        transition_frame_contrib=frac_diff.tolist(),
        new_joint=int(((b==3)&(a!=3)).sum()),lost_joint=int(((a==3)&(b!=3)).sum()),
        delta_joint_I_added=float(realE[(b==3)&(a!=3),2].sum()/len(e)),
        delta_joint_I_removed=float(realE[(a==3)&(b!=3),2].sum()/len(e)),
        mean_abs_I_no_coupling=float(np.abs(e[:,1]+e[:,2]-e[:,0]-data["no_indirect_check_couple"]).mean()),
        mean_abs_I_network_difference=float(np.abs(data["no_indirect_check_couple"]-e[:,3]).mean()))
    if "maeB" in data:
        eb=data["maeB"][1].astype(float)
        tb=contrasts(eb)
        confident=np.abs(true[:,2])>1.e-4
        bb=values(eb,b)-values(eb,a)
        diag.update(delta_B=float(bb.mean()),
                    delta_mean_refs=float(.5*(bb.mean()+exactE.mean())),
                    I_repeat_spearman=rnk(true[valid,2],tb[valid,2]),
                    I_repeat_sign_agreement=float((np.sign(true[confident,2])==np.sign(tb[confident,2])).mean()),
                    I_repeat_mae=float(np.abs(true[valid,2]-tb[valid,2]).mean()),
                    true_terms_B=(-nn*tb).mean(0).tolist())
    worst=np.argsort(-exactE,kind="stable")
    diag["worsening_decile_contribution"]=float(exactE[worst[:max(1,int((exactE>1.e-8).sum()*.1))]].sum()/len(e))
    cal=calibration(pred,true,data["sigma"],valid,changes)
    obs_case=dict(zip(feats,data["describe"][valid].mean(0).astype(float).tolist()))
    result=dict(**m,scores=scores,flips=diag,calibration=cal,features=obs_case)
    if "halls" in m["group"]:
        r0=aa["legacy"]
        result["decompose"]={}
        for mode in ("joint","independent","corrected","true_exact"):
            r1=routes[mode]
            result["decompose"][mode]=float_map(dict(renderer_at_old_policy=values(e-e_old,r0).mean(),
                route_under_new=(values(e,r1)-values(e,r0)).mean(),
                route_under_old=(values(e_old,r1)-values(e_old,r0)).mean(),
                renderer_at_new_policy=values(e-e_old,r1).mean(),
                combined=(values(e,r1)-values(e_old,r0)).mean(),
                v1_oracle_regret=(values(e,r1)-values(e,routes["true_exact"])).mean()))
        # Surgical diagnostics: use the same learned scores and fixed check mask;
        # erase/reallocate only split work scheduled on geometry-only ceiling tiles.
        corr=aa["corrected"]
        c=corr%2
        desc=data["describe"]
        ceiling=(desc[:,8]>=.95)&(desc[:,0]<1.e-7)
        drop=ceiling & (corr//2==1)
        prune=corr-2*drop
        refill=prune+2*best(pred[:,1]+c*pred[:,2],int(drop.sum()),valid&~ceiling&(prune//2==0))
        sr=true[drop,1]+c[drop]*true[drop,2]
        result["ceiling_ablation"]={"eligible":int(ceiling.sum()),"selected_split":int(drop.sum()),
            "harmful_splits":int((sr<0).sum()),"pred_mean_marginal":float((pred[drop,1]+c[drop]*pred[drop,2]).mean()) if drop.any() else None,
            "actual_mean_marginal":float(sr.mean()) if drop.any() else None, "refilled":int(((refill//2==1)&(prune//2==0)).sum())}
        for n_,a_ in (("prune",prune),("refill",refill)):
            result["ceiling_ablation"][n_]=float_map(dict(mae=values(e,a_).mean(),delta=(values(e,a_)-values(e,corr)).mean()))
            if "maeB" in data:
                eb_=data["maeB"][1]
                result["ceiling_ablation"][n_].update(float_map(dict(maeB=values(eb_,a_).mean(),deltaB=(values(eb_,a_)-values(eb_,corr)).mean())))
        sal=np.zeros((4,4),int); val=np.zeros((4,4),float)
        np.add.at(sal,(r0,corr),1)
        np.add.at(val,(r0,corr),(values(e,corr)-values(e,r0))/len(e))
        result["legacy_route_swap"]={"matrix_counts":sal.tolist(),"matrix_contrib":val.tolist(),
            "renderer_contrib_on_00":float(((r0==0)*values(e-e_old,r0)).mean()),
            "renderer_contrib_on_11":float(((r0==3)*values(e-e_old,r0)).mean()),
            "gi_renderer_contrib_same_route":float(values(data["gi"][1]-data["gi"][0],r0).mean()),
            "gi_corr_legacy_delta":float((values(data["gi"][1],corr)-values(data["gi"][0],r0)).mean())}
        result["by_region"]={}
        for j,name in enumerate(regions):
            area=int(data["region_count"][j].sum())
            if not area:continue
            rr,ggi=data["region_error"][j]
            bias=data["region_bias"][j]
            r1=aa["corrected"]
            result["by_region"][name]=dict(pixels=area,**float_map(dict(
                renderer_at_old_policy=values(rr[1]-rr[0],r0).mean(),
                route_under_new=(values(rr[1],r1)-values(rr[1],r0)).mean(),
                combined=(values(rr[1],r1)-values(rr[0],r0)).mean(),
                gi_combined=(values(ggi[1],r1)-values(ggi[0],r0)).mean(),
                gi_bias_old=values(bias[0],r0).sum()*64/area,
                gi_bias_v1=values(bias[1],r1).sum()*64/area,
                old_check_pixelshare=(data["region_count"][j]*(r0%2)).sum()/area,
                new_check_pixelshare=(data["region_count"][j]*(r1%2)).sum()/area,
                new_split_pixelshare=(data["region_count"][j]*(r1//2)).sum()/area)))
        d=values(e,aa["corrected"])-values(e_old,aa["legacy"])
        order=np.argsort(-d)[:8]
        result["worst_tiles"]=[dict(row=int(i)//(m["width"]//8),col=int(i)%(m["width"]//8),
            old_code=int(aa["legacy"][i]),v1_code=int(aa["corrected"][i]),change=float(d[i]),
            weight_at_old_code=float((e-e_old)[i,r0[i]]),policy_at_v1=float(e[i,r1[i]]-e[i,r0[i]]),
            features=dict(zip(feats,data["describe"][i].astype(float).tolist()))) for i in order]
    return result


def paired(rows, key):
    rng=np.random.default_rng(5080)
    g=[np.asarray([r["flips"][key] for r in rows if r["group"]==label]) for label in ("closed","open")]
    v=np.concatenate(g)
    boot=np.column_stack([a[rng.integers(0,len(a),(20000,len(a)))] for a in g]).mean(1)
    return dict(mean=float(v.mean()),low95=float(np.quantile(boot,.025)),high95=float(np.quantile(boot,.975)),
                improves=int((v<0).sum()),worsens=int((v>0).sum()))


def summary(rows):
    groups={}
    for group in ("closed","open","halls","halls_160","train_probe","held"):
        rr=[r for r in rows if r["group"]==group or (group=="held" and r["group"] in ("closed","open"))]
        if not rr:continue
        avg=lambda x:float(np.mean(x))
        h={"scenes":len(rr)}
        h["mean_mae"]={k:{met:avg([r["scores"][k][met] for r in rr]) for met in ("old","new","newB","oldB","predicted_gain")
            if met in rr[0]["scores"][k]} for k in rr[0]["scores"]}
        fs=[r["flips"] for r in rr]
        h["flips"]={k:(avg([f[k] for f in fs]) if np.isscalar(v) else np.mean([f[k] for f in fs],axis=0).tolist()) for
                    k,v in fs[0].items()}
        h["transition_counts_total"]=np.sum([f["transitions"] for f in fs],axis=0).tolist()
        h["calibration"]={k:{m:avg([r["calibration"][k][m] for r in rr if r["calibration"][k][m] is not None])
            if any(r["calibration"][k][m] is not None for r in rr) else None for m in rr[0]["calibration"][k]} for k in rr[0]["calibration"]}
        h["features"]={k:avg([r["features"][k] for r in rr]) for k in rr[0]["features"]}
        groups[group]=h
    try:
        conf={k:paired(rows,k) for k in ("delta","delta_B","delta_mean_refs")}
    except KeyError:
        conf={"delta":paired(rows,"delta")}
    return dict(groups=groups,paired_bootstrap=conf)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture",type=Path)
    cli.add_argument("--save",action="store_true",help="write new diagnosis.json next to capture")
    cli.add_argument("--save-details",action="store_true",help="write diagnosis_details.json next to capture")
    args=cli.parse_args()
    meta=json.loads((args.capture/"capture.json").read_text("utf8"))
    with np.load(args.capture/"blocks.npz",allow_pickle=False) as z:
        rows=[]
        for m in meta["scenes"]:
            pre=m["key"]+"__"
            data={k[len(pre):]:z[k] for k in z.files if k.startswith(pre)}
            rows.append(diagnose(m,data,meta["feature_names"],meta["region_names"]))
    result=dict(**summary(rows),cases=rows)
    if args.save or args.save_details:
        name="diagnosis_details.json" if args.save_details else "diagnosis.json"
        with (args.capture/name).open("x",encoding="utf8") as fp:
            json.dump(result,fp,indent=2,allow_nan=False)
    print(json.dumps(result["paired_bootstrap"]))
    for name,group in result["groups"].items():
        print(name,{k:round(v["new"],9) for k,v in group["mean_mae"].items()})


if __name__=="__main__":
    main()
