"""Frozen four-action diagnosis capture. Does not train or write old run files."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT/"solver_v1_run"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=RUN/"v1_pilot_20261217"/"solver_v1.pt")
    cli.add_argument("--run-name", required=True)
    cli.add_argument("--reference-repeat", action="store_true")
    cli.add_argument("--halls-160", action="store_true")
    cli.add_argument("--train-probe", type=int, default=8, help="number per room type, chosen from actual pilot fit")
    args = cli.parse_args()

    import torch as t
    from solver_v1_raster import RasterV1, scene, full, cp, gallery, out
    from solver_data import image, tiles
    from solver_labels import tracer, trace
    from solver_v1 import allocate
    from solver_v1_checks import amp
    from solver_v1_cli import make_models, hashes, result_dir
    from solver_v1_train import configure_cuda
    from scipy.ndimage import binary_dilation

    t.set_num_threads(2)
    env = configure_cuda()
    new, old = make_models(args.weights, with_old=True)
    kernels = {}
    start = time.perf_counter()
    meta = {"startup":env, "checkpoints":hashes(args.weights), "scenes":[]}
    cache = {}
    region_names = ["floor","walls","ceiling","objects","background","floor_near_silhouette","high_4sample_std"]
    desc_names = ["d4_std","geometry_std","material_std","max_minus_min_gi00","mean_abs_d16_d4","sky_or_void",
                  "floor_fraction","walls_fraction","ceiling_fraction","object_fraction"]

    def alternate(seed, w, h, spp, offset=310000000):
        high = seed >= 3000
        with np.load(out/"labels"/f"{seed}.npz") as data:
            expect, light = data["tri"], data["light"]
        tri, tree = gallery(seed, varied=seed >= 1000, open_top=high)
        assert np.array_equal(tri, expect)
        if high not in kernels:
            kernels[high] = tracer(high)
        triGPU,treeGPU = cp.asarray(tri),cp.asarray(tree)
        img, gi = cp.empty((h,w,3),"f"),cp.empty((h,w,3),"f")
        total, indirect = cp.zeros_like(img),cp.zeros_like(gi)
        for j in range(spp//32):
            trace(kernels[high],triGPU,treeGPU,w,h,light,offset+500*seed+j,32,img,gi)
            total += img*(32/spp)
            indirect += gi*(32/spp)
        y=tiles(t.as_tensor(cp.concatenate((total,indirect),-1).get(), device="cuda"))
        diag=round(float(light[2])*1000) if high else 0
        return RasterV1(t.as_tensor(tri,device="cuda"),w,h,*light[:2],diag), y

    def diagnostics(seed,r,y,y2,group,ra,rb):
        x,z,f = full(r)
        shared,gs,gsc = new.pair(x,z,f)
        p0,w0,gp0,legacy_score = old.start(x,z)
        gs0=old.detail(x,p0,w0,x[...,9:10])
        gsc0=old.detail(x,p0,w0,f)
        d4 = x[...,6:9]*x[...,9:10]
        d16 = x[...,6:9]*f
        D = t.stack((d4,d16,d4,d16),dim=1)[0]
        G = t.stack((t.stack((gp0,gp0,gs0,gsc0),dim=1)[0],
                     t.stack((shared.gi,shared.gi,gs,gsc),dim=1)[0])) # [2,4,N,64,3]
        rgb = D[None] + G
        err = (rgb - y[...,:3]).abs()
        errGI = (G - y[...,3:]).abs()
        E = err.mean((-1,-2)).transpose(1,2)   # [2,N,4]
        Egi = errGI.mean((-1,-2)).transpose(1,2)
        I0_joint = ((d16+gs-y[...,:3]).abs().mean((-1,-2)))[0]
        feat = new.features(x,z,shared)
        pred = new.benefit(feat)
        sig = new.benefit.uncertainty(feat)
        valid = new.valid(x)
        n = x.shape[1]
        k = n//4
        old_A=t.zeros((1,n),device=x.device,dtype=t.long).scatter_(1,legacy_score.topk(k,sorted=False).indices,3)
        acts=t.stack((old_A[0],*[allocate(pred,k,k,valid=valid,method=a)[0] for a in
                                 ("joint","independent","corrected")]))
        N = x[0,...,3:6]
        W = x[0,...,:3]*3
        hit = N.square().sum(-1) > .5
        floor = hit & ((W[...,1]).abs()<1e-4) & (N[...,1]>.99)
        ceil = hit & ((W[...,1]-3.7).abs()<1e-4) & (N[...,1]<-.99)
        walls = hit & ((((W[...,0].abs()-2.5).abs()<1e-4)&(N[...,0].abs()>.99))|
                       (((W[...,2]+2.).abs()<1e-4)&(N[...,2].abs()>.99)))
        objects = hit & ~(floor|ceil|walls)
        near = binary_dilation(image(objects[...,None],r.w)[...,0].cpu().numpy(),iterations=2)
        near = tiles(t.from_numpy(near).to(x.device)[...,None])[0,...,0] & floor
        ds=x[0,...,11].mean(-1)
        high_sd=t.zeros_like(valid[0]).scatter_(0,t.argsort(ds,descending=True,stable=True)[:k],True)
        masks = t.stack((floor,walls,ceil,objects,~hit,near,high_sd[:,None].expand(-1,64)))
        desc = t.stack((ds, x[0,...,2].std(-1,correction=0), x[0,...,6:9].std(-2,correction=0).mean(-1),
                        (shared.gi[0].amax(-2)-shared.gi[0].amin(-2)).mean(-1),
                        (d4-d16).abs().mean((-1,-2))[0], (~hit).float().mean(-1),
                        floor.float().mean(-1),walls.float().mean(-1),ceil.float().mean(-1),
                        objects.float().mean(-1)),-1)
        em=[]; bias=[]
        for mask in masks:
            em.append(t.stack(((err*mask[...,None]).mean((-1,-2)).transpose(1,2),
                               (errGI*mask[...,None]).mean((-1,-2)).transpose(1,2))))
            bias.append(((G-y[...,3:])*mask[...,None]).mean((-1,-2)).transpose(1,2))
        row = dict(mae=E, gi=Egi, no_indirect_check_couple=I0_joint, pred=pred[0], sigma=sig[0],
                   valid=valid[0], actions=acts, describe=desc, region_error=t.stack(em),
                   region_count=masks.sum(-1), region_bias=t.stack(bias))
        if y2 is not None:
            row["maeB"]=(rgb-y2[...,:3]).abs().mean((-1,-2)).transpose(1,2)
        key = f"s{seed}_{r.w}x{r.h}"
        for field,value in row.items():
            cache[f"{key}__{field}"]=(value.float() if value.dtype==t.bfloat16 else value).cpu().numpy()
        meta["scenes"].append(dict(seed=seed,width=r.w,height=r.h,key=key,group=group,tri=len(r.tri),
            valid_blocks=int(valid.sum()),n=n,k=k,ref_spp=ra,repeat_spp=rb))
        print(f"capture {key}, {group}, {len(r.tri)} triangles",flush=True)

    with t.inference_mode(), amp():
        for s in [*range(2000,2012),*range(4000,4012),101,102]:
            r,y=scene(s)
            spp=1024 if s in (101,102) else 512
            ys=alternate(s,r.w,r.h,spp)[1] if args.reference_repeat else None
            group="halls" if s in (101,102) else ("open" if s>=4000 else "closed")
            diagnostics(s,r,y,ys,group,spp,spp if ys is not None else None)
        if args.halls_160:
            for s in (101,102):
                r,y = alternate(s,160,120,1024,offset=410000000)
                diagnostics(s,r,y,None,"halls_160",1024,None)
        if args.train_probe:
            record=json.loads((args.weights.parent/"train.json").read_text("utf8"))
            train=record["train_scenes"]
            rng=np.random.default_rng(903)
            for high in (False,True):
                choices=[s for s in train if (s>=3000)==high]
                for s in sorted(rng.choice(choices,min(args.train_probe,len(choices)),replace=False).tolist()):
                    r,y=scene(s)
                    diagnostics(s,r,y,None,"train_probe",96,None)
    t.cuda.synchronize()
    path=result_dir(args.run_name)
    meta.update(region_names=region_names,feature_names=desc_names, gpu_wall_seconds=time.perf_counter()-start,
        torch_peak_allocated_bytes=t.cuda.max_memory_allocated(),torch_peak_reserved_bytes=t.cuda.max_memory_reserved(),
        repeated_pt_seed="310000000 + 500*scene + chunk, 32 spp/chunk",
        low_resolution_pt_seed="410000000 + 500*scene + chunk, 32 spp/chunk",
        code_order=["00","01","10","11"], renderer_order=["legacy","v1"],
        learned_action_order=["legacy","joint","independent","corrected"])
    with (path/"capture.json").open("x",encoding="utf8") as fp:
        json.dump(meta,fp,indent=2,allow_nan=False)
    np.savez_compressed(path/"blocks.npz",**cache)
    print(f"{path} ({meta['gpu_wall_seconds']:.1f} seconds GPU+offline PT; {t.cuda.max_memory_reserved()/2**20:.0f} MiB reserved)",flush=True)


if __name__=="__main__":
    main()
