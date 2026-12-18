"""Entry point for the experimental ProxyGI four-action SolverV1."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch as t
from solver_model import Solver
from solver_v1 import SolverV1
from solver_v1_checks import amp, capacity, check_scenes, evaluate, exhaustive, summary


ROOT = Path(__file__).resolve().parent
LEGACY = ROOT / "solver_run" / "solver.pt"
OUTPUT = ROOT / "solver_v1_run"


def make_models(weights=None, with_old=False):
    model = SolverV1()
    old = None
    if weights is None or with_old:
        snap = t.load(LEGACY, map_location="cpu", weights_only=True)
        if with_old:
            old = Solver()
            old.load_state_dict(snap)
            old = old.cuda().eval()
    if weights is None:
        model.from_legacy(snap)
    else:
        snap = t.load(weights, map_location="cpu", weights_only=True)
        if snap.get("version") != 1:
            raise ValueError("expected a SolverV1 checkpoint created by train")
        model.load_state_dict(snap["model"])
    return model.cuda().eval(), old


def result_dir(name):
    if name is None:
        return None
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("run name must use 1–64 ASCII letters, digits, underscores or hyphens")
    path = OUTPUT / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_json(path, name, result):
    if path is not None:
        with (path / name).open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False, ensure_ascii=False)
            f.write("\n")
        print(f"saved {path / name}", flush=True)


def hashes(weights):
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return dict(legacy_sha256=sha(LEGACY), v1_sha256=sha(weights) if weights is not None else None)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="task", required=True)
    cp = tasks.add_parser("check", help="exhaustive CPU checks plus CUDA four-action parity")
    cp.add_argument("--cpu-only", action="store_true")
    cp.add_argument("--scenes", nargs="+", type=int, default=[2000,4000,101,103])
    pp = tasks.add_parser("profile", help="real transient 512x512 batch 2, full backward and AdamW")
    pp.add_argument("--warm", type=int, default=10)
    pp.add_argument("--steady", type=int, default=100)
    pp.add_argument("--spp", type=int, default=8)
    tp = tasks.add_parser("train", help="streaming rendering warmup, freeze arrays, then train the router")
    tp.add_argument("--seed", type=int, default=5080)
    tp.add_argument("--scene-count", type=int, default=96)
    tp.add_argument("--batch-size", type=int, default=6)
    tp.add_argument("--render-steps", type=int, default=32)
    tp.add_argument("--route-steps", type=int, default=400)
    tp.add_argument("--cov-steps", type=int, default=48)
    ep = tasks.add_parser("eval", help="legacy and v1 same-capacity test; no equal-time claim")
    ep.add_argument("--weights", type=Path, required=True)
    ep.add_argument("--scenes", nargs="+", type=int,
                    default=[*range(2000,2012), *range(4000,4012), 101,102,103])
    ep.add_argument("--oracle", action="store_true", help="requires SciPy; uses reference only for offline comparison")
    ep.add_argument("--timing-frames", type=int, default=0, help="optional diagnostic eager wall/CUDA span timing")
    rp = tasks.add_parser("render", help="reference-free independent preview with live hard routing")
    rp.add_argument("--weights", type=Path, required=True)
    rp.add_argument("--scene", type=int, choices=[101,102,103], default=101)
    rp.add_argument("--method", choices=["joint","independent","corrected"], default="corrected")
    for p in (ep, rp):
        p.add_argument("--check", type=float, default=.25, help="fraction of blocks allowed to check (<=)")
        p.add_argument("--split", type=float, default=.25, help="fraction of blocks allowed to split (<=)")
    for p in (cp, pp, tp, ep, rp):
        p.add_argument("--run-name", required=p in (tp, rp),
                       help="write new results into solver_v1_run/NAME (must not exist)")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    t.set_num_threads(2)
    if args.task == "check" and args.cpu_only:
        r = exhaustive()
        save_json(result_dir(args.run_name), "check.json", r)
        print(json.dumps(r))
        return
    if args.task in ("eval", "render") and (not 0 <= args.check <= 1 or not 0 <= args.split <= 1):
        cli.error("capacities are fractions between 0 and 1")
    if args.task == "eval" and not 0 <= args.timing_frames <= 1000:
        cli.error("timing frame count must be in 0..1000")
    from solver_v1_train import configure_cuda, profile, train
    env = configure_cuda()
    t.manual_seed(getattr(args, "seed", 5080))
    if args.task == "check":
        core, old = make_models(with_old=True)
        result = dict(env=env, initialization=hashes(None), exhaustive=exhaustive(),
                      gpu=check_scenes(core, old, args.scenes))
        save_json(result_dir(args.run_name), "check.json", result)
        print("CPU and CUDA checks passed", result["exhaustive"])
    elif args.task == "profile":
        core, _ = make_models()
        print("profiling 512x512 x2 with distinct real training geometries", flush=True)
        result = dict(env=env, initialization=hashes(None),
                      report=profile(core, warm=args.warm, steady=args.steady, spp=args.spp))
        save_json(result_dir(args.run_name), "profile.json", result)
        print(json.dumps({k:v for k,v in result["report"].items() if k not in ("phases", "cuda_trace", "nvml_trace")}))
    elif args.task == "train":
        core, _ = make_models()
        result = train(core, seed=args.seed, scene_count=args.scene_count, batch_size=args.batch_size,
                       render_steps=args.render_steps, route_steps=args.route_steps, cov_steps=args.cov_steps)
        result = dict(env=env, initialization=hashes(None), parameters=sum(p.numel() for p in core.parameters()), **result)
        path = result_dir(args.run_name)
        snap = path / "solver_v1.pt"
        with snap.open("xb") as f:
            t.save({"version":1, "model":{k:v.cpu() for k,v in core.state_dict().items()}}, f)
        result["v1_sha256"] = hashes(snap)["v1_sha256"]
        save_json(path, "train.json", result)
        print(f"pilot checkpoint {snap}")
    elif args.task == "eval":
        core, old = make_models(args.weights, with_old=True)
        rows = evaluate(core, old, args.scenes, args.check, args.split, oracle=args.oracle,
                        timing_frames=args.timing_frames)
        agg = summary(rows)
        save_json(result_dir(args.run_name), "eval.json", dict(env=env, checkpoints=hashes(args.weights),
            same_capacities_not_equal_time=True, aggregate=agg, rows=rows))
        print(json.dumps(agg))
    elif args.task == "render":
        from PIL import Image
        from solver_data import image
        from solver_v1_raster import preset

        core, _ = make_models(args.weights)
        r = preset(args.scene)
        n = r.w*r.h//64
        kc, ks = round(n*args.check), round(n*args.split)
        with t.inference_mode(), amp():
            result = core.render(r, kc, ks, method=args.method)
        rgb = image(result.rgb, r.w).cpu().numpy()
        gi = image(result.gi, r.w).cpu().numpy()
        actions = result.actions.reshape(r.h//8, r.w//8).cpu().numpy()
        counts = capacity(result.actions)
        assert counts[1]+counts[3] <= kc and counts[2]+counts[3] <= ks
        assert np.isfinite(rgb).all() and rgb.min() >= 0
        path = result_dir(args.run_name)
        np.savez(path / "preview.npz", rgb=rgb, gi=gi, actions=actions)
        a = rgb * 1.7
        Image.fromarray(np.uint8(255*(a/(1+a))**(1/2.2)+.5)).save(path / "preview.png")
        report = dict(scene=args.scene, resolution=[r.w,r.h], method=args.method, check_cap=kc,
                      split_cap=ks, action_counts=counts, counts=result.counts, checkpoints=hashes(args.weights))
        save_json(path, "render.json", report)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
