"""Exact small routing tests and offline same-capacity evaluation."""
import itertools
import time

import numpy as np
import torch as t

from solver_model import Solver
from solver_v1 import SolverV1, allocate, gain_table, hdr_table


def amp():
    return t.autocast("cuda", dtype=t.bfloat16, cache_enabled=False)


def score(gains, actions):
    return gain_table(gains).gather(-1, actions[..., None]).squeeze(-1).sum(-1)


def capacity(actions):
    # One frame. Order matches the action code table.
    return t.bincount(actions.flatten(), minlength=4).cpu().tolist()


def exhaustive():
    rng = t.Generator().manual_seed(5080)
    n = 5
    poss = t.tensor(list(itertools.product(range(4), repeat=n)))
    c = (poss % 2).sum(-1)
    s = (poss // 2).sum(-1)
    ncases, noptimal, worst = 0, 0, 0.
    for zero_interaction in (False, True):
        for _ in range(32):
            g = t.randint(-10, 11, (1, n, 3), generator=rng).float()
            if zero_interaction:
                g[..., 2] = 0
            ok = t.rand(1, n, generator=rng) > .2
            kc, ks = [int(x) for x in t.randint(n+1, (2,), generator=rng)]
            legal = (c <= kc) & (s <= ks) & ((poss == 0) | ok).all(-1)
            oracle = score(g.expand(int(legal.sum()), -1, -1), poss[legal]).max()
            ind = allocate(g, kc, ks, valid=ok, method="independent")
            ans = allocate(g, kc, ks, valid=ok)
            ap = score(g, ans)
            assert (ans[~ok] == 0).all()
            assert int((ans % 2).sum()) <= kc and int((ans // 2).sum()) <= ks
            assert score(g, ind) <= ap <= oracle
            if zero_interaction:
                assert score(g, ind) == oracle
            ncases += 1
            noptimal += int(ap == oracle)
            worst = max(worst, float(oracle - ap))
    # Pure synergy; the joint start must recover it. Also verify strict skip,
    # NaN masking and deterministic tie breaks.
    blocks = t.tensor([[[-2., -1., 4.], [-1., -1., 0.], [float("nan"), 8, 3]]])
    assert allocate(blocks, 1, 1, method="independent").tolist() == [[0, 0, 0]]
    assert allocate(blocks, 1, 1).tolist() == [[3, 0, 0]]
    assert allocate(t.tensor([[[1., 0., 0.]] * 2]), 1, 0).tolist() == [[1, 0]]
    return dict(cases=ncases, corrected_matches_exact=noptimal, largest_raw_gain_gap=worst)


def strict_close(a, b, name, limit=2e-4, max_limit=5e-3):
    assert t.isfinite(a).all() and t.isfinite(b).all(), f"non-finite {name}"
    diff = (a-b).abs()
    mean, maximum = float(diff.mean()), float(diff.amax())
    assert mean < limit and maximum < max_limit, (name, mean, maximum)
    return dict(mean=mean, max=maximum)


@t.inference_mode()
def check_scenes(model, old, seeds):
    from solver_v1_raster import Raster, scene

    rows = []
    with amp():
        empty_x = t.zeros(1, 1, 64, 16, device="cuda")
        empty_z = t.zeros(1, 144, 16, device="cuda")
        empty = model.start(empty_x, empty_z)
        assert t.isfinite(empty.gi).all() and not t.count_nonzero(empty.gi)
        for seed in seeds:
            r, y = scene(seed)
            x, z = r.base()
            original = Raster(r.tri, r.w, r.h, r.args[1], r.args[2], r.args[3])
            x0, z0 = original.base()
            assert t.equal(x, x0) and t.equal(z, z0)
            n = x.shape[1]
            ids = t.arange(n, device=x.device)[None]
            f = r.fine(ids)
            f0 = original.fine(ids)
            assert t.equal(r.cam, original.cam) and t.equal(r.atlas, original.atlas)
            assert t.equal(f, f0)
            state, gs, gsc = model.pair(x, z, f)
            d4 = x[..., 6:9] * x[..., 9:10]
            d16 = x[..., 6:9] * f
            p, world, g0, _ = old.start(x, z)
            baseline = strict_close(gsc, old.detail(x, p, world, f), "legacy G11")
            strict_close(state.gi, g0, "legacy G00")
            vals = [(d4, state.gi), (d16, state.gi), (d4, gs), (d16, gsc)]
            target, contrast = hdr_table(x, f, state, gs, gsc, y)
            assert t.allclose(target[..., :1] - target, gain_table(contrast), atol=2e-7, rtol=0.)
            combos = dict()
            for code in (0, 1, 2, 3, 4):
                x2, z2 = r.base()
                r.atlas[4:].fill_(123)  # poison; only a paid check may rebuild these maps
                actions = t.full_like(ids, code) if code < 4 else ids % 4
                p2 = model.start(x2, z2)
                res = model.execute(r, x2, p2, actions)
                pieces = t.stack([d+g for d, g in vals], dim=2)
                expect = pieces.gather(2, actions[..., None, None, None].expand(-1,-1,1,64,3)).squeeze(2)
                same = strict_close(res.rgb, expect, f"scene {seed} plan {code}")
                count = res.counts
                c, s = int((actions % 2).sum()), int((actions // 2).sum())
                assert count["check_blocks"] == c and count["split_blocks"] == s
                assert count["extra_passes"] == count["check_calls"] == int(c > 0)
                assert count["extra_maps"] == 16 * int(c > 0)
                assert count["split_calls"] == int(s > 0) and count["base_maps"] == 4
                if c == 0:
                    assert (r.atlas[4:] == 123).all()
                # Routing features read exactly the same cheap pre-check inputs.
                assert t.equal(model.features(x2, z2, p2), model.features(x, z, state))
                assert t.isfinite(res.rgb).all() and (res.rgb >= 0).all()
                combos[str(code) if code < 4 else "mixed"] = dict(**same, counts=count,
                    mae=float((res.rgb - y[..., :3]).abs().mean()))
            row = dict(seed=seed, width=r.w, height=r.h, plans=combos, legacy_joint_parity=baseline)
            rows.append(row)
            print(f"parity {seed}: 4 actions + mixed, atlas equality and queue counters OK", flush=True)
    return rows


def integer_oracle(e, kc, ks, allowed):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import csc_matrix, eye, kron, vstack

    n = len(e)
    A = vstack((kron(eye(n), np.ones((1, 3))),
        csc_matrix(np.tile([[1, 0, 1], [0, 1, 1]], (1, n)))), format="csc")
    b = np.r_[np.ones(n), kc, ks]
    g = e[:, :1] - e[:, 1:]
    res = milp((-g * 100000).ravel(), integrality=1,
        bounds=Bounds(0., np.repeat(allowed.astype(float), 3)),
        constraints=LinearConstraint(A, -np.inf, b),
        options=dict(mip_rel_gap=1e-9, time_limit=8.))
    if not res.success or res.mip_gap > 1e-7:
        raise RuntimeError(f"oracle did not prove optimality: {res.message}")
    slots = np.rint(res.x).reshape(n, 3)
    assert (A @ slots.ravel() <= b).all()
    return (slots @ np.arange(1, 4)).astype(np.int64)


def timed(fn, frames):
    if frames == 0:
        return {}
    rng = np.random.default_rng(5080)
    for run in fn.values():
        for _ in range(3):
            run()
    t.cuda.synchronize()
    gpu = {name: [] for name in fn}
    wall = {name: [] for name in fn}
    start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    for _ in range(frames):
        for name in rng.permutation(list(fn)):
            begin = time.perf_counter()
            start.record()
            fn[name]()
            end.record()
            end.synchronize()
            wall[name].append((time.perf_counter() - begin) * 1000)
            gpu[name].append(start.elapsed_time(end))
    return {name: dict(frames=frames, gpu_span_p50_ms=float(np.median(gpu[name])),
                        gpu_span_p90_ms=float(np.percentile(gpu[name], 90)),
                        wall_p50_ms=float(np.median(wall[name])),
                        wall_p90_ms=float(np.percentile(wall[name], 90))) for name in fn}


@t.inference_mode()
def evaluate(model, old, seeds, fc, fs, *, oracle=False, timing_frames=0):
    from solver_v1_raster import Raster, scene, full

    rows = []
    with amp():
        for seed in seeds:
            r, y = scene(seed)
            x, z, f = full(r)
            state, gs, gsc = model.pair(x, z, f)
            e, gt = hdr_table(x, f, state, gs, gsc, y)
            valid = model.valid(x)
            pred = model.benefit(model.features(x, z, state))
            n = x.shape[1]
            kc, ks = round(n*fc), round(n*fs)
            original = Raster(r.tri, r.w, r.h, r.args[1], r.args[2], r.args[3])
            lr, lg, _ = old.render(original, min(kc, ks) / n)
            reference = y[..., :3]
            results = dict(legacy_learn=dict(mae=float((lr-reference).abs().mean()),
                gi_mae=float((lg-y[..., 3:]).abs().mean()) if y.shape[-1] == 6 else None))
            mse = ((pred - gt).square() * valid[..., None]).sum((0, 1)) / valid.sum().clamp_min(1)
            action = {m: allocate(pred, kc, ks, valid=valid, method=m) for m in ("joint", "independent", "corrected")}
            action["base"] = t.zeros_like(action["joint"])
            # Cheap equal-capacity alternative; does not get f or gt at decision time.
            proxy = t.stack((x[..., 11].mean(-1), x[..., 2].std(-1, correction=0),
                             t.zeros_like(x[..., 9].mean(-1))), -1)
            action["heuristic"] = allocate(proxy, kc, ks, valid=valid, method="independent")
            if oracle:
                idx = integer_oracle(e[0].cpu().numpy(), kc, ks, valid[0].cpu().numpy())
                action["oracle"] = t.from_numpy(idx).to(x.device)[None]
            for mode, a in action.items():
                x2, z2 = r.base()
                out = model.execute(r, x2, model.start(x2, z2), a)
                mae = float((out.rgb-reference).abs().mean())
                tor = e.gather(-1, a[..., None]).squeeze(-1)
                # BF16 batching can select a different fused kernel for packed
                # shapes, so a small floating-point difference is allowed.
                assert abs(mae - float(tor.mean())) < 2e-4, (seed, mode, mae, float(tor.mean()))
                hits = capacity(a)
                assert hits[1]+hits[3] <= kc and hits[2]+hits[3] <= ks
                assert out.counts["check_blocks"] == hits[1]+hits[3]
                assert out.counts["split_blocks"] == hits[2]+hits[3]
                assert out.counts["extra_maps"] == 16 * (hits[1]+hits[3] > 0)
                results[mode] = dict(mae=mae, gi_mae=float((out.gi-y[..., 3:]).abs().mean()) if
                    y.shape[-1] == 6 else None, action_counts=hits,
                    negative_blocks=int(((e[..., 0] < tor) & (a != 0)).sum()), counts=out.counts)
            # Same capacities, not same milliseconds. Time both through their
            # live eager entry points including python dispatch and synchronizations.
            times = timed({"legacy_learn": lambda: old.render(original, min(kc, ks) / n),
                "joint": lambda: model.render(r, kc, ks, method="joint"),
                "independent": lambda: model.render(r, kc, ks, method="independent"),
                "corrected": lambda: model.render(r, kc, ks)}, timing_frames)
            row = dict(seed=seed, width=r.w, height=r.h, case_blocks=n, check_cap=kc, split_cap=ks,
                       predicted_contrast_rmse=mse.sqrt().cpu().tolist(), results=results, eager=times)
            rows.append(row)
            print(f"eval {seed}: " + " ".join(f"{m}={v['mae']:.6f}" for m, v in results.items()), flush=True)
    return rows


def summary(rows):
    summary = dict(scenes=len(rows), groups={})
    groups = {"all": rows, "held_closed": [r for r in rows if 2000 <= r["seed"] <= 2011],
              "held_open": [r for r in rows if 4000 <= r["seed"] <= 4011],
              "galleries": [r for r in rows if r["seed"] in (101, 102)],
              "diagnostic": [r for r in rows if r["seed"] == 103]}
    for group, vals in groups.items():
        if not vals:
            continue
        summary["groups"][group] = {
            method: dict(mae=float(np.mean([r["results"][method]["mae"] for r in vals])),
                    scenes=len(vals), wins_vs_legacy=sum(r["results"][method]["mae"] <
                    r["results"]["legacy_learn"]["mae"] for r in vals))
            for method in vals[0]["results"]
        }
    return summary
