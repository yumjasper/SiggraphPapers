"""Streaming pilot training and a real 512² x2 optimizer-step memory probe."""
import subprocess
import threading
import time

import numpy as np
import torch as t

from solver_v1 import hdr_table, render_loss
from solver_v1_checks import amp
from solver_v1_raster import TRAIN_CLOSED, TRAIN_OPEN, batch, full, scene, transient_reference


MiB = 2**20
BUDGET_BYTES = 10_000_000_000
MAX_RESERVED = 6656 * MiB


def configure_cuda():
    if not t.cuda.is_available():
        raise RuntimeError("the GPU commands need a CUDA build of PyTorch")
    t.cuda.set_device(0)
    free, total = t.cuda.mem_get_info()
    # An allocator guard, not a claim about driver/external memory.
    if free < 8 * 2**30:
        raise RuntimeError(f"need 8 GiB free before a GPU run; only {free/MiB:.0f} MiB free")
    t.cuda.set_per_process_memory_fraction(min(MAX_RESERVED, free-2*2**30)/total, 0)
    t.cuda.reset_peak_memory_stats()
    return dict(gpu=t.cuda.get_device_name(0), torch=t.__version__, cuda=t.version.cuda,
                start_free_bytes=free, total_bytes=total, policy_bytes=BUDGET_BYTES,
                configured_allocator_limit_bytes=min(MAX_RESERVED, free-2*2**30))


def memory():
    free, total = t.cuda.mem_get_info(0)
    return dict(allocated_bytes=t.cuda.memory_allocated(0), reserved_bytes=t.cuda.memory_reserved(0),
                peak_allocated_bytes=t.cuda.max_memory_allocated(0),
                peak_reserved_bytes=t.cuda.max_memory_reserved(0),
                cuda_total_minus_free_bytes=total-free)


class Trace:
    """Track CUDA free/total and separately log NVML whole-card usage.

    They have different accounting under WDDM. Neither is a per-process peak.
    Synchronized CUDA allocator peaks are logged separately at phase boundaries.
    """
    def __init__(self, interval=.02):
        self.ts = time.perf_counter()
        self.interval = interval
        self.phase = "start"
        self.samples = []
        self.error = None
        self.nvml_samples = []
        self.nvml_error = None
        self.process = None
        self.nvml_interval_ms = 50
        self.nvml_thread = threading.Thread(target=self.read_nvml, daemon=True)
        self.running = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def take(self):
        free, total = t.cuda.mem_get_info(0)
        self.samples.append([round(time.perf_counter()-self.ts, 4), self.phase, total-free])

    def poll(self):
        try:
            while not self.running.wait(self.interval):
                self.take()
        except Exception as err:
            self.error = str(err)

    def read_nvml(self):
        try:
            for line in self.process.stdout:
                value = line.strip()
                if value.isdecimal():
                    self.nvml_samples.append([round(time.perf_counter()-self.ts, 4), self.phase,
                                               int(value) * MiB])
        except Exception as err:
            self.nvml_error = str(err)

    def __enter__(self):
        self.take()
        self.thread.start()
        uuid = str(t.cuda.get_device_properties(0).uuid)
        uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        try:
            self.process = subprocess.Popen(["nvidia-smi", "--id="+uuid, "--query-gpu=memory.used",
                "--format=csv,noheader,nounits", f"--loop-ms={self.nvml_interval_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                text=True, encoding="utf-8", errors="replace", bufsize=1)
            self.nvml_thread.start()
        except OSError as err:
            self.nvml_error = str(err)
        return self

    def mark(self, phase):
        self.phase = phase
        self.take()

    def __exit__(self, *args):
        self.running.set()
        self.thread.join()
        self.take()
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
            self.nvml_thread.join()
            self.process.stdout.close()
            if not self.nvml_samples and self.nvml_error is None:
                self.nvml_error = "nvidia-smi provided no numeric device samples"


def update(obj, optim, parameters):
    obj.backward()
    norm = t.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optim.step()
    return float(norm)


def phase_params(model, group):
    for name, p in model.named_parameters():
        p.requires_grad_(group == "profile" or
            (group == "render" and not name.startswith("benefit.")) or
            (group == "mean" and name.startswith(("benefit.features.", "benefit.mean."))) or
            (group == "cov" and name.startswith("benefit.spread.")))
    return [p for p in model.parameters() if p.requires_grad]


@t.no_grad()
def cache_targets(model, seeds):
    # Offline only. One image at a time on the GPU, train router on small tables.
    parts = []
    for seed in seeds:
        r, y = scene(int(seed))
        x, z, f = full(r)
        with amp():
            state, gs, gsc = model.pair(x, z, f)
            features = model.features(x, z, state)
        _, label = hdr_table(x, f, state, gs, gsc, y)
        parts.append((features[0].cpu(), label[0].cpu(), model.valid(x)[0].cpu()))
    return tuple(t.cat(x, dim=0).contiguous() for x in zip(*parts))


def train(model, *, seed, scene_count, batch_size, render_steps, route_steps, cov_steps):
    if not 2 <= scene_count <= len(TRAIN_CLOSED) + len(TRAIN_OPEN):
        raise ValueError("scene-count needs to be in [2,512]")
    if not 1 <= batch_size <= 27 or min(render_steps, cov_steps) < 0 or route_steps < 1:
        raise ValueError("invalid steps or batch; 160x120 supports BN <= 8192")
    t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_open = min(len(TRAIN_OPEN), max(1, round(scene_count * 192/512)))
    n_closed = scene_count - n_open
    if n_closed > len(TRAIN_CLOSED):
        n_closed, n_open = len(TRAIN_CLOSED), scene_count-len(TRAIN_CLOSED)
    chosen = np.r_[rng.choice(TRAIN_CLOSED, n_closed, replace=False),
                   rng.choice(TRAIN_OPEN, n_open, replace=False)]
    model.train()
    params = phase_params(model, "render")
    optim = t.optim.AdamW(params, lr=.00025, fused=True, weight_decay=.01)
    renderer = []
    begin = time.perf_counter()
    for step in range(render_steps):
        drawn = rng.choice(chosen, batch_size, replace=batch_size > scene_count)
        x, z, f, y = batch([scene(int(i)) for i in drawn])
        if x.shape[0] * x.shape[1] > 8192 or y.shape[-1] != 6:
            raise RuntimeError("renderer requires BN<=8192 and separate GI reference")
        optim.zero_grad(set_to_none=True)
        with amp():
            p, gs, gsc = model.pair(x, z, f)
        loss = render_loss(p, gs, gsc, y[..., 3:])
        gn = update(loss, optim, params)
        renderer.append(dict(step=step+1, loss=float(loss.detach()), grad_norm=gn))
    optim.zero_grad(set_to_none=True)
    del optim
    print(f"render warmup: {render_steps} completed, building frozen paired targets", flush=True)
    model.eval()
    feats, labels, valid = cache_targets(model, chosen)
    model.benefit.scale.copy_(labels[valid].square().mean(0).sqrt().clamp_min(1e-5))
    part = 2048
    learned = []
    for group, nsteps in (("mean", route_steps), ("cov", cov_steps)):
        if not nsteps:
            continue
        params = phase_params(model, group)
        optim = t.optim.AdamW(params, lr=.0015 if group == "mean" else .00075,
                               fused=True, weight_decay=.01)
        for k in range(nsteps):
            ids = t.from_numpy(rng.integers(len(feats), size=part))
            v, y, ok = (a.index_select(0, ids).cuda() for a in (feats, labels, valid))
            optim.zero_grad(set_to_none=True)
            a, b = model.benefit.losses(v, y, ok, covariance=group == "cov")
            loss = a if group == "mean" else b
            gn = update(loss, optim, params)
            if k in (0, nsteps-1) or (k+1) % 100 == 0:
                learned.append(dict(phase=group, step=k+1, loss=float(loss.detach()), grad_norm=gn))
        optim.zero_grad(set_to_none=True)
    elapsed = time.perf_counter()-begin
    return dict(seed=seed, train_scenes=chosen.astype(int).tolist(), train_blocks=len(valid),
                valid_train_blocks=int(valid.sum()), microbatch=batch_size,
                render_steps=render_steps, route_steps=route_steps, covariance_steps=cov_steps,
                render=renderer, router=learned, installed_scales=model.benefit.scale.cpu().tolist(),
                train_wall_seconds=elapsed, memory=memory())


def profile(model, *, warm=10, steady=100, spp=8):
    if not 1 <= spp <= 32 or warm < 1 or steady < 1:
        raise ValueError("invalid profile shape or step counts")
    model.train()
    params = phase_params(model, "profile")
    times = []
    checkpoints = []
    t.cuda.reset_peak_memory_stats()
    with Trace() as trace:
        trace.mark("reference_512_square")
        scenes = [transient_reference(i, 512, 512, spp) for i in (1000, 3000)]
        x, z, f, y = batch(scenes)
        assert x.shape == (2, 4096, 64, 16) and y.shape == (2, 4096, 64, 6)
        t.cuda.synchronize()
        checkpoints.append(dict(phase="inputs", **memory()))
        opt = t.optim.AdamW(params, lr=.00015, fused=True, weight_decay=.01)
        first = model.child[0].weight.detach().clone()
        gg = model.benefit.mean.weight.detach().clone()
        for j in range(1+warm+steady):
            measuring = j in (0, warm, warm+steady)
            opt.zero_grad(set_to_none=True)
            if measuring:
                trace.mark("cold_forward" if j == 0 else ("warm_forward" if j == warm else "steady_forward"))
            start = time.perf_counter()
            with amp():
                state, gs, gsc = model.pair(x, z, f)
                v = model.features(x, z, state).detach()
            a = render_loss(state, gs, gsc, y[..., 3:])
            _, labels = hdr_table(x, f, state, gs, gsc, y)
            b, c = model.benefit.losses(v, labels, model.valid(x), covariance=True)
            loss = a + .012*b + .001*c
            if measuring:
                t.cuda.synchronize()
                checkpoints.append(dict(phase="forward",step=j+1, **memory()))
                trace.mark("backward")
            loss.backward()
            norm = t.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if measuring:
                t.cuda.synchronize()
                checkpoints.append(dict(phase="backward",step=j+1, **memory()))
                trace.mark("adam_step")
            opt.step()
            t.cuda.synchronize()
            times.append((time.perf_counter() - start)*1000)
            if measuring:
                checkpoints.append(dict(phase="adam_step", step=j+1, loss=float(loss.detach()),
                                        norm=float(norm), **memory()))
                trace.mark("warm_steady")
        trace.mark("eval_switch")
        model.eval()
        with t.inference_mode(), amp():
            r, _ = scenes[0]
            spr = model.render(r, 1024, 1024)
            assert t.isfinite(spr.rgb).all()
        t.cuda.synchronize()
        checkpoints.append(dict(phase="eval_switch", **memory()))
        assert not t.equal(first, model.child[0].weight)
        assert not t.equal(gg, model.benefit.mean.weight)
    peak = memory()
    cuda_peak = max(v[2] for v in trace.samples)
    nvml_peak = max((v[2] for v in trace.nvml_samples), default=None)
    return dict(width=512, height=512, microbatch=2, dense_both_child_paths=True,
                reference_spp=spp, reference_training_seeds=[1000,3000], warm_steps=warm,
                steady_steps=steady, cold_steps=1, optimizer="fused AdamW", precision="BF16 autocast/FP32 params",
                memory=peak, sampled_cuda_total_minus_free_peak_bytes=cuda_peak,
                sampled_nvml_device_used_peak_bytes=nvml_peak,
                first_cuda_sample_bytes=trace.samples[0][2],
                first_nvml_sample_bytes=trace.nvml_samples[0][2] if trace.nvml_samples else None,
                sampled_nvml_device_under_10GB=nvml_peak <= BUDGET_BYTES if nvml_peak is not None else None,
                torch_reserved_under_10GB=peak["peak_reserved_bytes"] <= BUDGET_BYTES,
                process_peak_exact=False, poll_interval_seconds=trace.interval, poll_error=trace.error,
                cuda_trace=sorted(trace.samples), nvml_trace=trace.nvml_samples, phases=checkpoints,
                nvml_poll_interval_ms=trace.nvml_interval_ms, nvml_poll_error=trace.nvml_error,
                wall_step_ms_p50=float(np.median(times[1+warm:])),
                wall_step_ms_p90=float(np.percentile(times[1+warm:],90)))
