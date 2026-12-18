"""Windows/5080 adapter: keep the legacy raster and append a separate shadow pass."""
import functools
import importlib.util
import os
from pathlib import Path
import sys

# The original project often installs CuPy into the desktop user's TEMP.
# The executor can replace TEMP; prefer a normal import, then existing local installs.
if importlib.util.find_spec("cupy") is None:
    candidates = (
        os.environ.get("PROXYGI_CUPY_PATH"),
        str(Path.home() / "AppData" / "Local" / "Temp" / "proxygi_lib"),
    )
    for path in candidates:
        if path and (Path(path) / "cupy").is_dir():
            sys.path.insert(0, path)
            break

from solver_data import Raster, cp, gallery, launch, np, out, root, t, tiles


@functools.lru_cache(maxsize=1)
def extra_depth():
    # Reuse exactly the legacy geometry/lamp projection helpers. Keep the
    # original file unchanged; the additional translation unit adds one kernel.
    src = (root / "solver_raster.cu").read_text("utf8")
    src += "\n" + (root / "solver_v1_extra.cu").read_text("utf8")
    return cp.RawModule(code=src).get_function("depth_extra_v1")


class RasterV1(Raster):
    def __init__(self, tri, w, h, lx, lz, diag=0):
        super().__init__(tri, w, h, lx, lz, diag)
        self.counts = {}
        self.started = False

    def base(self):
        x, z = super().base(False)
        self.counts = dict(camera_passes=1, base_maps=4, extra_passes=0, extra_maps=0,
                           check_calls=0, check_blocks=0)
        self.started = True
        return x, z

    def fine(self, ids):
        if not self.started:
            raise RuntimeError("run base before the extra shadow pass")
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != t.long:
            raise ValueError("check ids must be int64 [1,K]")
        if ids.numel() == 0:
            return self.x.new_empty((1, 0, 64, 1))
        if self.counts["extra_passes"] == 0:
            self.atlas[4:].fill_(-1)
            launch(extra_depth(), (len(self.tri), 16), self.tri, self.atlas, *self.args)
            self.counts["extra_passes"] = 1
            self.counts["extra_maps"] = 16
        result = super().fine(ids.contiguous())
        self.counts["check_calls"] += 1
        self.counts["check_blocks"] += ids.numel()
        return result


PRESETS = {
    101: (256, 192, -.85, .65, 0),
    102: (256, 192, .78, -.62, 0),
    103: (512, 512, -.86109127, .92453656, 13350),
}

TRAIN_CLOSED = tuple(range(1000, 1320))
TRAIN_OPEN = tuple(range(3000, 3192))
HELD = tuple(range(2000, 2012)) + tuple(range(4000, 4012))


def preset(seed):
    """Reference-free procedural inputs for independent inference."""
    return RasterV1(t.as_tensor(gallery(seed)[0], device="cuda"), *PRESETS[seed])


def scene(seed):
    if seed == 103:
        data = np.load(root / "mesh_run" / "roomDeep.npy", allow_pickle=False)
        if data.shape != (512, 512, 3):
            raise ValueError("scene 103 requires its original 512x512 RGB reference")
        return preset(seed), tiles(t.as_tensor(data, device="cuda"))
    with np.load(out / "labels" / f"{seed}.npz", allow_pickle=False) as data:
        y, tri, light = data["y"], data["tri"], data["light"]
    diag = round(float(light[2]) * 1000) if seed >= 3000 else 0
    r = RasterV1(t.as_tensor(tri, device="cuda"), y.shape[1], y.shape[0], *light[:2], diag)
    return r, tiles(t.as_tensor(y, device="cuda"))


def full(r):
    x, z = r.base()
    f = r.fine(t.arange(x.shape[1], device=x.device)[None])
    return x, z, f


def batch(scenes):
    if not scenes:
        raise ValueError("missing scenes")
    parts = [(*full(r), y) for r, y in scenes]
    return tuple(t.cat(xs, dim=0) for xs in zip(*parts))


def transient_reference(seed, w, h, spp):
    """Real geometry and a fresh low-spp GI label for profiling, never saved."""
    from solver_labels import tracer, trace

    with np.load(out / "labels" / f"{seed}.npz", allow_pickle=False) as data:
        expected, light = data["tri"], data["light"]
    high = seed >= 3000
    tri, tree = gallery(seed, varied=True, open_top=high)
    if not np.array_equal(tri, expected):
        raise ValueError("reference geometry mismatch")
    kernel = tracer(high)
    img = cp.empty((h, w, 3), "f")
    gi = cp.empty_like(img)
    trace(kernel, cp.asarray(tri), cp.asarray(tree), w, h, light, 250000000 + seed, spp, img, gi)
    y = np.concatenate((img.get(), gi.get()), -1)
    if not np.isfinite(y).all():
        raise ArithmeticError("invalid transient reference")
    diag = round(float(light[2]) * 1000) if high else 0
    r = RasterV1(t.as_tensor(tri, device="cuda"), w, h, *light[:2], diag)
    return r, tiles(t.as_tensor(y, device="cuda"))
