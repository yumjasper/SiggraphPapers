"""Shared light field and hard four-action receiver routing (experimental v1).

Action code is 2 * split + check. The router is pre-check and pre-split.
No labels, reference-dependent normalization or higher-budget features at render time.
"""
from typing import NamedTuple

import torch as t
from torch import nn
from torch.nn import functional as F

from solver_model import Solver, stats, split, join, take, replace


class Shared(NamedTuple):
    parent: t.Tensor
    world: tuple
    gi: t.Tensor
    stats: t.Tensor


class Rendered(NamedTuple):
    rgb: t.Tensor
    gi: t.Tensor
    actions: t.Tensor
    counts: dict


def gain_table(g):
    c, s, i = g.unbind(-1)
    return t.stack((t.zeros_like(c), c, s, c + s + i), -1)


def allocate(g, kc, ks, *, valid=None, method="corrected"):
    """Deterministic feasible allocation for g[..., N, (C,S,I)], two <= caps.

    independent is exact for I=0. corrected compares two orders of coordinate
    ascent, the independent start and a joint-only candidate. joint only uses
    00/11. The offline integer solve is deliberately not in the render path.
    """
    if g.ndim != 3 or g.shape[-1] != 3:
        raise ValueError("expected [B,N,3] gains")
    if not (isinstance(kc, int) and isinstance(ks, int) and 0 <= kc <= g.shape[1] and
            0 <= ks <= g.shape[1]):
        raise ValueError("capacities must be integer counts in [0, N]")
    ok = t.isfinite(g).all(-1)
    if valid is not None:
        if valid.shape != ok.shape:
            raise ValueError("invalid mask shape")
        ok = ok & valid
    c, s, i = g.float().masked_fill(~ok[..., None], 0).unbind(-1)

    def positive(x, k):
        out = t.zeros_like(ok)
        if k == 0:
            return out
        order = t.argsort(x.masked_fill(~ok, -t.inf), dim=-1, descending=True, stable=True)[..., :k]
        return out.scatter_(-1, order, (x > 0).gather(-1, order) & ok.gather(-1, order))

    def code(check, fine):
        return check.long() + 2 * fine.long()

    if method == "joint":
        both = positive(c + s + i, min(kc, ks))
        return code(both, both)
    c0, s0 = positive(c, kc), positive(s, ks)
    if method == "independent" or min(kc, ks) == 0:
        return code(c0, s0)
    if method != "corrected":
        raise ValueError(f"unknown routing method: {method}")
    ca = positive(c + s0 * i, kc)
    sa = positive(s + ca * i, ks)
    sb = positive(s + c0 * i, ks)
    cb = positive(c + sb * i, kc)
    both = positive(c + s + i, min(kc, ks))
    choices = t.stack((t.zeros_like(c0, dtype=t.long), code(c0, s0), code(ca, sa),
                       code(cb, sb), code(both, both)), 1)
    table = gain_table(t.stack((c, s, i), -1)).transpose(0, 1)  # N,B,4
    val = table.gather(-1, choices.permute(2, 0, 1)).sum(0)
    work = (choices.remainder(2) + choices.div(2, rounding_mode="floor")).sum(-1)
    minimum = work.masked_fill(val != val.amax(1, keepdim=True), 2 * g.shape[1] + 1)
    pick = minimum.argmin(1)
    return choices[t.arange(len(choices), device=g.device), pick]


class Benefit(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.mean = nn.Linear(64, 3)
        self.spread = nn.Linear(64, 6)
        for head in (self.mean, self.spread):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("scale", t.tensor([.01, .01, .003]))

    def forward(self, z):
        return self.mean(self.features(z)).float() * self.scale

    def losses(self, features, target, valid, *, covariance=False):
        """Fit conditional means with MSE, covariance with detached residuals.

        The mask excludes empty camera blocks. The scale is one fixed training-set
        statistic per contrast, not a function of the reference for a frame.
        """
        h = self.features(features)
        mu = self.mean(h).float()
        r = target.detach().float() / self.scale - mu
        denom = valid.sum().clamp_min(1)
        mean = (r.square().mean(-1) * valid).sum() / denom
        if not covariance:
            return mean, None
        lower = self.factor(h.detach())
        u = t.linalg.solve_triangular(lower, r.detach().unsqueeze(-1), upper=False).squeeze(-1)
        nll = .5 * u.square().sum(-1) + lower.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        return mean, (nll * valid).sum() / denom

    def factor(self, h):
        """Cholesky factor in scaled gain units; FP32 math."""
        a, b, c, d, e, f = self.spread(h).float().unbind(-1)
        diag = lambda x: F.softplus(x) + .02
        off = lambda x: 4 * x.tanh()
        z = t.zeros_like(a)
        return t.stack((diag(a), z, z, off(b), diag(c), z, off(d), off(e), diag(f)), -1).reshape(*a.shape, 3, 3)

    def uncertainty(self, z):
        l = self.scale[:, None] * self.factor(self.features(z))
        directions = l.new_tensor([[1, 0, 0], [0, 1, 0], [1, 1, 1]])
        return (directions @ l).norm(dim=-1)


class SolverV1(Solver):
    def __init__(self):
        super().__init__()
        del self.policy
        self.benefit = Benefit()
        self.check_mode = nn.Linear(3, 64, bias=False)
        nn.init.zeros_(self.check_mode.weight)

    def from_legacy(self, state):
        skipped, missing = set(), set()
        expected = self.state_dict()
        common = {}
        for k, val in state.items():
            if k in expected and not k.startswith(("benefit.", "check_mode.")):
                common[k] = val
            else:
                skipped.add(k)
        missing.update(expected.keys() - common.keys())
        if (not skipped or not all(k.startswith("policy.") for k in skipped) or
                not all(k.startswith(("benefit.", "check_mode.")) for k in missing)):
            raise ValueError(f"unexpected legacy initialization: {sorted(skipped)}, {sorted(missing)}")
        return self.load_state_dict(common, strict=False)

    def start(self, x, z, steps=2):
        s = stats(x)
        p = self.parent(s)
        h = self.encoder(self.context(self.surface(z), p))
        light, mask = self.light(h, z, steps)
        # Supply a zero-valued sentinel only for rows without a usable source.
        empty = ~mask.any(-1)
        first = t.arange(z.shape[1], device=z.device) == 0
        mask = mask | (empty[:, None] & first)
        light = light.masked_fill(empty[:, None, None], 0)
        h = h.masked_fill(empty[:, None, None], 0)
        world = (h, light, mask)
        p, basis = self.coarse(p, world)
        return Shared(p, world, self.base(x, p, basis), s)

    @staticmethod
    def valid(x):
        return (x[..., 6:9] > 0).any(-1).any(-1)

    def features(self, x, z, shared):
        # Row-major four 4x4 quadrants; averages of cheap base channels only.
        raw = t.stack((x[..., 9], x[..., 11], x[..., 6:9].mean(-1), x[..., 2]), -1)
        b, n = raw.shape[:2]
        quadrants = raw.reshape(b, n, 2, 4, 2, 4, 4).transpose(3, 4).mean((4, 5)).reshape(b, n, 16)
        mask = (z[..., 6:9] > 0).any(-1, keepdim=True)
        scene = (z * mask).sum(1) / mask.sum(1).clamp_min(1)
        return t.cat((shared.parent.float(), shared.stats, quadrants, scene[:, None].expand(-1, n, -1)), -1)

    def detail(self, x, p, world, direct=None, checked=None):
        # direct is absent for 10. On a mixed queue, unchecked d4 is selected
        # before this call, and its slot does not reference any corrected pixel.
        b, k = x.shape[:2]
        if direct is None:
            u = split(x)
            mode = x.new_zeros((b, k, 16, 3))
        else:
            if checked is None:
                checked = t.ones((b, k), dtype=t.bool, device=x.device)
            u = split(t.cat((x[..., :9], direct, x[..., 10:]), -1))
            delta = split((direct - x[..., 9:10]).masked_fill(~checked[:, :, None, None], 0)).squeeze(-1)
            dmean = delta.mean(-1)
            ddev = delta.std(-1, correction=0)
            mode = t.stack((checked[:, :, None].expand_as(dmean).to(x.dtype), dmean, ddev), -1)
        h = self.child(stats(u)) + p[:, :, None] + self.check_mode(mode)
        h = self.local(h.reshape(b*k, 16, 64)).reshape(b, k*16, 64)
        h, values = self.refine(h, world)
        return join(self.fine(u, h.reshape(b, k, 16, 64), values.reshape(b, k, 16, 4, 3)))

    def pair(self, x, z, f):
        """Training / oracle only: all four labels via three GI decodes."""
        shared = self.start(x, z)
        gs = self.detail(x, shared.parent, shared.world)
        gsc = self.detail(x, shared.parent, shared.world, f)
        return shared, gs, gsc

    def execute(self, raster, x, state, actions):
        if actions.shape != x.shape[:2] or x.shape[0] != 1:
            raise ValueError("sparse raster execute expects one frame and one action per block")
        ci = (actions[0].remainder(2) == 1).nonzero().flatten()[None]
        si = (actions[0] >= 2).nonzero().flatten()[None]
        direct = x[..., 6:9] * x[..., 9:10]
        corrected = None
        if ci.numel():
            corrected = raster.fine(ci)
            direct = replace(direct, ci, take(x[..., 6:9], ci) * corrected)
        gi = state.gi
        if si.numel():
            u = take(x, si)
            p = take(state.parent, si)
            if corrected is None:
                g = self.detail(u, p, state.world)
            else:
                slots = t.zeros_like(actions).scatter_(1, ci, t.arange(1, ci.numel()+1, device=x.device)[None])
                where = slots.gather(1, si)
                valid = where > 0
                # Slot zero is a zero sentinel, never the result for another block.
                bank = t.cat((t.zeros_like(corrected[:, :1]), corrected), 1)
                d = t.where(valid[..., None, None], take(bank, where), u[..., 9:10])
                g = self.detail(u, p, state.world, d, valid)
            gi = replace(gi, si, g)
        counts = dict(raster.counts, split_blocks=si.numel(), split_calls=int(bool(si.numel())))
        return Rendered(direct + gi, gi, actions, counts)

    def render(self, raster, kc, ks, *, method="corrected"):
        x, z = raster.base()
        state = self.start(x, z)
        g = self.benefit(self.features(x, z, state))
        action = allocate(g, kc, ks, valid=self.valid(x), method=method)
        return self.execute(raster, x, state, action)


def hdr_table(x, f, shared, gs, gsc, y):
    """Offline targets: e00,e01,e10,e11 and signed C,S,I in raw HDR units."""
    with t.no_grad():
        d4 = x[..., 6:9] * x[..., 9:10]
        d16 = x[..., 6:9] * f
        p = shared.gi
        truth = y[..., :3]
        e = t.stack(tuple((d + g - truth).abs().mean((-1, -2)) for d, g in
                          ((d4, p), (d16, p), (d4, gs), (d16, gsc))), -1)
        a, b, c, d = e.unbind(-1)
        return e, t.stack((a-b, a-c, b+c-a-d), -1)


def render_loss(shared, gs, gsc, truth_gi):
    phi = lambda g: ((g.float() - truth_gi).square() + 1e-4).sqrt().mean()
    return phi(shared.gi) + .5 * (phi(gs) + phi(gsc))
