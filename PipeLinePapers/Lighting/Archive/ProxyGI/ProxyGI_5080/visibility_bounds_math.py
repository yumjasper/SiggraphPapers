"""Deterministic visibility bounds using areas, not rays, on a test family.

Parallel unit squares at z=0,1. Blockers are opaque coplanar rectangular
strips at z=1/2 spanning the full y range. No scene fitting, T or ray tests.
Runtime functions use only interval endpoints and the precomputed open kernel.
Reference integration in difference coordinates is reserved for evaluation.
Double precision, not a directed-rounding interval arithmetic implementation.
"""
import json
from pathlib import Path
import numpy as np

DOMAIN = (-.5, .5)
HALVES = ((-.5, 0.), (0., .5))
SCENES = {
    # Name: blocked x intervals, predicted fractions of each open half's conductance.
    "opaque_leak": ([(-.5, .5)], (.90, .90)),
    "open_missing": ([], (0., 0.)),
    "half_shared_leak": ([(0., .5)], (.90, .90)),
    "half_reversed": ([(0., .5)], (.20, .80)),
    "narrow_slot": ([(-.5, -.03125), (.03125, .5)], (0., 0.)),
    "thin_blocker": ([(-.015625, .015625)], (1., 1.))
}


def polygon_test(x, y, polygon, tol=1e-9):
    """One opaque, planar, convex, consistently wound polygon, unit-scale inputs.
    x and y contain vertices of convex supersets of two endpoint patches.
    'outside' excludes just this polygon. No per-segment tests.
    """
    o = polygon[0]
    normal = np.cross(polygon[1]-o, polygon[2]-o)
    if np.linalg.norm(normal) <= tol:
        return 'unknown'
    normal /= np.linalg.norm(normal)
    sx, sy = (x-o)@normal, (y-o)@normal
    if (min(sx)>tol and min(sy)>tol) or (max(sx)<-tol and max(sy)<-tol):
        return 'outside'
    if min(sx)>tol and max(sy)<-tol:
        x, y, sx, sy = y, x, sy, sx
    if not (max(sx)<-tol and min(sy)>tol):
        return 'unknown'
    inward = np.cross(normal, np.roll(polygon, -1, axis=0)-polygon)
    lengths = np.linalg.norm(inward, axis=1)
    if np.any(lengths <= tol):
        return 'unknown'
    inward /= lengths[:,None]
    def extrema(vertices, dist):
        h = np.einsum('ijk,jk->ij', vertices[:,None,:]-polygon, inward)/dist[:,None]
        return h.min(0), h.max(0)
    l1,u1 = extrema(x,-sx)
    l2,u2 = extrema(y,sy)
    if np.all(l1+l2>tol):
        return 'blocked'
    if np.any(u1+u2 < -tol):
        return 'outside'
    return 'unknown'


def polygon_checks():
    rng = np.random.default_rng(8102)
    src = np.array([[-.2,-.2,-.7],[.2,-.2,-.8],[.0,.2,-1.]])
    dst = np.array([[-.3,-.1,.8],[.3,-.1,.7],[.0,.3,.95]])
    tri = np.array([[-2.,-1.,0.],[2.,-1.,0.],[0.,2.,0.]])
    cuts = np.array([[0.,-1.,0.],[2.,-1.,0.],[0.,2.,0.]])
    for _ in range(100):
        Q,_ = np.linalg.qr(rng.normal(size=(3,3)))
        origin = rng.normal(size=3)
        for polygon, expected in ((tri,'blocked'), (tri+[5.,0.,0.],'outside'),
                                  (cuts,'unknown'), (tri+[0.,0.,2.],'outside')):
            obj = polygon@Q+origin
            x,y = src@Q+origin, dst@Q+origin
            assert polygon_test(x,y,obj)==polygon_test(y,x,obj[::-1])==expected
    return dict(rigid_transforms=100, configurations=4, both_orders=True)


def kernel(u):
    """Unit width, unit gap. Both y coordinates integrated analytically."""
    a = 1. + u*u
    return np.arctan(1./np.sqrt(a))/(np.pi*a**1.5)


def build_table(max_level, bins=2048):
    """For aligned intervals of width h, sum enclosed open-kernel weights.
    The difference coordinate has triangular density. Integrate its linear
    hat weight exactly on each bin and enclose the monotone kernel.
    """
    table = {}
    for level in range(1, max_level+1):
        n = 2**level
        h = 1./n
        pts = np.linspace(-h, h, 2*bins+1)
        weight = (h-abs((pts[1:]+pts[:-1])*.5))*(h/bins)
        for k in range(n):
            values = kernel(pts + k*h)
            # Kernel maximum at zero is a bin endpoint for k = 0 or 1.
            table[level, k] = (float(np.minimum(values[1:], values[:-1])@weight),
                               float(np.maximum(values[1:], values[:-1])@weight))
    return table


def footprint_cdf(z):
    """CDF of the normalized mean of two independent uniform coordinates."""
    if z <= 0.:
        return 0.
    if z >= 1.:
        return 1.
    return 2*z*z if z <= .5 else 1.-2*(1.-z)**2


def bounds(table, blocks, max_level, use_area=False):
    """Conservative bundle checks. Touch at one endpoint has zero area here."""
    lo = np.zeros(2)
    hi = np.zeros(2)
    hits = dict(clear=0, blocked=0, unresolved=0, split=0)
    stack = [(1, i, j, i) for i in range(2) for j in range(2)]
    while stack:
        lev, i, j, side = stack.pop()
        h = 2.**(-lev)
        a = -.5 + (i+j)*h*.5
        b = a+h
        if any(l <= a and b <= r for l,r in blocks):
            hits["blocked"] += 1
            continue
        low, high = table[lev, abs(i-j)]
        if all(b <= l or r <= a for l,r in blocks):
            lo[side] += low
            hi[side] += high
            hits["clear"] += 1
        elif lev == max_level:
            if use_area:
                blocked = h*h*sum(footprint_cdf((r-a)/h)-footprint_cdf((l-a)/h)
                                  for l,r in blocks)
                opened = h*h-blocked
                k = abs(i-j)
                kmin = kernel((k+1)*h)
                kmax = kernel(max(0,k-1)*h)
                lo[side] += max(0., kmin*opened, low-kmax*blocked)
                hi[side] += min(kmax*opened, high-kmin*blocked)
            else:
                hi[side] += high
            hits["unresolved"] += 1
        else:
            hits["split"] += 1
            stack.extend((lev+1, 2*i+p, 2*j+q, side) for p in (0,1) for q in (0,1))
    return lo, hi, hits


def schedule(table, blocks, fractions, max_level, use_area=False):
    """Use only predicted fractions and geometric enclosures."""
    lo, hi, counts = bounds(table, blocks, max_level, use_area)
    open_half = sum(np.mean(table[1,k]) for k in (0,1))
    pred = np.asarray(fractions) * open_half
    fixed = np.clip(pred, lo, hi)
    # Difference in fractions delivered by left versus right. Each area is 1/2.
    delta = [2*(lo[0]-hi[1]), 2*(hi[0]-lo[1])]
    return dict(bounds=[lo.tolist(), hi.tolist()], visits=sum(counts.values()),
                counts=counts, predicted=pred.tolist(), corrected=fixed.tolist(),
                violations=(abs(fixed-pred)>1.e-12).tolist(), contrast_bounds=delta)


def reference(blocks, order=24):
    """Offline evaluation. In each interval of u, the open m-length is linear.
    All changes of endpoint order are included as breakpoints. No visibility
    samples: use exact interval measure at a given displacement u.
    """
    x, weights = np.polynomial.legendre.leggauss(order)
    result = []
    for source in HALVES:
        lines = [(c, .5) for c in source] + [(c, -.5) for c in DOMAIN]
        lines += [(c, 0.) for block in blocks for c in block]
        cuts = {-1., 0., 1.}
        for c,s in lines:
            for d,t in lines:
                if t != s:
                    v = (c-d)/(t-s)
                    if -1 < v < 1:
                        cuts.add(v)
        value = 0.
        pts = sorted(cuts)
        for l,r in zip(pts, pts[1:]):
            u = .5*((r-l)*x+(r+l))
            a = np.maximum(source[0]+u/2, DOMAIN[0]-u/2)
            b = np.minimum(source[1]+u/2, DOMAIN[1]-u/2)
            length = np.maximum(b-a, 0.)
            for left,right in blocks:
                length -= np.maximum(np.minimum(b,right)-np.maximum(a,left),0.)
            value += (r-l)*.5*(weights @ (length*kernel(u)))
        result.append(float(value))
    return np.array(result)

def repair(raw, lower, upper, areas):
    """Cheap symmetric feasible repair, not an orthogonal projection."""
    base = np.clip((raw+raw.T)*.5, lower, upper)
    extra = base-lower
    slack = np.maximum(areas-lower.sum(0), 0.)
    ratio = np.minimum(1., np.divide(slack, extra.sum(0),
                                    out=np.ones_like(areas), where=extra.sum(0)>0))
    return lower+extra*np.minimum.outer(ratio, ratio)


def checks(table, seed=5080):
    rng = np.random.default_rng(seed)
    worst = dict(interval_violation=0., quadrature_difference=0., conservation_violation=0.,
                 local_error_increase=0., contrast_violation=0., coarse_update_error=0.)
    for _ in range(1000):
        edges = np.sort(rng.uniform(-.5,.5,4))
        blocks = [edges[:2],edges[2:]]
        fractions = rng.uniform(0,1,2)
        level = int(rng.integers(1,6))
        decision = schedule(table, blocks, fractions, level, use_area=True)
        base_lo,base_hi,_ = bounds(table, blocks, level)
        truth = reference(blocks)
        lo,hi = np.array(decision["bounds"])
        assert np.all(lo>=base_lo-1.e-12) and np.all(hi<=base_hi+1.e-12)
        worst["interval_violation"] = max(worst["interval_violation"], max(lo-truth), max(truth-hi))
        worst["quadrature_difference"] = max(worst["quadrature_difference"],
                                              max(abs(reference(blocks,12)-truth)))
        d = 2*(truth[0]-truth[1])
        dl,du = decision["contrast_bounds"]
        worst["contrast_violation"] = max(worst["contrast_violation"],dl-d,d-du)
        old, new = decision["predicted"], decision["corrected"]
        worst["local_error_increase"] = max(worst["local_error_increase"],
                                           max(abs(new-truth)-abs(old-truth)))
        # Separately test symmetric repair and the residual update in general graphs.
        n = 6
        areas = rng.uniform(.3,1.,n)
        x = rng.uniform(0,.04,(n,n))
        lower = (x+x.T)/2
        np.fill_diagonal(lower,0.)
        upper = lower+.7*(1-np.eye(n))
        raw = rng.uniform(0,1,(n,n))
        g = repair(raw, lower, upper, areas)
        assert np.all(g >= lower-1.e-12) and np.all(g <= upper+1.e-12)
        assert np.max(abs(g-g.T)) < 1.e-12
        worst["conservation_violation"] = max(worst["conservation_violation"],max(g.sum(0)-areas))
        albedo = rng.uniform(0,.95,n)
        F = albedo[:,None]*raw/areas
        Fp = albedo[:,None]*g/areas
        R = np.eye(n-1)[:,[0,0,1,2,3,4]]
        P = R.T*areas[:,None]/(R@areas)
        z = rng.random(n-1)
        b, bp = rng.uniform(0,1,(2,n-1))
        r = b+R@F@P@z-z
        changed = r+bp-b+R@(Fp-F)@P@z
        worst["coarse_update_error"] = max(worst["coarse_update_error"],
                                           max(abs(changed-(bp+R@Fp@P@z-z))))
    assert max(worst.values()) < 1.e-11
    return worst


def run():
    table = build_table(7)
    cases = {}
    for key,(blocks, fractions) in SCENES.items():
        plans = {str(2**lev): schedule(table,blocks,fractions,lev) for lev in range(1,8)}
        area = {str(2**lev): schedule(table, blocks, fractions, lev, True) for lev in range(1,8)}
        truth = reference(blocks)
        for plan in [*plans.values(), *area.values()]:
            lo,hi = np.array(plan["bounds"])
            assert np.all(lo-1.e-12<=truth) and np.all(truth<=hi+1.e-12)
            plan["max_error_before"] = float(max(abs(plan["predicted"]-truth)))
            plan["max_error_after"] = float(max(abs(plan["corrected"]-truth)))
        cases[key] = dict(truth=truth.tolist(), plans=plans, area=area)
    return dict(scope="Parallel unit square surfaces; CPU analytic geometry, no rays, no timing.",
                cases=cases, trials=1000, checks=checks(table), triangles=polygon_checks())


if __name__ == "__main__":
    data = run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(data,indent=2, allow_nan=False)+"\n",
                                                  encoding="utf-8")
    for key,case in data["cases"].items():
        print(key, 'reference', np.round(case['truth'],6))
        for n,p in case['plans'].items():
            a = case['area'][n]
            print(n,p["visits"],np.round(a["corrected"],6),np.round(a["contrast_bounds"],5),
                  "raw %.7f, basic %.7f, area %.7f"%(a["max_error_before"],
                                                     p["max_error_after"],a["max_error_after"]))
    print(data['checks'])
