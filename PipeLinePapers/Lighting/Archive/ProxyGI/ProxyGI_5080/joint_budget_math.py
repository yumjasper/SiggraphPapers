"""Algebra and a budgeted CPU thought experiment. No renderer or GPU timings.

Run python joint_budget_math.py to regenerate joint_budget_math.json.
Only the evaluator sees T. The small graph F plays the role of a network
prediction. No weights are fitted and the costs are dimensionless.
"""
import json
from pathlib import Path
import numpy as np


def check_identities(n=1000):
    # One binary split, three other states, four screen channels.
    rng = np.random.default_rng(5080)
    worst = dict(block=0., screen=0., split=0., gain=0., bound_violation=0.)
    for _ in range(n):
        F = rng.uniform(size=(5, 5))
        F *= rng.uniform(.1, .95, 5) / F.sum(0)
        H = rng.uniform(size=(4, 5))
        f = rng.uniform(size=5)
        z = rng.uniform(0, 2, 4)  # signed residuals too
        p = rng.uniform(.05, .95)
        P = np.zeros((5, 4))
        P[:2, 0], P[2:, 1:] = [p, 1-p], np.eye(3)
        R = (P > 0).T.astype(float)
        U = np.array([1., -1., 0., 0., 0.])
        V = np.array([1-p, -p, 0., 0., 0.])
        A, b, C = R@F@P, R@f, H@P
        B, L, D, J = R@F@U, V@F@P, V@F@U, H@U
        r, d = b + A@z - z, V@(f + F@P@z)
        xf = np.linalg.solve(np.eye(5)-F, f)
        s, h = R@xf-z, V@xf
        err = H@xf-C@z
        worst["block"] = max(worst["block"], abs(h-d-L@s-D*h),
                             np.max(abs(s-r-A@s-B*h)))
        worst["screen"] = max(worst["screen"], np.max(abs(err-C@s-J*h)))
        # Same local update and the same set of external receivers on both grids.
        mask = rng.integers(0, 2, 4)
        mask[0] = 0
        zi = z.copy()
        zi[0] += r[0]
        zi += mask*(b+A@zi-zi)
        zs = P@z
        zs[:2] = (f+F@zs)[:2]
        zs += (P@mask)*(f+F@zs-zs)
        vi, vs = C@(zi-z), H@zs-C@z
        worst["split"] = max(worst["split"], np.max(abs(vs-vi-(J+C@(mask*B))*d)))
        weight = rng.uniform(size=4)
        actual = weight@(err**2-(err-vs)**2)
        predicted = (weight*vs)@(2*err-vs)
        worst["gain"] = max(worst["gain"], abs(actual-predicted))
        # A posteriori certificate for the virtual model, never for true T.
        forcing = r+B*d
        loop = np.sum(A*A.T, axis=1)
        sh = (forcing+A@forcing)/(1-loop)
        np.testing.assert_allclose(loop, np.diag(A@A), atol=1e-14)
        tc, td = r+A@sh+B*d-sh, d+L@sh+D*d-d
        c = np.sqrt(np.max(weight@(H**2)))
        bound = c*(sum(abs(tc))+2*abs(td))/(1-np.max(F.sum(0)))
        discrepancy = np.sqrt(weight@((err-C@sh-J*d)**2))
        worst["bound_violation"] = max(worst["bound_violation"], discrepancy-bound)
    assert max(worst.values()) < 1e-11
    return dict(trials=n, maximum=worst)


def example(left, right, p, floor):
    # Floor -> both walls in equal shares, total fraction t.
    t = .4
    a = .5*(left+right)
    truth = (left*p+right*(1-p))/(1-t*a)
    after_i = a*(1+t*floor)
    after_ii = a*(1+t*after_i)
    after_s = after_i+(left-right)*(p-.5)
    return dict(left=left, right=right, source_left=p, floor=floor, truth=truth,
                outputs=[floor, after_i, after_ii, after_s],
                squared_errors=[(truth-y)**2 for y in [floor, after_i, after_ii, after_s]])


def longer_cycle():
    """No two-step return on a one-way ring. Test a distant camera."""
    A = .8*np.roll(np.eye(4), 1, axis=0)
    r = np.array([1.,0.,0.,0.])
    loop = np.sum(A*A.T, axis=1)
    estimate = (r+A@r)/(1-loop)
    truth = np.linalg.solve(np.eye(4)-A,r)
    assert np.all(loop == 0.) and estimate[2] == 0.
    np.testing.assert_allclose(truth[2], .8**2/(1-.8**4))
    return dict(two_step_returns=loop.tolist(), camera_index=2,
                estimated=estimate[2], actual=truth[2])


# The scheduler receives only model predictions, injection and current state.
# Each array has shape (independent scenes, regions per scene).
def predict(left, right, t, share, p, wall, floor):
    a, contrast = .5*(left+right), left-right
    rw, rf = 1+t*floor-wall, a*wall-floor
    d = p-.5+t*(share-.5)*floor
    vi = rf+a*rw
    vii = a*(1+t*(floor+vi))-floor
    vs = vi+contrast*d
    corrections = np.stack([np.zeros_like(vi), vi, vii, vs], axis=-1)
    e0 = rf+contrast*d
    e1 = e0+a*rw
    # Retain the coarse two-edge round trip, freezing the fine contrast.
    eloop = e1/(1-t*a)
    coarse = a/(1-a*t)-floor
    return corrections, coarse, e0, e1, eloop


def schedule(values, budget, allowed=(0, 1, 2, 3)):
    """Exact multiple-choice knapsack for independent scalar readouts."""
    costs = [0, 1, 2, 2]  # idle, one coarse sweep, two sweeps, split + one sweep
    batch, regions, _ = values.shape
    dp = np.zeros((batch, budget+1))
    choices = []
    for g in range(regions):
        nxt = dp.copy()
        arg = np.zeros(dp.shape, dtype=int)
        for k in allowed:
            if not k:
                continue
            c = costs[k]
            if c > budget:
                continue
            gain = dp[:, :-c] + values[:, g, k, None]
            improve = gain > nxt[:, c:] + 1.e-14
            arg[:, c:][improve] = k
            np.maximum(nxt[:, c:], gain, out=nxt[:, c:])
        choices.append(arg)
        dp = nxt
    remaining = np.full(batch, budget)
    result = np.zeros((batch, regions), dtype=int)
    for g in reversed(range(regions)):
        result[:, g] = choices[g][np.arange(batch), remaining]
        remaining -= np.array(costs)[result[:, g]]
    assert np.all(remaining >= 0)
    actual = np.take_along_axis(values, result[:, :, None], 2)[:, :, 0].sum(1)
    np.testing.assert_allclose(actual, dp[:, budget], atol=1.e-11)
    return result

def experiment():
    rng = np.random.default_rng(20261216)
    size = (2048, 8)
    budget = size[1]
    left, right = rng.uniform(.05, .90, (2, *size))
    t = rng.uniform(.10, .85, size)
    share = rng.uniform(.1, .9, size)
    p = rng.uniform(0, 1, size)
    a = (left+right)*.5
    mode = rng.integers(0, 4, size)
    old = rng.uniform(.3, 1.7, size)
    wall = np.choose(mode, [1., 1., 1/(1-a*t), old/(1-a*t)])
    floor = np.choose(mode, [0., a, a/(1-a*t), old*a/(1-a*t)])
    v, ce, e0, e1, eloop = predict(left, right, t, share, p, wall, floor)
    def gains(e):
        return v*(2*e[..., None]-v)
    plans = dict(idle=np.zeros(size, int), uniform_I=np.ones(size, int),
                 coarse_I_II=schedule(gains(ce), budget, (0, 1, 2)),
                 split_only=schedule(gains(eloop), budget, (0, 3)),
                 joint_0=schedule(gains(e0), budget),
                 joint_1=schedule(gains(e1), budget),
                 joint_loop=schedule(gains(eloop), budget),
                 joint_loop_reserve_1=schedule(gains(eloop), budget-1),
                 joint_loop_reserve_2=schedule(gains(eloop), budget-2))
    # Only below this line do we generate T. In all three worlds the network
    # features and all non-oracle decisions are completely identical.
    def evaluate(l, r):
        truth = (p*l+(1-p)*r)/(1-t*(share*l+(1-share)*r))
        err = truth-floor
        oracle = schedule(gains(err), budget)
        all_plans = dict(**plans, oracle=oracle)
        mse = {}
        for key, actions in all_plans.items():
            corr = np.take_along_axis(v, actions[:, :, None], 2)[:, :, 0]
            mse[key] = np.mean((err-corr)**2)
        assert mse['oracle'] <= min(mse.values())+1e-12
        return mse
    noisy = np.clip(np.stack((left, right))+rng.normal(0., .08, (2, *size)), .01, .97)
    return dict(scenes=size[0], regions=size[1], units=budget, action_costs=[0, 1, 2, 2],
                counts={k:np.bincount(x.ravel(), minlength=4).tolist() for k,x in plans.items()},
                mse_matching=evaluate(left, right), mse_noisy=evaluate(*noisy),
                mse_swapped=evaluate(right, left))


if __name__ == "__main__":
    tight = .35/(1-.4*.35)
    record = dict(
        scope="CPU algebra, synthetic independent scalar outputs, no GPU timing or training",
        identities=check_identities(),
        directed_ring=longer_cycle(),
        examples=[example(.6,.1,1.,0.), example(.6,.1,.5,0.),
                  example(.6,.1,1.,tight), example(.6,.1,0.,tight)],
        experiment=experiment())
    output = json.dumps(record, indent=2, allow_nan=False)
    print(output)
    Path(__file__).with_suffix(".json").write_text(output+"\n", encoding="utf-8")
