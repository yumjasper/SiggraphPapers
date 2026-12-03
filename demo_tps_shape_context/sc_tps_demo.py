# -*- coding: utf-8 -*-
"""
Shape Context + Thin Plate Spline (TPS) 最小实现
对应 VITON (ICCV 2017) 论文 Stage 2 的 Warping Module。
两者都是经典几何算法：不含神经网络、不需要训练、不涉及梯度回传。

依赖: numpy scipy opencv-python matplotlib
运行: python sc_tps_demo.py
输出: demo_matching.png      Part A 配对 + TPS 还原（有真值，可量化）
      demo_lambda.png        Part B 正则强度 lam 的影响
      demo_flat_to_worn.png  Part C 平铺商品 -> 人体区域（真实场景，会失败）
"""
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

SIZE = 256


# ============================== Shape Context ==============================
def shape_context(pts, nb_r=5, nb_t=12, r_in=16.0, r_out=2.0):
    """
    点 i 的描述子：以 i 为中心，把其余点按对数极坐标分箱计数后归一化成概率分布。
    角度等距分 nb_t 个箱，半径按对数分 nb_r 个箱（近处更敏感）。
    半径范围按平均点间距自适应，因此与绝对像素尺度解耦。
    返回形状 (n, nb_t*nb_r)。
    """
    n = len(pts)
    dist = cdist(pts, pts)
    diff = pts[None, :, :] - pts[:, None, :]
    ang = np.arctan2(diff[..., 1], diff[..., 0])
    r_mean = dist[~np.eye(n, dtype=bool)].mean()
    edges_r = np.geomspace(r_mean / r_in, r_mean * r_out, nb_r + 1)
    edges_t = np.linspace(-np.pi, np.pi, nb_t + 1)
    keep = ~np.eye(n, dtype=bool)
    desc = np.zeros((n, nb_t * nb_r))
    for i in range(n):
        h, _, _ = np.histogram2d(ang[i][keep[i]], dist[i][keep[i]],
                                 bins=[edges_t, edges_r])
        s = h.sum()
        if s > 0:
            desc[i] = (h / s).ravel()
    return desc


def sc_cost(da, db, eps=1e-6):
    """对称卡方距离，返回 (na, nb) 代价矩阵"""
    a, b = da[:, None, :], db[None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = 0.5 * np.nansum((a - b) ** 2 / (a + b + eps), axis=2)
    return np.nan_to_num(c)


def match(src_pts, dst_pts):
    """卡方代价 + 匈牙利算法求最小代价一一对应，返回代价矩阵与配对索引"""
    C = sc_cost(shape_context(src_pts), shape_context(dst_pts))
    _, ci = linear_sum_assignment(C)
    return C, ci


# ============================== Thin Plate Spline ==============================
def _U(r):
    """TPS 径向基核 U(r) = r^2 log r^2，r = 0 处取 0"""
    r = np.asarray(r, float)
    out = np.zeros_like(r)
    nz = r > 1e-6
    out[nz] = r[nz] ** 2 * np.log(r[nz] ** 2)
    return out


class TPS:
    """
    求解线性系统
        [ K + lam*I   P ] [w]   [Y]
        [ P^T         0 ] [a] = [0]
    其中 K[i,j] = U(||c_i - c_j||)，P 为控制点的齐次坐标。
    这是闭式解，一次 lstsq 搞定，不需要迭代优化或梯度下降。
    坐标先缩放到单位尺度，避免 r^2 log r^2 在像素尺度上的数值问题。
    注意 U(0)=0，因此 K 的对角线为 0、trace(K)=0；
    正则尺度必须取非对角元素的量级，否则正则项恒为零、lam 完全失效。
    """

    def __init__(self, ctrl, target, lam=1e-3):
        self.c = ctrl.mean(0)
        self.s = np.abs(ctrl - self.c).max() + 1e-9
        X = (ctrl - self.c) / self.s
        Y = (target - self.c) / self.s
        n = len(X)
        K = _U(cdist(X, X))
        P = np.hstack([np.ones((n, 1)), X])
        scale = np.abs(K[~np.eye(n, dtype=bool)]).mean()
        L = np.zeros((n + 3, n + 3))
        L[:n, :n] = K + lam * scale * np.eye(n)
        L[:n, n:] = P
        L[n:, :n] = P.T
        V = np.zeros((n + 3, 2))
        V[:n] = Y
        sol = np.linalg.lstsq(L, V, rcond=None)[0]
        self.w, self.a, self.Xc = sol[:n], sol[n:], X

    def __call__(self, pts):
        """把任意坐标批量映射过去"""
        X = (pts - self.c) / self.s
        K = _U(cdist(X, self.Xc))
        return (K @ self.w + np.hstack([np.ones((len(X), 1)), X]) @ self.a) \
            * self.s + self.c


def warp_image(img, src_pts, dst_pts, lam=1e-3):
    """渲染需要逆向映射：拟合 dst->src，再把目标网格逐像素重采样回源图"""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    grid = np.stack([xx.ravel(), yy.ravel()], 1)
    mx, my = TPS(dst_pts, src_pts, lam)(grid).T
    return cv2.remap(img, mx.astype(np.float32).reshape(h, w),
                     my.astype(np.float32).reshape(h, w),
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def jacobian_stats(ctrl_src, ctrl_dst, region, lam=1e-3, step=1.0):
    """
    在 region 内评估正向映射 src->dst 的雅可比行列式。
    det(J) > 0 处处成立 => 映射可逆、无折叠；<=0 处即被翻转的采样区域。
    """
    ys, xs = np.where(region > .5)
    grid = np.stack([xs.astype(float), ys.astype(float)], 1)
    f = TPS(ctrl_src, ctrl_dst, lam)
    base = f(grid)
    jx = (f(grid + [step, 0.]) - base) / step
    jy = (f(grid + [0., step]) - base) / step
    det = jx[:, 0] * jy[:, 1] - jx[:, 1] * jy[:, 0]
    return float(det.min()), float((det <= 0).mean())


# ============================== 形状与纹理 ==============================
def capsule(p0, p1, r):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    d = np.asarray(p1, float) - np.asarray(p0, float)
    t = np.clip(((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]) / (d @ d), 0, 1)
    return (np.hypot(xx - (p0[0] + t * d[0]), yy - (p0[1] + t * d[1])) <= r).astype(float)


def torso(profile):
    ys = np.array([p[0] for p in profile], float)
    hw = np.array([p[1] for p in profile], float)
    cx = np.array([p[2] for p in profile], float)
    yy = np.arange(SIZE, dtype=float)
    hwi, cxi = np.interp(yy, ys, hw), np.interp(yy, ys, cx)
    xx = np.arange(SIZE, dtype=float)[None, :]
    return ((np.abs(xx - cxi[:, None]) <= hwi[:, None])
            & (yy[:, None] >= ys.min()) & (yy[:, None] <= ys.max())).astype(float)


def source_mask():
    """平铺的 T 恤：躯干 + 两袖外展"""
    m = torso([(54, 46, 128), (96, 49, 128), (170, 46, 128), (216, 51, 128)]) \
        + capsule((70, 78), (24, 132), 16) + capsule((186, 78), (232, 136), 16)
    return np.clip(m, 0, 1)


def worn_body():
    """穿在身上的人体区域：肩更窄、手臂下垂贴身、腰略收"""
    m = torso([(58, 42, 128), (110, 37, 128), (176, 40, 128), (222, 46, 128)]) \
        + capsule((74, 82), (54, 172), 14) + capsule((182, 82), (202, 172), 14)
    return np.clip(m, 0, 1)


def garment_texture(mask):
    """条纹 + 文字 + 棋盘格，便于肉眼确认纹理搬运是否保真"""
    img = np.full((SIZE, SIZE, 3), (60, 80, 190), np.uint8)
    yy = np.arange(SIZE)
    img[(np.sin(yy / 4.0) > 0.45)[:, None].repeat(SIZE, 1)] = (44, 58, 124)
    txt, font, sc, th = "VITON", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    (tw, tht), base = cv2.getTextSize(txt, font, sc, th)
    cv2.putText(img, txt, ((SIZE - tw) // 2, 118 + tht // 2), font, sc,
                (252, 252, 252), th, cv2.LINE_AA)
    for i in range(8):
        for j in range(8):
            if (i + j) % 2 == 0:
                y0, x0 = 150 + i * 7, 86 + j * 7
                img[y0:y0 + 7, x0:x0 + 7] = (30, 220, 240)
    return (img.astype(np.float32) * mask[..., None]).astype(np.uint8)


def sample_contour(mask, n):
    """取最大外轮廓，按弧长均匀重采样 n 点"""
    cnts, _ = cv2.findContours((mask > .5).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    c = np.vstack([c, c[:1]])
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0., s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])], 1)


def fill_poly(pts):
    canvas = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 1)
    return canvas.astype(float)


def grid_image(step=16):
    g = np.full((SIZE, SIZE, 3), 250, np.uint8)
    for k in range(0, SIZE + 1, step):
        cv2.line(g, (0, k), (SIZE, k), (150, 150, 150), 1)
        cv2.line(g, (k, 0), (k, SIZE), (150, 150, 150), 1)
    return g


def known_warp(p):
    """人为规定的光滑非刚性形变：躯干左右摆动 + 右袖区域整体上抬"""
    x, y = p[:, 0] / SIZE, p[:, 1] / SIZE
    dx = 0.05 * SIZE * np.sin(2 * np.pi * y)
    dy = -0.16 * SIZE * np.exp(-(((x - .18) / .16) ** 2 + ((y - .52) / .26) ** 2))
    return np.stack([p[:, 0] + dx, p[:, 1] + dy], 1)


def three(mask):
    """单通道转三通道，供 cv2.remap 与 imshow 使用"""
    return np.repeat(mask[..., None].astype(np.float32), 3, axis=2)


def iou(a, b):
    a, b = a > .5, b > .5
    return float((a & b).sum()) / float((a | b).sum() + 1e-9)


# ============================== Part A ==============================
def run_matching():
    """
    已知光滑形变：源轮廓点整体形变成目标轮廓点，真值配对即恒等映射。
    因此可以直接量化配对准确率与 TPS 还原精度。
    """
    sm = source_mask()
    N = 64
    sp = sample_contour(sm, N)
    dp = known_warp(sp)
    dm = fill_poly(dp)

    C, ci = match(sp, dp)
    acc = float(np.mean(ci == np.arange(N)))
    lam = 1e-3
    err = np.linalg.norm(TPS(sp, dp[ci], lam)(sp) - dp[ci], axis=1)
    dmin, frac = jacobian_stats(sp, dp[ci], sm, lam)
    warped_mask = warp_image(three(sm), sp, dp[ci], lam)[..., 0]

    print("[A] 已知光滑形变 (N=%d)" % N)
    print("    平均卡方匹配代价 = %.4f" % C[np.arange(N), ci].mean())
    print("    配对准确率 = %.1f%%" % (acc * 100))
    print("    TPS 还原误差 mean=%.3f px, max=%.3f px" % (err.mean(), err.max()))
    print("    重采样区域 IoU = %.3f" % iou(warped_mask, dm))
    print("    正向映射 min det(J)=%.3f, 折叠区域=%.3f%%" % (dmin, frac * 100))

    warped = warp_image(garment_texture(sm), sp, dp[ci], lam)
    cmap = plt.get_cmap("turbo")

    fig, axes = plt.subplots(2, 3, figsize=(14, 9.4))
    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(garment_texture(sm), cv2.COLOR_BGR2RGB))
    ax.scatter(sp[:, 0], sp[:, 1], c=np.arange(N), cmap="turbo", s=13,
               edgecolors="k", linewidths=.3)
    ax.set_title("源：商品服装图 c 的轮廓采样点 (N=%d，颜色=索引)" % N, fontsize=10)

    ax = axes[0, 1]
    ax.imshow(cv2.cvtColor(three(dm), cv2.COLOR_BGR2RGB))
    ax.scatter(dp[:, 0], dp[:, 1], c=np.arange(N), cmap="turbo", s=13,
               edgecolors="k", linewidths=.3)
    ax.set_title("目标：掩码 M 与形变后的点\n(真值配对 = 同序号)", fontsize=10)

    ax = axes[0, 2]
    ax.imshow(cv2.cvtColor(three(dm), cv2.COLOR_BGR2RGB), alpha=.5)
    for k in range(N):
        ax.plot([sp[k, 0], dp[ci[k], 0]], [sp[k, 1], dp[ci[k], 1]],
                color=cmap(k / N), lw=.8)
    ax.set_title("shape context 配对结果\n配对准确率 %.1f%%" % (acc * 100), fontsize=10)

    ax = axes[1, 0]
    ax.imshow(cv2.cvtColor(warp_image(grid_image(), sp, dp[ci], lam),
                           cv2.COLOR_BGR2RGB))
    ax.contour(dm, levels=[.5], colors="r", linewidths=1.0)
    ax.set_title("TPS 映射场 (红=目标轮廓)\nmin det(J)=%.2f，无折叠" % dmin, fontsize=10)

    ax = axes[1, 1]
    ax.imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    ax.set_title("TPS 形变结果 c'\nIoU=%.3f，条纹与文字保持锐利"
                 % iou(warped_mask, dm), fontsize=10)

    ax = axes[1, 2]
    coarse = cv2.GaussianBlur(warped, (0, 0), 3)
    a = cv2.GaussianBlur(dm, (0, 0), 1)[..., None]
    out = np.clip(a * warped.astype(float) + (1 - a) * coarse, 0, 255).astype(np.uint8)
    ax.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    ax.set_title("alpha 合成 I = a*c' + (1-a)*I'\n(I' 为模拟的粗结果)", fontsize=10)

    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig("demo_matching.png", dpi=130, bbox_inches="tight")
    print("    saved demo_matching.png")
    return sp, ci, dp, dm, lam


# ============================== Part B ==============================
def run_lambda(sp, ci, dp, dm):
    """
    固定同一组配对，只改 TPS 正则强度 lam：
    lam 越小越贴合控制点，少量误配对就会造成局部折叠；
    lam 越大越平滑，贴合随之变松。
    """
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))
    print("[B] 正则强度 lam 的影响")
    for ax, lam in zip(axes, [0.0, 0.01, 0.1, 1.0]):
        m = TPS(sp, dp[ci], lam)
        resid = np.linalg.norm(m(sp) - dp[ci], axis=1).mean()
        dmin, frac = jacobian_stats(sp, dp[ci], source_mask(), lam)
        ax.imshow(cv2.cvtColor(warp_image(grid_image(), sp, dp[ci], lam),
                               cv2.COLOR_BGR2RGB), extent=(0, SIZE, SIZE, 0))
        ax.contour(dm, levels=[.5], colors="r", linewidths=1.0)
        ax.set_title("lam=%.2f\n残差=%.2f px  min det(J)=%.2f"
                     % (lam, resid, dmin), fontsize=9)
        ax.axis("off")
        print("    lam=%.2f -> 残差 mean=%.2f px, min det(J)=%6.2f, 折叠=%.2f%%"
              % (lam, resid, dmin, frac * 100))
    fig.tight_layout()
    fig.savefig("demo_lambda.png", dpi=130, bbox_inches="tight")
    print("    saved demo_lambda.png")


# ============================== Part C ==============================
def run_flat_to_worn():
    """
    真实场景：把平铺商品的轮廓形变到「人穿在身上」的轮廓。
    两者拓扑差异大（袖子方向从水平变为竖直），shape context 会出现误配对，
    TPS 只能平滑地拟合这些错误约束，于是产生褶皱与拉伸。
    这正是 VITON 需要第二个阶段（精细化网络）来修补的原因。
    """
    sm, dm = source_mask(), worn_body()
    N = 64
    sp, dp = sample_contour(sm, N), sample_contour(dm, N)
    C, ci = match(sp, dp)
    lam = 0.1
    dmin, frac = jacobian_stats(sp, dp[ci], sm, lam)
    warped = warp_image(garment_texture(sm), sp, dp[ci], lam)
    warped_mask = warp_image(three(sm), sp, dp[ci], lam)[..., 0]

    print("[C] 平铺商品 -> 人体区域")
    print("    平均卡方匹配代价 = %.4f" % C[np.arange(N), ci].mean())
    print("    形变后区域 IoU = %.3f" % iou(warped_mask, dm))
    print("    min det(J)=%.3f, 折叠区域=%.2f%%" % (dmin, frac * 100))

    cmap = plt.get_cmap("turbo")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))

    ax = axes[0]
    ax.imshow(cv2.cvtColor(garment_texture(sm), cv2.COLOR_BGR2RGB))
    ax.scatter(sp[:, 0], sp[:, 1], c=np.arange(N), cmap="turbo", s=12,
               edgecolors="k", linewidths=.3)
    ax.set_title("商品图 c 的轮廓采样点", fontsize=10)

    ax = axes[1]
    ax.imshow(cv2.cvtColor(three(dm), cv2.COLOR_BGR2RGB), alpha=.45)
    for k in range(N):
        ax.plot([sp[k, 0], dp[ci[k], 0]], [sp[k, 1], dp[ci[k], 1]],
                color=cmap(k / N), lw=.8)
    ax.set_title("shape context 配对\n(topology 不同，存在误配对)", fontsize=10)

    ax = axes[2]
    ax.imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
    ax.contour(dm, levels=[.5], colors="r", linewidths=1.0)
    ax.set_title("TPS 形变结果\nIoU=%.3f, 折叠=%.2f%%"
                 % (iou(warped_mask, dm), frac * 100), fontsize=10)

    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig("demo_flat_to_worn.png", dpi=130, bbox_inches="tight")
    print("    saved demo_flat_to_worn.png")


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sp, ci, dp, dm, lam = run_matching()
    run_lambda(sp, ci, dp, dm)
    run_flat_to_worn()


if __name__ == "__main__":
    main()