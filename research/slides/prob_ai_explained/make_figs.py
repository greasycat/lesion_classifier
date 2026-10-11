# purpose:     figures for the prob_ai_explained Beamer deck: how the A1 L5 behaviour-study map turns a mammogram
#              into calibrated lesion probabilities (patch classification -> score map -> prevalence shift ->
#              isotonic calibration -> reliability, prevalence, top-k places)
# expectation: every number and map comes from the read-only A1 checkpoint and calibrators on M-SYNTH test images
# created:     2026-10-07
"""Run: uv run python slides/prob_ai_explained/make_figs.py   -> slides/prob_ai_explained/figs/*.pdf|png"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "behavior"))
import msynth_heatmap as mh  # noqa: E402

FIG, PX = HERE / "figs", 0.085
FIG.mkdir(exist_ok=True)
EX = "images/ld1.1/dose100/r5mm/hetero/043/image.png"   # test image: clear lesion plus weaker false spots
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                     "savefig.dpi": 200})
model = mh.HeatmapModel(calib_mode="density")   # both calibrations; maps shown to readers use density mode
CMAP = "inferno"
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def load(rel):
    im = mh.acore.load_msynth(rel)
    bm = model.breast(rel, im)
    z = model.logits(im, bm)
    return im, bm, z, model.lesion(rel)


im, bm, z, lm = load(EX)
EXD = model.density(EX)
rs, cs = mh._bbox(bm, 40)
gray = mh._gray(im, bm, (1.0, 99.5))


def base(ax, outline=False):
    ax.imshow(gray[rs, cs], cmap="gray", vmin=0, vmax=1)
    if outline:
        ax.contour(lm[rs, cs], levels=[0.5], colors="cyan", linewidths=1.2)
    ax.set_axis_off()


def overlay(ax, p, norm, alpha=0.75, outline=False):
    base(ax, outline)
    pm = np.where(bm, p, np.nan)[rs, cs]
    a = alpha * np.clip(np.nan_to_num(norm(pm)), 0, 1) ** 0.5
    return ax.imshow(pm, cmap=CMAP, norm=norm, alpha=a)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def up(p_cell):
    return mh.acore.upsample_cells(torch.as_tensor(p_cell).double(), mh.acore.SHAPE).numpy()


cy, cx = [int(v) for v in np.argwhere(lm).mean(0)]

# ---------------------------------------------------------------- 1. task
fig, ax = plt.subplots(figsize=(6, 3.2))
base(ax, outline=True)
ax.annotate("lesion", (cx - cs.start + 70, cy - rs.start - 40), xytext=(cx - cs.start + 350, cy - rs.start - 250),
            color="cyan", fontsize=13, arrowprops=dict(color="cyan", arrowstyle="->"))
save(fig, "task.png")

# ---------------------------------------------------------------- 2. classification (incremental)
rng = np.random.default_rng(1)
from scipy.ndimage import binary_erosion  # noqa: E402


def grid(ax, r0, r1, c0, c1, dr=0, dc=0, **kw):
    """Model cell grid (32 px = 2.7 mm) over image rows r0:r1, cols c0:c1; dr/dc = axes offset of the shown crop."""
    kw = {"color": "white", "lw": 0.3, "alpha": 0.35} | kw
    for r in range(-(-r0 // 32) * 32, r1 + 1, 32):
        ax.plot([c0 - dc, c1 - dc], [r - dr, r - dr], **kw)
    for c in range(-(-c0 // 32) * 32, c1 + 1, 32):
        ax.plot([c - dc, c - dc], [r0 - dr, r1 - dr], **kw)


def cell_box(ax, i, j, col, dr, dc, lw=2):
    ax.add_patch(Rectangle((j * 32 - dc, i * 32 - dr), 32, 32, fc=col, alpha=0.45, ec=col, lw=lw))


li, lj = cy // 32, cx // 32
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axs[0]
base(ax)
grid(ax, rs.start, rs.stop, cs.start, cs.stop, rs.start, cs.start, lw=0.25, alpha=0.3)
Z = 6                                                       # zoom half-size in cells
i0 = int(np.clip(li - Z, 0, 1500 // 32 - 2 * Z - 1))      # keep the zoom window inside the image
j0 = int(np.clip(lj - Z, 0, 3000 // 32 - 2 * Z - 1))
zr, zc = slice(i0 * 32, (i0 + 2 * Z + 1) * 32), slice(j0 * 32, (j0 + 2 * Z + 1) * 32)
ni, nj = next((li + a, lj + b) for a, b in ((3, -4), (3, 4), (-3, -4), (-3, 4), (4, 0))     # normal cell inside the zoom
              if i0 < li + a < i0 + 2 * Z and j0 < lj + b < j0 + 2 * Z
              and bm[(li + a) * 32 + 16, (lj + b) * 32 + 16] and not lm[(li + a) * 32 + 16, (lj + b) * 32 + 16])
ax.add_patch(Rectangle((zc.start - cs.start, zr.start - rs.start), zc.stop - zc.start, zr.stop - zr.start, fill=False,
                       ec="yellow", lw=1.5))
ax = axs[1]
ax.imshow(gray[zr, zc], cmap="gray", vmin=0, vmax=1)
ax.contour(lm[zr, zc], levels=[0.5], colors="cyan", linewidths=1.2)
grid(ax, zr.start, zr.stop, zc.start, zc.stop, zr.start, zc.start, lw=0.6, alpha=0.6)
cell_box(ax, li, lj, "red", zr.start, zc.start)
cell_box(ax, ni, nj, "deepskyblue", zr.start, zc.start)
ax.set_axis_off()
ax.set_title("2.7 mm cells", fontsize=11)
save(fig, "cls_1_patch.png")

tr = pd.read_csv(ROOT / "manifests/msynth/train.csv")
fig, axs = plt.subplots(2, 4, figsize=(6.4, 3.4))
les = tr[(tr.lesion_present == 1) & (tr.dose_pct == 100) & (tr.lesion_density >= 1.06)].sample(4, random_state=3)
free = tr[(tr.lesion_present == 0) & (tr.dose_pct == 100)].sample(4, random_state=3)
for ax, r in zip(axs[0], les.itertuples()):
    a = mh.acore.load_msynth(r.image)
    b = model.breast(r.image, a)
    rr, cc = eval(r.lesion_rc)
    g = mh._gray(a, b, (1.0, 99.5))
    ax.imshow(g[rr - 128:rr + 128, cc - 128:cc + 128], cmap="gray", vmin=0, vmax=1)
    ax.add_patch(Rectangle((112, 112), 32, 32, fill=False, ec="red", lw=1.5))
for ax, r in zip(axs[1], free.itertuples()):
    a = mh.acore.load_msynth(r.image)
    b = model.breast(r.image, a)
    ys, xs = np.nonzero(binary_erosion(b, iterations=160))
    k = rng.integers(len(ys))
    rr, cc = ys[k], xs[k]
    g = mh._gray(a, b, (1.0, 99.5))
    ax.imshow(g[rr - 128:rr + 128, cc - 128:cc + 128], cmap="gray", vmin=0, vmax=1)
    ax.add_patch(Rectangle((112, 112), 32, 32, fill=False, ec="deepskyblue", lw=1.5))
for ax in axs.ravel():
    ax.set_xticks([]), ax.set_yticks([])
axs[0, 0].set_ylabel("lesion", color="red", fontsize=13)
axs[1, 0].set_ylabel("normal", color="deepskyblue", fontsize=13)
fig.tight_layout()
save(fig, "cls_2_examples.png")

# raw cell scores, training prior 50/50
raw_cells = sig(z)
fig, ax = plt.subplots(figsize=(6, 3.2))
base(ax)
cell = np.kron(raw_cells, np.ones((32, 32)))[:1500, :3000]
cell = np.where(bm, cell, np.nan)[rs, cs]
h = ax.imshow(cell, cmap=CMAP, vmin=0, vmax=1, alpha=0.75 * np.nan_to_num(cell) ** 0.5)
grid(ax, rs.start, rs.stop, cs.start, cs.stop, rs.start, cs.start, lw=0.25, alpha=0.3)
fig.colorbar(h, ax=ax, fraction=0.03, label="score")
save(fig, "cls_3_cells.png")

fig, ax = plt.subplots(figsize=(6, 3.2))
h = overlay(ax, up(raw_cells), plt.Normalize(0, 1))
fig.colorbar(h, ax=ax, fraction=0.03, label="score")
save(fig, "cls_4_smooth.png")

# ---------------------------------------------------------------- 3. test-set pass: ranking + reliability
man = pd.read_csv(ROOT / "manifests/msynth/test_p10.csv")
zl, zb = [], []
for r in man.itertuples():
    a, b, zz, l = load(r.image)
    lab = l if l is not None else np.zeros_like(b)
    rr = np.arange(zz.shape[0]) * 32 + 16
    cc = np.arange(zz.shape[1]) * 32 + 16
    ok = (rr[:, None] < 1500) & (cc[None, :] < 3000)
    R, C = np.meshgrid(np.minimum(rr, 1499), np.minimum(cc, 2999), indexing="ij")
    inb = b[R, C] & ok
    zl += zz[inb & lab[R, C]].tolist()
    zb += zz[inb & ~lab[R, C]].tolist()
zl, zb = np.array(zl), np.array(zb)
from sklearn.metrics import roc_auc_score  # noqa: E402
auc = roc_auc_score(np.r_[np.ones(len(zl)), np.zeros(len(zb))], np.r_[zl, zb])
fig, ax = plt.subplots(figsize=(6, 3.2))
bins = np.linspace(-12, 10, 60)
ax.hist(zb, bins, density=True, alpha=0.6, color="deepskyblue", label=f"normal cells ({len(zb):,})")
ax.hist(zl, bins, density=True, alpha=0.6, color="red", label=f"lesion cells ({len(zl):,})")
ax.set(xlabel="model score (log-odds, training prior 50/50)", ylabel="share of cells (each group sums to 1)", yticks=[])
ax.legend(frameon=False)
ax.text(0.98, 0.62, f"AUROC = {auc:.3f}", transform=ax.transAxes, ha="right")
save(fig, "ranking.pdf")

# pixel reliability within each breast density, pooled vs per-density calibration (test, prevalence 50 %)
DENS = ("fatty", "scattered", "hetero", "dense")
edges = np.r_[0, np.logspace(-4, 0, 17)]
H = {(m, d): np.zeros((3, len(edges) - 1)) for m in ("pooled", "density") for d in DENS}
for r in pd.read_csv(ROOT / "manifests/msynth/test_p50.csv").itertuples():
    a, b, zz, l = load(r.image)
    y = (l if l is not None else np.zeros_like(b))[b].astype(float)
    for mode in ("pooled", "density"):
        p = model.calibrate(zz, "p50", r.breast_density, mode)[b]
        k = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
        H[mode, r.breast_density] += np.stack([np.bincount(k, minlength=len(edges) - 1),
                                               np.bincount(k, weights=p, minlength=len(edges) - 1),
                                               np.bincount(k, weights=y, minlength=len(edges) - 1)])
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True)
for ax, mode, ttl in zip(axs, ("pooled", "density"), ("one curve for all breasts", "one curve per breast density")):
    ax.loglog([1e-4, 1], [1e-4, 1], "k:", lw=1)
    for d in DENS:
        h = H[mode, d]
        ok = h[0] > 1000
        ax.loglog(h[1][ok] / h[0][ok], np.maximum(h[2][ok] / h[0][ok], 1e-4), "o-", ms=3,
                  label=f"{d} (O/E {h[2].sum() / h[1].sum():.2f})")
    ax.set(title=ttl, xlabel="predicted p (pixel)", xlim=(1e-4, 1), ylim=(1e-4, 1))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
axs[0].set_ylabel("observed lesion fraction")
fig.tight_layout()
save(fig, "reliability.pdf")

# ---------------------------------------------------------------- 4. calibration (incremental)
cal = model.cal["views"]["p10"]
xs = np.linspace(-10, 10, 400)
stages = [("training prior 50/50", sig(xs), up(sig(z))),
          ("+ prevalence 10 %", sig(xs + cal["shift"]), up(sig(z + cal["shift"]))),
          ("+ correction fit on calibration set", np.interp(np.log(sig(xs + cal["shift"])) - np.log1p(-sig(xs + cal["shift"])),
                                                            cal["iso_x"], cal["iso_y"]), model.calibrate(z, "p10", mode="pooled"))]
norm = LogNorm(1e-3, 1, clip=True)
for k in range(3):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axs[0]
    for j in range(k + 1):
        ax.plot(xs, np.clip(stages[j][1], 1e-6, 1), lw=2.5 if j == k else 1.2, alpha=1 if j == k else 0.4,
                color=f"C{j}", label=stages[j][0])
    ax.set(yscale="log", ylim=(1e-5, 1.5), xlabel="model score (log-odds)", ylabel="probability shown")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    h = overlay(axs[1], stages[k][2], norm)
    fig.colorbar(h, ax=axs[1], fraction=0.03, label="p(lesion)")
    axs[1].set_title(f"max p = {np.nanmax(np.where(bm, stages[k][2], np.nan)):.2f}", fontsize=10)
    fig.tight_layout()
    save(fig, f"cal_{k + 1}.png")

# step 4: one curve per breast density
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1, 1.6]})
ax = axs[0]
ax.plot(xs, np.clip(stages[2][1], 1e-6, 1), lw=1.2, alpha=0.4, color="C2", label="one curve for all")
for j, d in enumerate(("fatty", "scattered", "hetero", "dense")):
    c = model.params("p10", d)
    L = np.log(sig(xs + c["shift"])) - np.log1p(-sig(xs + c["shift"]))
    q = np.clip(np.interp(L, c["iso_x"], c["iso_y"]), 1e-7, 1 - 1e-7)
    q = sig(np.log(q) - np.log1p(-q) + c["post_shift"])
    ax.plot(xs, np.clip(q, 1e-6, 1), lw=2.5 if d == EXD else 1.6, color=f"C{j + 3}", label=d)
ax.set(yscale="log", ylim=(1e-5, 1.5), xlabel="model score (log-odds)", ylabel="probability shown")
ax.legend(frameon=False, fontsize=8, loc="upper left")
p4 = model.calibrate(z, "p10", EXD)
h = overlay(axs[1], p4, norm)
fig.colorbar(h, ax=axs[1], fraction=0.03, label="p(lesion)")
axs[1].set_title(f"{EXD} breast: max p = {np.nanmax(np.where(bm, p4, np.nan)):.2f}", fontsize=10)
fig.tight_layout()
save(fig, "cal_4.png")

# ---------------------------------------------------------------- 5. prevalence: same image, two views
fig, axs = plt.subplots(1, 2, figsize=(9.5, 2.8))
for ax, v in zip(axs, ("p10", "p50")):
    h = overlay(ax, model.calibrate(z, v, EXD), norm)
    ax.set_title(f"prevalence {int(model.cal['views'][v]['prevalence'] * 100)} %   (max p = "
                 f"{np.where(bm, model.calibrate(z, v, EXD), 0).max():.2f})", fontsize=11)
fig.colorbar(h, ax=axs, fraction=0.02, label="p(lesion)")
save(fig, "baserate.png")


# ---------------------------------------------------------------- 6. top-k places
def top_places(view, k, sep_mm=10.0):
    s = up(sig(z + model.params(view, EXD)["shift"])) * bm
    q = F.avg_pool2d(torch.from_numpy(s).float()[None, None], 8)[0, 0]
    loc = (q == F.max_pool2d(q[None, None], 3, 1, 1)[0, 0]) & (q > 0)
    ii, jj = torch.nonzero(loc, as_tuple=True)
    p = model.calibrate(z, view, EXD)
    out = []
    for t in torch.argsort(q[ii, jj], descending=True).tolist():
        r, c = int(ii[t]) * 8 + 4, int(jj[t]) * 8 + 4
        if all(np.hypot(r - a, c - b) * PX >= sep_mm for _, a, b in out):
            out.append((float(p[r, c]), r, c))
            if len(out) == k:
                break
    return out, p


pl, p = top_places("p10", 3)
fig, ax = plt.subplots(figsize=(6, 3.2))
yy, xx = np.ogrid[rs, cs]
keep = np.zeros(gray[rs, cs].shape, bool)
for _, r, c in pl:
    keep |= (yy - r) ** 2 + (xx - c) ** 2 <= (6 / PX) ** 2
pn = LogNorm(min(q for q, _, _ in pl) / 2, max(q for q, _, _ in pl), clip=True)
overlay(ax, np.where(np.pad(keep, ((rs.start, 1500 - rs.stop), (cs.start, 3000 - cs.stop))), p, np.nan), pn, outline=True)
for n, (q, r, c) in enumerate(pl, 1):
    ax.text(c - cs.start + 55, r - rs.start - 55, str(n), color="red", fontsize=12, fontweight="bold")
ax.set_title("   ".join(f"#{n}  p = {q:.2g}" for n, (q, _, _) in enumerate(pl, 1)), fontsize=11)
save(fig, "topk.png")

DET = ROOT / "experiments/behavior_image_detection/density"     # results with density calibration
T = pd.read_csv(DET / "per_image_features.csv")
T = T[(T.split == "test") & (T.lesion_present == 1)].sort_values("view").drop_duplicates("image")
fig, ax = plt.subplots(figsize=(6, 3.0))
groups = ["fatty", "scattered", "hetero", "dense"]
x = np.arange(len(groups) + 1)
for j, k in enumerate((1, 3, 5)):
    vals = [np.mean(T.place_rank <= k)] + [np.mean(T[T.breast_density == g].place_rank <= k) for g in groups]
    ax.bar(x + (j - 1) * 0.26, vals, 0.26, label=f"top {k}", color=f"C{j}")
ax.set(xticks=x, xticklabels=["all"] + groups, ylim=(0.5, 1.02), ylabel="sensitivity (recall)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
save(fig, "topk_recall.pdf")

# ---------------------------------------------------------------- 7. image-level ROC with operating points
from sklearn.metrics import roc_curve  # noqa: E402
img = pd.read_csv(DET / "per_image.csv")
fig, ax = plt.subplots(figsize=(5.2, 4.2))
for v, col in (("test_p10", "C3"), ("test_p50", "C0")):
    d = img[img.set == v]
    y, P = d.lesion_present.to_numpy(), d.P_platt.to_numpy()
    fpr, tpr, _ = roc_curve(y, P)
    ax.plot(fpr, tpr, color=col, lw=2, label=f"prevalence {v[-2:]} %  (AUROC {roc_auc_score(y, P):.2f})")
    if v == "test_p10":
        for t, mk in ((0.1, "s"), (0.3, "o"), (0.5, "^")):
            f = P >= t
            se, fp = f[y == 1].mean(), f[y == 0].mean()
            ax.plot(fp, se, mk, color="k", ms=7, label=f"P \u2265 {t}: sens. {se:.2f}, spec. {1 - fp:.2f}")
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.set(xlabel="1 \u2212 specificity (false-alarm rate)", ylabel="sensitivity (recall)")
ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "roc.pdf")
print("auroc cells", auc, "top places", pl)
