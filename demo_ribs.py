import numpy as np
import matplotlib.pyplot as plt

from ribs.archives import CVTArchive
from ribs.emitters import EvolutionStrategyEmitter
from ribs.schedulers import Scheduler


# ============================================================
# 1. 构造 8 个分散在 10D 空间里的峰
# ============================================================

DIM = 10
N_PEAKS = 8
RNG_SEED = 42

rng = np.random.default_rng(RNG_SEED)


def make_peaks(
    n_peaks=8,
    dim=10,
    radius=1.5,
    min_separation=1.0,
):
    """
    在 10D 空间中生成多个彼此分散的峰。

    所有峰距离原点约 radius，
    因此不会出现某个峰天然比其他峰更靠近 x0=0 的情况。
    """
    peaks = []

    while len(peaks) < n_peaks:
        direction = rng.normal(size=dim)
        direction /= np.linalg.norm(direction)

        center = radius * direction

        # 保证峰在 [-1, 1]^10 内，并且不要太靠边
        if np.max(np.abs(center)) > 0.9:
            continue

        # 保证不同峰之间足够远
        if peaks:
            distances = [
                np.linalg.norm(center - p)
                for p in peaks
            ]

            if min(distances) < min_separation:
                continue

        peaks.append(center)

    return np.asarray(peaks)


PEAKS = make_peaks(
    n_peaks=N_PEAKS,
    dim=DIM,
    radius=1.5,
    min_separation=1.0,
)

print("10D peak centers:")
for i, peak in enumerate(PEAKS):
    print(f"peak {i}: {np.round(peak, 3)}")


# ============================================================
# 2. 多峰 objective
# ============================================================

def evaluate(solutions):
    """
    objective:
        到最近一个 peak 的负平方距离。

    每一个 peak 都是 objective = 0 的全局最优解。

    measures:
        直接使用全部 10 个 solution dimensions。
    """

    # solutions:
    #     (batch, 10)
    #
    # PEAKS:
    #     (8, 10)
    #
    # diff:
    #     (batch, 8, 10)

    diff = solutions[:, None, :] - PEAKS[None, :, :]

    dist_sq = np.sum(
        diff ** 2,
        axis=2,
    )

    # 每个 solution 离哪个 peak 最近
    nearest_peak = np.argmin(dist_sq, axis=1)

    # 到最近 peak 的平方距离
    min_dist_sq = np.min(dist_sq, axis=1)

    # 最大 objective = 0
    objectives = -min_dist_sq

    # 所有 10D 都是 measures
    measures = solutions.copy()

    return objectives, measures, nearest_peak


# ============================================================
# 3. 建立 10D CVT archive
# ============================================================

archive = CVTArchive(
    solution_dim=DIM,

    # 整个 10D measure space 用 5000 个 Voronoi cells
    centroids=5000,

    ranges=[(-1.0, 1.0)] * DIM,

    seed=123,
)


# ============================================================
# 4. Evolution Strategy Emitters
# ============================================================

emitters = [
    EvolutionStrategyEmitter(
        archive,

        # 所有 emitter 都从原点出发
        x0=np.zeros(DIM),

        # 注意这里故意比你的 0.1 大
        # 因为我们的 peaks 距离原点约 1.5
        sigma0=0.4,

        lower_bounds=np.full(DIM, -1.0),
        upper_bounds=np.full(DIM, +1.0),

        batch_size=64,

        # 显式写出来，方便实验
        ranker="2imp",
    )
    for _ in range(6)
]


scheduler = Scheduler(
    archive,
    emitters,
)


# ============================================================
# 5. Optimization
# ============================================================

N_ITERS = 1000

for itr in range(N_ITERS):

    solutions = scheduler.ask()

    objectives, measures, _ = evaluate(solutions)

    scheduler.tell(
        objectives,
        measures,
    )

    if itr % 100 == 0:
        elite_obj = archive.data("objective")

        print(
            f"itr={itr:4d} | "
            f"elites={len(archive):4d} | "
            f"best={elite_obj.max():.6f}"
        )


# ============================================================
# 6. 分析最终 archive
# ============================================================

elite_solutions = archive.data("solution")
elite_measures = archive.data("measures")
elite_objectives = archive.data("objective")


print("\n======================================")
print("Final archive")
print("======================================")

print("number of elites:", len(elite_solutions))

print("\nbest objective:")
print(elite_objectives.max())

print("\nmean objective:")
print(elite_objectives.mean())


# ============================================================
# 7. 看每个维度的 diversity
# ============================================================

mins = elite_solutions.min(axis=0)
maxs = elite_solutions.max(axis=0)
ranges = np.ptp(elite_solutions, axis=0)
stds = elite_solutions.std(axis=0)

print("\n10D diversity:")
for i in range(DIM):
    print(
        f"x{i}: "
        f"min={mins[i]: .4f}, "
        f"max={maxs[i]: .4f}, "
        f"range={ranges[i]: .4f}, "
        f"std={stds[i]: .4f}"
    )


# ============================================================
# 8. 看最终 elites 属于哪个 peak basin
# ============================================================

diff = (
    elite_solutions[:, None, :]
    -
    PEAKS[None, :, :]
)

dist_sq = np.sum(diff ** 2, axis=2)

basin = np.argmin(dist_sq, axis=1)


print("\n======================================")
print("Basin distribution")
print("======================================")

for k in range(N_PEAKS):

    mask = basin == k

    print(
        f"peak {k}: "
        f"{np.sum(mask)} elites"
    )


# ============================================================
# 9. 更关键：
#    算法到底有没有真正找到每一个 peak？
# ============================================================

print("\n======================================")
print("Closest elite to each peak")
print("======================================")

for k in range(N_PEAKS):

    distance = np.linalg.norm(
        elite_solutions - PEAKS[k],
        axis=1,
    )

    closest_index = np.argmin(distance)

    print(
        f"\nPeak {k}:"
    )

    print(
        "target:",
        np.round(PEAKS[k], 3),
    )

    print(
        "found :",
        np.round(
            elite_solutions[closest_index],
            3,
        ),
    )

    print(
        "distance:",
        distance[closest_index],
    )

    print(
        "objective:",
        elite_objectives[closest_index],
    )


# ============================================================
# 10. PCA：把 10D archive 投影到 2D
# ============================================================

X = elite_solutions

mean = X.mean(axis=0)

X_centered = X - mean

# PCA via SVD
_, _, Vt = np.linalg.svd(
    X_centered,
    full_matrices=False,
)

components = Vt[:2]

X_2d = X_centered @ components.T

peak_2d = (
    PEAKS - mean
) @ components.T


plt.figure(figsize=(10, 8))

plt.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=basin,
    s=12,
    alpha=0.5,
    cmap="tab10",
)

plt.scatter(
    peak_2d[:, 0],
    peak_2d[:, 1],
    marker="X",
    s=250,
    c=np.arange(N_PEAKS),
    cmap="tab10",
    edgecolors="black",
)

for i in range(N_PEAKS):
    plt.text(
        peak_2d[i, 0],
        peak_2d[i, 1],
        f" peak {i}",
    )

plt.xlabel("PCA dimension 1")
plt.ylabel("PCA dimension 2")
plt.title("10D QD archive projected to 2D")

plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# ============================================================
# 11. 每个 coordinate 的 min / max
# ============================================================

x = np.arange(DIM)

plt.figure(figsize=(10, 6))

plt.plot(
    x,
    mins,
    "o-",
    label="min",
)

plt.plot(
    x,
    maxs,
    "o-",
    label="max",
)

plt.axhline(-1, linestyle="--", alpha=0.4)
plt.axhline(+1, linestyle="--", alpha=0.4)

plt.xticks(x)

plt.xlabel("solution dimension")
plt.ylabel("value")

plt.title("Diversity of each solution dimension")

plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()
plt.show()