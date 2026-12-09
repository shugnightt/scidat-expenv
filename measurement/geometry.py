"""PH0 scaling and Levina–Bickel estimates on complete Euclidean point clouds."""
import hashlib

import numpy as np
from pipeline.profiling import span
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist, squareform


def seed_for(seed, *parts):
    material = "\0".join(map(str, (seed, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def windows(length, width, stride):
    if not 0 < stride <= width:
        raise ValueError("TTS requires 0 < stride <= width")
    if length < width:
        return []
    starts = list(range(0, length - width + 1, stride))
    if starts[-1] != length - width:
        starts.append(length - width)
    return [(s, s + width) for s in starts]


class Distances:
    """A capped dense cache or tiled exact distances. Indices always name real tokens."""

    def __init__(self, points, cfg, device="cpu", dense=None):
        self.points = points
        self.tile = cfg["distance_tile"]
        self.limit = cfg["distance_dense_mib"] * 1024**2
        self.device = device
        self.gpu = None
        self.dense = dense
        self.candidate_count = max(16, max(cfg["mle_k"]))
        self.full_neighbours = None
        n = len(points)
        if dense is None and device.startswith("cuda"):
            import torch
            with span("measurement.distances.to_device", device=device, n_points=n):
                self.gpu = torch.as_tensor(points, dtype=torch.float64, device=device)
        if dense is None and 8 * n**2 <= self.limit:
            with span("measurement.distances.dense_build", n_points=n, device=device, tile_size=self.tile):
                self.dense = np.empty((n, n), dtype=np.float64)
                for a in range(0, n, self.tile):
                    for b in range(a, n, self.tile):
                        rows = slice(a, min(n, a + self.tile))
                        cols = slice(b, min(n, b + self.tile))
                        block = self.compute(rows, cols)
                        self.dense[rows, cols] = block
                        if a != b:
                            self.dense[cols, rows] = block.T
                self.dense[np.diag_indices(n)] = 0

    def compute(self, rows, cols):
        if self.gpu is None:
            return cdist(self.points[rows], self.points[cols], metric="euclidean")
        import torch
        # Direct differences also return exact zero for duplicate stored vectors.
        return torch.cdist(self.gpu[rows], self.gpu[cols],
                           compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()

    def block(self, rows, cols):
        if self.dense is None:
            return self.compute(rows, cols)
        return self.dense[np.ix_(rows, cols)]

    def neighbour_indices(self, indices, count):
        """Exact sorted k-NN in a subset. Reuse the complete cloud for MLE."""
        n = len(indices)
        with span("measurement.neighbours.search", k=count, n_points=n, device=self.device) as labels:
            full = n == len(self.points) and np.array_equal(indices, np.arange(n))
            if full and self.full_neighbours is not None:
                d, j = self.full_neighbours
                if d.shape[1] >= count:
                    labels["cache_state"] = "hit"
                    return d[:, :count], j[:, :count]
            labels["cache_state"] = "miss"
            best = np.full((n, count), np.inf)
            neighbours = np.zeros((n, count), dtype=np.intp)
            def merge(rows, cols, block):
                d = np.concatenate((best[rows], block), axis=1)
                j = np.concatenate((neighbours[rows], np.broadcast_to(cols, block.shape)), axis=1)
                take = np.argpartition(d, count-1, axis=1)[:, :count]
                best[rows] = np.take_along_axis(d, take, axis=1)
                neighbours[rows] = np.take_along_axis(j, take, axis=1)
            for a in range(0, n, self.tile):
                rows = np.arange(a, min(n, a + self.tile))
                for b in range(a, n, self.tile):
                    cols = np.arange(b, min(n, b + self.tile))
                    block = self.block(indices[rows], indices[cols])
                    if a == b:
                        np.fill_diagonal(block, np.inf)
                    merge(rows, cols, block)
                    if a != b:
                        merge(cols, rows, block.T)
            order = np.argsort(best, axis=1)
            best = np.take_along_axis(best, order, axis=1)
            neighbours = np.take_along_axis(neighbours, order, axis=1)
            if full:
                self.full_neighbours = best, neighbours
            return best, neighbours

    def nearest(self, count):
        return self.neighbour_indices(np.arange(len(self.points)), count)[0]

    def mst_energy(self, indices, alpha):
        n = len(indices)
        if 8 * n**2 <= self.limit:
            d = self.block(indices, indices)
            # Single linkage merge heights are the edge lengths of the Euclidean MST.
            lengths = linkage(squareform(d, checks=False), method="single")[:, 2]
            return float(np.sum(lengths**alpha))
        # Boruvka with exact k-NN certificates. The first external neighbour in
        # a sorted row is globally nearest outside the current component. If all
        # k are internal, the k-th distance is a lower bound on every external edge.
        lengths, neighbours = self.neighbour_indices(indices, min(self.candidate_count, n-1))
        vertices = np.arange(n)
        labels = np.arange(n)
        energy = 0.0
        while np.any(labels != labels[0]):
            external = labels[neighbours] != labels[:, None]
            first = external.argmax(axis=1)
            known = external.any(axis=1)
            best = np.where(known, lengths[vertices, first], np.inf)
            other = neighbours[vertices, first].copy()
            component_best = np.full(n, np.inf)
            np.minimum.at(component_best, labels, best)
            unresolved = np.flatnonzero(~known & (lengths[:, -1] < component_best[labels]))
            for a in range(0, len(unresolved), self.tile):
                rows = unresolved[a:a+self.tile]
                for b in range(0, n, self.tile):
                    cols = np.arange(b, min(n, b + self.tile))
                    d = self.block(indices[rows], indices[cols])
                    d[labels[rows, None] == labels[cols]] = np.inf
                    update_minimum(rows, cols, d, best, other)
            # First entry per component in (label, distance, source-id) order.
            ordered = np.lexsort((np.arange(n), best, labels))
            selected = ordered[np.r_[True, np.diff(labels[ordered]) != 0]]
            parents = np.arange(n)
            def root(i):
                while parents[i] != i:
                    parents[i] = parents[parents[i]]
                    i = parents[i]
                return i
            for vertex in selected:
                left, right = root(labels[vertex]), root(labels[other[vertex]])
                if left != right:
                    parents[left] = right
                    energy += best[vertex]**alpha
            labels = np.array([root(i) for i in labels])
        return float(energy)


def update_minimum(rows, cols, distances, best, other):
    nearest = np.argmin(distances, axis=1)
    values = distances[np.arange(len(rows)), nearest]
    changed = values < best[rows]
    best[rows[changed]] = values[changed]
    other[rows[changed]] = cols[nearest[changed]]


def phd(distances, cfg, seed, progress=None):
    """OLS on log mean PH0 energy versus log sample size, including the entire cloud."""
    n = len(distances.points)
    minimum = cfg["phd_min_points"]
    sizes = np.unique(np.rint(np.geomspace(minimum, n, cfg["phd_scales"])).astype(int)) if n >= minimum else []
    info = {"n_points": n, "alpha": cfg["phd_alpha"], "seed": seed,
            "scales": [], "value": None, "reason": None}
    if len(sizes) < 3:
        info["reason"] = "insufficient_distinct_phd_scales"
        return info
    rng = np.random.default_rng(seed)
    for index, size in enumerate(sizes):
        energies = []
        repeats = 1 if size == n else cfg["phd_repeats"]
        with span("measurement.phd.scale", scale=index+1, n_scales=len(sizes),
                  sample_size=int(size), repeats=repeats, alpha=cfg["phd_alpha"]):
            for repeat in range(repeats):
                if progress:
                    progress(operation="global_phd", scale=index+1, scales=len(sizes),
                             sample_size=int(size), repeat=repeat+1, repeats=repeats)
                idx = np.arange(n) if size == n else np.sort(rng.choice(n, size, replace=False))
                algorithm = "single_linkage" if 8 * len(idx)**2 <= distances.limit else "boruvka"
                with span("measurement.phd.mst", repeat=repeat+1, mst_algorithm=algorithm,
                          dense_cache=distances.dense is not None, device=distances.device):
                    energies.append(distances.mst_energy(idx, cfg["phd_alpha"]))
        info["scales"].append({"n": int(size), "energies": energies})
    with span("measurement.phd.fit", n_points=n, n_scales=len(sizes)):
        means = np.array([np.mean(s["energies"]) for s in info["scales"]])
        if not np.all(np.isfinite(means) & (means > 0)):
            info["reason"] = "nonpositive_phd_energy"
            return info
        x, y = np.log(sizes), np.log(means)
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (slope*x + intercept)
        info.update(slope=float(slope), log_energy_rmse=float(np.sqrt(np.mean(residual**2))))
        if not np.isfinite(slope) or slope >= 1:
            info["reason"] = "phd_slope_outside_domain"
        else:
            info["value"] = float(cfg["phd_alpha"] / (1.0 - slope))
        return info


def mle(distances, cfg):
    """Levina–Bickel local Eq. (4), average over points and declared neighbour counts."""
    ks = cfg["mle_k"]
    n = len(distances.points)
    info = {"n_points": n, "k": ks, "by_k": [], "value": None, "reason": None}
    available = [k for k in ks if k < n]
    neighbours = distances.nearest(max(available)) if available else None
    duplicates = neighbours is not None and np.any(neighbours[:, 0] <= 0)
    for k in ks:
        value = reason = None
        with span("measurement.mle.aggregate_k", k=k, n_points=n):
            if k >= n:
                reason = "insufficient_mle_neighbours"
            elif duplicates:
                reason = "duplicate_points_in_mle_neighbourhood"
            else:
                inverse = np.mean(np.log(neighbours[:, k-1:k] / neighbours[:, :k-1]), axis=1)
                if np.any(inverse <= 0) or not np.isfinite(inverse).all():
                    reason = "degenerate_mle_neighbourhood"
                else:
                    value = float(np.mean(1.0 / inverse))
            info["by_k"].append({"k": k, "value": value, "reason": reason})
            if reason and not info["reason"]:
                info["reason"] = reason
    if not info["reason"]:
        info["value"] = float(np.mean([row["value"] for row in info["by_k"]]))
    return info


def cosine_shift(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise FloatingPointError("Encoder returned a non-finite vector")
    norm_x, norm_y = np.linalg.norm(x), np.linalg.norm(y)
    if min(norm_x, norm_y) <= 0:
        return None
    # Half the squared distance of unit vectors equals 1 - cosine. This
    # retains small shifts when the cosine would round to one.
    diff = x / norm_x - y / norm_y
    return float(np.clip(np.dot(diff, diff) / 2.0, 0.0, 2.0))
