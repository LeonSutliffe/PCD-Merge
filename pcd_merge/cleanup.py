"""Optional clean-up applied while merging: overlap de-duplication, noise
removal and removal of moving objects.

Every step only *removes* original points; nothing is resampled, averaged or
moved, so the points that remain keep their exact coordinates and all of their
fields. All steps are off unless asked for.

* **Overlap de-duplication.** Where two or more scans cover the same spot, the
  merged cloud otherwise gets two interleaved copies of each surface (twice the
  points, slightly "fuzzy" walls). Space is split into cells; in every cell
  that more than one scan reaches, only the points of the scan that sampled
  that cell most densely are kept. That is normally the scan whose sensor was
  closest, so it is also the most accurate. Areas seen by one scan only are
  never touched, and the full detail of the best scan is kept everywhere.
* **Noise filter.** Statistical outlier removal per scan: a point is dropped if
  its average distance to its neighbours is far above typical for that scan
  (dust, rain, stray returns). Conservative by default.
* **Moving objects.** A point from scan A is dropped when another scan B looked
  straight *through* that spot (B's laser went past it and hit something
  further away) and B has no point there itself. That is the signature of a
  person or car that was there for A and gone for B. Things that B simply could
  not see because they were hidden behind something are kept, and scans that
  do not reach a spot never count as evidence against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CleanupOptions:
    dedup: bool = False
    dedup_cell: float | None = None  # None = automatic
    denoise: bool = False
    denoise_neighbors: int = 20
    denoise_std_ratio: float = 3.0
    remove_moving: bool = False
    moving_margin: float | None = None  # None = automatic (from the point spacing)

    @property
    def any(self) -> bool:
        return self.dedup or self.denoise or self.remove_moving


@dataclass
class CleanupStats:
    """How many points each step removed, per input cloud."""

    noise: list[int] = field(default_factory=list)
    moving: list[int] = field(default_factory=list)
    duplicate: list[int] = field(default_factory=list)
    dedup_cell: float | None = None
    dedup_origin: np.ndarray | None = None  # corner of the dedup grid (common frame)
    no_sensor_position: list[int] = field(default_factory=list)

    def lines(self, names: list[str]) -> list[str]:
        out = []
        if self.no_sensor_position:
            out.append("Moving objects: no scanner position found for "
                       + ", ".join(names[i] for i in self.no_sensor_position)
                       + " (not a single-position scan?), so it was not used as evidence")
        for label, counts in (("noise points", self.noise),
                              ("points on moving objects", self.moving),
                              ("duplicate points in overlaps", self.duplicate)):
            if counts:
                detail = ", ".join(f"{n}: {c:,}" for n, c in zip(names, counts) if c)
                out.append(f"Removed {sum(counts):,} {label}"
                           + (f" ({detail})" if detail else ""))
        return out


def _xyz(d: np.ndarray) -> np.ndarray:
    return np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float64)


def _o3d_cloud(xyz: np.ndarray):
    import open3d as o3d

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.ascontiguousarray(xyz, dtype=np.float64))
    return pc


def point_spacing(xyz: np.ndarray, sample: int = 20000, seed: int = 0) -> float:
    """Median nearest-neighbour distance, estimated from a random sample."""
    if len(xyz) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), size=min(sample, len(xyz)), replace=False)
    sub = xyz[idx]
    d = np.asarray(_o3d_cloud(sub).compute_nearest_neighbor_distance())
    d = d[d > 0]
    if not len(d):
        return 0.0
    # The sample is sparser than the full cloud; scale back to full density.
    return float(np.median(d) * (len(sub) / len(xyz)) ** (1 / 2))


# --------------------------------------------------------------------------
# Noise


def noise_mask(xyz: np.ndarray, neighbors: int = 20, std_ratio: float = 3.0) -> np.ndarray:
    """True for points to keep (statistical outlier removal)."""
    keep = np.ones(len(xyz), dtype=bool)
    if len(xyz) <= neighbors:
        return keep
    _, idx = _o3d_cloud(xyz).remove_statistical_outlier(nb_neighbors=neighbors,
                                                        std_ratio=std_ratio)
    keep[:] = False
    keep[np.asarray(idx, dtype=np.int64)] = True
    return keep


# --------------------------------------------------------------------------
# Moving objects
#
# Three stages:
#
# 1. Evidence. A point of scan A counts as "gone" when another scan B measured
#    further than it in that direction (its laser went past the spot) and B
#    has no point of its own there. The comparison is made across the surface,
#    not along the beam: on a floor or ceiling seen at a grazing angle a few
#    centimetres of height difference between two scans turn into metres of
#    range difference, so the range difference is scaled by how steeply B's
#    beam meets the surface. Only directions where B actually has a return
#    count, and the angular cells are sized to the point density. In a thinned
#    preview a small distant object can simply be missed by B's sample, so
#    only directions B sampled densely enough to have hit a person-sized
#    object count.
# 2. Objects. The evidence points are grouped into clusters; specks and thin
#    strips (beam streaks along a floor or wall, the typical false alarms) are
#    dropped, as are flat horizontal patches (floor, ceiling, shelves), so
#    only object-sized groups remain.
# 3. Whole objects. Each remaining group is grown over the connected points of
#    the same scan that no other scan confirms, so the parts of a moved object
#    that the other scans could not look through (its far side, the bit
#    against a wall) go with it, while the floor it stood on, which the other
#    scans did see, stays.

_BASE_CELLS = 720 * 180  # 0.5 deg x 1 deg


class _RangeImage:
    """Closest return per (azimuth, elevation) cell, seen from a sensor."""

    def __init__(self, xyz: np.ndarray, origin: np.ndarray, az_step_deg: float | None = None,
                 el_step_deg: float | None = None):
        if az_step_deg is None or el_step_deg is None:
            # About a dozen returns per cell, assuming about half the sphere is
            # covered; never finer than 0.5 x 1 degree.
            k = max(1.0, np.sqrt(_BASE_CELLS * 6.0 / max(len(xyz), 1)))
            az_step_deg, el_step_deg = 0.5 * k, 1.0 * k
        self.origin = np.asarray(origin, dtype=np.float64)
        self.az_n = max(1, int(round(360 / az_step_deg)))
        self.el_n = max(1, int(round(180 / el_step_deg)))
        self.az_step = 2 * np.pi / self.az_n
        self.el_step = np.pi / self.el_n
        r, ia, ie = self._project(xyz)
        img = np.full((self.el_n, self.az_n), np.inf)
        np.minimum.at(img, (ie, ia), r)
        self.raw = img
        # Returns per cell, averaged with the neighbours: how densely this
        # sensor sampled each direction.
        cnt = np.zeros((self.el_n, self.az_n))
        np.add.at(cnt, (ie, ia), 1.0)
        pad = np.pad(cnt, ((1, 1), (0, 0)))
        self.density = sum(np.roll(pad, da, axis=1)[1 + de: 1 + de + self.el_n]
                           for de in (-1, 0, 1) for da in (-1, 0, 1)) / 9.0
        # Take the minimum over neighbouring cells as well: a point only counts
        # as "seen through" if the scan saw past it in all directions around it.
        out = img.copy()
        for de in (-1, 0, 1):
            shifted_e = np.full_like(img, np.inf)
            if de < 0:
                shifted_e[:de] = img[-de:]
            elif de > 0:
                shifted_e[de:] = img[:-de]
            else:
                shifted_e = img
            for da in (-1, 0, 1):
                out = np.minimum(out, np.roll(shifted_e, da, axis=1))
        self.img = out
        self.max_range = float(r.max()) if len(r) else 0.0

    def _project(self, xyz):
        v = xyz - self.origin
        r = np.linalg.norm(v, axis=1)
        az = np.arctan2(v[:, 1], v[:, 0])
        el = np.arcsin(np.clip(v[:, 2] / np.maximum(r, 1e-12), -1, 1))
        ia = np.floor((az + np.pi) / self.az_step).astype(np.int64) % self.az_n
        ie = np.clip(np.floor((el + np.pi / 2) / self.el_step).astype(np.int64), 0, self.el_n - 1)
        return r, ia, ie

    def beyond(self, xyz: np.ndarray) -> np.ndarray:
        """How much further this sensor measured than each point, in the
        point's direction and every neighbouring one (<= 0: not seen past;
        also 0 where the sensor has no return in that very direction)."""
        r, ia, ie = self._project(xyz)
        out = self.img[ie, ia] - r
        out[~np.isfinite(self.raw[ie, ia]) | (r >= self.max_range)] = 0.0
        return np.where(np.isfinite(out), out, 0.0)

    def expected_hits(self, xyz: np.ndarray, size: float) -> np.ndarray:
        """About how many returns this sensor would have put on a ``size``
        wide object at each point, had it been there. In a thinned preview a
        small, distant object may get none even though the full scan saw it,
        and then its absence says nothing."""
        r, ia, ie = self._project(xyz)
        el = (ie + 0.5) * self.el_step - np.pi / 2
        cell_sr = self.az_step * self.el_step * np.maximum(np.cos(el), 1e-3)
        return self.density[ie, ia] * (size / np.maximum(r, 1e-6)) ** 2 / cell_sr

    def seen_through(self, xyz: np.ndarray, margin: float) -> np.ndarray:
        """True where this sensor measured further than the point in every
        neighbouring direction, so its beams passed through that spot."""
        r = np.linalg.norm(xyz - self.origin, axis=1)
        return self.beyond(xyz) > margin + 0.02 * r


def plausible_origin(xyz: np.ndarray, origin: np.ndarray, sectors: int = 36) -> bool:
    """Does the scan look like it was taken from ``origin``?

    A single-position LiDAR scan surrounds its sensor. Clouds that were already
    moved into a site or map frame, or built from a moving sensor, usually
    don't surround their PCD VIEWPOINT, and then the "seen through" test would
    be meaningless, so such a cloud is not used as evidence.
    """
    if len(xyz) < 100:
        return False
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    if np.any(origin[:2] < lo[:2]) or np.any(origin[:2] > hi[:2]):
        return False
    v = xyz[:, :2] - origin[:2]
    az = np.arctan2(v[:, 1], v[:, 0])
    hist = np.bincount(((az + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors,
                       minlength=sectors)
    return (hist > 0.002 * len(xyz)).mean() >= 0.5


def _voxel_keys(xyz: np.ndarray, cell: float) -> np.ndarray:
    """One int64 per point naming its cell (21 bits per axis)."""
    q = np.floor(xyz / cell).astype(np.int64) + (1 << 20)
    q = np.clip(q, 0, (1 << 21) - 1)
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def _local_normals(xyz: np.ndarray, query: np.ndarray, cell: float):
    """Surface normal at each ``query`` point from the points of ``xyz`` in its
    cell (principal axes), and whether that patch is flat. Points in cells
    that are too sparse or not flat get no normal (NaN)."""
    normals = np.full((len(query), 3), np.nan)
    if not len(query) or not len(xyz):
        return normals
    # Two staggered grids, so a point near a cell border still gets a full patch.
    for shift in (0.0, 0.5):
        todo = np.flatnonzero(np.isnan(normals[:, 0]))
        if not len(todo):
            break
        off = shift * cell
        qk = _voxel_keys(query[todo] + off, cell)
        wanted = np.unique(qk)
        xk = _voxel_keys(xyz + off, cell)
        sel = np.isin(xk, wanted)
        if not sel.any():
            continue
        pk, inv = np.unique(xk[sel], return_inverse=True)
        p = xyz[sel]
        cnt = np.bincount(inv).astype(np.float64)
        mean = np.stack([np.bincount(inv, p[:, i]) for i in range(3)], 1) / cnt[:, None]
        d = p - mean[inv]
        cov = np.empty((len(pk), 3, 3))
        for i in range(3):
            for j in range(i, 3):
                cov[:, i, j] = cov[:, j, i] = np.bincount(inv, d[:, i] * d[:, j]) / cnt
        w, v = np.linalg.eigh(cov)
        flat = (cnt >= 6) & (w[:, 0] < 0.05 * np.maximum(w[:, 1], 1e-12))
        nrm = v[:, :, 0]
        pos = np.searchsorted(pk, qk)
        pos = np.clip(pos, 0, len(pk) - 1)
        hit = (pk[pos] == qk) & flat[pos]
        normals[todo[hit]] = nrm[pos[hit]]
    return normals


def _gone_evidence(a_xyz: np.ndarray, image: _RangeImage, b_xyz: np.ndarray, b_tree,
                   margin: float, normal_cell: float) -> np.ndarray:
    """Indices of points of A that sensor B saw through and has no point near."""
    beyond = image.beyond(a_xyz)
    r = np.linalg.norm(a_xyz - image.origin, axis=1)
    cand = np.flatnonzero(beyond > margin + 0.02 * r)
    # Only where B sampled densely enough to have seen a person-sized object.
    cand = cand[image.expected_hits(a_xyz[cand], 0.5) >= 4.0]
    if not len(cand):
        return cand
    # Measure the difference across the surface: on a flat patch, B's beam
    # ends ``beyond * |cos(incidence)|`` away from A's surface.
    nrm = _local_normals(a_xyz, a_xyz[cand], normal_cell)
    u = a_xyz[cand] - image.origin
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    cosi = np.abs(np.einsum("ij,ij->i", u, np.nan_to_num(nrm)))
    across = np.where(np.isnan(nrm[:, 0]), beyond[cand], beyond[cand] * cosi)
    cand = cand[across > margin + 0.02 * r[cand]]
    if not len(cand):
        return cand
    # Only if B has no point of its own there either.
    d = np.asarray(_o3d_cloud(a_xyz[cand]).compute_point_cloud_distance(b_tree))
    return cand[d > margin]


def _clusters(xyz: np.ndarray, cell: float) -> np.ndarray:
    """Connected groups of points: cells of size ``cell`` that touch, also
    diagonally, belong to one group. Returns a group number per point."""
    if not len(xyz):
        return np.zeros(0, dtype=np.int64)
    keys = _voxel_keys(xyz, cell)
    uk, inv = np.unique(keys, return_inverse=True)
    # Pairs of occupied neighbouring cells (half of the 26 offsets suffice).
    pairs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                nk = uk + (dx << 42) + (dy << 21) + dz
                pos = np.clip(np.searchsorted(uk, nk), 0, len(uk) - 1)
                src = np.flatnonzero(uk[pos] == nk)
                pairs.append((src, pos[src]))
    a = np.concatenate([p[0] for p in pairs]) if pairs else np.zeros(0, np.int64)
    b = np.concatenate([p[1] for p in pairs]) if pairs else np.zeros(0, np.int64)
    # Spread the smallest label over the pairs until nothing changes, with
    # pointer jumping so long chains converge quickly.
    lab = np.arange(len(uk))
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    _, lab = np.unique(lab, return_inverse=True)
    return lab[inv]


def _object_like(xyz: np.ndarray, labels: np.ndarray, cell: float, min_points: int) -> np.ndarray:
    """Which groups look like an object rather than a false alarm: enough
    points over more than one cell, some height (a flat horizontal patch is
    floor, ceiling or a shelf seen at a grazing angle, not something that
    moved), and not a thin line (a streak along one laser beam)."""
    n = labels.max() + 1 if len(labels) else 0
    ok = np.zeros(n, dtype=bool)
    cnt = np.bincount(labels, minlength=n)
    pairs = np.unique(np.stack([labels, _voxel_keys(xyz, cell)], 1), axis=0)
    cells = np.bincount(pairs[:, 0], minlength=n)
    for g in np.flatnonzero((cnt >= min_points) & (cells >= 2)):
        p = xyz[labels == g]
        lo, hi = np.percentile(p[:, 2], [10, 90])
        if hi - lo < 0.15:
            continue
        w = np.linalg.eigvalsh(np.cov(p.T))
        # Middle spread: a streak along one direction has almost none.
        ok[g] = np.sqrt(max(w[1], 0.0)) > min(0.25 * cell, 0.06)
    return ok


def moving_mask(parts_xyz: list[np.ndarray], origins: list[np.ndarray],
                margin: float, progress=None, skipped: list[int] | None = None,
                grow: float = 1.0) -> list[np.ndarray]:
    """For each cloud, True for points to keep (see the notes above).

    Indices of clouds whose sensor position is not plausible are appended to
    ``skipped``; they are still checked against the others, but never used as
    evidence. ``grow`` is how far (metres) a detected object may be extended
    over points that no other scan confirms."""
    keeps = [np.ones(len(x), dtype=bool) for x in parts_xyz]
    n = len(parts_xyz)
    if n < 2:
        return keeps
    images = []
    for i, (x, o) in enumerate(zip(parts_xyz, origins)):
        if plausible_origin(x, o):
            images.append(_RangeImage(x, o))
        else:
            images.append(None)
            if skipped is not None:
                skipped.append(i)
    trees = [None] * n

    def tree(b):
        if trees[b] is None:
            trees[b] = _o3d_cloud(parts_xyz[b])
        return trees[b]

    # Cells for the surface normals and for grouping: a few point spacings,
    # so a patch holds enough points, but small next to a person.
    cell = max(2.0 * margin, 0.15)
    for a in range(n):
        if progress:
            progress(a / n)
        xa = parts_xyz[a]
        if not len(xa):
            continue
        gone = np.zeros(len(xa), dtype=bool)
        for b in range(n):
            if a == b or images[b] is None or not len(parts_xyz[b]):
                continue
            gone[_gone_evidence(xa, images[b], parts_xyz[b], tree(b), margin, cell)] = True
        seeds = np.flatnonzero(gone)
        if not len(seeds):
            continue
        lab = _clusters(xa[seeds], cell)
        ok = _object_like(xa[seeds], lab, cell, min_points=5)
        seeds = seeds[ok[lab]]
        if not len(seeds) or grow <= 0:
            keeps[a][seeds] = False
            continue
        # Grow each object over nearby points of A that no other scan has a
        # point next to (its sides the others couldn't see through).
        reach = int(np.ceil(grow / cell))
        q = np.floor(xa / cell).astype(np.int64)
        lo = np.floor(xa[seeds] / cell).astype(np.int64).min(axis=0) - reach
        hi = np.floor(xa[seeds] / cell).astype(np.int64).max(axis=0) + reach
        box = np.all((q >= lo) & (q <= hi), axis=1)
        idx = np.flatnonzero(box & ~gone)
        if len(idx):
            # Within ``grow`` of a detected point.
            ref = _o3d_cloud(xa[seeds])
            d = np.asarray(_o3d_cloud(xa[idx]).compute_point_cloud_distance(ref))
            idx = idx[d <= grow]
        if len(idx):
            static = np.zeros(len(idx), dtype=bool)
            for b in range(n):
                if b == a or not len(parts_xyz[b]):
                    continue
                todo = np.flatnonzero(~static)
                if not len(todo):
                    break
                d = np.asarray(_o3d_cloud(xa[idx[todo]]).compute_point_cloud_distance(tree(b)))
                static[todo[d <= margin]] = True
            idx = idx[~static]
        both = np.r_[seeds, idx]
        lab = _clusters(xa[both], cell)
        hit = np.unique(lab[: len(seeds)])
        keeps[a][both[np.isin(lab, hit)]] = False
    return keeps


# --------------------------------------------------------------------------
# Overlap de-duplication


def dedup_mask(parts_xyz: list[np.ndarray], cell: float,
               weights: list[float] | None = None) -> list[np.ndarray]:
    """For each cloud, True for points to keep: in cells reached by several
    clouds, keep only the cloud with the most points in that cell.

    ``weights`` multiplies each cloud's counts; the preview uses it to stand
    in for the full clouds when it works on random subsets of different sizes."""
    sizes = [len(x) for x in parts_xyz]
    if len(parts_xyz) < 2 or sum(sizes) == 0:
        return [np.ones(s, dtype=bool) for s in sizes]
    xyz = np.concatenate([x for x in parts_xyz if len(x)])
    src = np.repeat(np.arange(len(parts_xyz), dtype=np.int64), sizes)
    ijk = np.floor((xyz - xyz.min(axis=0)) / cell).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    if np.prod(dims.astype(np.float64)) < 2 ** 62:
        key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        _, voxel = np.unique(key, return_inverse=True)
    else:
        _, voxel = np.unique(ijk, axis=0, return_inverse=True)
    voxel = voxel.ravel()
    # Count points per (voxel, source) and pick the source with most points.
    n_src = len(parts_xyz)
    pair = voxel * n_src + src
    upair, inv, counts = np.unique(pair, return_inverse=True, return_counts=True)
    pv, ps = upair // n_src, upair % n_src
    if weights is not None:
        counts = counts * np.asarray(weights, dtype=np.float64)[ps]
    # Sort by voxel, then count descending, then source ascending -> first per voxel wins.
    order = np.lexsort((ps, -counts, pv))
    first = np.ones(len(order), dtype=bool)
    first[1:] = pv[order][1:] != pv[order][:-1]
    winner_pair = np.zeros(len(upair), dtype=bool)
    winner_pair[order[first]] = True
    keep = winner_pair[inv.ravel()]
    return np.split(keep, np.cumsum(sizes)[:-1])


# --------------------------------------------------------------------------


def auto_dedup_cell(parts_xyz: list[np.ndarray]) -> float:
    """A cell several times the typical point spacing, so that two scans of the
    same surface land in the same cells, but small enough that a different
    scan can win on either side of a corner or an occlusion edge."""
    spacings = [point_spacing(x) for x in parts_xyz if len(x) > 1]
    s = max(spacings) if spacings else 0.0
    return max(4.0 * s, 1e-6) if s > 0 else 0.05


# why a point is removed (``clean_masks(why=...)``)
KEPT, NOISE, MOVING, DUPLICATE = 0, 1, 2, 3


def clean_masks(xyz: list[np.ndarray], origins: list[np.ndarray], opts: CleanupOptions,
                progress=None, weights: list[float] | None = None, why: list | None = None,
                ) -> tuple[list[np.ndarray], CleanupStats]:
    """Which points the chosen steps would remove, without removing them.

    ``xyz`` are the clouds' coordinates in the common frame and ``origins``
    the scanner positions in that frame. Returns, per cloud, True for points
    that are kept, plus the counts. ``weights`` is passed to :func:`dedup_mask`.
    If ``why`` is a list, it is filled with one uint8 array per cloud saying
    which step removed each point (:data:`NOISE`, :data:`MOVING`,
    :data:`DUPLICATE`; :data:`KEPT` for the rest).
    """
    stats = CleanupStats()
    n = len(xyz)
    several = n > 1
    steps = [s for s, on in (("noise", opts.denoise), ("moving", opts.remove_moving and several),
                             ("dedup", opts.dedup and several)) if on]

    def report(msg, frac, step):
        if progress:
            progress(msg, (steps.index(step) + frac) / len(steps))

    keep = [np.ones(len(x), dtype=bool) for x in xyz]
    reason = [np.zeros(len(x), dtype=np.uint8) for x in xyz]
    if why is not None:
        why[:] = reason
    # Indices (into the original arrays) of the points still in play.
    alive = [np.arange(len(x)) for x in xyz]

    def drop(masks, code):
        removed = []
        for i, m in enumerate(masks):
            gone = alive[i][~m]
            keep[i][gone] = False
            reason[i][gone] = code
            alive[i] = alive[i][m]
            removed.append(len(gone))
        return removed

    def cur():
        return [x[a] for x, a in zip(xyz, alive)]

    if opts.denoise:
        masks = []
        for i, x in enumerate(cur()):
            report(f"Removing noise ({i + 1}/{n})", i / n, "noise")
            masks.append(noise_mask(x, opts.denoise_neighbors, opts.denoise_std_ratio))
        stats.noise = drop(masks, NOISE)

    if opts.remove_moving and several:
        pts = cur()
        margin = opts.moving_margin
        if margin is None:
            s = max((point_spacing(x) for x in pts if len(x) > 1), default=0.0)
            margin = max(5.0 * s, 0.1) if s > 0 else 0.3
        masks = moving_mask(pts, [np.asarray(o, float) for o in origins], margin,
                            lambda f: report("Removing moving objects", f, "moving"),
                            skipped=stats.no_sensor_position)
        stats.moving = drop(masks, MOVING)

    if opts.dedup and several:
        report("Removing duplicate points in overlaps", 0.0, "dedup")
        pts = cur()
        cell = opts.dedup_cell or auto_dedup_cell(pts)
        stats.dedup_cell = cell
        nonempty = [x for x in pts if len(x)]
        stats.dedup_origin = np.concatenate(nonempty).min(axis=0) if nonempty else None
        stats.duplicate = drop(dedup_mask(pts, cell, weights), DUPLICATE)

    return keep, stats


def clean(parts: list[np.ndarray], origins: list[np.ndarray], opts: CleanupOptions,
          progress=None) -> tuple[list[np.ndarray], CleanupStats]:
    """Apply the chosen steps to already-transformed clouds (structured arrays
    in the common frame). ``origins`` are the sensor positions in that frame.
    """
    keep, stats = clean_masks([_xyz(p) for p in parts], origins, opts, progress)
    return [p[k] for p, k in zip(parts, keep)], stats
