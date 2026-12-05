"""Plot density-normalized semantic affinity for a DeepStreetSearch text query.

All selected indexed panoramas contribute to the map. Similarity is first
standardized relative to the selected gallery, then averaged within world-map
hexagons. A small neutral prior shrinks low-support hexagons toward zero;
optional one-ring smoothing reduces isolated noisy hexagons without drawing
predictions into unobserved cells.

This is *relative retrieval affinity*, not a geographic probability map.
The map cannot describe places absent from the index.

Notebook usage:
    result = search.score_locations('A mountain road surrounded by forest')
    figure, paths = plot_query_heatmap(
        result['coordinates'], result['scores'], result['query'],
        top_matches=result['matches'], output_dir=Path('outputs/figures/query_heatmaps'))
    display(figure)
    plt.close(figure)
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import TwoSlopeNorm

from tools.plot_dataset_density import land_geometry
from matplotlib.colors import Normalize


def choose_hex_grid(num_locations: int) -> int:
    """Conservative automatic resolutions for 20k / 200k / 1M galleries."""
    if num_locations < 50_000:
        return 90
    if num_locations < 300_000:
        return 140
    return 200


def _smooth_hexagon_means(offsets: np.ndarray, means: np.ndarray,
                          counts: np.ndarray, grid: int, strength: float) -> np.ndarray:
    """Average across *occupied* adjacent hexagons, weighted by local support.

    Matplotlib hexbin uses two offset rectangular lattices. Quantizing their
    centers to half-step integer coordinates lets us inspect the eight nearest
    occupied neighbors without scipy, a geographic raster, or O(H^2) search.
    Empty hexagons never acquire a value from smoothing.
    """
    if strength == 0:
        return means.copy()

    dx = 360.0 / grid
    dy = 180.0 / max(1, grid // 2)
    keys = np.rint(np.column_stack(((offsets[:, 0] + 180) * 2 / dx,
                                    (offsets[:, 1] + 90) * 2 / dy))).astype(np.int64)
    positions = {tuple(key): i for i, key in enumerate(keys)}
    neighbors = ((-2, 0), (2, 0), (0, -2), (0, 2),
                 (-1, -1), (-1, 1), (1, -1), (1, 1))
    result = means.copy()
    for i, (x, y) in enumerate(keys):
        weight = float(counts[i])
        total = weight * means[i]
        for sx, sy in neighbors:
            j = positions.get((x + sx, y + sy))
            if j is None:
                continue
            # A very dense neighbor cannot entirely overwhelm a sparse cell.
            nearby_weight = strength * min(counts[i], counts[j])
            total += nearby_weight * means[j]
            weight += nearby_weight
        result[i] = total / weight
    return result


def hexagon_values(coordinates: np.ndarray, similarities: np.ndarray,
                   grid: int, prior_count: float = 3.0,
                   smoothing: float = 0.25):
    """Aggregate into hexagons and return (offsets, counts, affinity, stats).

    `coordinates` must be (longitude, latitude); standardization is across all
    valid selected-gallery panoramas before any geographic aggregation.
    The neutral prior is applied after smoothing: n / (n + prior_count).
    """
    if grid < 2 or prior_count < 0 or not 0 <= smoothing <= 1:
        raise ValueError("grid >= 2, prior_count >= 0, and smoothing in [0, 1] are required")
    coordinates = np.asarray(coordinates, dtype=np.float64)
    similarities = np.asarray(similarities, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must have shape [N, 2] (longitude, latitude)")
    if similarities.ndim != 1 or len(similarities) != len(coordinates) or not len(similarities):
        raise ValueError("similarities must be nonempty and aligned with coordinates")
    if not np.isfinite(similarities).all():
        raise ValueError("Non-finite similarity score; check model/index before plotting")
    valid = (np.isfinite(coordinates).all(axis=1)
             & (np.abs(coordinates[:, 0]) <= 180)
             & (np.abs(coordinates[:, 1]) <= 90))
    if not valid.any():
        raise ValueError("No valid panorama coordinates in the gallery")
    points, scores = coordinates[valid], similarities[valid]
    mean, std = float(scores.mean()), float(scores.std())
    z = (scores - mean) / std if std > 1e-12 else np.zeros(len(scores))

    # Use the same matplotlib hexbin assignment for counts and scores; neither
    # is subsampled or top-K filtered. Keep this computation off the final axes.
    fig, ax = plt.subplots()
    kwargs = dict(gridsize=(grid, max(1, grid // 2)),
                  extent=(-180, 180, -90, 90), mincnt=1)
    counts_bin = ax.hexbin(points[:, 0], points[:, 1], **kwargs)
    means_bin = ax.hexbin(points[:, 0], points[:, 1], C=z,
                          reduce_C_function=np.mean, **kwargs)
    offsets = np.asarray(means_bin.get_offsets())
    count_offsets = np.asarray(counts_bin.get_offsets())
    if not np.allclose(offsets, count_offsets, rtol=0, atol=1e-8):
        plt.close(fig)
        raise RuntimeError("Hexagon score and count grids are not aligned")
    counts = np.asarray(counts_bin.get_array(), dtype=np.float64)
    means = np.asarray(means_bin.get_array(), dtype=np.float64)
    plt.close(fig)

    smoothed = _smooth_hexagon_means(offsets, means, counts, grid, smoothing)
    affinity = smoothed * counts / (counts + prior_count)
    stats = {"panoramas": len(points), "excluded": int((~valid).sum()),
             "mean": mean, "std": std, "hexagons": len(counts),
             "grid": grid, "min_count": int(counts.min()),
             "max_count": int(counts.max())}
    return offsets, counts, affinity, stats


def plot_query_heatmap(coordinates: np.ndarray, similarities: np.ndarray, query: str,
                       *, top_matches: list[dict] | None = None,
                       grid: int | None = None, prior_count: float = 3.0,
                       smoothing: float = 0.25, show_top_matches: bool = True,
                       land_path: str | Path | None = Path('outputs/grids/ne_10m_land.geojson'),
                       coastline_stride: int = 12,
                       output_dir: str | Path | None = None,
                       file_stem: str | None = None, dpi: int = 250):
    """Return (matplotlib figure, saved paths) for a query-affinity world map.

    Results are shown only where the selected gallery contains panorama data.
    A value of +1 is one gallery-wide panorama-level standard deviation above
    the *global mean*, after per-cell averaging/smoothing/shrinkage. It is not
    a standard error or a statistical significance level.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    if coastline_stride < 1 or dpi < 1:
        raise ValueError("coastline_stride and dpi must be positive")
    if grid is None:
        grid = choose_hex_grid(len(similarities))
    offsets, counts, affinity, stats = hexagon_values(
        coordinates, similarities, grid, prior_count, smoothing)

    # Keep map geometry and typography close to plot_dataset_density.py.
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Latin Modern Roman', 'CMU Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'font.size': 9,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
    })
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    fig.subplots_adjust(left=0.0, right=0.905, bottom=0.0, top=1.0)
    ax.set_facecolor('#f8f8f8')
    land = Path(land_path) if land_path is not None else None
    if land and land.is_file():
        polygons, outlines = land_geometry(land, coastline_stride)
        if polygons:
            ax.add_collection(PolyCollection(polygons, facecolors='#eeeeee',
                                             edgecolors='none', zorder=0))
            ax.add_collection(LineCollection(outlines, colors='#999999',
                                             linewidths=0.32, zorder=3))
    elif land is not None:
        print(f'Note: land boundary not found ({land}); map will omit coastlines')

    # Let matplotlib construct the actual hexagonal polygons, then replace
    # values with the coverage-aware aggregates computed on the identical grid.
    # Supplying occupied centers only ensures we never paint unobserved cells.
    artist = ax.hexbin(offsets[:, 0], offsets[:, 1], C=affinity,
                       gridsize=(grid, max(1, grid // 2)),
                       extent=(-180, 180, -90, 90), mincnt=1,
                       reduce_C_function=np.mean,
                        cmap = plt.get_cmap("YlOrRd").copy(),
                        norm = Normalize(vmin=0.5, vmax=2.0, clip=True),
                       linewidths=0, zorder=2)
    # Verify plotting centers were not remapped to a different set of bins.
    if (len(artist.get_array()) != len(affinity)
            or not np.allclose(artist.get_offsets(), offsets, rtol=0, atol=1e-8)):
        plt.close(fig)
        raise RuntimeError('Plotted hexagons do not match aggregated hexagons')

    if show_top_matches and top_matches:
        match_points = [(row['longitude'], row['latitude']) for row in top_matches
                        if (-180 <= row['longitude'] <= 180
                            and -90 <= row['latitude'] <= 90)]
        if match_points:
            matched = np.asarray(match_points)
            ax.scatter(matched[:, 0], matched[:, 1], s=18, marker='o',
                       facecolors='none', edgecolors="#2BFF00",
                       linewidths=0.7, zorder=4, label='Top retrieved matches')
            ax.legend(loc='lower left', frameon=False, fontsize=8)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(artist, ax=ax, fraction=0.03, pad=0.006)
    cb.set_label('Relative semantic affinity (gallery-normalized)', fontsize=9)
    cb.outline.set_linewidth(0.5)

    saved = []
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if file_stem is None:
            slug = re.sub(r'[^a-z0-9]+', '-', query.lower()).strip('-')[:42] or 'query'
            digest = hashlib.sha1(query.encode('utf-8')).hexdigest()[:10]
            file_stem = f'{slug}-{digest}'
        if Path(file_stem).name != file_stem or file_stem in ('.', '..'):
            plt.close(fig)
            raise ValueError('file_stem must be a filename, not a path')
        for ext in ('png', 'svg'):
            path = directory / f'{file_stem}.{ext}'
            fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0)
            saved.append(path)
    return fig, saved
