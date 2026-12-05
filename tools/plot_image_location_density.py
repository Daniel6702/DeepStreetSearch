"""Render an image-to-location geographic-head distribution on its *actual* grid cells.

All fine-grid probabilities are used. Density mode divides probability mass
by cell surface area. A logarithmic color scale, like the dataset-density plot,
displays the complete range of values without thresholding or percentile
saturation. Zero-probability covered cells are pale yellow; uncovered areas
are gray. Antimeridian-crossing polygons are split to avoid painting the map.

The output contains only the map and its colorbar, with no titles, footers,
or panorama-count annotations. Exports are tightly cropped PNG and SVG.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection, PolyCollection
from matplotlib.colors import FuncNorm
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from pyproj import Geod
from shapely.affinity import translate
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.validation import make_valid

from tools.plot_dataset_density import land_geometry


_GEOD = Geod(ellps="WGS84")


def _parts(geometry):
    """Yield polygons from a grid cell, including multipolygon components."""
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for subgeometry in geometry.geoms:
            yield from _parts(subgeometry)
    elif geometry.geom_type in {"LineString", "MultiLineString", "Point", "MultiPoint"}:
        # Polygon clipping at the antimeridian can return boundary lines.
        return
    else:
        raise ValueError(f"Unexpected geographic cell geometry: {geometry.geom_type}")


def cell_areas_km2(cells) -> np.ndarray:
    """Cell surface areas in km², preferably from the original equal-area grid.

    The inference class saves projected areas before converting polygons to
    lon/lat. This avoids the zero/incorrect geodesic ring areas that can occur
    for cells at the antimeridian or with complex boundaries. The geodesic
    calculation remains a fallback for callers providing bare polygons.
    """
    if hasattr(cells, "columns") and "area_km2" in cells.columns:
        areas = np.asarray(cells["area_km2"], dtype=np.float64).copy()
    else:
        areas = np.full(len(cells), np.nan, dtype=np.float64)

    # Some cells have zero area in the stored projection, often because the
    # polygon crosses the date line or contains a self-intersection. Measure
    # their *repaired, seam-split* polygons rather than suppressing the scores.
    for index in np.flatnonzero(~np.isfinite(areas) | (areas <= 0)):
        geometry = cells.geometry.iloc[index] if hasattr(cells.geometry, "iloc") else cells.geometry[index]
        area = sum(abs(_GEOD.geometry_area_perimeter(part)[0]) for part in _map_parts(geometry)) / 1e6
        if np.isfinite(area) and area > 0:
            areas[index] = area

    # Truly degenerate, non-polygonal cells have no defined density.
    return np.where(np.isfinite(areas) & (areas > 0), areas, np.nan)


def relative_location_values(cells, probabilities: np.ndarray,
                             mode: str = "density") -> np.ndarray:
    """Return values relative to the maximum cell value, within [0, 1].

    `density`: P(cell) / area(cell), suitable for unequal-size grid cells.
    `mass`: P(cell), matching the geo-head cell ranking directly.
    This step does not discard any predicted probability. All covered cells
    are rendered, including cells whose probabilities round to zero.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or len(probs) != len(cells):
        raise ValueError("Expected one probability per fine-grid cell")
    if not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("Geographic probabilities must be finite and nonnegative")
    if not np.isclose(probs.sum(), 1.0, atol=1e-5, rtol=1e-5):
        raise ValueError("Geographic probabilities must sum to one (softmax output)")
    if mode == "density":
        areas = cell_areas_km2(cells)
        usable = np.isfinite(areas) & (areas > 0)
        if not usable.any():
            raise ValueError("No cells have a usable surface area; select cell probability mass mode")
        if not usable.all():
            warnings.warn(
                f"{int((~usable).sum())} cells have undefined area and will be neutral in density mode; "
                "use cell probability mass mode to show their predicted probabilities",
                RuntimeWarning, stacklevel=2,
            )
        values = np.divide(probs, areas, out=np.zeros_like(probs), where=usable)
    elif mode == "mass":
        values = probs
    else:
        raise ValueError("mode must be 'density' or 'mass'")
    maximum = values.max()
    if maximum <= 0:
        raise ValueError("No positive probability in geographic head output")
    return values / maximum


def log_color_scale(relative_values: np.ndarray, gamma: float = 1.0):
    """Map ALL relative cell values to a continuous logarithmic color gradient.

    No top-K selection, percentile ceiling, or hard threshold is applied.
    Positive values remain strictly ordered. Exact zeros use the lowest color
    rather than becoming transparent (which would wrongly imply no coverage).
    """
    values = np.asarray(relative_values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Relative values must be a finite nonnegative vector")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    positive = values[values > 0]
    if not len(positive):
        raise ValueError("No nonzero geographic predictions to color")

    lower = float(positive.min())
    upper = float(positive.max())
    if lower == upper:
        # One distinct positive value: show zero cells in yellow and the
        # positive cells in red; if uniform, don't invent spatial contrast.
        if np.any(values == 0):
            lower = max(float(np.nextafter(lower, 0)), lower / 10)
        else:
            upper = upper * 10
    # Subtract logarithms rather than dividing extremes; a probability ratio
    # may overflow even though both probability values are finite.
    log_lower = np.log(lower)
    log_range = np.log(upper) - log_lower

    def forward(x):
        x = np.ma.asarray(x)
        fraction = (np.log(np.maximum(x, lower)) - log_lower) / log_range
        return np.power(np.clip(fraction, 0, 1), gamma)

    def inverse(y):
        y = np.ma.asarray(y)
        return np.exp(log_lower + log_range * np.power(np.clip(y, 0, 1), 1 / gamma))

    # FuncNorm preserves the original value domain on the colorbar. Gamma
    # adjusts contrast in *log space*, not which grid cells get drawn.
    normalized = FuncNorm((forward, inverse), vmin=lower, vmax=upper, clip=True)
    displayed = np.maximum(values, lower)
    return displayed, normalized


def _map_parts(geometry):
    """Return every drawable polygon, including invalid cells at the dateline.

    Some .aggrid cells become self-intersecting when transformed to WGS84.
    Such geometries cannot safely be passed to GEOS intersection: first
    unwrap longitude, then repair the *unwrapped* geometry, and only then
    clip at the antimeridian. Repairing before unwrapping would interpret
    a short seam-crossing cell as a large polygon across the world.
    """
    for polygon in _parts(geometry):
        rings = [polygon.exterior, *polygon.interiors]
        crosses_seam = any(
            np.any(np.abs(np.diff(np.asarray(ring.coords, dtype=float)[:, 0])) > 180)
            for ring in rings
        )
        if not crosses_seam:
            # Invalid polygons can also occur away from the date line.
            repaired = make_valid(polygon) if not polygon.is_valid else polygon
            for part in _parts(repaired):
                if part.area > 0:
                    yield part
            continue

        def unwrap_ring(ring, reference=None):
            points = np.asarray(ring.coords, dtype=float).copy()
            points[:, 0] = np.rad2deg(np.unwrap(np.deg2rad(points[:, 0])))
            if reference is not None:
                points[:, 0] += 360 * round((reference - points[:, 0].mean()) / 360)
            return points

        outer = unwrap_ring(polygon.exterior)
        midpoint = outer[:, 0].mean()
        holes = [unwrap_ring(ring, midpoint) for ring in polygon.interiors]
        unwrapped = Polygon(outer, holes)

        # Invalid / self-intersecting polygons cause GEOS "side location
        # conflict" in intersection(). make_valid may return multiple valid
        # polygons, all of which belong to the original probability cell.
        if not unwrapped.is_valid:
            unwrapped = make_valid(unwrapped)

        for valid_part in _parts(unwrapped):
            if valid_part.area <= 0:
                continue
            left, _, right, _ = valid_part.bounds
            first = int(np.floor((left + 180) / 360))
            last = int(np.floor((right + 180) / 360))
            for index in range(first, last + 1):
                clipped = valid_part.intersection(box(-180 + 360 * index, -90,
                                                      180 + 360 * index, 90))
                for part in _parts(clipped):
                    if part.area > 0:
                        yield translate(part, xoff=-360 * index)


def _ring_path(ring) -> MplPath:
    points = np.asarray(ring.coords, dtype=float)
    codes = np.full(len(points), MplPath.LINETO, dtype=np.uint8)
    codes[0] = MplPath.MOVETO
    codes[-1] = MplPath.CLOSEPOLY
    return MplPath(points, codes)


def _geometry_patch(polygon: Polygon) -> PathPatch:
    """Preserve holes with oppositely wound polygon rings."""
    polygon = orient(polygon, sign=1.0)
    rings = [_ring_path(polygon.exterior)]
    rings.extend(_ring_path(interior) for interior in polygon.interiors)
    path = MplPath.make_compound_path(*rings)
    return PathPatch(path)


def plot_image_location_density(cells, probabilities: np.ndarray, *,
                                mode: str = "density", threshold: float = 0.02,
                                gamma: float = 2.0,
                                land_path: str | Path | None = Path("outputs/grids/ne_10m_land.geojson"),
                                coastline_stride: int = 12,
                                output_dir: str | Path | None = None,
                                file_stem: str = "image_location_density",
                                dpi: int = 250):
    """Return (figure, saved paths) for a dense, index-free geo-head map.

    All grid cells are rendered and colored according to their probability.
    `gamma` adjusts contrast in logarithmic space without discarding tiles.
    `threshold` remains accepted for compatibility with earlier notebooks,
    but it is intentionally NOT used to flatten or suppress low values.
    Gray is reserved for places outside the geographic grid.
    """
    if not 0 <= threshold < 1:
        raise ValueError("threshold must lie in [0, 1)")
    if gamma <= 0 or coastline_stride < 1 or dpi < 1:
        raise ValueError("gamma, coastline_stride and dpi must be positive")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", file_stem) or file_stem in {".", ".."}:
        raise ValueError("file_stem must be a simple filename, not a path")

    # Use the full range of predicted values. A percentile scale caps the
    # strongest cells and can make the map look like top-K plus uniform yellow;
    # a linear scale similarly flattens the small probabilities.
    values, norm = log_color_scale(relative_location_values(cells, probabilities, mode), gamma)
    patches, patch_values = [], []
    for geometry, value in zip(cells.geometry, values):
        for polygon in _map_parts(geometry):
            patches.append(_geometry_patch(polygon))
            patch_values.append(float(value))
    if not patches:
        raise ValueError("Grid contains no plottable polygons")
    # Detect projection mismatches before exporting an apparently empty map.
    if not any((-180 < polygon.bounds[2] and polygon.bounds[0] < 180
                and -90 < polygon.bounds[3] and polygon.bounds[1] < 90)
               for geometry in cells.geometry for polygon in _parts(geometry)):
        raise ValueError("No grid polygons overlap the longitude/latitude map; check grid CRS")

    with plt.rc_context({
        "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 9,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    }):
        fig, ax = plt.subplots(figsize=(12.4, 6.0))
        fig.subplots_adjust(left=0, right=0.92, bottom=0, top=1)
        ax.set_facecolor("#f8f8f8")

        land = Path(land_path) if land_path is not None else None
        if land is not None and land.is_file():
            polygons, outlines = land_geometry(land, coastline_stride)
            if polygons:
                ax.add_collection(PolyCollection(polygons, facecolors="#eeeeee",
                                                 edgecolors="none", zorder=0))
                ax.add_collection(LineCollection(outlines, colors="#999999",
                                                 linewidths=0.32, zorder=3))
        elif land is not None:
            print(f"Note: coastline file not found: {land}")

        # Draw every grid cell, including exact zero-probability cells. The
        # colors retain the score ordering across the entire dynamic range.
        artist = PatchCollection(
            patches, cmap=plt.get_cmap("YlOrRd"), norm=norm,
            edgecolor="none", linewidth=0, antialiased=False, zorder=2,
        )
        artist.set_array(np.asarray(patch_values, dtype=np.float64))
        ax.add_collection(artist)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Explicitly align the colorbar with the final, aspect-corrected map
        # rectangle. fig.colorbar(..., ax=ax) can leave the bar taller because
        # the map is subsequently shrunk to its 2:1 geographic aspect ratio.
        ax.apply_aspect()
        map_bounds = ax.get_position()
        bar_axes = fig.add_axes([map_bounds.x1 + 0.006, map_bounds.y0,
                                 0.025, map_bounds.height])
        bar = fig.colorbar(artist, cax=bar_axes)
        bar.set_label("Relative probability density (log scale)" if mode == "density"
                      else "Relative cell probability (log scale)", fontsize=11)
        # Show relative color-intensity endpoints, not raw probability values.
        bar.set_ticks([norm.vmin, norm.vmax])
        bar.set_ticklabels(["0", "1"])
        bar.outline.set_linewidth(0.5)
        saved = []
        if output_dir is not None:
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            for extension in ("png", "svg"):
                destination = directory / f"{file_stem}.{extension}"
                fig.savefig(destination, dpi=dpi, bbox_inches="tight", pad_inches=0)
                saved.append(destination)
    return fig, saved
