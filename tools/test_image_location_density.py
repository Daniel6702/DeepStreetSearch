"""CPU-only regression tests for image-to-location geographic-head map."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from tools.plot_image_location_density import (
    _map_parts, cell_areas_km2, log_color_scale, plot_image_location_density, relative_location_values,
)


class Cells:
    def __init__(self, geometry):
        self.geometry = geometry

    def __len__(self):
        return len(self.geometry)


class ImageLocationMapTests(unittest.TestCase):
    def setUp(self):
        self.cells = Cells([
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(2, 0), (4, 0), (4, 2), (2, 2)]),
            MultiPolygon([
                Polygon([(5, 0), (6, 0), (6, 1), (5, 1)]),
                Polygon([(7, 0), (8, 0), (8, 1), (7, 1)]),
            ]),
        ])
        self.probabilities = np.array([0.2, 0.4, 0.4])

    def test_area_is_geodesic_and_positive(self):
        areas = cell_areas_km2(self.cells)
        self.assertTrue(np.all(areas > 10000))
        self.assertGreater(areas[1], areas[0] * 3.5)
        self.assertLess(areas[1], areas[0] * 4.5)

    def test_precomputed_area_handles_dateline_seam(self):
        import geopandas as gpd
        from pyproj import Geod

        # A 360-degree longitude span has zero *signed* geodesic ring area,
        # even though it is a nonempty polygon in the planar map geometry.
        seam_polygon = Polygon([(-180, -30), (180, -30), (180, 30), (-180, 30)])
        self.assertEqual(Geod(ellps="WGS84").geometry_area_perimeter(seam_polygon)[0], 0)
        cells = gpd.GeoDataFrame({"area_km2": [1_000_000.0]},
                                 geometry=[seam_polygon], crs="EPSG:4326")
        np.testing.assert_allclose(cell_areas_km2(cells), [1_000_000.0])
        np.testing.assert_allclose(relative_location_values(cells, [1.0]), [1.0])

    def test_degenerate_cell_does_not_crash_map(self):
        import matplotlib.pyplot as plt

        bad_polygon = Polygon([(-180, -30), (180, -30), (180, 30), (-180, 30)])
        cells = Cells([self.cells.geometry[0], bad_polygon])
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            values = relative_location_values(cells, [0.25, 0.75])
        np.testing.assert_allclose(values, [1.0, 0.0])
        self.assertTrue(any("undefined area" in str(w.message) for w in notices))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fig, _ = plot_image_location_density(cells, [0.25, 0.75], land_path=None)
        plt.close(fig)

    def test_invalid_area_recovers_from_repaired_date_line_polygon(self):
        import geopandas as gpd

        invalid = Polygon([(179, 10), (-179, 11), (179, 11), (-179, 10)])
        cells = gpd.GeoDataFrame({"area_km2": [0.0]},
                                 geometry=[invalid], crs="EPSG:4326")
        self.assertGreater(cell_areas_km2(cells)[0], 0)
        np.testing.assert_allclose(relative_location_values(cells, [1.0]), [1.0])

    def test_projected_equal_area_is_positive(self):
        import geopandas as gpd

        source = gpd.GeoDataFrame(geometry=self.cells.geometry, crs="EPSG:4326")
        areas = source.to_crs("EPSG:8857").geometry.area.to_numpy() / 1e6
        self.assertTrue(np.isfinite(areas).all())
        self.assertTrue(np.all(areas > 0))

    def test_log_colors_use_entire_probability_range(self):
        # Geometric scores spanning ten orders of magnitude must all have
        # different intensities; no percentile saturation or top-K cutoff.
        values = np.geomspace(1e-10, 1.0, 100)
        displayed, norm = log_color_scale(values, gamma=2)
        np.testing.assert_array_equal(displayed, values)
        mapped = norm(displayed)
        self.assertTrue(np.all(np.diff(mapped) > 0))
        self.assertGreater(len(np.unique(np.round(mapped, 3))), 90)
        self.assertAlmostEqual(float(mapped[0]), 0)
        self.assertAlmostEqual(float(mapped[-1]), 1)

    def test_zero_probability_is_yellow_not_missing(self):
        import matplotlib.pyplot as plt

        values = np.array([0.0, 1e-12, 1e-6, 1.0])
        displayed, norm = log_color_scale(values, gamma=2)
        self.assertEqual(displayed[0], displayed[1])
        self.assertEqual(float(norm(displayed[0])), 0)

        cells = Cells([
            Polygon([(2 * i, 0), (2 * i + 1, 0), (2 * i + 1, 1), (2 * i, 1)])
            for i in range(4)
        ])
        probabilities = values / values.sum()
        figure, _ = plot_image_location_density(
            cells, probabilities, mode="mass", threshold=0.2, land_path=None,
        )
        try:
            figure.canvas.draw()
            artist = figure.axes[0].collections[0]
            self.assertEqual(len(artist.get_array()), 4)
            colors = artist.get_facecolors()
            np.testing.assert_allclose(colors[0], plt.get_cmap("YlOrRd")(0))
            np.testing.assert_allclose(colors[1], colors[0])
            self.assertTrue(np.all(np.diff(colors[:, 0]) <= 0))
            self.assertEqual(figure.axes[0].get_facecolor()[:3],
                             (248 / 255, 248 / 255, 248 / 255))
            self.assertEqual(len(figure.texts), 0)
        finally:
            plt.close(figure)

    def test_colorbar_height_matches_map_and_ocean_color(self):
        import matplotlib.pyplot as plt

        figure, _ = plot_image_location_density(
            self.cells, self.probabilities, mode="mass", land_path=None,
        )
        try:
            figure.canvas.draw()
            map_box = figure.axes[0].get_position()
            color_box = figure.axes[1].get_position()
            self.assertAlmostEqual(map_box.y0, color_box.y0, places=8)
            self.assertAlmostEqual(map_box.y1, color_box.y1, places=8)
            np.testing.assert_allclose(figure.axes[0].get_facecolor()[:3],
                                       (248 / 255, 248 / 255, 248 / 255))
        finally:
            plt.close(figure)

    def test_plot_all_100_cells_with_distinct_colors(self):
        import matplotlib.pyplot as plt

        cells = Cells([
            Polygon([(-80 + (i % 10) * 3, -20 + (i // 10) * 3),
                     (-78 + (i % 10) * 3, -20 + (i // 10) * 3),
                     (-78 + (i % 10) * 3, -18 + (i // 10) * 3),
                     (-80 + (i % 10) * 3, -18 + (i // 10) * 3)])
            for i in range(100)
        ])
        probabilities = np.geomspace(1e-12, 1.0, 100)
        probabilities /= probabilities.sum()
        figure, _ = plot_image_location_density(cells, probabilities, mode="mass",
                                                 land_path=None)
        try:
            figure.canvas.draw()
            artist = figure.axes[0].collections[0]
            self.assertEqual(len(artist.get_array()), 100)
            colors = np.asarray(artist.get_facecolors())
            self.assertGreater(len(np.unique(np.round(colors, 3), axis=0)), 50)
            self.assertAlmostEqual(float(artist.norm(artist.get_array()[-1])), 1)
            self.assertGreater(float(artist.norm(artist.get_array()[50])), 0)
        finally:
            plt.close(figure)

    def test_dateline_tile_is_split_not_stretched_across_world(self):
        polygon = Polygon([(179, 10), (-179, 10), (-179, 11), (179, 11)])
        parts = list(_map_parts(polygon))
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(part.bounds[2] - part.bounds[0] <= 2 for part in parts))
        self.assertTrue(all(abs(part.centroid.x) > 170 for part in parts))

    def test_invalid_dateline_polygon_is_repaired_before_clipping(self):
        # Without make_valid on the unwrapped geometry, Shapely raises:
        # TopologyException: side location conflict at (180, 10.5).
        bowtie = Polygon([(179, 10), (-179, 11), (179, 11), (-179, 10)])
        self.assertFalse(bowtie.is_valid)
        pieces = list(_map_parts(bowtie))
        self.assertGreaterEqual(len(pieces), 2)
        self.assertTrue(all(part.is_valid and part.area > 0 for part in pieces))
        self.assertTrue(all(-180 <= part.bounds[0] <= part.bounds[2] <= 180
                            for part in pieces))
        self.assertAlmostEqual(sum(p.area for p in pieces), 1.0, places=6)

    def test_invalid_inland_polygon_is_repaired(self):
        bowtie = Polygon([(0, 0), (2, 2), (0, 2), (2, 0)])
        pieces = list(_map_parts(bowtie))
        self.assertEqual(len(pieces), 2)
        self.assertTrue(all(part.is_valid and part.area > 0 for part in pieces))
        self.assertAlmostEqual(sum(part.area for part in pieces), 2.0, places=6)

    def test_invalid_dateline_cell_keeps_its_probability_and_neighbors(self):
        import matplotlib.pyplot as plt

        cells = Cells([
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(179, 10), (-179, 11), (179, 11), (-179, 10)]),
        ])
        figure, _ = plot_image_location_density(cells, [0.2, 0.8],
                                                 mode="mass", land_path=None)
        try:
            figure.canvas.draw()
            artist = figure.axes[0].collections[0]
            # Every drawable part of the repaired cell retains its score.
            values = artist.get_array()
            self.assertGreater(len(values), 2)
            self.assertTrue(np.isclose(values.min(), 0.25))
            self.assertTrue(np.isclose(values.max(), 1))
            self.assertEqual(int(np.isclose(values, 0.25).sum()), 1)
        finally:
            plt.close(figure)

    def test_all_uniform_positive_cells_without_artificial_hotspots(self):
        import matplotlib.pyplot as plt

        figure, _ = plot_image_location_density(self.cells, [1 / 3] * 3,
                                                 mode="mass", land_path=None)
        try:
            figure.canvas.draw()
            colors = figure.axes[0].collections[0].get_facecolors()
            self.assertTrue(np.allclose(colors, colors[0]))
        finally:
            plt.close(figure)

    def test_log_scale_rejects_invalid_values(self):
        for values in ([0, 0], [-1, 1], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                log_color_scale(values)

    def test_mass_mode_matches_cell_ranking(self):
        values = relative_location_values(self.cells, self.probabilities, mode="mass")
        np.testing.assert_allclose(values, [0.5, 1.0, 1.0])

    def test_density_adjusts_for_cell_area(self):
        values = relative_location_values(self.cells, self.probabilities, mode="density")
        self.assertEqual(values[0], 1.0)
        self.assertLess(values[1], values[0])
        self.assertAlmostEqual(values[2], values[0], places=2)

    def test_invalid_probabilities_and_parameters(self):
        for probabilities in ([0.2, 0.8], [-0.1, 0.6, 0.5], [0, 0, 0],
                              [np.nan, 0.5, 0.5]):
            with self.assertRaises(ValueError):
                relative_location_values(self.cells, probabilities)
        with self.assertRaises(ValueError):
            relative_location_values(self.cells, self.probabilities, mode="nonsense")
        with self.assertRaises(ValueError):
            plot_image_location_density(self.cells, self.probabilities, threshold=1)
        with self.assertRaises(ValueError):
            plot_image_location_density(self.cells, self.probabilities, file_stem="../unsafe")

    def test_out_of_bounds_geometry_fails_instead_of_empty_map(self):
        outside = Cells([Polygon([(1000, 1000), (1001, 1000),
                                  (1001, 1001), (1000, 1001)])])
        with self.assertRaisesRegex(ValueError, "overlap the longitude/latitude map"):
            plot_image_location_density(outside, [1.0], mode="mass", land_path=None)

    def test_save_png_svg_and_no_figure_annotations(self):
        import matplotlib.pyplot as plt
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            figure, paths = plot_image_location_density(
                self.cells, self.probabilities, output_dir=directory,
                land_path=None, file_stem="sample", dpi=80,
            )
            try:
                self.assertEqual({p.suffix for p in paths}, {".png", ".svg"})
                self.assertTrue(all(p.stat().st_size > 0 for p in paths))
                # Only the colorbar has a label; there is no figure title/footer.
                self.assertEqual(len(figure.texts), 0)
                self.assertEqual(figure.axes[0].get_title(), "")
                with Image.open(Path(directory) / "sample.png") as output:
                    self.assertGreater(output.width, output.height)
            finally:
                plt.close(figure)

    def test_polygon_hole_supported(self):
        import matplotlib.pyplot as plt

        cells = Cells([Polygon([(0, 0), (4, 0), (4, 4), (0, 4)],
                               holes=[[(1, 1), (1, 3), (3, 3), (3, 1)]])])
        figure, _ = plot_image_location_density(cells, [1.0], land_path=None)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
