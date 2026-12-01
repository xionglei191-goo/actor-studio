import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from tools import bake_tongue_thickness as thickness
from tools.measure_dental_contact import dental_displacement, enamel_crossings
from tools.measure_lingual_floor import register_mandible, rigid_enamel
from tools.measure_tongue_clearance import tongue_region


class TongueFloorTests(unittest.TestCase):
    def test_enamel_is_sampled_inside_the_contact_segment(self):
        # The tooth corners fall on gum texels. The visible crown crosses the tongue inside the face.
        vertices = np.array([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.],
                             [.8, .8, -1.], [1.6, .8, 1.], [.8, 1.6, 1.]])
        uv = np.array([[0., 0.], [1., 0.], [0., 1.], [0., 0.], [0., 0.], [0., 0.]])
        crown = np.array([[0, 1, 2]])
        tongue = np.array([[3, 4, 5]])
        mask = np.zeros((64, 64), dtype="f")
        mask[11:22, 11:22] = 1.
        tissue, tooth, weights = enamel_crossings(vertices, tongue, crown, uv, mask)
        np.testing.assert_array_equal(tissue, [0])
        np.testing.assert_array_equal(tooth, [0])
        np.testing.assert_allclose(weights.sum(1), [1.])
        self.assertFalse(enamel_crossings(vertices, tongue, crown, uv, mask*0.)[0].size)
        vertices[3, 2] = 0.  # A single point touches. The tongue stays above the tooth plane.
        self.assertFalse(enamel_crossings(vertices, tongue, crown, uv, mask)[0].size)

    def test_posterior_dental_motion_matches_the_material_frame_and_fallback(self):
        axis = np.array([.20, 0., -np.sqrt(.96)])
        vectors = np.stack((axis, -axis, axis))
        posed = dict(tangents=vectors, bitangents=np.zeros((3, 3)), normals=np.zeros((3, 3)))
        field = np.array([[1., .5, .5, 1.], [1., .5, .5, .4], [1., .5, .5, 0.]])
        np.testing.assert_allclose(dental_displacement(field, posed, 1.25),
                                   [1.25*axis, [0., 0., -.5], [0., 0., 0.]], atol=1.e-7)

    def test_raised_floor_and_still_tongue_seam_keep_their_tissue_identity(self):
        # The first UV island is the tongue. One of its seam vertices is still.
        # One vertex on the other island follows the rising tongue.
        uv = np.array([[0, 0], [.2, 0], [0, .2], [.2, .2], [.6, 0], [.8, 0], [.6, .2], [.8, .2]])
        triangles = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]])
        motion = np.array([0, 2, 3, 2, 0, 0, 5, 0])
        expected = [True] * 4 + [False] * 4
        np.testing.assert_array_equal(tongue_region(uv, triangles, motion=motion), expected)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            tongue_region(uv, triangles, motion=np.ones(8))

    def test_floor_measurement_follows_the_mandible_through_translation_and_rotation(self):
        enamel = np.array([[-4., 7., 3.], [4., 7., 3.], [-7., 0., 2.], [7., 0., -1.]])
        a = np.radians(24)
        rotation = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
        translation = np.array([2., -8., -14.])
        fitted, offset, error = register_mandible(enamel @ rotation + translation, enamel)
        self.assertLess(error, 1.e-10)
        tissue = np.array([[-4., 3.5, 0.], [0., 3.5, 2.4], [4., 3.5, 0.]])
        recovered = (tissue @ rotation + translation) @ fitted + offset
        np.testing.assert_allclose(recovered, tissue, atol=1.e-10)

    def test_mixed_skin_vertices_at_coarse_lod_cannot_tilt_the_dental_reference(self):
        rest = np.random.default_rng(4).uniform(-8, 8, (14, 3))
        opened = rest + [0., -2., -6.]
        opened[-2:] += [0., 0., 1.5]
        ids = rigid_enamel(rest, opened, np.ones(14, dtype=bool))
        np.testing.assert_array_equal(ids, np.arange(12))

    def test_shared_edge_stays_closed_with_split_indices_and_simplified_uvs(self):
        # A ventral and a dorsal patch with a separate oral-floor triangle.
        # The floor shares the back edge in space but has its own vertex IDs.
        bottom = np.array([[-1, 6, 0], [1, 6, 0], [-1, 8, 0], [1, 8, 0]], dtype=float)
        vertices = np.vstack((bottom, bottom + [0, 0, 2], bottom[:2], [0, 5, 0]))
        tris = np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7], [8, 9, 10]])
        tongue = np.array([True, True, True, True, False])
        bottom_uv = np.array([[.1, .1], [.4, .1], [.1, .5], [.4, .5]])
        uv = np.vstack((bottom_uv, bottom_uv + [.45, 0], [[.1, .7], [.4, .7], [.1, .9]]))
        simple_uv = uv.copy()
        simple_uv[0] = [.15, .22]
        geometries = {
            "full": (vertices, tris, uv[tris], tongue),
            "simple": (vertices, tris, simple_uv[tris], tongue),
        }

        def displacement(image, positions):
            tex = np.asarray(image.convert("RGB"), dtype=float)
            return map_coordinates(
                tex[:, :, 0] - tex[:, :, 1],
                (positions[:, 1] * tex.shape[0] - .5, positions[:, 0] * tex.shape[1] - .5),
                order=1,
            )

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(thickness, "MAP_SIZE", 128),
            patch.object(thickness, "load_geometry", side_effect=geometries.__getitem__),
        ):
            output = Path(folder) / "field.png"
            thickness.bake("full", output)
            with Image.open(output) as image:
                self.assertGreater(displacement(image, simple_uv[[0]])[0], 2)
            thickness.bake("full", output, attachment_lods=["simple"])
            with Image.open(output) as image:
                pins = np.vstack((uv[[0, 1, 8, 9]], simple_uv[0]))
                np.testing.assert_array_equal(displacement(image, pins), 0)
                self.assertGreater(displacement(image, uv[[2]])[0], 10)
