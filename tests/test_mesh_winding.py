from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from plyfile import PlyData

from ricci import DiscreteMetric, TriangleMesh


DEMO = Path(__file__).resolve().parents[1] / 'demo'


def read_ply_faces(path):
    return [tuple(face) for face in PlyData.read(path)['face']['vertex_indices']]


def boundary_directions(faces):
    directed = Counter(edge for face in faces for edge in zip(face, face[1:] + face[:1]))
    return {edge: count - directed[edge[::-1]] for edge, count in directed.items()
            if count > directed[edge[::-1]]}


class MeshWindingTests(TestCase):
    def assert_ply_faces(self, mesh, expected):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'result.ply'
            mesh.save_ply(path)
            self.assertEqual(read_ply_faces(path), expected)

    def test_dome_ply_round_trip_preserves_source_winding(self):
        path = DEMO / 'dome.ply'
        source = read_ply_faces(path)
        self.assert_ply_faces(TriangleMesh.from_ply(path), source)

    def test_cube_fans_preserve_boundary_direction_and_close(self):
        path = DEMO / 'cube.ply'
        quads = read_ply_faces(path)
        mesh = TriangleMesh.from_ply(path)
        self.assertEqual(mesh.euler_characteristic, 2)
        self.assertEqual(boundary_directions(mesh.oriented_faces), {})
        for index, quad in enumerate(quads):
            fan = mesh.oriented_faces[2 * index:2 * index + 2]
            self.assertEqual(boundary_directions(fan), boundary_directions([quad]))
        self.assert_ply_faces(mesh, list(mesh.oriented_faces))

    def test_obj_and_moved_vertices_preserve_face_order_and_metric_topology(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'two-triangles.obj'
            path.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n'
                            'f 2 1 3\nf 2 1 4\n', encoding='utf-8')
            mesh = TriangleMesh.from_obj(path)
        # Both source faces traverse (1, 0). The round trip preserves that fact.
        expected = [(1, 0, 2), (1, 0, 3)]
        self.assertEqual(mesh.faces, [frozenset(face) for face in expected])
        moved = mesh.with_vertices(2 * mesh.vertices)
        self.assert_ply_faces(moved, expected)
        self.assertEqual(moved.boundary_edges, mesh.boundary_edges)
        self.assertEqual(moved.adjacent_faces(0), mesh.adjacent_faces(0))
        for edge, length in mesh.edge_lengths.items():
            self.assertAlmostEqual(moved.edge_lengths[edge], 2 * length)
        original_metric = DiscreteMetric(mesh, mesh.edge_lengths)
        moved_metric = DiscreteMetric(moved, moved.edge_lengths)
        np.testing.assert_allclose(moved_metric.gaussian_curvature,
                                   original_metric.gaussian_curvature)

    def test_face_with_repeated_vertex_fails_before_export(self):
        with self.assertRaisesRegex(ValueError, 'Face 0'):
            TriangleMesh(np.zeros((3, 3)), [(0, 1, 2, 1)])
