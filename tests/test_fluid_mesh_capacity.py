"""Exercise the mesh limits and observation guard without starting Kit."""
import unittest
from unittest.mock import Mock

from env.scene_manager.fluid_mesh import FluidMeshCapacityError, configure_mesh_capacity, validate_mesh_capacity


class FluidMeshTest(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.stage = Mock()
        self.path = "/Particle_Attribute/env_0/system"
        self.vertices = self.api.GetMaxVerticesAttr()
        self.triangles = self.api.GetMaxTrianglesAttr()
        for attr in (self.vertices, self.triangles):
            attr.HasAuthoredValueOpinion.return_value = False

    def test_only_output_limits_change(self):
        capacity = configure_mesh_capacity(self.api, 6072)
        self.vertices.Set.assert_called_once_with(262144)
        self.triangles.Set.assert_called_once_with(524288)
        self.stage.GetPrimAtPath.return_value.GetAttribute.return_value.Get.side_effect = [
            range(12000), range(24000)]
        validate_mesh_capacity(self.stage, self.path, capacity)
        self.stage.GetPrimAtPath.assert_called_once_with(self.path + "/Isosurface")

    def test_small_surfaces_have_independent_limits(self):
        for particles, vertices in [
            (1, 16384), (512, 16384), (513, 32768), (1024, 32768),
            (1025, 65536), (2048, 65536), (2049, 131072),
            (4096, 131072), (4097, 262144), (8192, 262144),
        ]:
            with self.subTest(particles=particles):
                capacity = configure_mesh_capacity(self.api, particles)
                self.assertEqual(capacity, (vertices, 2 * vertices))
                self.vertices.Set.assert_called_with(vertices)
                self.triangles.Set.assert_called_with(2 * vertices)
                mesh = self.stage.GetPrimAtPath.return_value
                attrs = mesh.GetAttribute.return_value
                attrs.Get.side_effect = [range(3000), range(6000)]
                validate_mesh_capacity(self.stage, self.path, capacity)
                for values in ([range(vertices)], [range(100), range(2 * vertices)]):
                    attrs.Get.side_effect = values
                    with self.assertRaises(FluidMeshCapacityError):
                        validate_mesh_capacity(self.stage, self.path, capacity)

    def test_skip_large_empty_and_authored_systems(self):
        for n, authored in [(8193, False), (0, False), (6072, True)]:
            with self.subTest(count=n, authored=authored):
                self.triangles.HasAuthoredValueOpinion.return_value = authored
                capacity = configure_mesh_capacity(self.api, n)
                self.assertIsNone(capacity)
                validate_mesh_capacity(self.stage, self.path, capacity)
                self.vertices.Set.assert_not_called()
                self.triangles.Set.assert_not_called()
                self.stage.GetPrimAtPath.assert_not_called()

    def test_fail_before_consuming_incomplete_mesh(self):
        capacity = configure_mesh_capacity(self.api, 8192)
        mesh = self.stage.GetPrimAtPath.return_value
        for fields in [[None], [[]], [range(240000)], [range(10000), range(480000)]]:
            mesh.GetAttribute.return_value.Get.side_effect = fields
            with self.assertRaisesRegex(FluidMeshCapacityError, "compact_fluid_mesh"):
                validate_mesh_capacity(self.stage, self.path, capacity)
        mesh.IsValid.return_value = False
        with self.assertRaisesRegex(FluidMeshCapacityError, "Missing fluid mesh"):
            validate_mesh_capacity(self.stage, self.path, capacity)

    def test_failed_attribute_write(self):
        self.triangles.Set.return_value = False
        with self.assertRaises(FluidMeshCapacityError):
            configure_mesh_capacity(self.api, 100)
