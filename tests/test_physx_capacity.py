"""Compact allocations should fail closed if the SDK cannot validate them."""
import unittest
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from env.environment.physx_capacity import LIMITS, PhysXCapacityError, check_capacity, compact_limits


class TestPhysXCapacity(unittest.TestCase):
    def config(self, **overrides):
        config = OmegaConf.load(Path(__file__).resolve().parents[1] / "env_cfg/sim/sim_config.yml")
        config.scene.num_envs = 5
        return OmegaConf.merge(config, overrides)

    def test_compact_options_default_to_off(self):
        config = self.config()
        self.assertIs(config.compact_physx_buffers, False)
        self.assertIs(config.compact_fluid_mesh, False)
        for key in ("compact_physx_buffers", "compact_fluid_mesh"):
            enabled = self.config(**{key: True})
            self.assertIs(enabled[key], True)
            self.assertNotEqual(enabled.compact_physx_buffers, enabled.compact_fluid_mesh)

    def test_change_only_three_allocations(self):
        config = self.config(physx={"gpu_max_num_partitions": 8})
        self.assertEqual(compact_limits(config, device="cpu", use_fabric=False), {
            "gpu_found_lost_aggregate_pairs_capacity": 1048576,
            "gpu_total_aggregate_pairs_capacity": 1048576,
            "gpu_max_rigid_contact_count": 1048576,
        })
        self.assertEqual(dict(config.physx), {"gpu_max_num_partitions": 8})

    def test_reject_unverified_configurations_and_explicit_limits(self):
        for values in ({"scene": {"num_envs": 6}}, {"decimation": 2},
                       *({"physx": {key: 2097152}} for key in LIMITS)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                compact_limits(self.config(**values), device="cpu", use_fabric=False)
        for device, fabric in (("cuda:0", False), ("cpu", True)):
            with self.subTest(device=device, fabric=fabric), self.assertRaises(ValueError):
                compact_limits(self.config(), device=device, use_fabric=fabric)

    def test_guard_checks_each_pool(self):
        for key, limit in LIMITS.values():
            stats = SimpleNamespace(**{field: 0 for field, _ in LIMITS.values()})
            setattr(stats, key, int(0.9 * limit))
            check_capacity(stats)
            for value in (int(0.9 * limit) + 1, limit, -1, None):
                setattr(stats, key, value)
                with self.subTest(key=key, value=value), self.assertRaisesRegex(PhysXCapacityError, key):
                    check_capacity(stats)
