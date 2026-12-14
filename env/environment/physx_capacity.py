"""Opt-in PhysX allocation limits for small evaluation batches."""


class PhysXCapacityError(RuntimeError):
    """Retry the same batch with the original buffer sizes."""


# Each statistic counts entries, not bytes. Only reduce buffers that are
# unusually large for a small scene. Leave particle and solver settings alone.
LIMITS = {
    "gpu_found_lost_aggregate_pairs_capacity": ("gpu_mem_found_lost_aggregate_pairs", 1 << 20),
    "gpu_total_aggregate_pairs_capacity": ("gpu_mem_total_aggregate_pairs", 1 << 20),
    "gpu_max_rigid_contact_count": ("gpu_mem_rigid_contact_count", 1 << 20),
}


def compact_limits(config):
    if not 1 <= config.scene.num_envs <= 5 or config.decimation != 1:
        raise ValueError("Compact PhysX buffers require 1-5 environments and decimation 1")
    if config.get("device", "cpu") != "cpu" or config.get("use_fabric", False):
        raise ValueError("Compact PhysX buffers require the CPU/USD pipeline")
    custom = config.get("physx") or {}
    if any(field in custom for field in LIMITS):
        raise ValueError("Do not combine compact PhysX buffers with explicit buffer limits")
    return {field: limit for field, (_, limit) in LIMITS.items()}


def check_capacity(stats):
    for field, limit in LIMITS.values():
        value = getattr(stats, field, None)
        if value is None or value < 0 or value * 10 >= limit * 9:
            raise PhysXCapacityError(f"Unsafe {field} count {value} of {limit}. Retry without --compact_physx_buffers")


def make_capacity_check(stage):
    from omni.physx import get_physx_statistics_interface
    from omni.physx.bindings._physx import PhysicsSceneStats
    from pxr import PhysicsSchemaTools, UsdPhysics, UsdUtils

    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise PhysXCapacityError("Compact PhysX buffers require exactly one simulation scene")
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    scene_id = PhysicsSchemaTools.sdfPathToInt(scenes[0].GetPath())
    stats = PhysicsSceneStats()
    read = get_physx_statistics_interface().get_physx_scene_statistics

    def check():
        if not read(stage_id, scene_id, stats):
            raise PhysXCapacityError("PhysX statistics unavailable. Retry without --compact_physx_buffers")
        check_capacity(stats)

    return check
