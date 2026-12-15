"""Opt-in output buffer sizing for small PhysX particle sets."""


class FluidMeshCapacityError(RuntimeError):
    """The current layout must be retried with the original mesh buffers."""


def configure_mesh_capacity(api, particle_count):
    # These limits are for the extracted surface only. Keep larger systems
    # and authored limits intact, including their original grid and filters.
    if not 0 < particle_count <= 8192:
        return None
    vertices = api.GetMaxVerticesAttr()
    triangles = api.GetMaxTrianglesAttr()
    if vertices.HasAuthoredValueOpinion() or triangles.HasAuthoredValueOpinion():
        return None
    # The small pouring scenes can contain three distinct surfaces per
    # environment. Size each independently. A particle count is a heuristic,
    # so the observation-time overflow guard remains mandatory.
    vertex_limit = 1 << max(14, (int(particle_count) * 32 - 1).bit_length())
    capacity = (vertex_limit, vertex_limit * 2)
    if not vertices.Set(capacity[0]) or not triangles.Set(capacity[1]):
        raise FluidMeshCapacityError("Cannot set fluid mesh limits. Retry without --compact_fluid_mesh")
    return capacity


def validate_mesh_capacity(stage, system_path, capacity):
    """Check the rendered mesh before forwarding observations to the policy."""
    if capacity is None:
        return
    prim = stage.GetPrimAtPath(system_path + "/Isosurface")
    if not prim or not prim.IsValid():
        raise FluidMeshCapacityError(f"Missing fluid mesh at {system_path}. Retry without --compact_fluid_mesh")
    for field, limit in zip(("points", "faceVertexCounts"), capacity, strict=True):
        values = prim.GetAttribute(field).Get()
        if values is None or len(values) == 0 or len(values) >= limit * 0.9:
            raise FluidMeshCapacityError(
                f"Unsafe fluid mesh {field} count at {system_path}. Retry without --compact_fluid_mesh"
            )
