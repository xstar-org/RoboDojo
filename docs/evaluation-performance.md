# Evaluation performance

## Measuring evaluation throughput

Use a fixed task, seed, layout list, renderer and camera resolution on both
revisions. Record the renderer from Kit after reset. Keep physics settings,
policy history, video recording and the number of active environments equal.
For an action window, divide the change in `sum(env.take_action_cnt)` by
elapsed wall time. Report initialization, retries and idle time separately.
Record the number of environments still active at the end of the window.

For RGB transfer details and pixel checks, see [Batch camera capture](batch-camera-capture.md#rgb-packing-and-pixel-parity).

## Smaller fluid surface buffers

For Isaac Sim 5.1 fluid evaluations on the CPU/USD pipeline with Fabric
disabled, pass `--compact_fluid_mesh` to `scripts/eval_policy.sh` or
`src/eval_client/main.py`. It can be combined with `--batch_cpu_controls` and
`--defer_usd_writeback`. The flag is off by default.

For each isosurface with 1–8,192 particles and no authored capacity, this
option budgets 32 vertices per particle, rounded up to the next power of
two with a minimum of 16,384 and a maximum of 262,144 vertices. The triangle
limit is twice the vertex limit. This sizes each surface independently.
The stock 5.1 values are 1,048,576 and 2,097,152. The particle spacing,
physical properties, surface extraction grid, smoothing, camera settings
and simulation cadence remain unchanged. The count threshold is a heuristic
based on small pouring scenes. It does not bound the surface complexity.

Before sending each observation, the evaluator checks the generated USD
mesh for each active compact fluid. If the mesh is missing, empty or at least
90% full, the worker raises `FluidMeshCapacityError` without advancing the
current layouts. Resume with the same run ID and omit the flag. Also inspect
PhysX warnings during validation, since observations sample only some physics
steps. Compare frame quality and outcomes before using a new asset set.

Keep the simulation device set to CPU for this workflow. RoboDojo requests
GPU dynamics for the particle solver in `BaseEnv.setup_physics`. Selecting
the CUDA simulation device changes the tensor and scene pipeline, and the
existing scene manager skips fluid objects in that mode.

## Small evaluation batches on a shared simulation GPU

On Isaac Sim 5.1 the optional `--compact_physx_buffers` flag reduces the
rigid contact, found/lost aggregate pair and total aggregate pair capacities
to 1,048,576 entries each. It is independent of `--compact_fluid_mesh`.
Use the CPU/USD pipeline with one to five environments per process and
decimation 1. The flag rejects explicit overrides of these three limits.
Physics frequencies, iterations, particle counts and rendering stay unchanged.

Each simulation step checks the three usage counters. Missing statistics
or a counter at 90% of its capacity abort the batch before it is recorded.
Resume the same run without this flag and check the SDK log for overflow
warnings. Use separate run IDs, temporary directories and Kit portable
roots when running multiple clients. Allocate disjoint tasks or layouts
before launching clients. `scripts/eval_parallel.py` repeats the workload
and should only be used for load tests. Compare per-layout scores against
the serial baseline before using this mode for evaluation.

## Troubleshooting

### PhysX log buffering during startup

For tasks with PhysX monitoring, check the stdout buffer if startup stops
during collision cooking. On Linux, if the enlarged pipe is smaller than
64 KiB, the monitor tries a local socket pair and keeps the pipe if that
fallback is unavailable. This absorbs bursts while Python cannot drain logs.
It does not eliminate backpressure from sustained output.

### Observation and policy timeouts

When an observation provider or policy raises a connection error or timeout,
the evaluation worker propagates the error. Resume with the same run ID once
the dependency is available. A coordinator should defer that task and schedule
ready tasks first. Avoid immediately restarting a worker on a missing input.
