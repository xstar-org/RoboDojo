# Independent multi-environment camera capture

RoboDojo already exposes batched observations/actions and tracks termination per
environment. This change serializes the independent tiled camera render products
within a single physics state when `num_envs > 1`, so head and wrist products do
not interfere. Each camera is read after two render synchronization passes;
physics must not advance during capture. Camera resolution, scene configuration,
control, rewards and physics settings are unchanged. The env1 rendering path is
preserved. This is a correctness prerequisite, not a reduced-render-pass option.

Use the matching XPolicyLab VPP2 batch adapter with `eval_batch: true` and the
VPP2 backend batch API. Acceptance requires distinct valid head/left/right frames
for all requested environment IDs, including tails and terminated environments,
and task-score comparisons. Successful image decoding alone does not establish
equivalent camera inputs or task performance.

## Measuring evaluation throughput

Use a fixed task, seed, layout list, renderer and camera resolution on both
revisions. Record the renderer from Kit after reset. Keep physics settings,
policy history, video recording and the number of active environments equal.
For an action window, divide the change in `sum(env.take_action_cnt)` by
elapsed wall time. Report initialization, retries and idle time separately.
Record the number of environments still active at the end of the window.

The capture manager allocates three channels for RGB. The Warp kernel reads
four channels per source pixel and writes the first three while splitting
tiles. This transfers 25% fewer bytes for RGB and avoids strided RGB copies
in the CPU observation and video paths. The renderer, synchronization passes,
reset warmup and camera order stay unchanged. To check pixel parity, read the
same annotator twice before the next render, once with the preallocated RGB
buffer and once without an output buffer. Compare the first three channels
for every environment and every camera with exact array equality.

For tasks with PhysX monitoring, check the stdout buffer if startup stops
during collision cooking. On Linux, if the enlarged pipe is smaller than
64 KiB, the monitor tries a local socket pair and keeps the pipe if that
fallback is unavailable. This absorbs bursts while Python cannot drain logs.
It does not eliminate backpressure from sustained output.

When an observation provider or policy raises a connection error or timeout,
the evaluation worker propagates the error. Resume with the same run ID once
the dependency is available. A coordinator should defer that task and schedule
ready tasks first. Avoid immediately restarting a worker on a missing input.
