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

## RGB packing and pixel parity

The capture manager allocates three channels for RGB. The Warp kernel reads
four channels per source pixel and writes the first three while splitting
tiles. This transfers 25% fewer bytes for RGB and avoids strided RGB copies
in the CPU observation and video paths. The renderer, synchronization passes,
reset warmup and camera order stay unchanged. To check pixel parity, read the
same annotator twice before the next render, once with the preallocated RGB
buffer and once without an output buffer. Compare the first three channels
for every environment and every camera with exact array equality.

See [Evaluation performance](evaluation-performance.md) for throughput measurement and troubleshooting.
