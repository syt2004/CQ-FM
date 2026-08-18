# CQ-FM three-stage reproduction contract

## Fixed training chain

1. Train Stage 1 on `datasets/metaworld_mt50`; keep `checkpoints/best.pt` and
   the white-background diagnostics.
2. Calibrate the released SmolVLA visual representation into the frozen
   Stage-1 coordinates.
3. Adapt the released `checkpoints/smolvla_metaworld` action expert for 500
   optimizer updates with effective batch 32, seed 1000, and CQ weight 0.01.
4. Select micro-step `001600` (200 optimizer updates) and publish
   `theta_0 + 0.25(theta_200-theta_0)`.
5. Train the successful-demonstration target predictor `g_psi` for 80 epochs.
6. Evaluate SmolVLA, Stage 2, and Stage 2+3 with the same seeds, camera,
   five-action execution horizon, and environment success predicate.

## Fixed primary evaluation

```text
tasks: reach-v3, button-press-v3, push-v3
seeds: 6000..6009
episodes: 10 per task and method
camera: LeRobot MetaWorld profile
execution horizon: 5
```

Primary metric is success rate. Secondary metrics are maximum/sum reward,
velocity RMS, acceleration RMS, jerk RMS, action saturation, action-bound
violations, non-finite actions, and flying failures.

## Retention policy

Keep only:

- released SmolVLA and SmolVLA skeleton checkpoints;
- Stage-1, selected Stage-2, interpolated policy, Stage-3 target, and visual adapter;
- feature store required to retrain Stage 1/3;
- the 30-episode retained evaluation and representative videos;
- scripts and tests reachable from the canonical commands in `CQ-FM/README.md`.

Smoke runs, failed calibration sweeps, superseded Stage-2 runs, old task
matrices, and abandoned baseline assets are disposable.
