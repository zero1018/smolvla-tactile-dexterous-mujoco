# Experiment plan

## Sanity gate

Run `dexvla smoke --steps 12`. Require finite observations/rewards, valid image
shapes, action/state dimensions no larger than SmolVLA's 32-D limits, and no
MuJoCo compile errors.

## Pilot

Collect 5 episodes with the scripted visual-servo expert. Inspect trajectories,
tactile peaks, object displacement, and failure reasons. Do not start GPU
training until dataset validation passes.

## Main data collection

Collect at least 50 episodes over randomized object XY position, mass, friction,
lighting, and camera perturbations. Keep failures with explicit success labels
for diagnosis; optionally export a success-only training split.

## Baselines

1. Random normalized joint commands.
2. Scripted DLS Cartesian expert with fixed hand closure.
3. Scripted expert with tactile force limiting.
4. Fine-tuned SmolVLA with visual input.
5. Fine-tuned SmolVLA with tactile channels appended to state.

## Metrics

- pick success rate and 95% bootstrap interval;
- maximum fingertip force and over-force rate;
- time to first contact and time to lift;
- minimum object height gain;
- action jerk and episode latency;
- collision count and invalid-action count.

Use at least three evaluation seeds and report per-seed JSON plus aggregate CSV.

## Stop conditions

- Stop training if dataset validation fails.
- Stop rollout on non-finite action, state, or force.
- Abort a motion on force over the configured hard limit.
- Do not deploy to hardware without calibrated joint mapping, watchdog,
  emergency stop, workspace bounds, and a low-speed dry run.
