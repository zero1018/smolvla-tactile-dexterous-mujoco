# Claude Code audit resolution

Independent read-only audit: 2026-07-30, Claude Code 2.1.220.

| Finding | Resolution |
|---|---|
| macOS depth degradation | `depth_reliable=False`, explicit UserWarning, Ubuntu/EGL evidence gate |
| historical-contact success false positive | success now requires current two-finger contact, palm proximity, and 8 cm lift |
| instability detected after frame skip | qpos/qvel/qacc checked after every MuJoCo substep |
| unsafe GraspNet checkpoint load | fail-closed `weights_only=True`; no unsafe fallback |
| global non-latched force release | per-finger proportional release with 50% hysteresis |
| randomization baseline not restored | baseline mass/friction restored before every reset |
| unknown inference robot type | inference no longer injects the custom type |
| duplicate success logic | centralized `_grasp_held()` / `_is_success()` |
| interrupted writer not finalized | both writers finalize; native manifest marks interrupted status |
| missing regression tests | added randomization, instability, hysteresis, and hardware fail-closed tests |
| initial pose not validated | checked against actuator ranges |
| retarget clipping/degeneracy hidden | both contribute to residual |

Remaining external gates:

1. Ubuntu/EGL depth accuracy check.
2. LeRobot dataset creation and 100-step SmolVLA train with current pinned version.
3. Official HUG inference with user-licensed MANO assets.
4. Vendor geometry, calibration, SDK, watchdog, emergency stop, and real-hardware validation.
