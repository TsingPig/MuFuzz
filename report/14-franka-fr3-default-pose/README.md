# 14. Franka FR3 default pose

The bundled MJCF generated from `franka_description` initializes `fr3_joint4` and `fr3_joint6` at zero. The source joint limits are `[-3.077, -0.1169]` and `[0.4398, 4.6216]` rad, respectively.

## Reproduce

Install MuJoCo 3.9.0 and run from this directory.

```bash
python -m pip install mujoco==3.9.0
python repro.py
```

The script reports two out-of-range joint positions in the reset state.

The upstream project independently reproduced the discrepancy and added it to its backlog.
