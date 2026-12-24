# 12. RoboSuite Jaco gripper force and torque readings

The standalone Jaco three-finger gripper model produces extreme `force_ee` and `torque_ee` readings immediately after reset and a call to `mj_forward` at zero control.

## Reproduce

Install MuJoCo 3.9.0 and run from this directory.

```bash
python -m pip install mujoco==3.9.0
python repro.py
```

The script prints both sensor vectors after `mj_forward` and after one zero-control step. The peak component magnitudes after `mj_forward` are approximately `3.47e17` for `force_ee` and `3.42e15` for `torque_ee`. Both exceed the check threshold of `1e12`.

The proposed upstream patch moves the force/torque site from the palm to the gripper mount. The pull request remains open.
