# 01. Gymnasium-Robotics Humanoid phantom keyframes

`humanoid.xml` and `humanoidstandup.xml` declare five keyframe slots through `nkey` without assigning poses to those slots. MuJoCo initializes each slot to zero. Both knee hinges have an upper limit of approximately `-0.03491 rad`, so zero is outside the declared range.

## Reproduce

Install MuJoCo 3.9.0 and run from this directory.

```bash
python -m pip install mujoco==3.9.0
python repro.py
```

The script loads both XML files and checks the compiled keyframe joint positions. It reports five affected keyframes and ten knee violations per model.
