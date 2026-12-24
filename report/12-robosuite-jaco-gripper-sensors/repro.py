"""Measure the Jaco gripper's force and torque at zero control."""
import json
from pathlib import Path

import mujoco


SENSOR_NAMES = ("force_ee", "torque_ee")
THRESHOLD = 1e12


def sensor_readings(model, data):
    return {name: data.sensor(name).data.tolist() for name in SENSOR_NAMES}


def main():
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("model.xml")))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    after_forward = sensor_readings(model, data)
    mujoco.mj_step(model, data)
    after_step = sensor_readings(model, data)
    reproduced = all(max(map(abs, values)) > THRESHOLD for values in after_forward.values())
    print(json.dumps({
        "after_forward": after_forward,
        "after_zero_control_step": after_step,
        "threshold": THRESHOLD,
        "reproduced": reproduced,
    }, indent=2))
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())
