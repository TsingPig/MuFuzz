"""Check declared MuJoCo ranges on the bundled model."""
import json
from pathlib import Path

import mujoco


MODEL_NAMES = ('humanoid.xml', 'humanoidstandup.xml')
CHECK = "keyframe joints"
EPSILON = 1e-9


def range_violations(model, qpos, ctrl):
    joints = []
    actuators = []
    if CHECK != "keyframe controls":
        for joint_id in range(model.njnt):
            if not model.jnt_limited[joint_id] or model.jnt_type[joint_id] not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                continue
            value = float(qpos[model.jnt_qposadr[joint_id]])
            low, high = map(float, model.jnt_range[joint_id])
            if value < low - EPSILON or value > high + EPSILON:
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
                joints.append({"name": name, "value": value, "range": [low, high]})
    if CHECK != "keyframe joints":
        for actuator_id in range(model.nu):
            if not model.actuator_ctrllimited[actuator_id]:
                continue
            value = float(ctrl[actuator_id])
            low, high = map(float, model.actuator_ctrlrange[actuator_id])
            if value < low - EPSILON or value > high + EPSILON:
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
                actuators.append({"name": name, "value": value, "range": [low, high]})
    return joints, actuators


def check_model(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    if CHECK == "default pose":
        data = mujoco.MjData(model)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        else:
            mujoco.mj_resetData(model, data)
        poses = [(None, data.qpos, data.ctrl)]
    else:
        poses = [
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, index) or f"key_{index}",
             model.key_qpos[index], model.key_ctrl[index])
            for index in range(model.nkey)
        ]

    violations = []
    for keyframe, qpos, ctrl in poses:
        joints, actuators = range_violations(model, qpos, ctrl)
        if joints or actuators:
            violations.append({
                "keyframe": keyframe,
                "joints": joints,
                "actuators": actuators,
            })
    return {"model": path.name, "violations": violations}


def main():
    root = Path(__file__).resolve().parent
    results = [check_model(root / name) for name in MODEL_NAMES]
    print(json.dumps(results, indent=2))
    return 0 if all(result["violations"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
