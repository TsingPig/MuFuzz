# MuFuzz

Artifact for *MuFuzz: RL-Guided Physics-Aware Fuzzing for MuJoCo Robotics Simulation Assets* (ICSE 2027).

## Run on the bundled Humanoid seed

Run these commands from the repository root.

    python -m pip install -e ".[train]" "mujoco==3.9.0"
    python tools/fuzz/run_selector_fuzz.py --selector rule --budget 4 --horizon 10 --layer actor --source dm_control --allow-incomplete-curated --out-dir runs/rule
    python tools/train/train_rl.py --algo ppo --episode-steps 4 --budget 8 --horizon 10 --device cpu --layer actor --source dm_control --allow-incomplete-curated --reward-profile beta_main_reward --normalize-reward --no-plots --out-dir runs/ppo

The runs exercise the baseline and PPO on the sample corpus.

## Reports

[21 issue reports](report/README.md), with runnable cases [01](report/01-gymnasium-humanoid-phantom-keyframes/README.md), [12](report/12-robosuite-jaco-gripper-sensors/README.md), and [14](report/14-franka-fr3-default-pose/README.md).

MuFuzz code is released for research use. Bundled model assets retain their upstream licenses.
