# 11. RoboSuite Jaco arm default pose

The standalone Jaco arm MJCF initializes `j2s7s300_joint_2`, `j2s7s300_joint_4`, and `j2s7s300_joint_6` at zero. Each joint declares a positive lower limit.

## Finding

The script reports three joint limit violations in the raw reset state. The largest is about `1.13446 rad` (65 degrees) on `j2s7s300_joint_6`.

RoboSuite's robot initialization supplies its own in-range joint positions.
