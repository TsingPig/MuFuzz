# 20. NEXTAGE pristine instability

The MJCF generated from the NEXTAGE Open URDF exhibits an acceleration spike when stepped with its shipped solver settings at zero control.

## Finding

The script runs up to 400 steps from the reset state. It reports a peak `|qacc|` of approximately `1.05e9` and `mjWARN_BADQACC`.

The source model is [`NextageOpen.urdf` in `rtmros_nextage`](https://github.com/tork-a/rtmros_nextage/blob/ac270fb969fa54abeb6863f9b388a9e20c1f14e0/nextage_description/urdf/NextageOpen.urdf). Its ROS package declares a BSD license.
