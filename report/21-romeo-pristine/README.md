# 21. Romeo pristine instability

The Romeo model exhibits a large acceleration spike when stepped from its shipped reset state at zero control.

## Finding

The script runs up to 400 steps with the bundled solver settings. It reports a peak `|qacc|` of approximately `9.61e7` and `mjWARN_BADQACC`.

The bundled MJCF derives from the [`romeo_description` ROS package](https://github.com/ros-aldebaran/romeo_robot/tree/master/romeo_description), which declares a BSD license.
