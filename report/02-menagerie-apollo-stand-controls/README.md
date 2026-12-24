# 02. Apptronik Apollo stand controls

The Menagerie Apollo model assigns four `stand` keyframe controls outside their actuator ranges. A stand pose should initialize every limited actuator within its declared `ctrlrange`.

## Finding

The script checks compiled keyframe controls. It reports four entries in `stand` for `l_hip_aa`, `l_elbow_fe`, `r_shoulder_fe`, and `r_shoulder_ie`. The largest range excess in the bundled model is about `0.85847`.

The upstream fix reordered the stand controls to match the actuator declarations.
