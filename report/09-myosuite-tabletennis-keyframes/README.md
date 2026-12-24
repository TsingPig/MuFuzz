# 09. MyoSuite table-tennis keyframes

`myoarm_tabletennis.xml` contains joint positions outside the declared intervals for auxiliary knee coordinates, `pelvis_x`, and `mp_flexion`. The table-tennis environment can initialize from these keyframes.

## Finding

The script reports fourteen joint range violations across two keyframes.

The upstream patch brought the affected joint positions into range.
