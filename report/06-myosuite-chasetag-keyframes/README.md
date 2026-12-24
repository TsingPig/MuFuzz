# 06. MyoSuite Chasetag keyframes

`myolegs_chasetag.xml` carries the same left-knee range mismatch into the Chasetag model. Positive values for `knee_angle_l_rotation3` and `knee_angle_l_translation2` exceed their declared upper bounds.

## Finding

The script checks the compiled keyframes and reports eight violations across four poses.

The upstream discussion routed the Chasetag XML to MyoSuite. The merged MyoSim patch updates the OSL variant.
