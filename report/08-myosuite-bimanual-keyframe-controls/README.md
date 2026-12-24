# 08. MyoSuite bimanual keyframe controls

`myoarm_bionic_bimanual.xml` initializes the prosthesis left-elbow actuator `prosthesis/Lelbow` to zero in four keyframes. The actuator declares a lower control bound of `0.05`.

## Finding

The script checks every limited actuator's keyframe control. It reports one elbow control violation in each of four keyframes.

The upstream patch moved the elbow controls into the declared range.
