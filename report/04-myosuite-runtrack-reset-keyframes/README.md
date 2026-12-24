# 04. MyoSuite RunTrack reset keyframes

`myoosl_runtrack.xml` contains reset poses that put left-knee auxiliary coordinates outside their declared limits. RunTrack initialization and reset read those poses from the compiled model.

## Finding

The script checks every compiled keyframe against the joint limits. It reports eleven violations across five keyframes in the bundled model.

The upstream fix updated the RunTrack XML.
