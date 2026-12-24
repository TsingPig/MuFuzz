# 05. MyoSim shared myolegs keyframes

The bundled snapshot for `myolegs.xml` contains positive `knee_angle_l_rotation3` and `knee_angle_l_translation2` values in its keyframes. Their declared upper limits are close to zero.

## Finding

The script reports eight violations across four keyframes. Each affected pose initializes both auxiliary coordinates above their upper bounds.

The shared model was discussed in the grouped left-knee report. The merged patch changes the legacy OSL XML covered by [report 07](../07-myosim-osl-keyframes/README.md).
