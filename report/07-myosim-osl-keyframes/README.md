# 07. MyoSim legacy OSL keyframes

The bundled legacy `myolegs_osl.xml` snapshot initializes left-knee auxiliary coordinates outside their limits, including `knee_angle_l_rotation3` and `knee_angle_l_translation2`.

## Finding

The script reports eleven violations across five keyframes in this snapshot.

The upstream patch clamped the legacy OSL keyframes to their declared ranges. Its regression check reported ten violations in the patch's base revision and zero after the patch.
