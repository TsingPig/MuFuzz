# 19. iCub pristine instability

The generated MJCF for the `iCubGazeboV2_5` model starts with two joint positions outside their limits and exhibits an acceleration spike at zero control.

## Finding

The script checks the reset state and steps the model at zero control for up to 400 steps. It reports two joint limit violations, a peak `|qacc|` of approximately `1.68e9`, and `mjWARN_BADQACC`.

The bundled MJCF and meshes derive from the `robotology/icub-models` asset under the accompanying CC BY-SA license.
