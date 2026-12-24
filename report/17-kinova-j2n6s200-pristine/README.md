# 17. Kinova Jaco2 J2N6S200 pristine instability

The generated MJCF for `j2n6s200` starts with two joints outside their declared limits. A zero-control rollout from the same reset state also crosses the acceleration threshold.

## Finding

The script reports both joint range violations and a peak `|qacc|` of approximately `1.41e6` within 400 simulation steps. This exceeds the `1e6` threshold. The simulator warning count is zero.
