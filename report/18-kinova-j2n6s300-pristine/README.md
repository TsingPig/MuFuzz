# 18. Kinova Jaco2 J2N6S300 pristine instability

The generated MJCF for `j2n6s300` starts with two joints outside their declared limits. The reset state also produces large accelerations at zero control.

## Finding

The script reports both joint range violations, a peak `|qacc|` of approximately `6.34e7`, and `mjWARN_BADQACC` within 400 simulation steps.
