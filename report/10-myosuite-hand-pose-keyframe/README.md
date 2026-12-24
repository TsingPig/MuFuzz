# 10. MyoSuite hand-pose keyframe

The legacy `myohand_pose.xml` initializes `pm2_flexion` to approximately `-0.04581 rad` in a keyframe. The joint's declared lower limit is zero.

## Finding

The script reports one joint range violation.

MyoSuite 3 replaced the legacy XML with recipe-built hand environments. The upstream range check passed on the replacement environments.
