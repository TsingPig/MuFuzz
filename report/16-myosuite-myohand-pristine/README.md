# 16. MyoSuite MyoHand Pen and SAR pristine instability

The `myohand_pen` and `myohand_sar` models develop extreme generalized acceleration when stepped from their shipped reset states at zero control.

## Finding

The script runs each model for up to 400 simulation steps with its shipped solver settings. Peak `|qacc|` is approximately `5.85e7` for Pen and `6.32e9` for SAR. Both runs raise `mjWARN_BADQACC`.

The upstream maintainer confirmed stable behavior for the updated models in MyoSuite 3.
