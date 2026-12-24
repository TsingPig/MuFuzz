# 03. Wonik Allegro default pose

The Menagerie Wonik Allegro left-hand model starts with `thj0` and its actuator `tha0` at zero. Both have a declared interval of `[0.263, 1.396]`.

## Finding

The script checks the MuJoCo reset state. It reports one joint position and one actuator control below their declared lower bounds.
