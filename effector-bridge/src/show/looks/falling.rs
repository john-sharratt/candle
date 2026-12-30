//! The drop: the whole house at full warm white at once, falling along half a
//! cosine, cooling through orange to a last red.

/// How long each curve is, in beats of its own tempo.
const LONG: f64 = 6.0;
const SHORT: f64 = 3.5;
/// The fall, in seconds, from which it has the detail of the long curve.
const DETAILED: f64 = 2.0;

/// The tempo it is written at to fall over `seconds`, and its phrases. The
/// last red stands on until the next look takes the room.
pub fn text(seconds: f64) -> (f64, &'static str) {
    match seconds >= DETAILED {
        true => (
            LONG * 60.0 / seconds,
            "1 beat: white 2700 @1>.93\n\
             1 beat: white 2700 @.93>.75\n\
             1 beat: white 2700 @.75>.5\n\
             1 beat: white 2700 @.5>.25\n\
             1/2 beat: white 2700 @.25>.15\n\
             1/2 beat: wash #ffa757>#ff6020 @.4>.24\n\
             1/2 beat: wash #ff6020>#ff1000 @.24>.12\n\
             1 beat: wash #ff0000 @.1",
        ),
        false => (
            SHORT * 60.0 / seconds,
            "1/2 beat: white 2700 @1>.95\n\
             1/2 beat: white 2700 @.95>.81\n\
             1/2 beat: white 2700 @.81>.61\n\
             1/2 beat: white 2700 @.61>.39\n\
             1/2 beat: white 2700 @.39>.19\n\
             1/2 beat: wash #ffa757>#ff2000 @.4>.15\n\
             1 beat: wash #ff0000 @.1",
        ),
    }
}
