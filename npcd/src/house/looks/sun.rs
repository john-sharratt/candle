//! The sun's height over the house (`docs/house_lights.md` §4.2), from where
//! the house is and the clock alone: no sensor and no network call. The
//! almanac's low-precision formulas — good to about a hundredth of a degree in
//! declination, far finer than a room's daylight needs.

/// The sun's height at which it has set or not yet risen: its upper edge on
/// the horizon, refraction counted.
pub const SET: f64 = -0.833;

/// Where the sun stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    /// Degrees over the horizon.
    pub elevation: f64,
    /// Degrees clockwise from true north, 0 to 360.
    pub bearing: f64,
}

/// Where the sun stands at `lat`, `lon` (degrees, north and east positive)
/// at `unix_ms`.
pub fn sun(lat: f64, lon: f64, unix_ms: f64) -> Sun {
    let n = unix_ms / 86_400_000.0 + 2_440_587.5 - 2_451_545.0;
    let l = (280.460 + 0.985_647_4 * n).rem_euclid(360.0);
    let g = (357.528 + 0.985_600_3 * n).rem_euclid(360.0).to_radians();
    let lambda = (l + 1.915 * g.sin() + 0.020 * (2.0 * g).sin()).to_radians();
    let eps = (23.439 - 0.000_000_4 * n).to_radians();
    let ra = (eps.cos() * lambda.sin()).atan2(lambda.cos());
    let dec = (eps.sin() * lambda.sin()).asin();
    let gmst = (18.697_374_558 + 24.065_709_824_419_08 * n).rem_euclid(24.0);
    let hour_angle = (gmst * 15.0 + lon).to_radians() - ra;
    let lat = lat.to_radians();
    let up = lat.sin() * dec.sin() + lat.cos() * dec.cos() * hour_angle.cos();
    let east = -dec.cos() * hour_angle.sin();
    let north = lat.cos() * dec.sin() - lat.sin() * dec.cos() * hour_angle.cos();
    Sun {
        elevation: up.asin().to_degrees(),
        bearing: east.atan2(north).to_degrees().rem_euclid(360.0),
    }
}

/// The sun's elevation over the horizon at `lat`, `lon` at `unix_ms`, in
/// degrees.
pub fn elevation(lat: f64, lon: f64, unix_ms: f64) -> f64 {
    sun(lat, lon, unix_ms).elevation
}

/// Whether the sun is up at `lat`, `lon` at `unix_ms`.
pub fn up(lat: f64, lon: f64, unix_ms: f64) -> bool {
    elevation(lat, lon, unix_ms) > SET
}

/// The next sunset after `from_ms` at `lat`, `lon`, to the minute; `None`
/// where the sun does not set within two days.
pub fn next_set(lat: f64, lon: f64, from_ms: f64) -> Option<f64> {
    const MINUTE: f64 = 60_000.0;
    let mut was = up(lat, lon, from_ms);
    (1..=2 * 24 * 60).find_map(|m| {
        let t = from_ms + f64::from(m) * MINUTE;
        let now = up(lat, lon, t);
        let set = was && !now;
        was = now;
        set.then_some(t)
    })
}

/// When the sun rises and sets in the day of `from_ms` to 24 hours later, to
/// the minute: the first rising and the first setting in it, either `None`
/// where the sun does not cross the horizon that way in the day.
pub fn rise_and_set(lat: f64, lon: f64, from_ms: f64) -> (Option<f64>, Option<f64>) {
    const MINUTE: f64 = 60_000.0;
    let (mut rise, mut set) = (None, None);
    let mut was = up(lat, lon, from_ms);
    for m in 1..=24 * 60 {
        let t = from_ms + f64::from(m) * MINUTE;
        let now = up(lat, lon, t);
        match (was, now) {
            (false, true) if rise.is_none() => rise = Some(t),
            (true, false) if set.is_none() => set = Some(t),
            _ => {}
        }
        was = now;
    }
    (rise, set)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unix milliseconds of a UTC date and time.
    fn utc(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> f64 {
        chrono::NaiveDate::from_ymd_opt(y, mo, d)
            .unwrap()
            .and_hms_opt(h, mi, 0)
            .unwrap()
            .and_utc()
            .timestamp_millis() as f64
    }

    fn near(a: f64, b: f64, by: f64) {
        assert!((a - b).abs() < by, "{a} is not within {by} of {b}");
    }

    /// **The sun stands where the almanac puts it**: at the June solstice's
    /// noon at Greenwich, 90° less the latitude plus the tilt; overhead on
    /// the equator at the March equinox's noon; at the December solstice's
    /// noon at 34° south, 90° less 34° plus the tilt; and under the horizon
    /// at midnight.
    #[test]
    fn the_sun_stands_where_the_almanac_puts_it() {
        near(elevation(51.4769, 0.0, utc(2024, 6, 21, 12, 2)), 61.96, 0.1);
        near(elevation(0.0, 0.0, utc(2024, 3, 20, 12, 7)), 89.8, 0.4);
        // 150° east: local noon is 02:00 UTC.
        near(
            elevation(-34.0, 150.0, utc(2024, 12, 21, 1, 58)),
            79.44,
            0.1,
        );
        assert!(elevation(-34.0, 150.0, utc(2024, 12, 21, 14, 0)) < -20.0);
    }

    /// **The sun goes round by its bearing**: at 34° south in midsummer it
    /// rises south of east, crosses north at noon and sets south of west.
    #[test]
    fn the_sun_goes_round() {
        let at = |h, m| sun(-34.0, 150.0, utc(2024, 12, 21, h, m)).bearing;
        near(at(8, 50), 242.0, 3.0);
        near(at(5, 0), 270.0, 8.0);
        let noon = at(1, 58);
        assert!(!(3.0..=357.0).contains(&noon), "{noon} is not north");
        near(
            sun(-34.0, 150.0, utc(2024, 12, 20, 19, 0)).bearing,
            118.0,
            3.0,
        );
    }

    /// **The next sunset is found to the minute**, and none where the sun
    /// does not set: at the pole in midsummer.
    #[test]
    fn the_next_sunset_is_found() {
        // 34° south, 150° east, midsummer: the sun sets about 19:00 local,
        // 09:00 UTC, an hour either way for the longitude within its zone.
        let set = next_set(-34.0, 150.0, utc(2024, 12, 21, 2, 0)).unwrap();
        assert!(set > utc(2024, 12, 21, 8, 30) && set < utc(2024, 12, 21, 9, 30));
        assert!(up(-34.0, 150.0, set - 60_000.0));
        assert!(!up(-34.0, 150.0, set));
        assert_eq!(next_set(89.0, 0.0, utc(2024, 6, 21, 0, 0)), None);
    }

    /// **A day's sunrise and sunset are found to the minute**, each the
    /// moment the sun crosses the horizon that way; at the pole in midsummer
    /// there are neither.
    #[test]
    fn a_days_sunrise_and_sunset() {
        // 34° south, 150° east, from 14:00 UTC (midnight local): sunrise
        // about 19:40 UTC, sunset about 09:00 UTC the next day.
        let from = utc(2024, 12, 21, 14, 0);
        let (rise, set) = rise_and_set(-34.0, 150.0, from);
        let (rise, set) = (rise.unwrap(), set.unwrap());
        assert!(rise > utc(2024, 12, 21, 18, 30) && rise < utc(2024, 12, 21, 20, 30));
        assert!(set > utc(2024, 12, 22, 8, 30) && set < utc(2024, 12, 22, 9, 30));
        assert!(!up(-34.0, 150.0, rise - 60_000.0) && up(-34.0, 150.0, rise));
        assert_eq!(
            rise_and_set(89.0, 0.0, utc(2024, 6, 21, 0, 0)),
            (None, None)
        );
    }
}
