//! Which scenes draw a thing one could name (§8) — a dancer, a skull, a shoal
//! of fish — and not light and pattern alone, told from the preset itself: it
//! puts one of the pack's pictures of things on the screen, or draws a jointed
//! figure, a shape of many parts each placed by which part it is. They are
//! kept as a list, a scene's name a line, `kb/nye/figures.txt`, written by
//! `tests/figures.rs`.

/// The texture pack's pictures of things, as presets name them.
const PICTURES: [&str; 18] = [
    "cartunemask1",
    "chloemall",
    "chloemallcornermask",
    "eyeball",
    "heart",
    "kaite",
    "manyfish",
    "onefish",
    "pic",
    "portal1",
    "portal2",
    "prayerwheel",
    "rose",
    "ruin",
    "shub1",
    "skull",
    "smalltiled_ensign_meat",
    "wrenches",
];
/// The parts of a shape drawn as a figure, and the least of them that are
/// placed each by its number.
const PARTS: u32 = 50;
const PLACED: usize = 8;

/// Whether `name`, as a preset's shader names what it samples, is one of the
/// pictures: `sampler_heart`, or with how it is read, `sampler_fw_heart`.
fn pictured(name: &str) -> bool {
    let bare = ["fw_", "fc_", "pw_", "pc_"]
        .iter()
        .find_map(|p| name.strip_prefix(p))
        .unwrap_or(name);
    PICTURES.contains(&bare)
}

/// How many times `code` asks whether something is a certain whole number:
/// `(i == 3)`, `equal(i, 3)`.
fn asks_which(code: &str) -> usize {
    let code: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    let whole = |s: &str| {
        s.split_once(')')
            .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    let equals = code.split("==").skip(1).filter(|s| whole(s)).count();
    let called = code
        .split("equal(")
        .skip(1)
        .filter(|s| s.split_once(',').is_some_and(|(_, n)| whole(n)))
        .count();
    equals + called
}

/// Whether the preset `text` draws a figure.
pub fn figure(text: &str) -> bool {
    let text = text.to_lowercase();
    let sampled = text.split("sampler_").skip(1).any(|s| {
        let end = s.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        pictured(&s[..end.unwrap_or(s.len())])
    });
    let jointed = |shape: usize| {
        let parts = format!("shapecode_{shape}_num_inst=");
        let many = text
            .lines()
            .filter_map(|l| l.strip_prefix(parts.as_str())?.trim().parse::<u32>().ok())
            .any(|n| n >= PARTS);
        let code = format!("shape_{shape}_per_frame");
        many && text
            .lines()
            .filter_map(|l| l.strip_prefix(code.as_str())?.split_once('='))
            .map(|(_, c)| asks_which(c.split("//").next().unwrap_or(c)))
            .sum::<usize>()
            >= PLACED
    };
    sampled || (0..4).any(jointed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A scene with a picture of a thing in it is one, by whichever name it
    /// is read**; noise and clouds are no things.
    #[test]
    fn a_picture_of_a_thing_is_a_figure() {
        assert!(figure("comp_1=`ret = tex2D(sampler_heart, uv).xyz;"));
        assert!(figure("warp_4=`sampler sampler_fw_Manyfish;"));
        assert!(!figure("comp_1=`ret = tex2D(sampler_main, uv).xyz;"));
        assert!(!figure("comp_1=`tex2D(sampler_pw_noise_lq, uv);"));
        assert!(!figure("comp_1=`tex2D(sampler_hearts, uv);"));
    }

    /// **So is a shape of many parts, each put where that part goes**; a
    /// shape of many alike is a pattern.
    #[test]
    fn a_jointed_shape_is_a_figure() {
        let parts = |n: usize| -> String {
            (0..n)
                .map(|k| format!("shape_1_per_frame{k}=x = x + (part == {k})*0.1; // (a==1)\n"))
                .collect()
        };
        let of = |many: u32, n| figure(&format!("shapecode_1_num_inst={many}\n{}", parts(n)));
        assert!(of(200, 8));
        assert!(!of(200, 7));
        assert!(!of(49, 8));
        assert_eq!(asks_which("equal(instance, 12)+(q1==q2)+(a == 1.5)"), 1);
    }
}
