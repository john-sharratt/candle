//! A mission as a character reads it whose world has a workspace
//! (`docs/world_workspace.md` §3).
//!
//! No table of npcd's stands in such a world, so nothing here names one: the character
//! ticks its steps off and ends the mission with tools of its own. A step is plain text,
//! also when it names a program: nothing but the character signs it off.

use super::*;

impl Mission {
    /// The steps such a character works through: all but the way back to a table, which the
    /// engine gives a mission of the worlds that have one.
    pub fn own_steps(&self) -> impl Iterator<Item = &Todo> {
        self.todo
            .iter()
            .filter(|t| !(t.reports && t.text == TO_THE_TABLE))
    }

    /// The steps it may tick off, each on one line as the grammar offers it. One that waits
    /// for an authorizer is not among them.
    pub fn steps_to_tick(&self) -> Vec<String> {
        self.own_steps()
            .filter(|t| !t.done && !t.critical)
            .map(|t| one_line(&t.text))
            .filter(|t| !t.is_empty())
            .collect()
    }

    /// The step that `said` names, in the mission's own words, when it may be ticked off.
    pub fn step_named(&self, said: &str) -> Option<&str> {
        let said = one_line(said).to_lowercase();
        self.own_steps()
            .filter(|t| !t.done && !t.critical)
            .find(|t| one_line(&t.text).to_lowercase() == said)
            .map(|t| t.text.as_str())
    }

    /// The mission as the section its prompt carries under "What has been asked of you:".
    pub fn workspace_text(&self) -> String {
        let mut out = self.mission_text();
        let steps: Vec<String> = self.own_steps().map(Todo::line).collect();
        let tick = match steps.is_empty() {
            true => "",
            false => " Tick each step off with `mission_step` once it is done.",
        };
        if !steps.is_empty() {
            out.push_str("\nThe steps that see it through:\n");
            out.push_str(&steps.join("\n"));
        }
        out.push_str(&format!(
            "\nCarry it out.{tick} You end it yourself: with `mission_done` and what came of \
             it, or with `mission_cancel` and why, if it cannot be done or is no longer worth \
             doing."
        ));
        out
    }

    /// [`Self::workspace_text`] and the fingerprint of it.
    pub fn workspace_prompt(&self) -> MissionPrompt {
        let text = self.workspace_text();
        let mut h = DefaultHasher::new();
        text.hash(&mut h);
        MissionPrompt {
            text,
            fingerprint: h.finish(),
        }
    }

    /// The mission as the line that rouses a character it has just been given to.
    pub fn workspace_standing_text(&self) -> String {
        format!("What has been asked of you: {}", self.workspace_text())
    }
}

/// `text` with every run of white space as one space.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lodged(todo: Vec<Todo>) -> Mission {
        let by = "u_op".to_string();
        Mission::new("Hold the shelf.", todo, Origin::Lodged { by })
    }

    /// **It says how it is ended and names no table**, the way back to one that the engine
    /// gave it left out, and a step the lodger wrote about a report kept.
    #[test]
    fn it_is_read_without_a_table() {
        let mut m = lodged(vec![
            Todo::new("std/count --shelf 4\n  until it is empty"),
            Todo::new("report the sum to Ann"),
            Todo::report(TO_THE_TABLE),
        ]);
        assert!(m.check_off("report the sum to Ann", StepOutcome::Achieved));
        let text = m.workspace_text();
        assert_eq!(
            text,
            "Hold the shelf.\nThe steps that see it through:\n[ ] std/count --shelf 4\n  until \
             it is empty\n[done] report the sum to Ann\nCarry it out. Tick each step off with \
             `mission_step` once it is done. You end it yourself: with `mission_done` and what \
             came of it, or with `mission_cancel` and why, if it cannot be done or is no longer \
             worth doing."
        );
        assert!(!lodged(Vec::new()).workspace_text().contains("step"));
    }

    /// A step is offered on one line and found again by it; one that is signed off, waits
    /// for an authorizer or is the table's is neither.
    #[test]
    fn a_step_is_named_on_one_line() {
        let mut m = lodged(vec![
            Todo::new("std/count\n  --shelf 4"),
            Todo::new("sort it"),
            Todo::critical("burn it"),
            Todo::report(TO_THE_TABLE),
        ]);
        m.check_off("sort it", StepOutcome::Achieved);
        assert_eq!(m.steps_to_tick(), ["std/count --shelf 4"]);
        assert_eq!(
            m.step_named("STD/count --shelf  4"),
            Some("std/count\n  --shelf 4")
        );
        for other in ["sort it", "burn it", TO_THE_TABLE, ""] {
            assert_eq!(m.step_named(other), None, "{other}");
        }
    }

    /// What is read anew is sealed anew, and nothing else is.
    #[test]
    fn the_fingerprint_is_of_what_is_read() {
        let steps = || vec![Todo::new("count"), Todo::new("sort")];
        let mut m = lodged(steps());
        let before = m.workspace_prompt();
        assert_eq!(before, lodged(steps()).workspace_prompt());
        m.check_off("count", StepOutcome::Achieved);
        assert_ne!(before.fingerprint, m.workspace_prompt().fingerprint);
    }
}
