// SPDX-License-Identifier: AGPL-3.0-only

//! The interface scale: one number that makes everything the toolkit draws
//! larger.
//!
//! It exists because of bug report cd06861d, filed anonymously from Windows:
//! "Is there a way to zoom in on the gui. I can't read what's on my screen. The
//! color scheme doesn't have much contrast but that not a problem if the
//! fontsize would be bigger." There was no way, and they were right to ask.
//!
//! # A multiplier, and not a font size
//!
//! The text sizes in `theme.rs` are not free variables. Every fixed number in
//! the layout was chosen against them: the body rows' heights, the offsets the
//! top menus drop from, the widths of the tool strip and the properties panel,
//! the character count a file name is cut to. Enlarging the text alone
//! overflows every one of those, and each would need its own repair.
//!
//! So the value here is handed to iced as its application scale factor, which
//! enlarges the whole logical coordinate space instead: text, icons, buttons,
//! panels, menus, the navigation cube, the gizmo and the resize grips grow
//! together and stay in proportion. Nothing is stretched -- glyphs are
//! rasterised again at the larger physical size -- and the 3D view keeps the
//! window's native resolution, because only its rectangle changes.
//!
//! **It multiplies whatever the system already applies** and never replaces it
//! (`iced_winit-0.14.0/src/window/state.rs:66-69`). A display the system
//! scales to 150% and an interface scale of 125% lay out at 1.875. That is
//! also why the application never chooses a scale by itself: iced has already
//! honoured the system's, and a second guess would double a setting that was
//! correct.
//!
//! # A whole percent from one table
//!
//! [`STEPS`] is the only place the allowed values are written. The control,
//! the shortcuts, the file's header, the parser and the hint all read it.
//!
//! Steps, and not a continuous value, for two reasons. A control dragged to
//! change the scale is rescaled under the pointer that is dragging it, so the
//! value runs away. And every distinct factor rasterises its own set of glyphs
//! into the atlas, which a short table bounds and a slider would not.
//!
//! **[`Scale`] can hold nothing but a member of that table**, and that is what
//! makes a hand-edited file safe. iced divides the window by this number
//! (`iced_graphics-0.14.0/src/viewport.rs:18-21`), so a zero, a negative or a
//! NaN would lay the interface out in an infinite or undefined space with no
//! control left on screen to undo it. Whatever the file says, what comes out
//! of [`load`] is one of [`STEPS`].
//!
//! # The floor is the default
//!
//! Nobody asked for a smaller interface, and stopping at 100% buys something
//! that matters more than the steps it gives up: **holding ctrl `-` always
//! arrives at the default and stops there**, on every keyboard layout. The
//! reset chord cannot promise that, because `0` is a shifted key on AZERTY
//! and on Czech layouts. With steps below the default, the one chord that
//! works everywhere would overshoot it.

use std::path::Path;

/// The file the scale is kept in.
const FILE: &str = "interface.conf";
/// The one key in it. A percentage and not a factor, because it is what the
/// readout shows and so what somebody opening the file expects to find.
const KEY: &str = "scale_percent";

/// Every scale the interface can be drawn at, as whole percentages, smallest
/// first.
///
/// **The first is the default and the last is the largest**, and both are read
/// from here rather than written again: see [`Scale::DEFAULT`] and
/// [`Scale::LARGEST`].
///
/// 200% is where it stops because of the smallest screen this has to stay
/// usable on. A 1366x768 laptop at 200% is 683 layout pixels wide, which still
/// holds the widest fixed card: the bug report's, 520 and its padding of 16 a
/// side. At 250% the same screen is 546 wide and does not, and nothing in the
/// interface scrolls sideways.
pub const STEPS: [u16; 5] = [100, 125, 150, 175, 200];

/// One of [`STEPS`].
///
/// The field is private so that the only ways to make one are the two
/// constants, [`Scale::stepped`] and [`Scale::nearest`], each of which can
/// only produce a member of the table. See the module documentation for why
/// that is worth a type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Scale(u16);

/// Which way to move through [`STEPS`].
///
/// A direction and not a target value, because all three routes to a change --
/// the chords, the two buttons on the welcome screen and the same two in the
/// Help menu -- are "one more", "one less" or "back to normal". None of them
/// names a percentage, so none of them can name a wrong one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleStep {
    /// One step up the table.
    Larger,
    /// One step down it.
    Smaller,
    /// Back to [`Scale::DEFAULT`], from anywhere.
    Reset,
}

impl Scale {
    /// What a first run, a missing file and an unreadable one all get.
    pub const DEFAULT: Scale = Scale(STEPS[0]);
    /// The top of the table.
    pub const LARGEST: Scale = Scale(STEPS[STEPS.len() - 1]);

    /// The scale as the whole percentage the file and the readout show.
    pub fn percent(self) -> u16 {
        self.0
    }

    /// The scale as the multiplier iced wants.
    pub fn factor(self) -> f32 {
        f32::from(self.0) / 100.0
    }

    /// The scale one step away, or `None` when there is no such step.
    ///
    /// `None` is how a caller learns it is at an end, which is what lets the
    /// button there be drawn as unavailable and the chord say why nothing
    /// happened. `Reset` always has an answer, and at the default that answer
    /// is the scale it started from.
    pub fn stepped(self, step: ScaleStep) -> Option<Scale> {
        match step {
            ScaleStep::Larger => STEPS.iter().copied().find(|&percent| percent > self.0).map(Scale),
            ScaleStep::Smaller => {
                STEPS.iter().rev().copied().find(|&percent| percent < self.0).map(Scale)
            }
            ScaleStep::Reset => Some(Scale::DEFAULT),
        }
    }

    /// The step closest to a percentage somebody wrote by hand.
    ///
    /// Anything finite lands on a real step, so a value below the table reads
    /// as the smallest and one above it as the largest. **A tie goes to the
    /// smaller step**, which is what the strict comparison is for: of the two
    /// ways to be wrong about `137.5`, the smaller interface is the one that
    /// still fits the window it opens in.
    ///
    /// A value that is not finite is nobody's idea of a size, and reads as the
    /// default.
    pub fn nearest(percent: f64) -> Scale {
        if !percent.is_finite() {
            return Scale::DEFAULT;
        }
        // Clamped into the table before any distance is measured, and the
        // clamp is not a shortcut. From far enough away every step is the
        // same distance in floating point -- `100.0 - 1e40` and `200.0 - 1e40`
        // are one and the same number -- so nothing would ever compare nearer
        // than the first step, and an absurdly large value would read as the
        // SMALLEST scale.
        let percent = percent.clamp(f64::from(STEPS[0]), f64::from(STEPS[STEPS.len() - 1]));
        let distance = |step: u16| (f64::from(step) - percent).abs();
        let mut nearest = STEPS[0];
        for step in STEPS {
            if distance(step) < distance(nearest) {
                nearest = step;
            }
        }
        Scale(nearest)
    }
}

/// `125%`, which is how the readout, the status line and the diagnostics all
/// write it.
impl std::fmt::Display for Scale {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}%", self.0)
    }
}

/// What the file says the scale is, before anyone has judged whether it is a
/// number.
///
/// **The first occurrence of the key answers**, as `welcome.rs` reads its own:
/// a file with the key twice is a file somebody edited, and the line they will
/// look at first is the first one.
///
/// **A byte-order mark in front of the file is not part of the key.** Notepad
/// saving as "UTF-8 with BOM" puts U+FEFF before the first character, and the
/// shared scanner trims with `str::trim`, which does not count that character
/// as white space. A file made by hand with the key on its first line then
/// had a key spelt `\u{feff}scale_percent`, matched nothing, and read as the
/// default with no word of complaint -- from a file that looks correct in
/// every editor, made by somebody who could not read the interface well
/// enough to use the control. One mark is taken off the front and no more.
/// A file this application wrote was never affected: its first line is a
/// comment, so a mark added to it later lands on a line that is skipped.
///
/// Its own function so that the test which mangles this file can count how
/// many of its mutants still get this far, through the code that really
/// decides it.
fn value_in(text: &str) -> Option<&str> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    crate::paths::entries(text).find(|(key, _)| *key == KEY).map(|(_, value)| value)
}

/// The scale a value from the file means.
///
/// Read as a float and then snapped, and not as an integer, for two reasons.
/// `125.0` is a reasonable thing to type. And **a float is the only parse that
/// tells an absurd number from garbage**: `1e9` and `1e40` are finite, so they
/// clamp to the largest step as any other too-large number does, where an
/// integer parse would have refused both and silently dropped to the default.
///
/// One trailing `%` is allowed, because the interface shows the value with one
/// and somebody will copy what they see.
fn from_value(value: &str) -> Scale {
    value
        .strip_suffix('%')
        .unwrap_or(value)
        .trim()
        .parse::<f64>()
        .map_or(Scale::DEFAULT, Scale::nearest)
}

/// The scale a config text asks for, and the default when it does not say.
fn parse(text: &str) -> Scale {
    value_in(text).map_or(Scale::DEFAULT, from_value)
}

/// The same, from whatever bytes were on disk.
///
/// Bytes that are not UTF-8 are not a settings file. `read_to_string` would
/// have said so with an error; reading bytes and deciding here keeps that case
/// in the pure half, where a test can reach it without a file.
fn parse_bytes(bytes: &[u8]) -> Scale {
    std::str::from_utf8(bytes).map_or(Scale::DEFAULT, parse)
}

/// The file's whole text for a scale.
///
/// The header lists the steps and names the default from [`STEPS`] itself, so
/// the comment a user reads before editing cannot disagree with what the
/// parser will accept.
fn render(scale: Scale) -> String {
    let steps = STEPS.map(|step| step.to_string()).join(" ");
    format!(
        "# BrokkrSculpt interface scale.\n\
         # A whole percent, one of {steps}. Delete this file for {}.\n\
         {KEY} = {}\n",
        Scale::DEFAULT,
        scale.percent(),
    )
}

/// Split out so the tests can point it at a file of their own, the way
/// `welcome::read_from` and `Palette::load_from` are.
///
/// **Never rewrites what it could not read.** A file this build does not
/// understand may be one a newer build wrote, and the default is a perfectly
/// good answer to give without destroying it.
fn read_from(path: Option<&Path>) -> Scale {
    let Some(bytes) = path.and_then(|path| std::fs::read(path).ok()) else {
        return Scale::DEFAULT;
    };
    parse_bytes(&bytes)
}

/// The writing half, at a path the caller chose. Worded as `Palette::save`
/// words its own failures, so the two read alike in the status line.
fn write_to(path: &Path, scale: Scale) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|why| format!("could not create {}: {why}", parent.display()))?;
    }
    std::fs::write(path, render(scale))
        .map_err(|why| format!("could not write {}: {why}", path.display()))
}

/// The scale chosen on this machine, or the default.
///
/// Every way of not finding one is the default: no config directory, no file,
/// a file that cannot be read, one that is not text, one without the key and
/// one whose value is not a number. None of them is reported, because a first
/// run is the first of those and has nothing wrong with it.
pub fn load() -> Scale {
    read_from(crate::paths::config_file(FILE).as_deref())
}

/// Remember the scale, and say why not when it cannot be remembered.
///
/// Returns the failure rather than dropping it, unlike the welcome tick: a
/// scale that silently fails to stick sends somebody who cannot read the
/// screen back to an unreadable one at the next launch, with nothing to tell
/// them it will happen.
///
/// **Inert under `cfg(test)`, deliberately**, the way `Palette::save` and the
/// update journal's `record` are. The scale chords are dispatched through the
/// real `update` by the application's tests, and a writer that honoured them
/// would rewrite the `interface.conf` of whoever runs the suite. That is not
/// hypothetical: on 2026-09-05 a test sending `PaletteSynced` replaced the
/// synced `filaments.conf` on the developer's machine with its own fixture. A
/// test that wants the file goes through [`write_to`] and a path of its own.
///
/// Inert is not the same as always succeeding. A test can ask for the failure
/// instead, through [`SavesFail`], and still no file is touched.
pub fn save(scale: Scale) -> Result<(), String> {
    #[cfg(test)]
    {
        if SAVES_FAIL.get() {
            return Err(SavesFail::WHY.to_string());
        }
    }
    if cfg!(test) {
        return Ok(());
    }
    let Some(path) = crate::paths::config_file(FILE) else {
        return Err("no config directory to write to".to_string());
    };
    write_to(&path, scale)
}

#[cfg(test)]
thread_local! {
    /// Whether [`save`] fails on this thread. See [`SavesFail`].
    static SAVES_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While one of these is alive, every [`save`] on its thread fails.
///
/// **What the application does after a save that failed is the part that
/// matters, and nothing could show it one.** `save` is inert under test, so
/// the application's tests only ever saw the write succeed -- and the failure
/// they could not reach is the one that sends somebody back to an unreadable
/// screen at the next launch. This makes the failure without making a file:
/// no path is opened, no directory is looked for and no environment variable
/// is read or set.
///
/// Per thread, as the counters in `brokkr-core` are and for their reason: the
/// suite runs its tests on parallel threads, and a shared switch would fail
/// the saves of whichever other test happened to be running. And a guard
/// rather than a setter, so that a test which panics half way still puts the
/// switch back for whatever the harness runs on that thread next.
#[cfg(test)]
pub(crate) struct SavesFail(());

#[cfg(test)]
impl SavesFail {
    /// What a failed save says, worded as [`write_to`] words a real one.
    pub(crate) const WHY: &'static str = "could not write /scratch/interface.conf: read-only";

    /// Make every save on this thread fail until the value is dropped.
    pub(crate) fn on_this_thread() -> Self {
        SAVES_FAIL.set(true);
        SavesFail(())
    }
}

#[cfg(test)]
impl Drop for SavesFail {
    fn drop(&mut self) {
        SAVES_FAIL.set(false);
    }
}

/// The size to ask for at launch, and whether to open maximised.
///
/// **iced multiplies the size it is given by the application's scale** before
/// it asks for the window (`iced_winit-0.14.0/src/conversion.rs:39-42`), so
/// passing its default through at 200% would open a window twice as wide and
/// twice as tall as the one this application has always opened, on a screen
/// that may not hold it. Dividing first cancels that, and the window opens the
/// size it does at 100%. The default is read from iced and not written again
/// here, so the two cannot drift.
///
/// That window now holds less: the same pixels show a smaller layout. So
/// above the default it also opens maximised (`conversion.rs:43`), because
/// somebody who asked for a larger interface needs the room and should not
/// have to find the maximise button to get it. At the default nothing changes
/// from the build before this existed.
pub fn launch_window(scale: Scale) -> (iced::Size, bool) {
    (iced::window::Settings::default().size / scale.factor(), scale > Scale::DEFAULT)
}

/// The chords, in one line, for the places that draw the control.
///
/// "ctrl" on every platform, as every other key label in the application says
/// it, although on a Mac the key is cmd. The percentage is the default's own,
/// so the line cannot outlive a change to the table.
pub fn hint() -> String {
    format!("ctrl + larger, ctrl - smaller, ctrl 0 back to {}", Scale::DEFAULT)
}

/// What the status line says when a change is refused because a gesture is
/// held.
///
/// It names what to let go of, and not merely that something is in the way: a
/// refusal that does not say how to get past it reads as a key that does not
/// work.
pub const REFUSED: &str =
    "interface scale unchanged — release the mouse button, or the s or u key, first";

/// What the status line says after the scale changed, or was reset to what it
/// already was.
///
/// **"could not" is load bearing.** The header colours a status as an error
/// when it contains that phrase (`app/panel.rs`), and a save that failed
/// without it would be drawn in the same quiet grey as one that worked.
pub fn said(scale: Scale, saved: &Result<(), String>) -> String {
    match saved {
        Ok(()) => format!("interface scale {scale}"),
        Err(why) => format!("interface scale {scale} — could not save it: {why}"),
    }
}

/// What the status line says when a step was asked for and there is none.
///
/// A held chord repeats until it runs out of table, so this is the line most
/// people will end on, and it has to read as an answer and not as a failure.
pub fn said_at_the_end(scale: Scale) -> String {
    let which = if scale == Scale::LARGEST { "largest" } else { "smallest" };
    format!("interface scale {scale} — that is the {which}")
}

/// The display line of the diagnostics.
///
/// The report that asked for larger text could not be diagnosed for want of
/// exactly these: whether the system was already scaling, by how much, and how
/// large a window the interface had to fit in. `measured` is the whole window
/// in physical pixels and the factor iced laid it out with, which is the
/// system's factor times this scale -- so dividing by the scale recovers the
/// system's, and dividing the window by the factor gives the layout's size.
///
/// **`None` is said out loud and never guessed at.** Nothing is known before
/// the first frame is drawn, nor in the frame after the scale changed, when
/// the factor on hand was measured against the old one. A factor that is not
/// finite and positive is treated the same way: dividing by it would print
/// `inf` or `NaN` in the one line a reader is scanning for facts.
pub fn describe(scale: Scale, measured: Option<((u32, u32), f32)>) -> String {
    match measured {
        Some(((width, height), factor)) if factor.is_finite() && factor > 0.0 => format!(
            "display: interface scale {scale}, os scale {:.2}, window {width}x{height} px, \
             layout {:.0}x{:.0}",
            factor / scale.factor(),
            width as f32 / factor,
            height as f32 / factor,
        ),
        _ => format!(
            "display: interface scale {scale}, os scale and window size not known yet \
             (no frame drawn)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("brokkr-interface-{name}-{}", std::process::id()))
    }

    /// Every step, as the type the rest of the application holds.
    fn every_scale() -> [Scale; 5] {
        STEPS.map(Scale)
    }

    /// **The floor is the default**, and that is the property the way home
    /// rests on: holding ctrl `-` has to stop at 100% and not below it.
    ///
    /// The factors are checked as well because they are what reaches iced, and
    /// iced divides by them.
    #[test]
    fn the_steps_rise_from_the_default_and_every_one_is_a_usable_factor() {
        assert!(
            STEPS.windows(2).all(|pair| pair[0] < pair[1]),
            "the steps are not strictly ascending: {STEPS:?}"
        );
        assert_eq!(Scale::DEFAULT.percent(), 100, "the default is not 100%");
        assert_eq!(Scale::DEFAULT, Scale(STEPS[0]), "the default is not the first step");
        assert_eq!(STEPS.iter().min(), Some(&100), "a step sits below the default");
        assert_eq!(Scale::LARGEST.percent(), 200, "the largest is not 200%");
        assert_eq!(Scale::LARGEST, Scale(STEPS[4]), "the largest is not the last step");
        assert_eq!(
            every_scale().map(Scale::factor),
            [1.0, 1.25, 1.5, 1.75, 2.0],
            "a step does not turn into the factor its percentage names"
        );
        for scale in every_scale() {
            assert!(
                scale.factor().is_finite() && scale.factor() >= 1.0,
                "{scale} would hand iced the factor {}",
                scale.factor()
            );
        }
    }

    /// A held chord repeats, so both ends have to answer `None` and stay
    /// where they are rather than wrap or walk off the table.
    #[test]
    fn larger_and_smaller_walk_every_step_and_stop_at_the_ends() {
        let mut scale = Scale::DEFAULT;
        let mut climbed = vec![scale.percent()];
        while let Some(next) = scale.stepped(ScaleStep::Larger) {
            scale = next;
            climbed.push(scale.percent());
            assert!(climbed.len() <= STEPS.len(), "larger never ran out: {climbed:?}");
        }
        assert_eq!(climbed, [100, 125, 150, 175, 200]);
        assert_eq!(Scale::LARGEST.stepped(ScaleStep::Larger), None);

        let mut descended = vec![scale.percent()];
        while let Some(next) = scale.stepped(ScaleStep::Smaller) {
            scale = next;
            descended.push(scale.percent());
            assert!(descended.len() <= STEPS.len(), "smaller never ran out: {descended:?}");
        }
        assert_eq!(descended, [200, 175, 150, 125, 100]);
        assert_eq!(Scale::DEFAULT.stepped(ScaleStep::Smaller), None);

        for scale in every_scale() {
            assert_eq!(
                scale.stepped(ScaleStep::Reset),
                Some(Scale(100)),
                "reset from {scale} did not arrive at the default"
            );
        }
    }

    /// Garbage is the default and not the largest step, the smallest step or
    /// a crash. `inf` and `NaN` are in the list because the float parser
    /// accepts both as numbers, and `1e999` because it overflows to infinity
    /// without being an error.
    #[test]
    fn a_value_that_is_not_a_number_is_the_default() {
        for value in ["", "abc", "NaN", "inf", "-inf", "1e999", "%", "0x7d"] {
            assert_eq!(
                parse(&format!("scale_percent = {value}\n")),
                Scale(100),
                "{value:?} was read as a scale"
            );
        }
        // The control: the same line with a number in it is read, so the
        // defaults above are the parser's verdict and not a key that never
        // matched.
        assert_eq!(parse("scale_percent = 150\n"), Scale(150));
    }

    /// A number outside the table is still a number, and clamps. `1.5` is in
    /// the list because it is what somebody who thinks in factors will type.
    ///
    /// `1e40` is there because it failed. It is finite, so it is not garbage,
    /// but from that far away every step is the same distance in floating
    /// point, and a nearest-step search that had not clamped first answered
    /// with the first step it looked at: the SMALLEST, for the largest number
    /// in the list.
    #[test]
    fn zero_a_negative_and_an_absurd_value_all_land_on_a_real_step() {
        for value in ["0", "-150", "1.5"] {
            assert_eq!(from_value(value), Scale(100), "{value:?} did not clamp to the smallest");
        }
        for value in ["5000", "1e9", "1e40"] {
            assert_eq!(from_value(value), Scale(200), "{value:?} did not clamp to the largest");
        }
    }

    /// Snapping is to the nearer step, and an exact tie goes DOWN.
    #[test]
    fn a_value_between_two_steps_takes_the_nearer_one_and_a_tie_goes_down() {
        assert_eq!(from_value("130"), Scale(125));
        assert_eq!(from_value("140"), Scale(150));
        assert_eq!(from_value("137.5"), Scale(125), "a tie between 125 and 150 went up");
        assert_eq!(from_value("112.5"), Scale(100), "a tie between 100 and 125 went up");
        // The spellings somebody copying the readout, or writing a float, will
        // use. 125 and not the default, so a spelling that failed to parse
        // could not pass by accident.
        for value in ["125", "125%", "125 %", "125.0", "+125"] {
            assert_eq!(from_value(value), Scale(125), "{value:?} was not read as 125%");
        }
    }

    /// What is written is what is read, and the header a user reads before
    /// editing lists exactly the values the parser accepts.
    #[test]
    fn every_step_survives_a_round_trip_through_the_file_format() {
        for scale in every_scale() {
            assert_eq!(parse(&render(scale)), scale, "{scale} did not survive the file format");
        }
        // The whole file, written out, so a reworded header or a renamed key
        // shows up here as a difference somebody has to mean.
        assert_eq!(
            render(Scale(125)),
            "# BrokkrSculpt interface scale.\n\
             # A whole percent, one of 100 125 150 175 200. Delete this file for 100%.\n\
             scale_percent = 125\n"
        );
    }

    /// A first run has no file, and a machine with no home has no directory
    /// to look in. Neither is an error.
    #[test]
    fn a_missing_file_and_no_config_directory_are_both_the_default() {
        let path = scratch("missing");
        let _ = std::fs::remove_file(&path);
        assert_eq!(read_from(Some(&path)), Scale(100));
        assert_eq!(read_from(None), Scale(100), "no config directory was not the default");
    }

    /// Through a real file, every step, including the parent directory being
    /// made on the way: a first save is usually the first thing ever written
    /// to the config directory.
    #[test]
    fn the_scale_survives_being_written_and_read_back() {
        let directory = scratch("roundtrip");
        let _ = std::fs::remove_dir_all(&directory);
        let path = directory.join("interface.conf");
        for scale in every_scale() {
            write_to(&path, scale).expect("temp is writable");
            assert_eq!(read_from(Some(&path)), scale, "{scale} did not stick");
        }
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// A file that is not a settings file reads as the default, and a key
    /// that is not ours does not answer for ours.
    #[test]
    fn a_corrupt_file_and_somebody_elses_key_are_the_default() {
        let path = scratch("corrupt");
        // The control first: this path, read by this function, does yield a
        // scale when the file is good, so every default below is a verdict on
        // the content.
        std::fs::write(&path, "scale_percent = 175\n").expect("temp is writable");
        assert_eq!(read_from(Some(&path)), Scale(175));

        std::fs::write(&path, "\u{0}not a config at all\n[section]\n").expect("temp is writable");
        assert_eq!(read_from(Some(&path)), Scale(100), "NUL bytes were read as a scale");

        // Not UTF-8 anywhere in the file, with a perfectly good line after it:
        // a file that is not text is not trusted for the part that looks like
        // text.
        std::fs::write(&path, b"\xff\xfe\xc0\nscale_percent = 175\n").expect("temp is writable");
        assert_eq!(read_from(Some(&path)), Scale(100), "bytes that are not text were read");

        std::fs::write(&path, "something_else = 200\n").expect("temp is writable");
        assert_eq!(read_from(Some(&path)), Scale(100), "another key answered for ours");

        // The first occurrence wins, in both orders, so neither "the last"
        // nor "the larger" can pass for it.
        std::fs::write(&path, "scale_percent = 150\nscale_percent = 200\n")
            .expect("temp is writable");
        assert_eq!(read_from(Some(&path)), Scale(150), "the second occurrence won");
        std::fs::write(&path, "scale_percent = 200\nscale_percent = 150\n")
            .expect("temp is writable");
        assert_eq!(read_from(Some(&path)), Scale(200), "the second occurrence won");
        let _ = std::fs::remove_file(&path);
    }

    /// **A file made by hand in Notepad is read for what it says.**
    ///
    /// "UTF-8 with BOM" is one of the encodings Notepad offers, and it puts
    /// three bytes in front of the first character. A file somebody typed
    /// from nothing has the key on that first line, so the mark was glued to
    /// the key, the key matched nothing, and 150 read as 100.
    ///
    /// The control is the same bytes under somebody else's key. Taking the
    /// mark off must not be what makes a line ours.
    #[test]
    fn a_byte_order_mark_in_front_of_the_key_does_not_hide_it() {
        assert_eq!(
            parse_bytes(b"\xef\xbb\xbfscale_percent = 150\r\n"),
            Scale(150),
            "a byte-order mark before the key hid the key"
        );
        assert_eq!(
            parse_bytes(b"\xef\xbb\xbfsomething_else = 150\r\n"),
            Scale(100),
            "another key answered for ours once the mark was off it"
        );
        // And in front of a file this application wrote, where the mark lands
        // on the header's first line: read before, and still read.
        let marked = format!("\u{feff}{}", render(Scale(175)));
        assert_eq!(parse_bytes(marked.as_bytes()), Scale(175));
    }

    /// A seeded xorshift, so a failure is reproducible from the seed printed
    /// with it. Hand rolled as `brokkr-core`'s own is: `rand` is not a
    /// dependency of this workspace.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, limit: usize) -> usize {
            if limit == 0 { 0 } else { (self.next() % limit as u64) as usize }
        }

        fn byte(&mut self) -> u8 {
            (self.next() >> 24) as u8
        }
    }

    /// **Whatever is on disk, what comes out is one of the steps.**
    ///
    /// This is the property the whole type exists for, asked of files damaged
    /// the ways files really are: a few flipped bits, a write cut short, a run
    /// of bytes replaced. The same seeds run on every machine, so a failure
    /// names the seed that reproduces it.
    ///
    /// The damage is sized to the file. It is about 130 bytes, so eight flips
    /// or a 64-byte run -- what the mesh readers' fuzz uses on files of
    /// thousands -- leaves almost nothing that is still a settings file.
    ///
    /// # The control
    ///
    /// A fuzz of a parser that never ran proves nothing, and this one has two
    /// checks standing in front of the number parser that a mutant can bounce
    /// off: the bytes must still be text, and the key must still be spelt.
    /// Either failing gives the default without one digit being looked at. So
    /// the mutants are counted, through the real [`value_in`]:
    ///
    /// * those that still handed the number parser a value;
    /// * of those, the ones whose value was itself damaged, so that the
    ///   parser had to judge something nobody wrote. A count of results that
    ///   merely differ from what went in would not do: every truncated file
    ///   differs, by losing the key;
    /// * and those that still read as the 150 that was written, which is
    ///   damage landing in the header and being correctly ignored.
    ///
    /// As measured, of 900 mutants, each from a seed of its own, 239 reached
    /// the number parser (184 of the flipped, 12 of the truncated, 43 of the
    /// replaced), 23 of those with a damaged value, and 216 still read 150.
    /// The other 661 lost the key or stopped being text. The floors are well
    /// under those figures: a tripwire for a fuzz that has stopped reaching
    /// the parser, and not a pin on one random number generator's stream.
    ///
    /// **The seeds are checked to be distinct, because once they were not.**
    /// The low bit was ORed into each to keep it from being zero, which gave
    /// every odd run the seed of the even run before it: 450 mutants made
    /// twice, every count twice what it should have been, and a floor of six
    /// damaged values that three files could meet.
    #[test]
    fn every_mangled_settings_file_still_yields_a_usable_scale() {
        let valid = render(Scale(150)).into_bytes();
        assert_eq!(parse_bytes(&valid), Scale(150), "the seed file itself does not read");

        let mut seeds = std::collections::HashSet::new();
        let mut tried = 0usize;
        let mut reached = 0usize;
        let mut damaged_value = 0usize;
        let mut unchanged = 0usize;
        for strategy in 0..3u64 {
            for run in 0..300u64 {
                // One more than the pair, so that no seed is zero -- a
                // xorshift started at zero stays there -- and no two runs
                // share one. The low bit used to be ORed in instead, which
                // made every odd run a repeat of the even one before it.
                let seed = (strategy << 32 | run) + 1;
                assert!(seeds.insert(seed), "seed {seed} was used twice");
                let mut noise = Noise(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut bytes = valid.clone();
                match strategy {
                    // A few flipped bits, which is what a failing disk
                    // produces.
                    0 => {
                        for _ in 0..1 + noise.below(3) {
                            let at = noise.below(bytes.len());
                            bytes[at] ^= 1 << noise.below(8);
                        }
                    }
                    // Cut short, which is what a write interrupted by a crash
                    // or a full disk leaves behind.
                    1 => {
                        let keep = noise.below(bytes.len());
                        bytes.truncate(keep);
                    }
                    // A run replaced wholesale, which is what a partial sync
                    // looks like.
                    _ => {
                        let at = noise.below(bytes.len());
                        // At least one byte: a run of none replaces
                        // nothing, and the file it leaves is not a mutant.
                        let length = (1 + noise.below(7)).min(bytes.len() - at);
                        for slot in &mut bytes[at..at + length] {
                            *slot = noise.byte();
                        }
                    }
                }

                let scale = parse_bytes(&bytes);
                assert!(
                    STEPS.contains(&scale.percent()),
                    "seed {seed}: a mangled file produced {scale}, which is not a step"
                );
                assert!(
                    scale.factor().is_finite() && scale.factor() >= 1.0,
                    "seed {seed}: a mangled file would hand iced the factor {}",
                    scale.factor()
                );

                tried += 1;
                let had_a_value = std::str::from_utf8(&bytes).ok().and_then(value_in).is_some();
                reached += usize::from(had_a_value);
                unchanged += usize::from(scale == Scale(150));
                damaged_value += usize::from(had_a_value && scale != Scale(150));
            }
        }

        assert_eq!(tried, 900);
        assert!(
            reached >= tried / 6,
            "only {reached} of {tried} mutants still had a value for the number parser, so \
             this is measuring the text check and the key lookup and not the parser"
        );
        assert!(
            damaged_value >= 12,
            "only {damaged_value} of {tried} mutants reached the number parser with a value \
             that was itself damaged, so the parser is only ever being shown what was written"
        );
        assert!(
            unchanged >= tried / 6,
            "only {unchanged} of {tried} mutants still read as the scale that was written, so \
             damage to the header is no longer being ignored"
        );
    }

    /// **The window is the size it has always been, whatever the scale.**
    ///
    /// iced multiplies the size it is given by the application's factor, so
    /// the product below is what the window manager is asked for. Written as
    /// numbers and not as iced's default divided again: 1024x768 is what
    /// every build so far has opened at, and a toolkit update that changed
    /// the default should fail here and be a decision.
    #[test]
    fn the_launch_window_is_the_same_size_on_screen_at_every_scale() {
        let (size, maximised) = launch_window(Scale::DEFAULT);
        assert_eq!(size, iced::Size::new(1024.0, 768.0), "100% no longer opens as it always has");
        assert!(!maximised, "100% opens maximised, which it never did");

        let expected = [
            (Scale(125), 819.2, 614.4),
            (Scale(150), 682.666_7, 512.0),
            (Scale(175), 585.142_9, 438.857_1),
            (Scale(200), 512.0, 384.0),
        ];
        for (scale, width, height) in expected {
            let (size, maximised) = launch_window(scale);
            assert!(
                (size.width - width).abs() < 0.001 && (size.height - height).abs() < 0.001,
                "{scale} asks for {}x{}, not {width}x{height}",
                size.width,
                size.height
            );
            let on_screen = size * scale.factor();
            assert!(
                (on_screen.width - 1024.0).abs() < 0.001
                    && (on_screen.height - 768.0).abs() < 0.001,
                "{scale} opens {}x{} on screen",
                on_screen.width,
                on_screen.height
            );
            assert!(maximised, "{scale} does not open maximised");
        }
    }

    /// Both forms of the display line, whole, and the two factors that must
    /// never be divided by.
    #[test]
    fn the_display_line_says_unknown_before_a_frame_and_divides_the_factor_after() {
        let unknown = "display: interface scale 125%, os scale and window size not known yet \
                       (no frame drawn)";
        assert_eq!(describe(Scale(125), None), unknown);

        // A 150% system under a 125% interface lays out at 1.875.
        assert_eq!(
            describe(Scale(125), Some(((1536, 1152), 1.875))),
            "display: interface scale 125%, os scale 1.50, window 1536x1152 px, layout 819x614"
        );
        // And the same window on a system that is not scaling at all, so the
        // system's factor is seen to be derived and not a constant.
        assert_eq!(
            describe(Scale(200), Some(((1366, 768), 2.0))),
            "display: interface scale 200%, os scale 1.00, window 1366x768 px, layout 683x384"
        );

        for factor in [f32::NAN, 0.0, -1.5, f32::INFINITY] {
            assert_eq!(
                describe(Scale(125), Some(((1536, 1152), factor))),
                unknown,
                "a factor of {factor} was divided by"
            );
        }
    }

    /// **The words of every line a change can end on, and the failed save's
    /// above all.** "could not" is what the header looks for to draw a status
    /// in the error colour, so the `Err` wording is the one whose exact words
    /// matter.
    ///
    /// Only the words are pinned here. What the application does once a save
    /// has failed -- that it goes on saying so while the chord repeats, and
    /// writes again as soon as it can -- is pinned in `app.rs`, whose tests
    /// reach the failure through [`SavesFail`] and the real `update`.
    #[test]
    fn a_save_that_fails_is_worded_so_the_status_line_turns_red() {
        let failed = said(Scale(125), &Err("could not write /nowhere: read-only".to_string()));
        assert_eq!(
            failed,
            "interface scale 125% — could not save it: could not write /nowhere: read-only"
        );
        assert!(failed.contains("could not"));

        let saved = said(Scale(125), &Ok(()));
        assert_eq!(saved, "interface scale 125%");
        assert!(!saved.contains("could not"), "a save that worked is worded as a failure");

        // The other lines a change can end on must not read as failures
        // either, or the commonest outcome of a held chord would be drawn red.
        assert_eq!(said_at_the_end(Scale(200)), "interface scale 200% — that is the largest");
        assert_eq!(said_at_the_end(Scale(100)), "interface scale 100% — that is the smallest");
        assert!(!said_at_the_end(Scale(200)).contains("could not"));
        assert!(!REFUSED.contains("could not"));
        assert_eq!(hint(), "ctrl + larger, ctrl - smaller, ctrl 0 back to 100%");
    }
}
