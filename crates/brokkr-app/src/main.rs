// SPDX-License-Identifier: AGPL-3.0-only

//! BrokkrSculpt: a voxel and SDF based 3D sculpting application.

// **No console window on Windows.** Without this the binary is built for the
// console subsystem, so double-clicking it opens a black terminal beside the
// application and leaves it there for the session. A Windows tester's first
// screenshot on 2026-08-30 had exactly that in it.
//
// Redirected output still works: the subsystem flag governs whether a console
// is ALLOCATED, not whether inherited handles are written to. So
// `brokkrsculpt.exe --version | grep ...` -- which is how `release.yml` reads
// the build ordinal back out of what it just built -- keeps working, because
// its stdout is a pipe. What is lost is running `--version` interactively in
// an existing `cmd` window, where the output goes nowhere: attaching to a
// parent console needs `AttachConsole` and is not worth it for a flag whose
// only consumer is CI.
//
// Release builds only. A debug build keeps its console, because that is where
// `env_logger` output goes while developing.
//
// If this is wrong, CI fails loudly at the readback rather than shipping
// something broken -- which is the safe direction for a change that cannot be
// tested from this machine.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod account;
mod app;
mod articles;
mod breadcrumbs;
mod camera;
mod crash;
mod cursor;
mod cut;
mod cut_preview;
mod gizmo;
mod icon;
// `/dev/input` and the evdev crate are Linux only, and so is everything that
// reads them: the stylus in `tablet` and the puck in `spacemouse` both sit
// behind the same gate. Windows and macOS need Pointer Input, Wintab or IOKit
// instead, which is separate work rather than a port of this.
#[cfg(target_os = "linux")]
mod input_watch;
mod interface;
mod logo;
mod message;
mod navcube;
mod palette;
mod paths;
mod printer;
// Reading HID devices on macOS and on Windows, the way `input_watch` reads
// them on Linux. Both the pen and the puck come through whichever applies.
#[cfg(target_os = "macos")]
mod raw_hid;
#[cfg(target_os = "windows")]
mod raw_input;
mod recent;
mod report;
mod slicer;
mod spacemouse;
mod tablet;
mod theme;
mod thumbnails;
mod timeline;
mod update;
mod viewport;
mod welcome;

use app::Brokkr;

/// A named function rather than a closure: iced needs this to be callable for
/// any lifetime of the borrowed state, and a closure gets inferred at one
/// specific lifetime instead.
fn app_theme(_state: &Brokkr) -> iced::Theme {
    theme::theme()
}

/// How long `--tablets` runs the real pipe waiting for the pen to report.
///
/// Long enough to find the pen and press it after reading the instruction,
/// short enough that a redirected run does not look hung.
const TABLET_LISTEN: std::time::Duration = std::time::Duration::from_secs(8);

fn main() -> iced::Result {
    // **The channel CI reads the build ordinal back out of.**
    //
    // `release.yml` stamps `BROKKR_BUILD` and then greps this output for it,
    // because the way that stamp goes wrong is silent: `build.rs` returns early
    // when `BROKKR_COMMIT` is set, and a cached build-script output would ship a
    // binary reporting the previous run's ordinal with nothing anywhere saying
    // so. Compiling proves nothing; asking the artefact does.
    //
    // Flat `key = value`, the same shape `paths::entries` parses, so the update
    // files, the signed manifest and this output all read alike.
    //
    // This is not the "hidden flag pointing the updater elsewhere" that the plan
    // forbids: it takes no argument, opens no socket and writes nothing. Before
    // `crash::install()`, like its two neighbours, so keep it to `option_env!`
    // reads and printing -- there is no panic handler installed yet. Printing
    // the commit is also the AGPL corresponding-source answer.
    if std::env::args().any(|argument| argument == "--version") {
        // Formatted in `update::version_report` rather than here, so it can be
        // unit tested: `main` itself cannot be called from a test, since it
        // reads the real arguments and ends by running the window, and CI
        // greps this exact output for the build
        // ordinal. A reworded line would break the release pipeline silently.
        print!("{}", update::version_report());
        return Ok(());
    }
    // A tablet that does not work is hard to diagnose from inside a running
    // application, so the same detection logic is available without one.
    if std::env::args().any(|argument| argument == "--tablets") {
        use std::io::Write;
        print!("{}", tablet::report());
        // The scan says what is listed; only running the pipe says whether it
        // delivers, and a tablet in mouse mode is listed and silent. Flushed,
        // because the release binary's output is usually a redirect and the
        // instruction has to be readable before the wait, not after it.
        println!(
            "Press the pen to the tablet now: listening for {} seconds.",
            TABLET_LISTEN.as_secs()
        );
        let _ = std::io::stdout().flush();
        print!("{}", tablet::listen(TABLET_LISTEN));
        return Ok(());
    }
    // Likewise for the puck: "it is plugged in and nothing happens" is
    // otherwise indistinguishable from "it was never found".
    if std::env::args().any(|argument| argument == "--spacemouse") {
        print!("{}", spacemouse::report());
        return Ok(());
    }

    // Before anything can panic, and before the window opens. A panic used to
    // take the window and leave nothing behind but a backtrace on a terminal
    // the user had not launched from.
    crash::install();

    // `brokkrsculpt`, not `brokkr_app`: env_logger filters on the MODULE PATH,
    // and the module path is the crate root name, which for a binary target is
    // the `[[bin]] name` rather than the package name. It read `brokkr_app`
    // until 2026-08-21, matched nothing, and so every `log::info!` in this
    // crate had been invisible since the day it was written -- which is why an
    // import or a resample left no trace in a log people were being told to
    // read. `brokkr_gpu` IS correct: that one is a library.
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("warn,brokkrsculpt=info,brokkr_gpu=info"),
    )
    .init();

    // **Read once, here, and handed to both things that need it.** The
    // window's settings are built before the application's state exists, and
    // they need the scale: see `interface::launch_window`. The state needs it
    // too, and is given this value where it used to read the file again. iced
    // sizes the window from the settings and scales it by what the state
    // answers (`iced_winit-0.14.0/src/lib.rs:1391`, `conversion.rs:39-43`),
    // so two reads that disagreed opened a window sized for one scale and
    // laid out at another -- and a second copy of the application stepping
    // the scale in between is all that takes. iced boots through any closure
    // that returns the state (`iced-0.14.0/src/application.rs:540-548`), so
    // the value can simply be carried in.
    application(interface::load()).run()
}

/// The application as iced will run it, with every setting given, and not yet
/// running.
///
/// Its own function so that a test can ask iced what the window will be opened
/// with, which is the only way to see what the builder calls below add up to:
/// each of them returns a new builder and none of them says what it replaced.
/// Building it starts nothing -- the boot closure is not called until `run`.
fn application(
    scale: interface::Scale,
) -> iced::Application<
    impl iced::Program<State = Brokkr, Message = message::Message, Theme = iced::Theme>,
> {
    let (size, maximized) = interface::launch_window(scale);

    iced::application(move || Brokkr::new(scale), Brokkr::update, Brokkr::view)
        .title(Brokkr::title)
        .subscription(Brokkr::subscription)
        .theme(app_theme)
        // The interface scale. iced multiplies the system's own factor by
        // this and lays out again whenever the answer changes, so the hook is
        // the whole of the wiring.
        .scale_factor(Brokkr::scale_factor)
        .default_font(theme::FONT)
        .antialiasing(true)
        // **Every window setting goes in this one literal, and no builder call
        // that sets one field of it may appear anywhere in this chain.**
        // `.window` replaces the whole struct
        // (`iced-0.14.0/src/application.rs:253-255`), so a per-field call
        // such as `.exit_on_close_request`, `.window_size` or `.centered`
        // made BEFORE it is silently undone, and one made after it silently
        // undoes a field set here. That is exactly how Alt+F4 and the
        // taskbar's close came to quit with unsaved work: the
        // `.exit_on_close_request(false)` above this call was reset to the
        // default of `true` by it, from the day the title bar was merged
        // (2026-08-22) until 2026-12-11, and the only close that still asked
        // was the title bar's own button, which never goes through iced's
        // check.
        .window(iced::window::Settings {
            // The close request must not end the process on its own: unsaved
            // work needs a prompt first. With this `true`, iced closes the
            // window itself and never tells the application
            // (`iced_winit-0.14.0/src/lib.rs:1084-1104`). With it `false`, the
            // request arrives through `Brokkr::subscription` as
            // `Message::CloseRequested`, and the application is the only
            // thing that closes the window -- so this field and that
            // subscription must be changed together, or the window either
            // closes without asking or cannot be closed at all.
            exit_on_close_request: false,
            // No compositor title bar: the application draws its own, the
            // way SindriCAD does, so there is one bar instead of two.
            // `panel.rs`'s `header` carries the move, maximise, minimise and
            // close that the decoration would have provided.
            decorations: false,
            // The size is iced's default divided by the interface scale,
            // because iced multiplies it back before asking for the window
            // (`iced_winit-0.14.0/src/conversion.rs:39-42`): the window opens
            // the size it always has, and above 100% it opens maximised as
            // well.
            size,
            maximized,
            ..Default::default()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A request to close the window reaches the application, and does not
    /// close it.**
    ///
    /// Asked of the settings iced will open the window with, read back out
    /// of the finished builder through `Program::window`, and not of any one
    /// call on the way: the calls replace one another, and the question is
    /// what is left once they have all run. Before 2026-12-11 this failed:
    /// `.exit_on_close_request(false)` was called, and then undone by the
    /// `.window` after it.
    ///
    /// The rest of what the literal sets is asked too, because moving one
    /// field back out into a builder call is the same mistake the other way
    /// round. Both scales, because the second is the one that maximises.
    #[test]
    fn the_window_hands_a_close_request_to_the_application_instead_of_closing() {
        for scale in [
            interface::Scale::DEFAULT,
            interface::Scale::DEFAULT
                .stepped(interface::ScaleStep::Larger)
                .expect("a step above the default"),
        ] {
            let window = iced::Program::window(&application(scale))
                .expect("an application, unlike a daemon, opens a window");
            assert!(
                !window.exit_on_close_request,
                "at {scale} iced closes the window on Alt+F4 or the taskbar's close by itself, so \
                 the unsaved-work prompt is never asked"
            );
            let (size, maximized) = interface::launch_window(scale);
            assert!(!window.decorations, "at {scale} the compositor draws a second title bar");
            assert_eq!(window.size, size, "at {scale} the launch size was lost");
            assert_eq!(window.maximized, maximized, "at {scale} the launch maximise was lost");
        }
    }
}
