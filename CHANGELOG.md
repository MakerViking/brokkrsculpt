# Changelog

What changed in each BrokkrSculpt build, newest first. Everything under
**Unreleased** ships in the next rolling beta, and the release notes on the
[beta release](https://github.com/MakerViking/brokkrsculpt/releases/tag/beta)
are generated from that section.

Every green `main` produces a build, so most entries land under Unreleased and
stay there until a milestone is worth naming. To draw that line, rename the
heading to `## 0.1.NN (YYYY-MM-DD)` and open a fresh `## Unreleased` above it.
Cutting in the same commit as the last change is tidiest but not required: when
Unreleased is empty the release job falls back to the newest named section, so
the build carrying a cut still publishes real notes rather than replacing good
notes with none.

Written for someone deciding whether to download, not for someone reading the
diff. A change nobody can notice does not belong here; a change that alters
what the application does to your model does, even when it is a fix.

This file starts on 2026-08-29, the day of the first public build. For anything
before it, see the
[commit history](https://github.com/MakerViking/brokkrsculpt/commits/main).

## Unreleased

### Fixed: models tore apart in the macOS viewport

On a Mac, a model of more than about 65,000 vertices -- which is nearly every
real one -- drew parts of itself as spikes pointing at its own centre, and
painting or masking tore more of it the same way. The cause was how the
viewport asked Metal to draw: each part of the model was handed over as an
offset into one big buffer, and past the 65,536th vertex Metal read that
offset's vertices as zero. The model itself was never wrong, so nothing you
exported was affected; only the picture of it was. The masking display that
was listed as wrong on macOS was the same fault, and is fixed with it.
Verified on GitHub's macOS runner, whose GPU is virtual; not yet on a
physical Mac.

### The first public build

BrokkrSculpt is now downloadable for **Linux, Windows and macOS**. Nothing is
signed yet, so both Windows and macOS will warn you about the download — the
release notes quote each warning and say what to do about it.

The three are not equally finished, and
[the README says specifically what is unproven on each](https://github.com/MakerViking/brokkrsculpt#what-works-on-which-platform).
Linux is where this is built and used every day. Windows and macOS compile from
the same commit and pass the same suite, but have had far less time in front of
real hardware.

### Added

- **The whole interface can be made larger.** Press **A+** at the top of the
  welcome screen or of the **Help** menu, or hold **ctrl** (**cmd** on a Mac)
  and press `+`. Text, icons, buttons, panels and menus all grow together, a
  step at a time.

  **A-** or **ctrl** `-` steps back down, and **ctrl** `0` returns to normal.
  The keys work with any dialog open, so there's a way back from a size that
  turned out too big. The one exception is a text box you are typing in, which
  may take the key as a character: click outside the box first.

  The choice is kept in `interface.conf` beside your other settings and is
  still there next time you start. It multiplies whatever scaling your system
  already applies, and the model is still drawn at the screen's full
  resolution. Above the normal size the window opens filling the screen,
  because a larger interface needs the room.

  Someone on Windows asked for this because they couldn't read the text, and
  they were right that there was no way to change it. They also said the
  contrast is low. That's true of the faintest text, and this build brightens
  it in the menus and in what a dialog asks you to decide (see Changed below);
  hints and the status line are still in it.

  Driven on Linux (KDE Wayland, display scaling 1.5) at every step: the brush,
  the move handles, the cube and the menus all land under the pointer, and
  every dialog can still be reached at the largest size. Windows, where the
  request came from, and macOS have not been tried on real hardware yet.

- **Your own filaments in the exported 3MF.** A new **FILAMENT** section in the
  properties panel shows what is loaded in each of the printer's slots, and
  **Sync filaments from printer** reads it straight off a Snapmaker U1 over the
  network — colour, material and vendor per tool head. Exporting a 3MF now
  declares those filaments, so the file opens in OrcaSlicer showing what is
  actually in your machine instead of four built-in colours nobody chose.

  A slot with nothing loaded is left alone rather than blanked, and the status
  line says which ones were skipped. The palette is kept in `filaments.conf`
  beside your printer settings and can be edited by hand.

- **Paint, in filament slots.** Brush **8** paints the surface under the
  stroke with one of your printer's slots — pick which on the swatch row that
  replaces the strength slider while the brush is live — and **ctrl** or
  **alt** drag erases. What you paint is a slot NUMBER, never a colour: the
  viewport shows it in whatever that slot's filament is today, the FILAMENT
  panel's **show paint** hides it without changing anything, and the exported
  3MF assigns each painted triangle to that slot, so OrcaSlicer opens it ready
  to print in those filaments. Paint is saved with the model, undone a stroke
  at a time, mirrored with the mirror planes, and stencilled by the surface
  patterns. It has no strength or falloff, because a slot has no half.

  Paint travels with the material: through the transform gizmo, a turn, a
  resample, a merge, a split, a duplicate and under the Move brush. A cut
  face is unpainted, because it is new surface; paint it if you want it in
  another filament. The edge of a painted region is cut through the
  triangles it crosses rather than stepping a whole triangle at a time, in
  the viewport and in the exported file alike, so a curve painted across a
  form comes out as a curve.

### Fixed

- **The section headings in the properties panel now brighten under the
  pointer.** BODIES, PATTERN, PEN and the rest were always meant to lift to
  white when you point at them, which is how you can tell they fold, and they
  never did. They look exactly as before until you point at one.

- **A dialog or menu taller than its window now scrolls.** In a short window
  the welcome screen lost its Close button and both ticks, the right-click
  menu lost its last rows while masking, and the bug report lost Send and
  Cancel with no other way out. Each now scrolls instead of dropping what
  didn't fit.

- **A long file name can no longer push minimise, maximise and close off the
  title bar.** The name is cut short instead, and a long status message stops
  at two lines. The bar is the same height whichever it shows, so the viewport
  under it no longer moves when a long message arrives.

- **"Smooth" no longer runs into "Linear" in the right-click menu.** The four
  falloff buttons there were narrower than their longest label, which was
  drawn across the edge of the button beside it. Each label now has the whole
  width of its own button.

- **The bug report's preview no longer hides the end of each line under its
  scrollbar.** The box that shows exactly what will be sent drew its scrollbar
  over the last character or two of every full line. The text now wraps beside
  the bar.

- **Resizing the window no longer cuts a move in two or commits a half-typed
  name.** With the move gizmo up, a resize closed the move as its own undo
  step, and a name being typed in the BODIES list was taken as finished. The
  gizmo is also redrawn for the new window size straight away.

- **A click on an empty part of the File or Help menu no longer goes through
  it.** It used to close the menu, or land on the timeline when that was
  behind.

- **Windows said "no tablet found" to everyone.** The PEN panel and the bug
  report read a device list that only the Linux scanner ever filled, so on
  Windows the line was a default rather than a finding, whether or not a pen
  was reporting. Windows now enumerates its HID devices at startup, names the
  pen with its pressure range, tilt and eraser, and listens for a pen whichever
  of the two top-level usages its driver presents. `brokkrsculpt.exe --tablets
  > tablets.txt` lists every HID device and says why each is or is not a
  stylus, including the mouse-mode case, which is the one to check first: a
  tablet whose driver has Windows Ink switched off is a mouse to every
  application. A tablet plugged in after launch is not seen until a relaunch.

- **Vendor forks and every packaging format are found, not just OrcaSlicer.**
  Snapmaker ships its own OrcaSlicer fork, BambuStudio is the same lineage again,
  and any of them can arrive as a native package, an AppImage, a flatpak or a
  snap. Rather than a list of names times a list of install locations — a table
  that is wrong the day somebody forks again — a preset directory is now
  recognised by its shape, and the slicer's config file is read by its own name
  instead of always `OrcaSlicer.conf`. Where several are installed, the one you
  used most recently wins.

  If yours still is not found, put `datadir = /path/to/it` in `slicer.conf`
  beside your other settings and it is used before anything is probed.

- **Opening an exported 3MF no longer changes your printer in OrcaSlicer.** The
  file named no machine, so Orca invented a printer, a process and four filaments
  all called `(yourfile.3mf)` — and wrote that invented printer into its own
  settings, so the machine you had selected was displaced by opening a model. An
  export now names the presets your slicer already has.

  **Your printer's address and credentials are deliberately left out of the
  file.** A machine preset holds `print_host`, `printhost_apikey` and
  `printhost_password`; an exported model is something you hand to other people,
  so those keys are stripped on the way in. Binding matches on the preset name,
  which is not a secret.

  If your presets cannot be read, the export still works and the status line says
  so rather than leaving you to find out in the slicer.

- **An exported 3MF now sits on the bed instead of half under it.** A 3MF opened
  as a *project* is placed exactly where the file says, unlike an STL, which the
  slicer drops onto the bed for you — and the file said the origin, so the model
  arrived on the plate's front-left corner with half of it below the bed. It now
  carries a transform that rests it on the bed and, when your OrcaSlicer machine
  preset can be read, centres it on your actual plate. Only 3MF was affected;
  STL and OBJ never carried a transform and are unchanged.

- **"Check printer" reads the config file it tells you to write.** It looked for
  `printer` while every other setting in the application is a `.conf` file, so a
  perfectly good `printer.conf` was ignored and the application reported no
  printer at all. Both names are read now, and a missing file names the `.conf`
  one.

- **Sign in to TinkerAtlas, optionally.** It exists for one reason: an
  anonymous bug report cannot be answered. Signed out, a report carries no
  account and no credential; signed in, it goes under your name — and the line
  above the Send button says which before you press it.
- **A bug button in the corner of the viewport**, so reporting something does
  not require finding a menu.
- **Updates, checked and applied.** The application asks GitHub which build is
  published, and can download and install it for you. Three things are worth
  knowing before you decide whether you want that.

  It is **on by default and there is a tick to turn it off** — on the welcome
  screen, and in the Help menu so it stays reachable once you have turned the
  welcome screen off. Turning it off stops the check as well as the offer;
  nothing phones home to display nothing.

  Every update is **signed**, and the signature is checked before anything is
  written. What is signed is a manifest carrying the length and the SHA-256 of
  each download, so the bytes are bound to the release they claim to belong to
  rather than merely being someone's bytes. The public key is compiled into the
  application; the private half has never been on a build server.

  **Linux is the only platform where the swap itself has been run.** Windows and
  macOS use the same verified download and the same checks, and their
  replacement step has been tested against everything except real hardware —
  which, on those two, is the part that can go wrong. Each keeps a copy of the
  build it replaced and writes a `RECOVER-BROKKRSCULPT.txt` beside the
  application saying how to put it back. Set `BROKKR_NO_SELF_UPDATE=1` and the
  update is downloaded and verified but never installed, which is what macOS did
  before this and what to fall back to if the swap ever misbehaves.
- **Stylus and SpaceMouse on Windows and macOS.** Written, compiled on each
  platform, and never yet connected to hardware by anyone involved. The PEN and
  PUCK panels say which state they are in — listening, or actually reading — so
  a single screenshot from someone with a tablet settles it. If it never starts
  reading, strokes run at full pressure exactly as a mouse does.

### Changed

- **What a dialog asks you to decide on is easier to read.** What deleting,
  merging or splitting a body will cost, why an imported model is thought to
  be lying down, and what a bug report will send and where were all in the
  faintest grey the application has, which is fainter than a line of text
  should be. They are now in the brighter grey the unsaved-changes prompt
  already used. Hints, the shortcut list and the status line are unchanged.

- **The File and Help menus are easier to read.** Their names in the title bar
  and every entry in them were in that same faintest grey, and are now in the
  brighter one, as SindriCAD draws its menu bar. They still light up under the
  pointer as before.

- **Bug reports now say how the display is set up:** the interface scale, the
  system's display scaling and the window size. The report that asked for
  larger text carried none of them, so nobody could tell how small the text
  was on that screen.
- **An imported model now arrives at a size you can work with.** A generative
  export carries no units and lands about two millimetres across, which is far
  too small to sculpt and was being taken at face value. It is now recognised
  and brought in at a real size.
- **An import chooses its own resolution from the mesh** rather than inheriting
  whatever the last thing on screen was built at. The same file imported twice
  used to give two different results depending on what you had open before.
- **The brush follows the model.** A 3 mm brush is a brush on a 60 mm figure and
  a pin on a 200 mm one; the radius is now a proportion of what you are working
  on rather than a fixed number.
- **Undo holds about four times as many steps** in the same memory. Nothing
  about undo behaves differently — there is simply more of it.

### Fixed

- **Selecting with the cut tool now tells you where the button actually is.**
  Ctrl and a cut gesture protects what you circled instead of removing it, and
  the message afterwards sent you to the BODIES panel, which has no such
  button. The mask card in the corner now carries a **split off** verb beside
  invert and clear, and the message names it. The same message also named
  whichever body happened to be selected rather than the one you had just
  masked.
- **A failed update now says why, somewhere you can read it.** The install
  button on the welcome screen reported its outcome into the status line
  behind that screen, so a refused install left nothing on screen at all.
  Refusals appear on the welcome screen itself, and every update outcome is
  written to `update-log.txt` beside the crash report and included in
  Help > Report a bug — on Windows there is no console, so until now a failed
  update left no trace anywhere once the window was closed.
- **A newly installed build that will not start is retried** for a couple of
  seconds before giving up, and the message says how many attempts it took.
  Windows antivirus can hold a file it has just seen appear.
- **The "mesh pool full" warning now has a button instead of bad advice.**
  After a lot of cutting the pool can be fragmented rather than actually
  full — there is room, it is just stranded. The warning used to tell you to
  reopen the file, which meant closing a sculpt to fix a display problem.
  It now offers **Rebuild view**, which packs the pool in place. It is a
  button and not something a cut decides for you: it is a full remesh, and
  a few seconds of one arriving uninvited mid-stroke is worse than the
  warning it silences.
- **A mask no longer hangs in the air waiting to catch moving material.**
  Dragging an unmasked part of a model towards a masked one made the moving
  part arrive masked, and stretched it on the way in. Protection now travels
  with the material it protects.
- **The tool strip stopped clipping its own labels** once it grew a scrollbar.

### Known problems

- **Masking renders wrong on macOS.** The tint spreads past the mask and shows a
  seam between bricks. The mask itself is correct, so brushes stop where they
  should and exports are unaffected — but you cannot trust the blue to tell you
  where it is. Linux and Windows are unaffected.
- **Nothing is signed** on Windows or macOS, which is a cost rather than an
  oversight and is what the beta is partly for.
