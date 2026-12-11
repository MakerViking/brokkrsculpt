# Driving BrokkrSculpt

How to launch, drive and screenshot the running application, so that an
interaction can be verified end to end rather than only in the test suite.

Two facts to start from: **this project has shipped a green-but-dead
interaction twice**, and no test in the suite can catch a third, because both
3D handle picking and widget picking need a compositor. That is what this is
for. It is not a substitute for `cargo test`; it is the only way to answer
"does the handle actually grab".

Written against a KDE Wayland session, which is what the tooling below assumes.
The traps section is the part worth reading before you script anything: every
one of them has produced a confident wrong conclusion here.

## The three tools

| | |
|---|---|
| `scripts/drive.py` | virtual pointer and keyboard over `/dev/uinput` |
| `scripts/shot.sh` | screenshot the window, refusing anything it cannot prove is ours |
| `scripts/drive.py --geometry` | where the window is right now |

## Always, in this order

**1. Build, then check the binary is the one you built.** A GUI fix means
nothing until the process is the one you just compiled, and the mistake is
silent — a stale process looks exactly like a failed fix. This has wasted a
session here before.

```bash
cargo build --release -p brokkr-app
ls -l --time-style=+%H:%M:%S target/release/brokkrsculpt; date +%H:%M:%S
pgrep -x brokkrsculpt || ./target/release/brokkrsculpt &
```

**2. Drive it.** Coordinates are WINDOW-LOCAL; `drive.py` reads the window
position from KWin every run, so nothing is hard-coded to where the window
happened to be. The unit is the compositor's logical pixel, which is the
application's layout pixel only at an interface scale of 100%. For any other,
see [the section on it](#driving-at-an-interface-scale-other-than-100) below.

```bash
cat > /tmp/t.txt <<'EOF'
move 420 418        # viewport centre of a 1024x768 window
key w               # arm the gizmo
sleep 700
EOF
scripts/drive.py /tmp/t.txt
```

**3. Screenshot, and LOOK at it.** A blank frame is a failure to launch, and a
screenshot you did not read is not evidence.

```bash
./scripts/shot.sh /tmp/out.png
```

## Converting a capture position into a drive coordinate

`shot.sh` captures at the output's scale factor, **1.5** on this desktop: a
1024x768 window comes back 1536x1152. So a feature you can see at image
`(ix, iy)` is driven at `(ix / 1.5, iy / 1.5)`.

Verified: the brush ring drawn at the pointer lands at exactly
`window_local * 1.5` in the capture, with no offset on either axis. Do not
assume that survives a change of scale or a second monitor — re-check it by
moving to a point over the model and confirming the ring is where you aimed.

## Driving at an interface scale other than 100%

The application multiplies its whole layout by the interface scale, set from
the welcome screen, the Help menu or with ctrl `+` and ctrl `-`. `drive.py`
aims in the compositor's pixels, which that setting does not touch. So a
layout position `(x, y)`, the kind the code's constants give you, is driven
at `(x * scale, y * scale)`.

Put `scale 1.5` at the top of the script and write the rest in layout pixels;
the multiplication is done for you. The driver cannot read the application's
setting, so a script that changes the scale follows the chord with a new
`scale` line. A script written for 100% aims at the wrong places at anything
else.

A capture is a picture of the screen, so the interface scale is already in it.
With no `scale` line, a capture position still divides by the output's scale
and nothing else. Under a `scale` line it divides by the output's scale and
then by the interface scale as well.

**The setting is saved, and a driven chord saves it too.** Every accepted step
writes `interface.conf` in the real config directory, so the next launch, the
owner's included, comes up at whatever size the script left. Launch the
application under test against scratch directories instead, and set both: the
state directory holds the autosave and the pending crash report, and a launch
takes the report.

```bash
mkdir -p /tmp/brokkr-scratch/config /tmp/brokkr-scratch/state
XDG_CONFIG_HOME=/tmp/brokkr-scratch/config XDG_STATE_HOME=/tmp/brokkr-scratch/state \
    ./target/release/brokkrsculpt &
```

A scratch config is a first run, so the welcome screen is up and covers the
viewport until `key esc` closes it. A window that starts above 100% opens
maximised, so the `1024x768` in the examples here is not its size. Ask
`drive.py --geometry`.

None of this section has been checked by driving yet. It is arithmetic over
the fact that iced multiplies the system's factor by the application's. Check
it the way the conversion above was checked: move to a point over the model
and confirm the ring is where you aimed.

## Controls worth knowing before you script anything

- **Left** press picks a gizmo handle, or sculpts.
- **Middle or right drag** orbits; **shift** with them pans. Right *click*
  opens the brush menu, so use middle for orbiting.
- **Wheel** zooms about the surface under the cursor.
- `w` arms the transform gizmo, `1`-`8` pick a brush, `x`/`y`/`z` toggle a
  mirror plane, `m` masks, `esc` cancels a live drag, `ctrl+z` undoes.
- `ctrl` with `+`, `-` or `0` makes the whole interface larger, smaller, or
  the normal size again, and works with a dialog open. Refused while a drag or
  the `s` or `u` key is held. A text field that has the focus sees the key
  first and may type it instead, the bug report's description included, so
  click outside the field before the chord.
- **A key name in `drive.py` is a position, and the keyboard layout decides
  the character.** `key +` and `key -` press the keys that type those on this
  desktop's Norwegian layout. From a US chart the same two characters are
  different keys, and ctrl `-` arrives as ctrl `+`. `=` is shift `0` here, so
  there is no `key =`.
- A **release with no motion is deliberately a no-op** — it will not re-bake.
  If you are testing a drag, move at least a few pixels.

## The traps, all of which have produced confident wrong conclusions here

**Focus.** Everything typed goes to whatever the compositor thinks is focused.
`drive.py` activates the window and **refuses to run** if it did not come
forward, because the alternative is typing into the user's terminal — that is
how a capture once showed a brush changed and a mirror plane on that no code
had touched. If it refuses, something took focus back; do not work around it.
`not driving` is a different message and a different fact: KWin never said it
had raised the window, so either no window of that class is open or the
request itself could not be run. It quotes what KWin answered. That is a
reason to look at the request and says nothing about who is at the desk.

**A locked session looks focused and quiet.** KWin keeps naming the
application as the active window under the lock screen, and the pointer does
not move, so neither check notices. Keys go to the password field and a
capture returns the last frame before the lock. Both tools ask logind for
`LockedHint` first and stop with "the session is locked". The idle lock here
is 15 minutes, so a long build between two drives is enough to meet it.

**Absolute, never relative.** libinput accelerates relative motion, so a delta
of 500 does not travel 500 pixels. The device is absolute over the logical
desktop union, read from `kscreen-doctor`.

**A drag is many small steps.** An application tells a drag from a click by
travel; one jump reads as neither. `drag` emits 24 steps by default.

**`shot.sh` may refuse, and that is it working.** It checks focus before *and*
after the grab and compares the image's aspect ratio to the window's, then
deletes anything it cannot prove is ours, because it once captured a media
player and a private browsing session instead of the application. Never work
around it with `spectacle -f`.

**Check for unsaved work before killing the app to rebuild.** The title bar
shows `*` for unsaved work. The autosave in `$XDG_STATE_HOME/brokkrsculpt/autosave.brokkr` is
only written every two minutes, and File > Recover is the way back.

## Reading the status line is most of the value

The status line names what actually happened, and it is usually a better oracle
than the picture. Real examples, each of which confirmed a whole code path:

- `moved 16.75 mm — exact, 14 ms, not one voxel recomputed` — the lossless
  `Bake::Exact` route.
- `resized to 100/45/100% — resampled in 122 ms` — a per-axis scale on the Y
  axis alone, and it names the cost.
- `cancelled the drag` — a gesture abandoned rather than committed.

If a gesture produced no status change at all, the press probably missed the
handle. Screenshot before assuming the feature is broken.

## Screenshotting a gesture MID-drag

`drive.py` releases the button when the script ENDS, because closing the uinput
device is a release as far as the compositor is concerned. So a drag always
commits, and a screenshot taken afterwards shows the result rather than the
gesture. To catch the middle of one, run the script in the background with a
long trailing `sleep` and take the shot during it:

```bash
(scripts/drive.py /tmp/drag.txt >/dev/null 2>&1 &)
sleep 4
./scripts/shot.sh /tmp/mid.png
```

This is the only way to see a live preview at all. Without it the cut tool's
preview looks like it does not exist, because every screenshot shows the
committed cut.

**A one-shot tool disarms after it fires.** The cut is armed with `c` and is
back to Sculpt after one drag, so a second drag in the same script is a sculpt
stroke on the model. That is easy to misread as the tool misbehaving. Re-arm
between gestures.

## What has been driven this way, and worked

Arming the gizmo; dragging an axis arrow; dragging a per-axis scale box;
abandoning a live drag with a second button; scrolling while holding a handle;
orbiting; adding a primitive from the BODIES panel; `ctrl+z`; and the whole cut
tool, including its live preview, the depth-bounded lasso and the ctrl-drag
selection. Most of those are behaviours no test in the suite can reach.
