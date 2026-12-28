// SPDX-License-Identifier: AGPL-3.0-only

//! The widget tree.
//!
//! Split out of `app.rs`, which was doing state, input handling and every
//! widget in one file. Nothing here holds state of its own: each function
//! reads `Brokkr` and returns an `Element`.
//!
//! This is a child module of `app` rather than a sibling so that `Brokkr`'s
//! fields can stay private. A sibling would have forced every one of them to
//! `pub(crate)` just to draw them.

use std::sync::Arc;

use brokkr_core::{BrushKind, FalloffCurve, MaskFilter, MirrorAxis, PatternKind};
use iced::widget::{
    button, checkbox, column, container, mouse_area, opaque, pick_list, responsive, rich_text, row,
    scrollable, sensor, slider, space, span, stack, text, text_editor, text_input,
};
use iced::{Alignment, Element, Length, Padding};

use super::{
    Brokkr, COARSEST_VOXEL_MM, FINEST_VOXEL_MM, PuckAction, SpaceMouseConfig, SpaceMouseSetting,
};
use glam::Vec2;

use crate::app::{MaskCard, SizingTarget, Tool};
use crate::icon;
use crate::message::{ConfirmChoice, ExportFormat, MaskGenerator, Message, PanelSection, TopMenu};
use crate::spacemouse::{self, ButtonAction};
use crate::tablet::Diagnosis;
use crate::theme;
use crate::viewport::{ThumbnailCell, Viewport};

/// A folder's body count, as a string that was never formatted.
///
/// **A table and not `format!`, because this is read in a panel row.** `view()`
/// runs at display rate, so formatting a number here is one allocation per
/// folder per frame -- the mistake `detail_advice` is cached to avoid,
/// multiplied by the number of folders. A folder can hold at most
/// [`brokkr_core::MAX_BODIES`] bodies, so the whole range fits a literal table
/// and the lookup is free.
fn count_label(count: usize) -> &'static str {
    const LABELS: [&str; brokkr_core::MAX_BODIES + 1] = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
        "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
        "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46",
        "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61",
        "62", "63", "64",
    ];
    LABELS.get(count).copied().unwrap_or("many")
}

/// Everything one body row draws that is not a field of its own `Node`.
///
/// **A struct, because every one of these is worked out ONCE for the whole
/// list.** Each is a subtree question -- how many bodies are under this row,
/// whether the active body is, whether solo is showing it -- and asked per row
/// each would be a walk per row: `O(n^2)` at display rate, which is the mistake
/// this panel's header exists to forbid. Bundled rather than passed as five
/// positional `bool`s, because five bare booleans at a call site is exactly the
/// shape that gets two of them swapped.
#[derive(Debug, Clone, Copy)]
struct RowFacts {
    /// Bodies in this row's subtree. Zero for a body, which counts nothing but
    /// itself.
    count: usize,
    /// Draw the accent bar: this row is active, or it is a COLLAPSED folder
    /// holding the active body, whose own row is therefore not on screen.
    marked: bool,
    /// Offer the solo circle: this row is active, or it is a folder holding the
    /// active body, collapsed or not.
    soloable: bool,
    /// This row is the one solo is showing, so its circle is the way out.
    soloed: bool,
    /// Solo is off, or this row is inside the soloed subtree. `false` is the
    /// fourth eye state: the row's own eye is on and it is still not drawn.
    in_scope: bool,
    /// A row drag is in flight, so every row tracks the pointer and the one
    /// under it decides where the block would go.
    ///
    /// List-wide rather than per row, as `refusing` below it is, and here
    /// anyway: the alternative is more positional arguments on `body_row`,
    /// which is the shape this struct exists to avoid.
    dragging: bool,
    /// ...and the gap the pointer is over refuses the block, so the cursor says
    /// so. There is no indicator in this state, which is exactly why the cursor
    /// has to carry it. A press that has not moved yet is NOT this: nothing has
    /// been refused, the drag simply has not started.
    refusing: bool,
    /// This row is the dragged block's root, folded away for the duration.
    ///
    /// Otherwise an expanded twelve-child folder makes twelve rows dead with no
    /// local feedback while the explanation appears in a status line at the
    /// other end of the window. **It is a drawing state and not a document
    /// edit**: the `collapsed` bit is in the file, and a drag that dirtied it
    /// would cost an undo press for a gesture that moved nothing.
    folded: bool,
    /// The drop would land INSIDE this row: it is a closed folder and the
    /// pointer is in its middle band.
    drop_into: bool,
}

/// One row of the body list, and how tall it is laid out.
///
/// **Fixed rather than left to the content**, and that is load-bearing rather
/// than tidy: which band of a row the pointer is in is a fraction of the row's
/// height, `mouse_area::on_move` reports a point and not a fraction, and the
/// only height the panel can divide by is one it chose. It is also the number
/// the scrollable is already sized in, so the six-rows-visible promise stops
/// being approximate.
const ROW_H: f32 = 32.0;
const ROW_H_BARE: f32 = 22.0;

/// How far one level of nesting indents a row, and the width of the accent bar
/// down its inside edge.
///
/// At module scope because the drop indicator is drawn at the same indent as
/// the row it would become a sibling of, and it is not a row.
const INDENT_PER_DEPTH: f32 = 12.0;
const MARKER: f32 = 2.0;

/// Where a row's first real column -- the chevron, or the blank standing in for
/// one -- begins, at a given depth.
///
/// **Four terms and not two, because [`Brokkr::body_row`] builds the offset out
/// of three widgets rather than one number**: its leading run is
/// `row![marker(MARKER), space(depth * INDENT_PER_DEPTH), ..].spacing(theme::S2)`,
/// so a spacing falls after the marker AND after the indent, and the second one
/// belongs to no child. Anything drawing at a row's depth without being a row of
/// that shape has to reproduce all four. Dropping the trailing `S2` lands half
/// an indent step short -- 6 px right of the depth above and 6 px left of the
/// depth named -- which is dead centre between the two depths the drop line
/// exists to tell apart.
fn row_content_x(depth: u8) -> f32 {
    MARKER + theme::S2 + f32::from(depth) * INDENT_PER_DEPTH + theme::S2
}

/// The two-pixel line that says where a dragged row would land, indented to the
/// depth it would take.
///
/// **The indent is the whole message.** A line between two rows says where in
/// the ORDER the block goes; only its indent says whose child it becomes, and
/// the two adjacent rows either side of a folder's last child name the same
/// gap at two different depths. A line with no indent would make the one
/// gesture that gets a row back out of a folder indistinguishable from the one
/// that keeps it in -- and a line at HALF a step is worse, because it reads as
/// ambiguous against both neighbours rather than as wrong. This row carries no
/// spacing of its own, so the whole offset is the one space.
fn drop_line<'a>(depth: u8) -> Element<'a, Message> {
    row![
        space().width(Length::Fixed(row_content_x(depth))),
        container(space()).width(Length::Fill).height(Length::Fixed(2.0)).style(theme::drop_line),
    ]
    .into()
}

impl Brokkr {
    pub fn view(&self) -> Element<'_, Message> {
        let viewport = iced::widget::shader(Viewport::new(Arc::clone(&self.shared)))
            .width(Length::Fill)
            .height(Length::Fill);

        let well = container(viewport)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(theme::viewport_well);

        let scene = match (self.menu, self.cube_menu) {
            // Mutually exclusive by construction -- opening either swallows the
            // press that would have opened the other -- but ordered anyway
            // rather than left to whichever `stack!` happened to draw last.
            (Some(at), _) => stack![well, self.overlay(), self.tool_menu(at)],
            (None, Some(cube)) => stack![well, self.overlay(), self.cube_menu_card(cube)],
            (None, None) => stack![well, self.overlay()],
        };

        let body = column![
            self.header(),
            row![
                self.tool_strip(),
                column![
                    self.timeline_strip(),
                    container(scene).width(Length::Fill).height(Length::Fill)
                ]
                .spacing(theme::S2)
                .width(Length::Fill),
                self.tools(),
            ]
            .spacing(theme::S3)
        ]
        .spacing(theme::S3)
        .padding(theme::S3);

        // **Above everything**, and it is the only card that can be. It is
        // raised at startup before any other state can ask for a card, and
        // reopened only from the Help menu, so nothing it could cover is
        // waiting on an answer. Ranking it lower would let the unsaved-work
        // prompt draw over a screen that has not been dismissed yet.
        if self.welcome {
            return stack![body, self.welcome_card(), self.resize_frame()].into();
        }

        // The unsaved-work prompt outranks an open menu: it is modal, and a
        // menu drawn over it would be reachable while the prompt is not.
        if let Some(pending) = &self.confirm {
            return stack![body, self.confirm_card(pending), self.resize_frame()].into();
        }

        // Same reasoning, one rank down: a delete asks about one body where the
        // prompt above asks about the whole document, so losing the document
        // outranks it. It cannot in practice be up at the same time as either
        // of the two below, but the ordering is stated rather than assumed.
        if let Some(pending) = &self.pending_delete {
            return stack![body, self.delete_card(pending), self.resize_frame()].into();
        }

        // And the merge prompt, which asks the same question about the same
        // kind of size. It cannot be up at the same time as the delete one --
        // both are raised from a verb press and either returns before the
        // other could be -- but the ordering is stated rather than assumed.
        if let Some(pending) = &self.pending_merge {
            return stack![body, self.merge_card(pending), self.resize_frame()].into();
        }

        // And the split preview, which is the same family again: one row is
        // about to become several and the card is the only place the number is
        // ever said. Below the merge card by the same argument -- neither can
        // be up at once, and the order is stated rather than assumed.
        if let Some(pending) = &self.pending_split {
            return stack![body, self.split_card(pending), self.resize_frame()].into();
        }

        // Same reasoning, one rank down: the bug report is modal too, and it
        // yields to the unsaved prompt because losing work outranks filing a
        // report about it.
        if let Some(draft) = &self.bug_report {
            return stack![body, self.bug_report_card(draft), self.resize_frame()].into();
        }

        // And one rank below that. It only ever appears just after an import,
        // when neither of the two above can be up, but the ordering is stated
        // rather than assumed.
        if let Some(up) = self.orient_prompt {
            return stack![body, self.orient_prompt_card(up), self.resize_frame()].into();
        }

        match self.top_menu {
            // Over everything, and offset down past the bar it drops from.
            //
            // **Each menu at a depth of its own, which is what the empty
            // layers are for.** A card and both menus are, to the widget
            // tree, one scrollable each: the containers and the `opaque`
            // around it pass its identity straight through
            // (`iced_widget-0.14.2/src/container.rs:236-250`,
            // `helpers.rs:600-614`). A tree keeps the state of a widget whose
            // kind has not changed at its place
            // (`iced_core-0.14.0/src/widget/tree.rs:63-67`), and how far a
            // scrollable is scrolled is its state. So with all three at the
            // same depth, whatever replaced a scrolled menu inside one update
            // opened scrolled by as much:
            // "Welcome screen", chosen from the foot of a Help menu in a short
            // window, raised the welcome card with its first row -- the scale
            // control, put first so that it is always showing -- above the top
            // of the window. A card is the second layer, the File menu the
            // third and the Help menu the fourth, so each finds something that
            // is not a scrollable where the last one was and starts at its
            // top.
            //
            // The empty layers cost nothing: a stack takes its size from its
            // first layer, which is still `body`, and a `space` has no size
            // and takes no event.
            Some(which) => {
                let menu = container(self.top_menu_panel(which))
                    .padding(Padding { top: 40.0, ..Padding::ZERO });
                match which {
                    TopMenu::File => stack![body, space(), menu, self.resize_frame()],
                    TopMenu::Help => stack![body, space(), space(), menu, self.resize_frame()],
                }
                .into()
            }
            None => stack![body, self.resize_frame()].into(),
        }
    }

    /// The window's resize frame: eight invisible strips around the edges.
    ///
    /// An undecorated window gets **no resize border from the compositor** --
    /// Wayland has no concept of one for a client that has taken over its own
    /// decoration -- so without this the window cannot be resized at all. That
    /// was the state for exactly as long as it took to notice.
    ///
    /// Laid over the whole application as a `stack!` layer. That works because
    /// iced 0.14's stack layers do NOT block what is underneath: only the
    /// strips carry a `mouse_area`, and the large `space` in the middle
    /// handles no events, so every press that is not on an edge falls straight
    /// through to the application.
    fn resize_frame(&self) -> Element<'_, Message> {
        use iced::window::Direction;

        // Thin enough not to steal presses from a maximised panel's edge,
        // thick enough to hit on a 1.5x display, where this is nine physical
        // pixels.
        const EDGE: f32 = 6.0;
        const CORNER: f32 = 14.0;

        let grip = |width: Length, height: Length, direction: Direction| {
            mouse_area(space().width(width).height(height))
                .on_press(Message::ResizeStarted(direction))
                .interaction(match direction {
                    Direction::North | Direction::South => {
                        iced::mouse::Interaction::ResizingVertically
                    }
                    Direction::East | Direction::West => {
                        iced::mouse::Interaction::ResizingHorizontally
                    }
                    Direction::NorthWest | Direction::SouthEast => {
                        iced::mouse::Interaction::ResizingDiagonallyDown
                    }
                    Direction::NorthEast | Direction::SouthWest => {
                        iced::mouse::Interaction::ResizingDiagonallyUp
                    }
                })
        };
        let corner = |direction| grip(Length::Fixed(CORNER), Length::Fixed(CORNER), direction);

        column![
            row![
                corner(Direction::NorthWest),
                grip(Length::Fill, Length::Fixed(EDGE), Direction::North),
                corner(Direction::NorthEast),
            ],
            row![
                grip(Length::Fixed(EDGE), Length::Fill, Direction::West),
                space().width(Length::Fill).height(Length::Fill),
                grip(Length::Fixed(EDGE), Length::Fill, Direction::East),
            ]
            .height(Length::Fill),
            // Aligned to the END, because the row is as tall as the corners
            // and the strip is thinner: left at the default it sits at the TOP
            // of that row and leaves the window's last eight pixels -- the
            // ones anyone actually aims at -- uncovered. That is precisely how
            // this shipped the first time, with every edge resizing except
            // the bottom.
            row![
                corner(Direction::SouthWest),
                grip(Length::Fill, Length::Fixed(EDGE), Direction::South),
                corner(Direction::SouthEast),
            ]
            .align_y(Alignment::End),
        ]
        .into()
    }

    fn header(&self) -> Element<'_, Message> {
        // The side of the mark, which is the tallest thing in the bar that
        // does not wrap. Named because the bar's padding is worked out from
        // it further down, and the two must not come apart.
        const MARK: f32 = 24.0;

        // The wordmark, as ONE text run rather than two widgets side by side.
        // Two `text`s in a row cannot sit flush: a row's spacing applies
        // between them, and setting it to zero leaves the glyphs kerned as two
        // separate runs anyway. `rich_text` colours spans inside a single run,
        // which is what makes it read as BrokkrSCULPT and not Brokkr SCULPT.
        let wordmark = row![
            crate::logo::mark(MARK),
            rich_text::<(), Message, _, _>([
                span("Brokkr").color(theme::TEXT),
                span("SCULPT").color(theme::ACCENT),
            ])
            .size(theme::TEXT_SIZE),
        ]
        .spacing(theme::S2)
        .align_y(Alignment::Center);

        let menus = TopMenu::ALL.into_iter().fold(
            row![].spacing(theme::S2).align_y(Alignment::Center),
            |assembled, menu| {
                assembled.push(
                    button(text(menu.label()).size(theme::TEXT_SIZE_SMALL))
                        .padding(Padding {
                            top: 2.0,
                            bottom: 2.0,
                            left: theme::S3,
                            right: theme::S3,
                        })
                        .style(if self.top_menu == Some(menu) {
                            theme::tool_button_active
                        } else {
                            theme::menu_item
                        })
                        .on_press(Message::TopMenuToggled(menu)),
                )
            },
        );

        // What the sculpt is called, and whether it has unwritten changes. The
        // star matches the window title, which shares `document_name`.
        let title = format!("{}{}", self.document_name(), if self.unsaved { "*" } else { "" });

        // The window controls. The window is undecorated, so if these are not
        // here there is no way to minimise, maximise or close it at all.
        //
        // Icons rather than the en dash, white square and multiplication sign
        // these used to be: a Unicode character is resolved through per-platform
        // font fallback, so the same three controls draw differently on another
        // machine. `window_control` carries the hover state in its background
        // because an icon cannot take the button's text colour.
        let control = |name: icon::IconName, style: theme::ButtonStyle, message: Message| {
            button(icon::icon(name, theme::ICON_CHROME, theme::TEXT_DIM))
                .padding(Padding { top: theme::S1, bottom: theme::S1, left: 7.0, right: 7.0 })
                .style(style)
                .on_press(message)
        };

        // Two lines of the status and no more, as a height.
        //
        // The status wraps, and has to: the sentence a failed relaunch leaves
        // here is some 170 characters, far longer than the bar, and once the
        // welcome screen is down the only other copy of it is under Export,
        // in a section that may be folded shut. But a wrap with no bound makes
        // the bar as tall as the sentence is long, and in a narrow window that
        // is most of the window. Two lines hold that sentence beside a long
        // file name in a window 1024 wide, as measured with the fonts of one
        // Linux machine; in a narrower window its end is cut off.
        //
        // **And in a narrow enough window there is no status at all, which is
        // accepted and not overlooked.** The status is the one child of its
        // group that fills, so it is given what the wordmark, the menus and
        // the name leave. A window opened at the launch size and then scaled
        // up without being maximised is 585 layout pixels wide at 175% and
        // 512 at 200%, and there, measured with the same machine's fonts, the
        // status is about 175 and 105 pixels wide beside `untitled`, 105 and
        // 30 beside a name of 21 characters, and 45 and nothing beside a long
        // one. The sentence that refuses a change of scale wants about 190 to
        // show whole in its two lines. So in that window a refused step, the
        // end of the table and a failed save can each go unread, and the
        // only other copy of the status is under Export.
        //
        // Left so because nothing here repairs the worst of it. Had the name
        // given way first, the status would have about 150 pixels at 512,
        // still short of that sentence, and it cannot be measured ahead of
        // the name without also moving to the right-hand end of the bar in
        // every window. What bounds the damage is that the window is hard to
        // arrive at and easy to leave: maximise is always on the bar, and a
        // scale above the default opens maximised from the next launch on.
        let status_lines =
            2.0 * text::LineHeight::default().to_absolute(iced::Pixels(theme::CAPTION_SIZE)).0;

        // Everything in the bar that can give way, as ONE group, so that the
        // three controls after it are not part of the contest.
        let left = row![
            wordmark,
            menus,
            // Cut to a length and kept on one line. A name used to be drawn
            // whole and wrapped where it ran out of room, and in a row that is
            // not a cosmetic problem: see the comment on `bar` below.
            text(shorten(&title))
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE)
                .wrapping(text::Wrapping::None),
            // Takes the slack, so the status and the controls sit right and
            // everything else stays left.
            container(
                text(self.status.clone())
                    .size(theme::CAPTION_SIZE)
                    .width(Length::Fill)
                    .align_x(Alignment::End)
                    .color(
                        if self.status.contains("not exported") || self.status.contains("could not")
                        {
                            theme::ERROR
                        } else {
                            theme::TEXT_MUTE
                        }
                    ),
            )
            .width(Length::Fill)
            .max_height(status_lines)
            .clip(true),
        ]
        .spacing(theme::S4)
        .align_y(Alignment::Center);

        // **The controls are sized before anything that can grow.** A row
        // lays out its shrink-sized children first, in index order, each
        // taking what it wants from the width still unspent, and only then
        // hands what is left to the children that fill
        // (`iced_core-0.14.0/src/layout/flex.rs:99-139`, `:191-245`). When
        // this was one flat row the name came before the controls in that
        // order, so a long enough file name spent the whole width and left
        // minimise, maximise and close with none -- in a window that has no
        // other way to be closed. As the only fill child, the group is now
        // measured last and gets what the controls did not take.
        //
        // Clipped, because the group can still be handed less than its fixed
        // parts need, and a name on one line is drawn past the box it was
        // given rather than squeezed into it. The spacing is the same token
        // inside the group and out, so nothing moves while everything fits.
        //
        // **The row is always as tall as two lines of status, and the padding
        // round it gives up the difference.** A row is as tall as its tallest
        // child. That was the mark until the status wrapped, and two lines of
        // a caption are 26 pixels to the mark's 24, so the bar was two pixels
        // taller for as long as a long sentence stood in it and the tool
        // strip, the viewport and the panel were two pixels lower. At 100% in
        // a wide window few sentences wrap. At 200% on a 1280x720 screen the
        // layout is 640 wide and most do: arming the gizmo there moved the
        // bar's lower edge by six device pixels and resized the viewport with
        // it. So the row has the 26 outright, whatever the status says, and
        // the padding above and below is the one pixel less that keeps the bar
        // at 36. Everything in the row is centred in it, which puts the mark,
        // the menus, the controls and one line of status exactly where six of
        // padding round a 24 pixel row put them.
        let bar = row![
            container(left).width(Length::Fill).clip(true),
            control(icon::IconName::Minimise, theme::window_control, Message::WindowMinimise),
            control(
                icon::IconName::Maximise,
                theme::window_control,
                Message::TitleBarDoubleClicked,
            ),
            control(icon::IconName::Close, theme::window_control_close, Message::WindowClose),
        ]
        .spacing(theme::S4)
        .height(Length::Fixed(status_lines))
        .align_y(Alignment::Center);
        let above_and_below = theme::S2 - (status_lines - MARK) / 2.0;

        container(
            // Dragging the bar moves the window, and a double click maximises
            // it, because this IS the title bar now. `mouse_area` honours event
            // capture, so a press that lands on one of the buttons above is
            // taken by the button and never starts a drag.
            mouse_area(bar)
                .on_press(Message::TitleBarDragged)
                .on_double_click(Message::TitleBarDoubleClicked),
        )
        .padding(Padding {
            top: above_and_below,
            bottom: above_and_below,
            left: theme::S4,
            right: theme::S3,
        })
        .width(Length::Fill)
        .style(theme::panel)
        .into()
    }

    /// The interface scale's control: `A-`, the scale it is at, `A+`.
    ///
    /// Drawn in two places, the head of the welcome screen and the top of the
    /// Help menu, and built here so the two cannot come to differ. See
    /// [`crate::interface`] for what the scale is and why it moves in steps.
    ///
    /// # Large, because of who it is for
    ///
    /// It was asked for by somebody who could not read the screen, so it cannot
    /// be one more line of caption-sized text that has to be read to be found.
    /// The glyphs are the largest text the application sets, a letter with a
    /// sign beside it is the convention for exactly this control, and the pair
    /// can be told apart by shape without reading either.
    ///
    /// They are 26 high as a line and 32 with the padding, which is the height
    /// of the welcome screen's lockup: the row they share there does not grow,
    /// and neither does the card.
    ///
    /// # An end that cannot step says so
    ///
    /// A button at the end of the table has no `on_press`, which is what makes
    /// an iced button inert. The glyph is muted by an explicit colour and not
    /// left to the style, because `theme::tool_button` draws a disabled button
    /// exactly as it draws an idle one, and a control that looks pressable and
    /// is not reads as a control that is broken.
    ///
    /// # The readout is between the buttons, and that is geometry
    ///
    /// **A press here moves the layout out from under the pointer.** The window
    /// keeps its size and everything in it is laid out again at the new scale,
    /// so a second press without moving the mouse lands on whatever has
    /// arrived underneath. The readout is inert and sits where the opposite
    /// button would otherwise be: a press that has drifted off `A+` finds the
    /// number or the text around the row, and never `A-`. Every width is
    /// fixed, so the row is the same size whatever the number says and the
    /// buttons do not shift as it changes.
    fn interface_scale_stepper(&self) -> Element<'_, Message> {
        use crate::interface::ScaleStep;

        const BUTTON: f32 = 44.0;
        const READOUT: f32 = 56.0;

        let scale = self.interface_scale;
        let stepper = |label: &'static str, step: ScaleStep| {
            let enabled = scale.stepped(step).is_some();
            button(
                text(label)
                    .size(theme::TITLE_SIZE)
                    .width(Length::Fill)
                    .align_x(Alignment::Center)
                    .color(if enabled { theme::TEXT } else { theme::TEXT_MUTE }),
            )
            .width(Length::Fixed(BUTTON))
            .padding(Padding { top: 3.0, bottom: 3.0, left: 0.0, right: 0.0 })
            .style(theme::tool_button)
            .on_press_maybe(enabled.then_some(Message::InterfaceScaleStepped(step)))
        };

        row![
            stepper("A-", ScaleStep::Smaller),
            container(text(scale.to_string()).size(theme::TEXT_SIZE).color(theme::TEXT))
                .width(Length::Fixed(READOUT))
                .align_x(Alignment::Center),
            stepper("A+", ScaleStep::Larger),
        ]
        .spacing(theme::S2)
        .align_y(Alignment::Center)
        .into()
    }

    /// The modal prompt shown when an action would discard unsaved work.
    ///
    /// Two layers, and both are load bearing. `modal_layer` is full size and
    /// swallows presses, because iced 0.14 has no modal and a bare `stack!`
    /// layer lets clicks through to the sliders and the Reset button
    /// underneath. The card sits on it, centred, using `menu_card` rather than
    /// `overlay_card`: at 0.82 alpha over the translucent debug overlay neither
    /// was readable.
    fn confirm_card(&self, pending: &super::PendingAction) -> Element<'_, Message> {
        // The three styles are all plain `fn`s of the same shape, so the
        // parameter is spelled out rather than left to inference -- otherwise
        // the first call fixes the closure to one specific function's type and
        // the other two stop compiling.
        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let answer = |label: &'static str, choice: ConfirmChoice, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5,
                })
                .style(style)
                .on_press(Message::ConfirmAnswered(choice))
        };

        let card = container(
            column![
                text("Unsaved changes").size(theme::TEXT_SIZE).color(theme::TEXT),
                // Names the document and the action, because "are you sure?" on
                // its own does not say what is about to be lost.
                text(format!(
                    "{} will discard the changes to {}.",
                    pending.describe(),
                    self.document_name()
                ))
                .size(theme::TEXT_SIZE_SMALL)
                .color(theme::TEXT_DIM),
                row![
                    answer("Save", ConfirmChoice::Save, theme::tool_button_active),
                    answer("Discard", ConfirmChoice::Discard, theme::danger_button),
                    answer("Cancel", ConfirmChoice::Cancel, theme::tool_button),
                ]
                .spacing(theme::S3),
            ]
            .spacing(theme::S4),
        )
        .padding(theme::S5)
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// The welcome screen.
    ///
    /// Two columns, as SindriCAD's is: what to do down the left, something to
    /// read down the right, "show this on startup" along the foot. See
    /// [`crate::welcome`] for what did not come across from that one and why --
    /// briefly, there is no webview to put its remote pane in and no sign-in to
    /// put its account row in.
    ///
    /// The right column is the substitution that matters. SindriCAD's is a
    /// news page fetched from TinkerAtlas; this is the keys, because there is
    /// no manual yet and a beta is the moment people meet them for the first
    /// time. It is deliberately short: a wall of text on a modal is read by
    /// nobody, and everything here is also discoverable in the interface.
    fn welcome_card(&self) -> Element<'_, Message> {
        let lockup = row![
            crate::logo::mark(32.0),
            rich_text::<(), Message, _, _>([
                span("Brokkr").color(theme::TEXT),
                span("SCULPT").color(theme::ACCENT),
            ])
            .size(theme::TEXT_SIZE),
        ]
        .spacing(theme::S3)
        .align_y(Alignment::Center);

        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let action = |label: &'static str, message: Message, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .width(Length::Fill)
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S4,
                    right: theme::S4,
                })
                .style(style)
                .on_press(message)
        };

        let mut left = column![
            action("New sculpt", Message::NewSculpt, theme::tool_button_active),
            action("Open…", Message::OpenRequested, theme::tool_button),
            action("Import mesh…", Message::ImportRequested, theme::tool_button),
        ]
        .spacing(theme::S2)
        .width(Length::Fixed(220.0));

        // The recent list, exactly as SindriCAD presents it: the file name
        // first and the directory under it, because the name is what anyone
        // scans for and the directory is only ever the tiebreak.
        let recent = self.recent.paths();
        if !recent.is_empty() {
            left = left.push(space::vertical().height(theme::S3));
            left = left.push(text("Recent").size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_DIM));
            for path in recent.iter().take(6) {
                let name = shorten(
                    &path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.to_string_lossy().into_owned()),
                );
                let folder = shorten(
                    &path
                        .parent()
                        .map(|dir| dir.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                );
                left = left.push(
                    button(
                        column![
                            text(name).size(theme::TEXT_SIZE).color(theme::TEXT),
                            text(folder).size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_DIM),
                        ]
                        .spacing(1),
                    )
                    .width(Length::Fill)
                    .padding(Padding {
                        top: theme::S2,
                        bottom: theme::S2,
                        left: theme::S3,
                        right: theme::S3,
                    })
                    .style(theme::tool_button)
                    .on_press(Message::OpenRecent(path.clone())),
                );
            }
        }

        // **The account row, and signing in is optional.** It buys one thing
        // and the copy says which: a bug report that can be answered. Nothing
        // else in the application changes when it is empty -- see
        // [`crate::account`] and `report::send`.
        left = left.push(space::vertical().height(theme::S3));
        left = left.push(match &self.account {
            Some(account) => column![
                {
                    // The picture is optional in the strongest sense: a
                    // profile with none, a host that will not answer and a
                    // format we do not decode all arrive here as `None`, and
                    // in every one of them the row is the name alone. A
                    // missing face must never cost the account row.
                    let mut who = row![].spacing(theme::S2).align_y(Alignment::Center);
                    if let Some(handle) = &self.avatar {
                        who = who.push(
                            container(
                                iced::widget::image(handle.clone())
                                    .width(Length::Fixed(AVATAR_ROW_PX))
                                    .content_fit(iced::ContentFit::Cover),
                            )
                            .clip(true)
                            .width(Length::Fixed(AVATAR_ROW_PX))
                            .height(Length::Fixed(AVATAR_ROW_PX)),
                        );
                    }
                    who.push(
                        text(account.label().to_string()).size(theme::TEXT_SIZE).color(theme::TEXT),
                    )
                },
                button(text("Sign out").size(theme::TEXT_SIZE_SMALL))
                    .padding(Padding {
                        top: theme::S1,
                        bottom: theme::S1,
                        left: theme::S3,
                        right: theme::S3
                    })
                    .style(theme::tool_button)
                    .on_press(Message::SignOutRequested),
            ]
            .spacing(theme::S1),
            None => column![
                action(
                    if self.signing_in {
                        "Waiting for the browser…"
                    } else {
                        "Sign in with TinkerAtlas"
                    },
                    Message::SignInRequested,
                    theme::tool_button,
                ),
                text("Optional. Lets us reply to your bug reports.")
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_MUTE),
            ]
            .spacing(theme::S1),
        });

        // **The articles, which is what SindriCAD's right column is.** It
        // embeds the site in an iframe; there is no webview here, so the same
        // articles arrive as data and are drawn with the same widgets as
        // everything else. Three states, as that one has: asking, answered, and
        // unreachable with a retry.
        let feed: Element<'_, Message> = match &self.feed {
            crate::articles::Feed::Idle | crate::articles::Feed::Loading => {
                text("Fetching the latest articles…")
                    .size(theme::TEXT_SIZE_SMALL)
                    .color(theme::TEXT_MUTE)
                    .into()
            }
            crate::articles::Feed::Failed(why) => column![
                // Says which way it failed rather than "offline": a 503 and no
                // route are different problems and only one of them is yours.
                text(why.clone()).size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_MUTE),
                button(text("Try again").size(theme::TEXT_SIZE_SMALL))
                    .padding(Padding {
                        top: theme::S1,
                        bottom: theme::S1,
                        left: theme::S3,
                        right: theme::S3
                    })
                    .style(theme::tool_button)
                    .on_press(Message::ArticlesRetried),
            ]
            .spacing(theme::S2)
            .into(),
            crate::articles::Feed::Ready(articles) if articles.is_empty() => {
                text("Nothing published yet.")
                    .size(theme::TEXT_SIZE_SMALL)
                    .color(theme::TEXT_MUTE)
                    .into()
            }
            crate::articles::Feed::Ready(articles) => {
                // **Two to a row, picture on top.** The single narrow column
                // this replaced could only carry a thumbnail beside the words,
                // which left the picture too small to be worth its bytes and
                // the text too narrow to carry a summary. Two wide cards give
                // both, and match the page these articles come from.
                let mut grid = column![].spacing(theme::S3);
                for pair in articles.chunks(GRID_COLUMNS) {
                    let mut line = row![].spacing(theme::S3);
                    for article in pair {
                        let mut card = column![].spacing(theme::S1).width(Length::Fill);
                        // Cloning the HANDLE and not the pixels: it is
                        // refcounted and keeps its id, so the renderer's atlas
                        // entry survives the frame. Building a handle here
                        // instead would mint a new id every frame and re-upload
                        // every thumbnail. See `articles::Article::thumbnail`.
                        //
                        // No picture is an ordinary outcome, so the card simply
                        // has none rather than a placeholder that would draw the
                        // eye to what is missing.
                        if let Some(handle) = &article.thumbnail {
                            card = card.push(
                                container(
                                    iced::widget::image(handle.clone())
                                        .width(Length::Fill)
                                        .content_fit(iced::ContentFit::Cover),
                                )
                                .clip(true)
                                .width(Length::Fill)
                                .height(Length::Fixed(CARD_THUMB_PX)),
                            );
                        }
                        card = card.push(
                            text(article.title.clone()).size(theme::TEXT_SIZE).color(theme::TEXT),
                        );
                        card = card.push(
                            text(article.summary.clone())
                                .size(theme::TEXT_SIZE_SMALL)
                                .color(theme::TEXT_DIM),
                        );
                        card = card.push(
                            text(article.date.clone())
                                .size(theme::CAPTION_SIZE)
                                .color(theme::TEXT_MUTE),
                        );
                        line = line.push(
                            button(card)
                                .width(Length::Fill)
                                .padding(theme::S2)
                                .style(theme::tool_button)
                                .on_press(Message::LinkOpened(article.link.clone())),
                        );
                    }
                    // A last row with one article in it must not stretch that
                    // card across the width the pair would have had.
                    for _ in pair.len()..GRID_COLUMNS {
                        line = line.push(space::horizontal());
                    }
                    grid = grid.push(line);
                }
                scrollable(grid).height(Length::Fixed(GRID_HEIGHT_PX)).into()
            }
        };

        // **The two buttons, which are the point of the panel.** The articles
        // say what the community is doing; these are how someone acts on it.
        // Both go through the same one-host check every article link does, so
        // neither can be turned into a way to open something else.
        let atlas = |label: &'static str, link: &'static str, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S4,
                    right: theme::S4,
                })
                .style(style)
                .on_press(Message::LinkOpened(link.to_string()))
        };
        // **Beside the words where there is room, and under them where there
        // is not.** As one row this heading came apart in a narrow window. A
        // row measures its shrink-sized children first and gives a child that
        // fills whatever they leave (`iced_core-0.14.0/src/layout/flex.rs:
        // 99-141`, `:191-245`), so the two buttons took what they wanted and
        // the words had the rest. In the launch window at 200%, a layout 512
        // wide and a heading 230 wide, the rest was 7.5 pixels. A word does
        // not break, so the title stood three lines tall, the subtitle one
        // word to a line, and "Join TinkerAtlas" was drawn on top of both. At
        // 175% the words had 52 pixels and it was the same picture. That
        // window is what pressing `A+` four times on this card makes, and
        // pressing `A+` on this card is what somebody who cannot read it does
        // first.
        //
        // **Under, because no way of sharing the line fits.** The title's
        // longest word is about 121 pixels and the narrower button 118: 245
        // with the gap, in 230. That rules out a fill portion for each side
        // and a cap on either, which only move the squeeze from the words to
        // the buttons.
        //
        // **`responsive`, because it is the one thing here that is told a
        // width.** The application holds none for its window: `viewport_size`
        // is the 3D view's. A wrapping row would have been the better tool,
        // since it measures where this compares a width with a constant, but
        // it offers every child the whole line and packs each line from the
        // left (`iced_widget-0.14.2/src/row.rs:419`, `:452-480`). It cannot
        // put the buttons at the far end of a line they share with the words,
        // so it would have moved them in every window where this heading was
        // already right. `responsive` hands its closure the width the heading
        // is given (`responsive.rs:85-88`), and at [`HEADING_ROW_PX`] or more
        // the closure builds the row exactly as it always was.
        //
        // **Its height is `Shrink`, and has to be.** It fills both ways unless
        // told otherwise (`responsive.rs:44-45`), and a column or a row that
        // is handed a child filling downwards fills downwards itself
        // (`column.rs:148-149`, `row.rs:139-140`), all the way up to the
        // scrollable every card sits in, which offers its content a height
        // without end (`scrollable.rs:448-459`). Left to fill, this heading
        // came out with a title of no height, and the card under it stopped
        // scrolling in a window too short to hold it. Shrinking, it is as
        // tall as what it built (`responsive.rs:97`).
        //
        // **Under the words the buttons keep to the right-hand end**, where
        // the row has them, and that is geometry and not taste. A second
        // press of `A+` with the pointer left where it was comes down on this
        // heading a little right of the card's middle; see the scale control
        // below. Buttons set from the left are what it would find there.
        // Both were laid out and pressed: every window from 560 by 400 to
        // 1700 by 2000 in steps of 40, with articles loaded, each step of the
        // scale, the middle of `A+` and its four corners. With the buttons
        // at the left the second press opened a web page in 227 of those
        // windows, nearly square ones among them and from the middle of the
        // button. At the right it did in 27, each a fifth taller than it is
        // wide or more, and only from one corner. The row by itself, before
        // it could change shape, did in 279.
        let heading = responsive(move |given| {
            let words = column![
                text("Welcome to BrokkrSculpt").size(theme::TITLE_SIZE).color(theme::TEXT),
                text("A sculpting tool for people who print what they make.")
                    .size(theme::TEXT_SIZE)
                    .color(theme::TEXT_DIM),
            ]
            .spacing(theme::S1);
            let join =
                atlas("Join TinkerAtlas", crate::articles::JOIN_URL, theme::tool_button_active);
            let visit = atlas("Visit TinkerAtlas", crate::articles::VISIT_URL, theme::tool_button);
            if given.width >= HEADING_ROW_PX {
                row![words.width(Length::Fill), join, visit]
                    .spacing(theme::S2)
                    .align_y(Alignment::Center)
                    .into()
            } else {
                // The buttons wrap as well, and for the same reason: side by
                // side they are 245 pixels, and at 200% there are 230. A
                // wrapping row lines its rows up with one another and no more
                // (`row.rs:489-522`), so the container is what takes them to
                // the end of the heading.
                column![
                    words,
                    container(row![join, visit].spacing(theme::S2).wrap().align_x(Alignment::End))
                        .width(Length::Fill)
                        .align_x(Alignment::End),
                ]
                .spacing(theme::S2)
                .into()
            }
        })
        .height(Length::Shrink);

        let right = column![
            heading,
            text("Latest from TinkerAtlas").size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_DIM),
            feed,
        ]
        .spacing(theme::S3)
        .width(Length::Fill);

        // **The wording comes from the offer, because the direction is not
        // always forward.** A rollback publishes a higher `seq` naming a LOWER
        // build, so the user can legitimately be offered an older ordinal and
        // calling that an upgrade would be a small lie told on every launch.
        // `headline` is the one place that decides; see `update::Offer`.
        // **A real button, not a coloured line of text.** This was
        // `.padding(0)` with `tool_button`, which drew no fill and gave the
        // pointer almost nothing to hit -- a Windows tester clicked it and
        // reported that nothing happened. Accent-filled and padded like every
        // other primary action in the application, so it reads as pressable and
        // has a target worth aiming at.
        let update: Element<'_, Message> = match &self.offer {
            Some(offer) => {
                let busy = self.downloading_update || self.installing_update;
                let label = if self.installing_update {
                    format!("Installing build {}…", offer.build)
                } else if self.downloading_update {
                    format!("Downloading build {}…", offer.build)
                } else if self.downloaded_update.is_some() {
                    format!("Install build {} and restart", offer.build)
                } else {
                    format!("{} — get it", offer.headline())
                };
                // Three states, in the order a user meets them: install what is
                // already verified on disk, download it, or -- for a build that
                // needs the whole archive -- the release page, which is the
                // honest answer rather than handing over a bare executable that
                // will not work on its own.
                let action = if self.downloaded_update.is_some() {
                    Message::UpdateInstallPressed
                } else if offer.payload.is_some() && !offer.requires_reinstall {
                    Message::UpdateDownloadRequested
                } else {
                    Message::LinkOpened(crate::articles::RELEASE_PAGE.to_string())
                };
                let mut pressable = button(text(label).size(theme::TEXT_SIZE_SMALL))
                    .padding(Padding {
                        top: theme::S2,
                        bottom: theme::S2,
                        left: theme::S4,
                        right: theme::S4,
                    })
                    .style(theme::tool_button_active);
                // **No `on_press` while busy**, which is what actually disables
                // an iced button -- and the swap can take a minute on Windows,
                // where it waits for antivirus to release the staged file.
                if !busy {
                    pressable = pressable.on_press(action);
                }
                pressable.into()
            }
            None => space::horizontal().into(),
        };

        // **The refusal goes here, next to the button that produced it**, and
        // not only in the status line: this card is drawn over a full-window
        // scrim and returns before every other card in `view`, so the status
        // line beneath it cannot be read while the card is up. An install
        // started from the button above therefore had exactly one place to
        // report a failure, and that place was behind this card. That is why
        // the Windows relaunch error has never been read by anyone.
        //
        // **Above the foot row and not inside it**, which is a layout decision
        // and not a preference. The row already holds two checkboxes, the
        // update button and Close, and iced lays a row out in index order,
        // giving each shrink-sized child the width still unspent and then
        // subtracting what it took (`iced_core`'s `layout::flex::resolve`). A
        // wrapped sentence placed before Close therefore reports the width of
        // its widest line and leaves Close with nothing -- and Close is the
        // button the refusal itself tells the user to press.
        //
        // The first draft of this wrapped the update BUTTON instead, which put
        // the sentence inside the row while this comment claimed it had not.
        let foot = row![
            checkbox(self.welcome_on_startup)
                .label("Show this screen on startup")
                .on_toggle(Message::WelcomeOnStartupSet)
                .text_size(theme::TEXT_SIZE_SMALL),
            // Beside the screen's own tick, because it governs the same kind of
            // thing: an outbound connection. The property this card is meant to
            // hold is that **every outbound connection has exactly one visible
            // switch** -- see `articles.rs`. The articles and the avatar are
            // governed by the tick to its left; this one governs the updater.
            checkbox(self.update_settings.when != crate::update::When::Never)
                .label("Check for updates")
                .on_toggle(Message::UpdateCheckSet)
                .text_size(theme::TEXT_SIZE_SMALL),
            // **The offer fills, so that Close is measured before it.** Between
            // two spaces and shrink-sized it was measured ahead of Close, by
            // the rule given above, and its label is a sentence too. With a
            // build on offer in a window 585 wide it took all but 4 pixels of
            // what the ticks had left, and at 512 all of it: Close was laid
            // out in no width, its one word drawn past the edge of the card.
            // Those are the launch window at 175% and 200%. A child that
            // fills is measured after every child that does not
            // (`iced_core-0.14.0/src/layout/flex.rs:99-141`, `:191-245`), so
            // Close has its width first and it is the offer that wraps.
            //
            // Centred in what is left, which is where the two spaces held it,
            // so in a window with room for the row nothing has moved.
            container(update).width(Length::Fill).align_x(Alignment::Center),
            button(text("Close").size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5
                })
                .style(theme::tool_button)
                .on_press(Message::WelcomeClosed),
        ]
        .align_y(Alignment::Center)
        .spacing(theme::S3);

        // **The refusal goes above that row, full width**, and not only in the
        // status line: this card is drawn over a full-window scrim and returns
        // before every other card in `view`, so the status line beneath it
        // cannot be read while the card is up. An install started from the
        // button in the row above therefore had exactly one place to report a
        // failure, and that place was behind this card. That is why the Windows
        // relaunch error has never been read by anyone.
        let foot: Element<'_, Message> = match &self.update_failure {
            Some(why) => column![
                text(why.as_str())
                    .size(theme::CAPTION_SIZE)
                    .color(theme::ERROR)
                    .width(Length::Fill),
                foot,
            ]
            .spacing(theme::S2)
            .into(),
            None => foot.into(),
        };

        // **The keys stay.** They are the one thing a first-time user cannot get
        // anywhere else -- there is no manual -- and they are cheap here: a
        // strip under the two columns rather than a third column, so neither
        // the actions nor the articles lose width to them.
        let key = |keys: &'static str, what: &'static str| {
            row![
                container(text(keys).size(theme::CAPTION_SIZE).color(theme::ACCENT))
                    .width(Length::Fixed(72.0)),
                text(what).size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
            ]
            .spacing(theme::S2)
        };
        let keys = row![
            column![
                key("1 – 8", "pick a brush"),
                key("shift", "smooth, while held"),
                key("ctrl / alt", "carve instead of add"),
                key("[ and ]", "brush size"),
                key("s / u drag", "size and strength"),
            ]
            .spacing(2)
            .width(Length::Fill),
            column![
                key("x y z", "mirror across a plane"),
                key("w", "move, turn and scale a body"),
                key("m", "mask, to protect what you have"),
                key("ctrl+Z", "undo, a whole stroke at a time"),
                key("right-click", "the current tool's settings"),
            ]
            .spacing(2)
            .width(Length::Fill),
        ]
        .spacing(theme::S4);

        // **The interface scale, on the first row of the first screen.** This
        // card is what a first run shows, and somebody who cannot read it
        // cannot be sent to a menu to fix that: the control has to be here,
        // large, before anything that needs reading. First also because the
        // first row is the one still on screen when the card is taller than
        // its window and has to scroll.
        //
        // **In the centre of the row and not at its right end**, which is
        // where a control beside a lockup would usually go. Pressing it moves
        // the layout under a pointer that has not moved, and in a window large
        // enough to centre this card the card grows about its own middle, so
        // the pointer is left nearer that middle than the button it pressed.
        // From the right end that carries a second press down and to the
        // left, onto "Visit TinkerAtlas" in the row below, which opens a web
        // page. From the centre it carries it straight down onto the heading,
        // which does nothing.
        //
        // The lockup and the hint both fill, so they split what the control
        // leaves equally and that is what centres it: a row measures its
        // shrink-sized children before the ones that fill
        // (`iced_core-0.14.0/src/layout/flex.rs:99-139`), so the control's
        // width is settled first.
        let head = row![
            container(lockup).width(Length::Fill),
            self.interface_scale_stepper(),
            text(crate::interface::hint())
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_DIM)
                .width(Length::Fill),
        ]
        .spacing(theme::S4)
        .align_y(Alignment::Center);

        let card = container(
            column![head, row![left, right].spacing(theme::S5), keys, foot,].spacing(theme::S4),
        )
        .padding(theme::S5)
        // **Wide enough for two article cards side by side**, which is what
        // sets it: 220 for the actions, 16 of gap, two ~330 cards and the
        // padding. The narrow card this replaced could only stack articles in
        // one column, and that column could not carry a picture worth showing.
        .max_width(960.0)
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// The bug report dialog.
    ///
    /// It shows the payload rather than describing it. `diagnostics` was
    /// written on the principle that "the user can read exactly what they are
    /// sending before they send it", and uploading it would have quietly ended
    /// that -- so the whole body is on screen, scrollable, assembled by the
    /// same function that sends it. A summary of what is attached is a summary
    /// that goes out of date; this cannot.
    fn bug_report_card<'a>(&'a self, draft: &'a super::BugReport) -> Element<'a, Message> {
        let payload = self.assemble_report();
        let ready = payload.is_some() && !draft.sending;

        let preview: Element<'_, Message> = match &payload {
            // With its bar beside the text and not over it. A plain
            // `scrollable` floats its bar across the content's right-hand ten
            // pixels, and this content is text wrapped to the full width, so
            // every full line lost its last character or two under the bar,
            // in the box whose whole purpose is that it can be read. The
            // payload nearly always overflows 150 pixels, so the bar was
            // nearly always there.
            //
            // `TEXT_DIM` and not `TEXT_MUTE`, for the same reason: this is the
            // one block of text in the application whose purpose is to be read
            // before a decision, and ten-pixel monospace in the muted ink was
            // 3.41:1 on this card, under the 4.5:1 a line of text needs. See
            // `theme::TEXT_MUTE`.
            Some(report) => scroll_to_fit(
                text(report.to_json())
                    .size(theme::CAPTION_SIZE)
                    .font(theme::MONO)
                    .color(theme::TEXT_DIM),
            )
            .height(Length::Fixed(150.0))
            .into(),
            None => text("describe the problem and the exact payload appears here")
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE)
                .into(),
        };

        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let action = |label: &'static str, message: Option<Message>, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5,
                })
                .style(style)
                .on_press_maybe(message)
        };

        let card = container(
            column![
                text("Report a bug").size(theme::TEXT_SIZE).color(theme::TEXT),
                text("What happened? The first line becomes the title.")
                    .size(theme::TEXT_SIZE_SMALL)
                    .color(theme::TEXT_DIM),
                text_editor(&draft.description)
                    .height(Length::Fixed(110.0))
                    .on_action(Message::BugReportEdited),
                checkbox(draft.with_detail)
                    .label("attach the diagnostics and what this session did")
                    .on_toggle(Message::BugReportDetailToggled)
                    .text_size(theme::CAPTION_SIZE),
                // **Says which of the two it is, before the Send button.**
                // Signing in changes what leaves the machine -- the report
                // stops being anonymous and is filed under a name -- and a
                // user who signed in on a different screen should not have to
                // infer that here. Signed out, the old sentence stands
                // unchanged because the old behaviour is unchanged.
                text(match &self.account {
                    Some(account) => format!(
                        "Sent to tinkeratlas.com as {}, so we can reply. \
                         Home directories are removed.",
                        account.label()
                    ),
                    None => "Sent anonymously to tinkeratlas.com. \
                             Home directories are removed."
                        .to_string(),
                })
                .size(theme::CAPTION_SIZE)
                // A disclosure, so it is read before Send and not after: in
                // `TEXT_DIM`, as every sentence a decision rests on is.
                .color(theme::TEXT_DIM),
                preview,
                row![
                    action(
                        if draft.sending { "Sending…" } else { "Send" },
                        ready.then_some(Message::BugReportSubmitted),
                        // Styled by whether it will actually do something. A
                        // button that looks pressable and is not is a worse
                        // failure than one that looks unavailable, because the
                        // user concludes the application ignored them.
                        if ready { theme::tool_button_active } else { theme::tool_button },
                    ),
                    // Always available, and not only as a fallback. A user
                    // without a network, or who would rather read it into an
                    // issue themselves, gets the same bytes.
                    action(
                        "Copy",
                        payload.is_some().then_some(Message::BugReportCopied),
                        theme::tool_button,
                    ),
                    action("Cancel", Some(Message::BugReportDismissed), theme::tool_button),
                ]
                .spacing(theme::S3),
            ]
            .spacing(theme::S3)
            .width(Length::Fixed(520.0)),
        )
        .padding(theme::S5)
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// The panel that drops from an open top bar menu.
    ///
    /// Positioned with the same padding trick the right click menu uses, since
    /// the widget tree is already a `stack!` over the viewport and iced 0.14 has
    /// no popup of its own. That is also why `iced_aw` is not here: it lags iced
    /// releases, and this codebase is pinned to iced 0.14 and wgpu 27 for
    /// reasons that have already cost a session.
    fn top_menu_panel(&self, which: TopMenu) -> Element<'_, Message> {
        let entry = |label: &'static str, message: Message| {
            button(text(label).size(theme::TEXT_SIZE_SMALL))
                .width(Length::Fill)
                .padding(Padding { top: 3.0, bottom: 3.0, left: theme::S3, right: theme::S3 })
                .style(theme::menu_item)
                .on_press(message)
        };
        let separator = || {
            container(text("").size(1))
                .width(Length::Fill)
                .height(Length::Fixed(1.0))
                .style(theme::panel)
        };

        let body = match which {
            TopMenu::File => {
                let exports = ExportFormat::ALL.into_iter().fold(
                    column![].spacing(1),
                    |assembled, format| {
                        assembled.push(entry(
                            match format {
                                ExportFormat::Stl => "Export STL…",
                                ExportFormat::Obj => "Export OBJ…",
                                ExportFormat::ThreeMf => "Export 3MF…",
                            },
                            Message::ExportRequested(format),
                        ))
                    },
                );
                // Recent files, if there are any. Shown by file name, since the
                // full path is usually far wider than the menu -- but a name on
                // its own is ambiguous across directories, so the path goes in
                // the status line when one is chosen.
                let recent =
                    self.recent.paths().iter().fold(column![].spacing(1), |assembled, path| {
                        let label = path
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_else(|| path.display().to_string());
                        assembled.push(
                            button(text(label).size(theme::TEXT_SIZE_SMALL))
                                .width(Length::Fill)
                                .padding(Padding {
                                    top: 3.0,
                                    bottom: 3.0,
                                    left: theme::S3,
                                    right: theme::S3,
                                })
                                .style(theme::menu_item)
                                .on_press(Message::OpenRecent(path.clone())),
                        )
                    });

                let mut items = column![
                    entry("New", Message::NewSculpt),
                    entry("Open…", Message::OpenRequested),
                    // "and replace" because that is what it does: the mesh
                    // becomes the whole document, and every body already in it
                    // goes. Named "Import mesh…" it read as an add, which is
                    // the one thing it is not -- and the day importing a mesh
                    // AS a new body ships, both entries can sit here and say
                    // which is which.
                    entry("Import and replace…", Message::ImportRequested),
                ]
                .spacing(1);
                // Only when there is one to recover. A permanently greyed item
                // would say "this application crashes" every time the menu is
                // opened.
                if self.has_autosave() {
                    items = items.push(entry("Recover autosave", Message::RecoverAutosave));
                }
                if !self.recent.is_empty() {
                    items = items.push(separator()).push(
                        text("RECENT")
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_MUTE)
                            .width(Length::Fill),
                    );
                    items = items.push(recent);
                    items = items.push(separator());
                }
                items
                    .push(entry("Save", Message::SaveRequested))
                    .push(entry("Save As…", Message::SaveAsRequested))
                    .push(separator())
                    .push(exports)
                    // Below the exports, because it IS an export -- of a file
                    // the user does not have to name or find afterwards.
                    .push(entry("Open in OrcaSlicer", Message::OpenInSlicer))
                    .push(entry("Check the printer", Message::PrinterChecked))
            }
            // No Settings menu: the properties panel already carries every
            // setting there is, and a second surface for the same state would
            // drift from it.
            TopMenu::Help => column![
                // **The interface scale's second home**, by the rule the
                // update tick below states for itself: a control that lives
                // only on a screen the user can turn off is not a control.
                // Both homes draw the one widget and send the one message.
                //
                // First in the menu, because this card hangs from the top left
                // of the window and its first rows are the ones no window is
                // too small to show. That is not true of the last rows, and
                // the scale is the setting somebody raises until things stop
                // fitting.
                //
                // The label is above the buttons and not beside them so that
                // there is something of this card's own over the row. A
                // larger interface grows away from the window's top left
                // corner, so a pointer that has not moved is left above and
                // to the left of the button it pressed. What a second press
                // finds there is the number or this line, and not the title
                // bar the menu hangs from.
                text("Interface scale").size(theme::TEXT_SIZE_SMALL).color(theme::TEXT),
                self.interface_scale_stepper(),
                text(crate::interface::hint()).size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
                separator(),
                text(format!("BrokkrSculpt {}", env!("CARGO_PKG_VERSION")))
                    .size(theme::TEXT_SIZE_SMALL)
                    .color(theme::TEXT),
                // **The ordinal first, then the commit.** This line said
                // `build <commit>` back when there was no build number, which
                // was merely imprecise -- and became actively misleading the day
                // an ordinal existed, because a tester asked "which build are
                // you on?" reads a git SHA and answers with that. Both are
                // wanted: the ordinal is what the updater compares and what a
                // user can say out loud, the commit is what a bug report needs.
                text(super::build_label()).size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                text("AGPL-3.0-only").size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                separator(),
                // Freshness, not enforcement. A channel that went quiet is
                // indistinguishable from a maintainer who did, and this design
                // refuses to guess which -- so it says how long it has been and
                // stops there. Nothing anywhere expires on the user.
                text(self.update_freshness.clone())
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_MUTE),
                // **The update tick's second home.** The default is `always`,
                // so the switch has to be reachable without the welcome screen
                // -- a control only on a screen the user turned off is not a
                // control. Both surfaces write the same file through the same
                // message, so they cannot drift.
                checkbox(self.update_settings.when != crate::update::When::Never)
                    .label("Check for updates")
                    .on_toggle(Message::UpdateCheckSet)
                    .text_size(theme::TEXT_SIZE_SMALL),
                // **The offer's second home, for the same reason as the tick.**
                // The `always` default is justified by the user who turned the
                // welcome screen off -- and until this existed, that user was
                // told a build was out and given nowhere to act on it. A status
                // line and a URL is not an answer when the application already
                // has the verified bytes on disk.
                //
                // A fixed phrase per state rather than the ordinal, because
                // `entry` borrows its label and a formatted one cannot outlive
                // the call; the numbers are in the status line and on the card.
                {
                    let offer: Element<'_, Message> = if self.downloaded_update.is_some() {
                        entry("Install the update and restart", Message::UpdateInstallPressed)
                            .into()
                    } else if self
                        .offer
                        .as_ref()
                        .is_some_and(|o| o.payload.is_some() && !o.requires_reinstall)
                    {
                        entry("Download the update", Message::UpdateDownloadRequested).into()
                    } else {
                        space::vertical().height(0).into()
                    };
                    offer
                },
                separator(),
                // Only when there is something to go back TO: a pending crash
                // report, a running ordinal matching what we installed, and a
                // kept copy still on disk with a matching digest.
                {
                    // A fixed phrase, for the same reason `PendingAction::describe`
                    // returns `&'static str`: `entry` borrows its label, so a
                    // formatted one cannot outlive the call. The ordinal goes to
                    // the status line, where the outcome is already reported.
                    let revert: Element<'_, Message> = match self.crash_revert {
                        Some(_) => {
                            entry("Go back to the previous build", Message::UpdateRevertRequested)
                                .into()
                        }
                        None => space::vertical().height(0).into(),
                    };
                    revert
                },
                entry("Welcome screen", Message::WelcomeOpened),
                entry("Copy diagnostics", Message::DiagnosticsCopied),
                entry("Report a bug…", Message::BugReportOpened),
                entry("Open the issue tracker", Message::IssueOpened),
            ]
            .spacing(theme::S1),
        };

        // Under whichever button opened it, roughly. The bar is laid out by
        // iced so the exact x is not knowable here; left aligned under the
        // menus is close enough and cannot fall off the edge.
        let left = match which {
            TopMenu::File => 96.0,
            TopMenu::Help => 148.0,
        };

        // **Opaque, over the card and nothing else.** A press on a part of the
        // card that is not a button -- a caption, a separator, the gap between
        // two entries -- used to travel on to whatever was underneath: the
        // viewport, where an open menu takes the next press as the one that
        // closes it, or the timeline strip, which stored a view. That mattered
        // little while every row was a target somebody aimed at. The scale
        // buttons move the layout under a pointer that stays where it is, so
        // the second of two presses lands beside the button as often as on it.
        //
        // `opaque` captures presses inside its own bounds and only those
        // (`iced_widget-0.14.2/src/helpers.rs:671-684`), which is the rule
        // every capture here is held to, and it wraps the card and not the
        // padding that positions it, so a press beside the menu still closes
        // it.
        //
        // It does one thing more, and that one is not a capture. It answers
        // for the pointer over the whole of its box (`helpers.rs:686-705`),
        // and a stack hides the pointer from every layer under one that
        // answers (`stack.rs:266-273`). So nothing beneath the card sees a
        // hover or the wheel while the pointer is over it: turning the wheel
        // over this menu does not zoom the camera behind it, as it does not
        // over a modal card. Before the card was opaque that was already true
        // over each entry, since a button answers too, and untrue over the
        // captions and the gaps between them.
        //
        // The body scrolls for the File menu's sake: with a full list of
        // recent files it is taller than a small window, and what fell off the
        // end was Save and every export.
        container(opaque(
            container(scroll_to_fit(body))
                .padding(theme::S2)
                .width(Length::Fixed(190.0))
                .style(theme::menu_card),
        ))
        .padding(Padding { left, top: 0.0, ..Padding::ZERO })
        .into()
    }

    /// The stats readout over the viewport, and the button that opens it.
    ///
    /// Collapsed to a single icon by default. Seven lines of monospace sat
    /// permanently across the top-left of the model, which is the corner a
    /// sculpt is as likely to occupy as any other, and none of it is wanted
    /// while actually sculpting.
    ///
    /// **The mesh-pool warning is deliberately outside the collapse and shows
    /// in both states.** It does not report a statistic, it reports that part
    /// of the model is not on the screen — and this project has already shipped
    /// that failure twice as something the user had to go looking for. It is
    /// also not a flicker: `overflowed` clears only when the pool actually gets
    /// space back -- a whole-model rebuild, or a body being deleted -- so once
    /// it is up it stays up until the condition is really gone.
    fn overlay(&self) -> Element<'_, Message> {
        let pool = self.shared.stats();

        // `tool_toggle` rather than a style and a colour picked side by side:
        // the icon is a canvas drawn at a fixed colour and cannot follow the
        // button's foreground the way text does. See `icon.rs`'s header.
        let (style, ink) = theme::tool_toggle(self.stats_open);
        let toggle = button(icon::icon(icon::IconName::Info, theme::ICON_CHROME, ink))
            .padding(theme::S2)
            .style(style)
            .on_press(Message::StatsToggled);

        let mut stacked = column![toggle].spacing(theme::S2);

        if self.stats_open {
            stacked = stacked.push(
                container(self.stats_readout(pool)).padding(theme::S3).style(theme::overlay_card),
            );
        }

        if pool.overflowed > 0 {
            // What frees space is named, because the obvious remedy does not
            // work: hiding a body is a draw-time skip and it keeps every slice
            // it holds. A user reading "the pool is full" and reaching for the
            // eye would see the count stay exactly where it is.
            //
            // **And there are two ways to be full, which need different
            // sentences.** The allocator never splits or merges blocks and it
            // is the bump watermark, not what is live, that fails a request --
            // so an editing session that only ever SHRINKS meshes walks the
            // watermark up while the live total falls. Thirty trims measures
            // 1.45x on the render bench. In that state "delete a body or
            // resample coarser" is advice about a problem the user does not
            // have: there is room, it is just stranded, and only a full rebuild
            // of the view gets it back.
            let fragmented = pool.vertices_watermark > (pool.vertices as u64).saturating_mul(5) / 4;
            let remedy = if fragmented {
                "the pool is fragmented by editing, not full"
            } else {
                "delete a body or resample coarser -- hiding one frees nothing"
            };
            let warning = format!(
                "MESH POOL FULL: {} bricks missing from the view\n{remedy}",
                pool.overflowed
            );
            let card = column![
                text(warning).size(theme::TEXT_SIZE_SMALL).font(theme::MONO).color(theme::ERROR)
            ]
            .spacing(theme::S2);
            // **The remedy is a button, and only in the state it answers.**
            // This used to say "reopen the file to recover it", which is advice
            // to close a document with unsaved work in order to fix a display
            // problem -- and the fix is three statements the application can do
            // in place. Offered only when the pool is FRAGMENTED: on a pool
            // that is genuinely full a rebuild is a multi-second freeze that
            // refuses exactly the same bricks again, so there the sentence
            // above is the whole answer and a button would be a trap.
            //
            // **`opaque`, but only in the state that has a button.** The
            // button captures its own bounds; the card's PADDING does not, and
            // a press that lands a few pixels off a button the banner is
            // inviting you to hit would fall straight through to the shader and
            // carve a divot out of the model behind it. That is this project's
            // own recorded gotcha, and it is why `mask_card` is wrapped.
            //
            // Only when fragmented, so the warning-without-a-button keeps
            // exactly the fall-through behaviour it has today: making a region
            // of the viewport unsculptable is a real cost, and it is worth
            // paying only where there is something to click.
            let card: Element<'_, Message> = if fragmented {
                opaque(
                    container(
                        card.push(
                            button(text("Rebuild view").size(theme::CAPTION_SIZE))
                                .padding(theme::S1)
                                .style(theme::tool_button)
                                .on_press(Message::ViewRebuilt),
                        ),
                    )
                    .padding(theme::S3)
                    .style(theme::overlay_card),
                )
            } else {
                container(card).padding(theme::S3).style(theme::overlay_card).into()
            };
            stacked = stacked.push(card);
        }

        if let Some(card) = &self.mask_card {
            stacked = stacked.push(self.mask_card(card));
        }

        // **Bottom right, and a `stack!` rather than a corner of the column
        // above.** The column grows downward from the top left -- stats,
        // overflow warning, mask card -- so anything appended to it lands
        // under whatever happens to be showing, which is a different place
        // every session. A second layer pinned to the opposite corner is
        // somewhere a user can learn.
        //
        // The `Fill` container does NOT capture: it is a `container`, whose
        // `mouse_interaction` is `None`, so `Stack` lets presses through to the
        // shader behind it and a drag started over empty viewport still
        // sculpts. The `Button` inside captures, and only inside its own
        // bounds. That is the rule this file records for `mask_card`, applied
        // the other way round -- see [`Self::mask_card`] and [`modal_layer`].
        let bug = container(
            button(icon::icon(icon::IconName::Bug, theme::ICON_CHROME, theme::TEXT_DIM))
                .padding(theme::S2)
                .style(theme::tool_button)
                .on_press(Message::BugReportOpened),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .align_x(Alignment::End)
        .align_y(Alignment::End)
        .padding(theme::S4);

        // **The FILL layer goes first, and that is not cosmetic.** `Stack`
        // takes its size from its base layer and lays the rest out inside it
        // (`iced_widget-0.14.2` `Stack::layout`). With the top-left column
        // first the stack was shrink-sized to that column, so this layer's
        // "bottom right" was the bottom right of a box about one button
        // across -- and the bug drew directly on top of the info toggle. One
        // button visible, wrong glyph, and nothing at all in the corner it was
        // written for.
        stack![bug, container(stacked).padding(theme::S4)].into()
    }

    /// The standing mask card, over the viewport, whenever anything is masked.
    ///
    /// See [`MaskCard`] for why it exists and why it is
    /// unconditional. This is the layout half; the two things worth reading
    /// here are the `opaque` and the absence of any formatting.
    ///
    /// # It MUST be `opaque`, and "a `stack!` child captures" is not true
    ///
    /// Capture only happens where a child actually captures. `Button` does, so
    /// the three verb buttons below are safe; everything else on this card is a
    /// `container` and a `text`, and neither captures anything.
    /// `Stack::update` levitates the cursor for the layers below only when the
    /// upper child's `mouse_interaction` is non-`None`
    /// (`iced_widget-0.14.2/src/stack.rs:266-273`), and both of those return
    /// `Interaction::None`. So without this wrapper a press on the card's
    /// padding falls straight through to the shader and starts a stroke on the
    /// model behind it — this project's own recorded gotcha, walked back into.
    /// `opaque` captures presses only, only inside its bounds, which is legal
    /// under the rule the viewport is written to; see [`modal_layer`].
    ///
    /// # The three reflex verbs, and why only when the card names this body
    ///
    /// Invert, Clear and Split off are here so that the things a user reaches
    /// for mid-sculpt are one click away without a chord or a menu. They act on
    /// the ACTIVE body, so they are shown only when the percentage above them is
    /// about the active body: a card that is up purely because something is
    /// masked OFF screen would otherwise offer to clear a mask that is not
    /// there. See [`MaskCard::names_the_active_body`].
    ///
    /// **Split off is here because this card is the only mask surface that
    /// survives the tool being disarmed.** `mask_block`'s own copy of it is
    /// behind `self.tool == Tool::Mask` AND an open tool menu, and a ctrl cut
    /// drag lands in `Tool::Sculpt` (`finish_cut`), so that gate is shut before
    /// the status line naming the verb can even be read. It was named as being
    /// in the BODIES panel, which has no such button -- the Split icon there is
    /// `Message::BodySplit`, a different operation -- and a beta user hunted for
    /// it within an hour of the repository going public.
    ///
    /// It is NOT gated any more tightly than its two siblings, and that is
    /// deliberate rather than an omission: `split_the_mask_off` answers every
    /// bad case with a status line saying why -- no mask, a mask covering the
    /// whole body, a body off screen, a mask that does not divide it -- so an
    /// enabled button can refuse but can never quietly do the wrong thing.
    /// Gating it on `Document::split_masked_guard` instead would put a walk of
    /// the document on the `view()` path, which the section below forbids.
    ///
    /// # Nothing here computes or formats
    ///
    /// Both strings arrive built. `view()` runs at display rate, and a
    /// percentage worked out in here would be a pass over the mask every frame.
    fn mask_card<'a>(&self, card: &'a MaskCard) -> Element<'a, Message> {
        let mut body =
            column![text(card.headline.as_str()).size(theme::TEXT_SIZE_SMALL).color(theme::MASK)]
                .spacing(theme::S1);
        if !card.off_screen.is_empty() {
            body = body.push(
                text(card.off_screen.as_str()).size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
            );
        }
        if !card.elsewhere.is_empty() {
            body = body.push(
                text(card.elsewhere.as_str()).size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
            );
        }
        if card.names_the_active_body() {
            let verb = |label: &'static str, message: Message| {
                button(text(label).size(theme::CAPTION_SIZE))
                    .padding(theme::S1)
                    .style(theme::tool_button)
                    .on_press(message)
            };
            // Split off last, because it changes the document's shape where the
            // other two only change the mask sitting on it.
            body = body.push(
                row![
                    verb("invert", Message::MaskInverted),
                    verb("clear", Message::MaskCleared),
                    verb("split off", Message::BodySplitMasked),
                ]
                .spacing(theme::S2),
            );
        }
        opaque(container(body).padding(theme::S3).style(theme::overlay_card))
    }

    /// What the stats readout says: frame rate, frame time, triangles, bricks,
    /// resident memory and what history is holding.
    fn stats_readout(&self, pool: brokkr_gpu::PoolStats) -> Element<'_, Message> {
        let frame_ms = self.perf.average_frame_ms();
        let fps = if frame_ms > 0.0 { 1000.0 / frame_ms } else { 0.0 };

        let volume_mb = self.doc_stats.resident_bytes as f64 / (1024.0 * 1024.0);
        let pool_mb =
            (pool.vertices as f64 * 24.0 + pool.triangles as f64 * 12.0) / (1024.0 * 1024.0);
        let history_mb = self.history_stats.bytes as f64 / (1024.0 * 1024.0);

        let lines = vec![
            format!(
                "{fps:6.1} fps    {frame_ms:5.2} ms avg   {:5.2} ms worst",
                self.perf.worst_frame_ms()
            ),
            format!(
                "edit {:5.3} ms   remesh {:5.3} ms   {} stamps   {} dirty   (load {:.0} ms)",
                self.perf.edit_ms,
                self.perf.remesh_ms,
                self.perf.stamps,
                self.perf.dirty_bricks,
                self.perf.load_ms
            ),
            format!(
                "{} triangles   {} drawn / {} culled / {} hidden bricks",
                pool.triangles, pool.drawn, pool.culled, pool.hidden
            ),
            format!(
                "brush {}   mirror {}   radius {:.2} mm",
                self.effective_brush().kind,
                self.symmetry.label(),
                self.brush.radius
            ),
            format!(
                "{} meshed bricks   pen {}",
                pool.bricks,
                match self.tablet.devices().first() {
                    Some(device) => format!("{:.2} ({})", self.perf.pressure, device.name),
                    None => self.tablet.describe(),
                }
            ),
            format!(
                "{} dense + {} uniform bricks   {volume_mb:.1} MB volume   {pool_mb:.1} MB mesh",
                self.doc_stats.dense_bricks, self.doc_stats.uniform_bricks
            ),
            format!(
                "history {} undo / {} redo   {history_mb:.1} MB of {} MB{}{}",
                self.history_stats.undo_entries,
                self.history_stats.redo_entries,
                self.history_stats.budget_bytes / (1024 * 1024),
                // Only when there is one, because a deleted body is the
                // uncommon case and a permanent "+ 0 MB" would read as noise --
                // but while history IS holding one, the number it holds is not
                // in the figure to its left and has its own allowance.
                if self.history_stats.reclaim_bytes > 0 {
                    format!(
                        "   + {:.1} MB of {} MB deleted",
                        self.history_stats.reclaim_bytes as f64 / (1024.0 * 1024.0),
                        self.history_stats.reclaim_budget_bytes / (1024 * 1024)
                    )
                } else {
                    String::new()
                },
                if self.history_stats.dropped > 0 {
                    format!("   {} dropped", self.history_stats.dropped)
                } else {
                    String::new()
                }
            ),
        ];

        lines
            .into_iter()
            .fold(column![].spacing(2), |stacked, line| {
                stacked.push(text(line).size(theme::TEXT_SIZE_SMALL).font(theme::MONO))
            })
            .into()
    }

    /// What a face of the navigation cube should become, at the cursor.
    ///
    /// Fusion's ViewCube right-click menu. The difference worth stating is that
    /// this turns the MODEL, not the camera: a mesh that arrived lying down
    /// would still export lying down if all this did was re-aim the view, and
    /// landing upright on the plate is the whole reason it exists.
    fn cube_menu_card(&self, menu: super::CubeMenu) -> Element<'_, Message> {
        const WIDTH: f32 = 190.0;
        // Roughly how tall it comes out; only used to keep it on screen.
        const HEIGHT: f32 = 250.0;

        let choices = brokkr_core::Facing::ALL.into_iter().fold(
            column![].spacing(theme::S1),
            |assembled, facing| {
                let current = facing == menu.facing;
                assembled.push(
                    button(text(crate::navcube::facing_label(facing)).size(theme::CAPTION_SIZE))
                        .width(Length::Fill)
                        .style(if current { theme::tool_button_active } else { theme::tool_button })
                        // The face is already there, so there is nothing to do
                        // and a button that says so beats one that no-ops.
                        .on_press_maybe((!current).then_some(Message::OrientFace(facing))),
                )
            },
        );

        let body = column![
            text(format!("{} FACE", crate::navcube::facing_label(menu.facing).to_uppercase()))
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE),
            text("move it to").size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
            choices,
            text("exact, and reversible by turning back")
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_DIM),
        ]
        .spacing(theme::S3);

        // Kept on screen. The cube lives in the top right corner, so this one
        // opens against the right edge every time and would always hang off.
        let left = menu.at.x.min((self.viewport_size.x - WIDTH).max(0.0)).max(0.0);
        let top = menu.at.y.min((self.viewport_size.y - HEIGHT).max(0.0)).max(0.0);

        container(
            container(body).padding(theme::S4).width(Length::Fixed(WIDTH)).style(theme::menu_card),
        )
        .padding(Padding { left, top, ..Padding::ZERO })
        .into()
    }

    /// Offer to stand an imported model up.
    ///
    /// Modal, and on the same `modal_layer` as the unsaved-work prompt, for
    /// the reason documented there: a bare `stack!` layer in iced 0.14 lets
    /// clicks through to the sliders underneath.
    fn orient_prompt_card(&self, up: brokkr_core::Facing) -> Element<'_, Message> {
        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let answer = |label: &'static str, accept: bool, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5,
                })
                .style(style)
                .on_press(Message::OrientPromptAnswered(accept))
        };

        let card = container(
            column![
                text("This model came in lying down").size(theme::TEXT_SIZE).color(theme::TEXT),
                // Says what was observed, not just what it concluded. The
                // reader can then judge the guess instead of trusting it.
                text(format!(
                    "It stands on a flat base, and that base is now facing {}. \
                     Mesh files do not state which axis is up, and the model and \
                     printing worlds disagree, so this is a guess.",
                    crate::navcube::facing_label(up).to_lowercase()
                ))
                .size(theme::CAPTION_SIZE)
                // `TEXT_DIM`, like the line under it: the reader is being
                // asked to judge this, so it cannot be the faint one.
                .color(theme::TEXT_DIM),
                text("Turning it is exact -- nothing is resampled -- and you can turn it back from the cube at any time.")
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_DIM),
                row![
                    answer("Stand it up", true, theme::tool_button_active),
                    answer("Leave it", false, theme::tool_button),
                ]
                .spacing(theme::S3),
            ]
            .spacing(theme::S4),
        )
        .padding(theme::S5)
        .width(Length::Fixed(420.0))
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// The current tool's own controls, at the cursor.
    ///
    /// This is ZBrush's QuickMenu: the documented point of it there is reaching
    /// the brush numbers without moving the cursor to the edge of the screen,
    /// and that is the point of it here. Nomad reaches the same place from the
    /// other direction -- it has no radial menu at all, and its answer is a
    /// bound key plus a drag, which is the `s` and `u` gesture.
    ///
    /// Radius and strength get a typed field as well as a slider, because that
    /// is the thing a slider genuinely cannot do: name an exact 2.5 mm.
    fn tool_menu(&self, at: Vec2) -> Element<'_, Message> {
        const WIDTH: f32 = 210.0;
        // Roughly how tall it comes out. Only used to keep it on screen, so
        // being a little out costs nothing. Sized for the taller of the two
        // blocks at the foot, which is the mask's: three verb buttons, two rows
        // of filters, an amount slider, a tint slider, a switch and a pattern
        // readout all come out well above the pattern block they replace.
        // **Sized once for all seven verbs**, which is why Grow and Shrink ship
        // with Blur and Sharpen rather than after them -- and once again for the
        // three generators, their two sliders and the masked split, which is
        // where the block's growth stops. At a 768-high window this card now
        // reaches most of the way down it; anything further has to take
        // something out rather than add to the number.
        const HEIGHT: f32 = 660.0;

        let numeric = |label: &'static str,
                       which: SizingTarget,
                       range: std::ops::RangeInclusive<f32>,
                       step: f32,
                       on_slide: fn(f32) -> Message| {
            let value = match which {
                SizingTarget::Radius => self.brush.radius,
                SizingTarget::Strength => self.brush.strength,
            };
            column![
                row![
                    text(label)
                        .size(theme::CAPTION_SIZE)
                        .color(theme::TEXT_DIM)
                        .width(Length::FillPortion(2)),
                    text_input("", &self.menu_field_text(which))
                        .on_input(move |text| Message::MenuFieldEdited(which, text))
                        .on_submit(Message::MenuFieldSubmitted)
                        .size(theme::CAPTION_SIZE)
                        .width(Length::FillPortion(1)),
                ]
                .spacing(theme::S2)
                .align_y(Alignment::Center),
                slider(range, value, on_slide).step(step),
            ]
            .spacing(theme::S1)
        };

        // **Each label is given its button's whole width and centred in it.**
        // Four across this menu are 43.5 pixels a button, and 40 once the
        // menu scrolls and its bar takes 14. A button's own padding is ten
        // either side, which left a label 23.5, and a word that cannot break
        // is drawn past the box it is given: "Smooth", 36.7 wide in the
        // fallback font of the desktop this was seen on, ran out through its
        // button's edge and into "Linear" beside it, at every interface scale.
        // With no padding at the sides the label has the whole button, and
        // its margin is what centring leaves: 3.4 either side of that word,
        // and 1.6 in the menu that scrolls. Above and below it keeps the
        // toolkit's own, so the row is the height of every other row of
        // buttons in the menu.
        //
        // The panel's copy of this row, `falloff_row`, has 50.5 a button. There
        // the same word overruns its padding and stays inside its button, so
        // that row is as it was.
        let falloff =
            FalloffCurve::ALL.into_iter().fold(row![].spacing(theme::S1), |assembled, curve| {
                assembled.push(
                    button(
                        text(curve.label())
                            .size(theme::CAPTION_SIZE)
                            .width(Length::Fill)
                            .align_x(Alignment::Center),
                    )
                    .padding(Padding { left: 0.0, right: 0.0, ..button::DEFAULT_PADDING })
                    .width(Length::Fill)
                    .style(if curve == self.brush.falloff {
                        theme::tool_button_active
                    } else {
                        theme::tool_button
                    })
                    .on_press(Message::FalloffChanged(curve)),
                )
            });

        let patterns = || {
            PatternKind::ALL.into_iter().fold(row![].spacing(theme::S1), |assembled, kind| {
                let (style, ink) = theme::tool_toggle(kind == self.brush.pattern.kind);
                assembled.push(
                    button(icon::icon(icon::IconName::for_pattern(kind), theme::ICON_CHROME, ink))
                        .width(Length::Fill)
                        .style(style)
                        .on_press(Message::PatternChanged(kind)),
                )
            })
        };

        let mut body = column![
            text(self.live_tool_label()).size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
            numeric(
                "Radius mm",
                SizingTarget::Radius,
                super::MIN_RADIUS_MM..=self.max_radius(),
                0.05,
                Message::BrushRadiusChanged
            ),
        ]
        .spacing(theme::S3);

        // The same substitution the panel makes: while painting there is no
        // strength and no falloff to offer, and the thing to offer instead is
        // the filament. A menu that listed both under PAINT contradicted the
        // panel beside it.
        if self.brush.kind == BrushKind::Paint && self.tool != Tool::Mask {
            body = body.push(self.filament_picker());
        } else {
            body = body
                .push(numeric(
                    "Strength",
                    SizingTarget::Strength,
                    super::MIN_STRENGTH..=self.max_strength(),
                    0.01,
                    Message::BrushStrengthChanged,
                ))
                .push(text("Falloff").size(theme::CAPTION_SIZE).color(theme::TEXT_DIM))
                .push(falloff);
        }

        if self.tool == Tool::Mask {
            // The pattern's own row is NOT built here, and the mask block
            // carries a readout of it instead. See `mask_block`.
            body = body.push(self.mask_block());
        } else {
            body = body
                .push(text("Pattern").size(theme::CAPTION_SIZE).color(theme::TEXT_DIM))
                .push(patterns());

            // The pattern's own numbers only mean anything once one is chosen.
            if self.brush.pattern.kind != PatternKind::None {
                let floor = self.doc.voxel_size() * brokkr_core::MIN_SCALE_VOXELS;
                body = body.push(
                    column![
                        text(format!("Feature  {:.2} mm", self.brush.pattern.scale_mm))
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_DIM),
                        slider(
                            floor..=brokkr_core::MAX_SCALE_MM,
                            self.brush.pattern.scale_mm.clamp(floor, brokkr_core::MAX_SCALE_MM),
                            Message::PatternScaleChanged
                        )
                        .step(0.05_f32),
                        text(format!("Depth  {:.2}", self.brush.pattern.depth))
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_DIM),
                        slider(0.0..=1.0, self.brush.pattern.depth, Message::PatternDepthChanged)
                            .step(0.02_f32),
                    ]
                    .spacing(theme::S1),
                );
            }
        }

        // Kept on screen: opened near the right or bottom edge it would
        // otherwise hang off, and the controls furthest from the cursor are the
        // ones that would go.
        let left = at.x.min((self.viewport_size.x - WIDTH).max(0.0)).max(0.0);
        let top = at.y.min((self.viewport_size.y - HEIGHT).max(0.0)).max(0.0);

        // Scrolling, for the viewport that is shorter than the menu. The clamp
        // above can only move the card up, and once `top` is zero it has
        // nothing left to give: the rows past the bottom edge were simply not
        // drawn. In mask mode those are the generators and the masked split,
        // and the generators are offered nowhere else.
        container(
            container(scroll_to_fit(body))
                .padding(theme::S4)
                .width(Length::Fixed(WIDTH))
                .style(theme::menu_card),
        )
        .padding(Padding { left, top, ..Padding::ZERO })
        .into()
    }

    /// The mask's own controls, in place of the PATTERN block.
    ///
    /// # The pattern is still live here, and that is why it is still named here
    ///
    /// Masking keeps the pattern deliberately -- it is ZBrush's alpha masking
    /// and it costs nothing, because a pattern is already a multiplier in
    /// 0..1 and so is a mask. But this block REPLACES the pattern's controls,
    /// so without the readout at the foot the pattern would go on multiplying
    /// into every mask stamp with nothing on screen saying which one. That is
    /// worse than switching it off, which is why the answer is a line of text
    /// and not a `PatternKind::None`. **Do not "fix" the missing pattern row by
    /// disabling the pattern.**
    ///
    /// # What the toggle does and does not reach
    ///
    /// The tint, and only the tint. The standing mask card is built in
    /// `refresh_mask_card` from the document alone and consults neither of
    /// these, so switching the tint off cannot produce a masked body with
    /// nothing on screen to say so. Both are session state and neither dirties
    /// the document.
    ///
    /// # Seven verbs in a two-column grid, and one slider
    ///
    /// Clear, Invert and Mask All happen on the press: all three are O(1) and
    /// there is nothing to drag. Blur, Sharpen, Grow and Shrink choose which
    /// filter the ONE absolute amount slider below them drives. Two columns
    /// rather than one row of four, and not only for the plan's sake: the four
    /// across the 178 px this block gets is 44 px a button, and "Sharpen" does
    /// not fit in it -- the falloff row above is four across all the same, and
    /// did not get away with it either: "Smooth", a character shorter, ran
    /// into the button beside it until its label was given the whole of its
    /// own, with no padding at the sides.
    ///
    /// One shared slider rather than four labelled ones, because `const HEIGHT`
    /// is sized once for the whole block and four of them is 160 px of it.
    ///
    /// **The amount slider sits at zero between gestures and that is not a
    /// bug.** The filter is absolute, so the amount belongs to the drag and not
    /// to the document; leaving it at 1.0 would re-blur an already-blurred mask
    /// the instant the next grab touched it.
    fn mask_block(&self) -> Element<'_, Message> {
        let verb = |label: &'static str, message: Message| {
            button(text(label).size(theme::CAPTION_SIZE))
                .width(Length::Fill)
                .style(theme::tool_button)
                .on_press(message)
        };

        let filter = |which: MaskFilter| {
            button(text(which.label()).size(theme::CAPTION_SIZE))
                .width(Length::Fill)
                .style(if which == self.mask_filter {
                    theme::tool_button_active
                } else {
                    theme::tool_button
                })
                .on_press(Message::MaskFilterChosen(which))
        };

        // A generator is a press and never a drag: unlike the four filters it
        // has no amount, so there is nothing to hold open and nothing to commit
        // on release. What it reads instead are the two sliders below it, which
        // is why they sit under the row rather than one per button.
        let generator = |which: MaskGenerator| {
            button(text(which.label()).size(theme::CAPTION_SIZE))
                .width(Length::Fill)
                .style(theme::tool_button)
                .on_press(Message::MaskGenerated(which))
        };

        let mut block = column![
            text("Mask").size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
            row![verb("Clear", Message::MaskCleared), verb("Invert", Message::MaskInverted)]
                .spacing(theme::S1),
            verb("Mask all", Message::MaskAllApplied),
            row![filter(MaskFilter::Blur), filter(MaskFilter::Sharpen)].spacing(theme::S1),
            row![filter(MaskFilter::Grow), filter(MaskFilter::Shrink)].spacing(theme::S1),
            text(format!("Amount  {:.2}", self.mask_amount))
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_DIM),
            // `on_release` is what makes the whole drag ONE undo entry: every
            // step of it re-applies from the same snapshot, and the release is
            // where that snapshot goes into history.
            slider(0.0..=1.0, self.mask_amount, Message::MaskAmountChanged)
                .step(0.05_f32)
                .on_release(Message::MaskAmountReleased),
            // Not disabled when the tint is off: the slider is where a user who
            // turned it off finds out what they turned off, and moving it is
            // the obvious way to ask for it back.
            text(format!("Tint  {:.2}", self.mask_tint))
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_DIM),
            slider(0.0..=1.0, self.mask_tint, Message::MaskTintChanged).step(0.05_f32),
            checkbox(self.show_mask)
                .label("Show mask")
                .on_toggle(|_| Message::ShowMaskToggled)
                .text_size(theme::CAPTION_SIZE),
            text("Make one from the shape").size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
            MaskGenerator::ALL.into_iter().fold(row![].spacing(theme::S1), |assembled, which| {
                assembled.push(generator(which))
            }),
            // In MILLIMETRES, which is the whole of what makes this better than
            // ZBrush's: its cavity masking is resolution-relative and this is
            // not, so the number means the same thing after a resample.
            text(format!("Feature  {:.2} mm", self.mask_feature_mm))
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_DIM),
            slider(super::MASK_FEATURE_RANGE_MM, self.mask_feature_mm, Message::MaskFeatureChanged)
                .step(0.05_f32),
            // In VOXELS with the millimetres beside it, and the other way round
            // would be wrong: the ceiling is twice the narrow band, which is a
            // property of the field and not of the model, so a millimetre
            // slider's maximum would move under a resample.
            text(format!(
                "Thinner than  {} vx ({:.2} mm)",
                self.mask_thickness_voxels,
                self.mask_thickness_voxels as f32 * self.doc.voxel_size()
            ))
            .size(theme::CAPTION_SIZE)
            .color(theme::TEXT_DIM),
            slider(
                1.0..=brokkr_core::MAX_THICKNESS_VOXELS as f32,
                self.mask_thickness_voxels as f32,
                Message::MaskThicknessChanged
            )
            .step(1.0_f32),
            // Here rather than in the bodies panel's verb row, which is icons:
            // this is a mask operation, it reads with the verbs it belongs to,
            // and it costs no new icon and no new icon test.
            //
            // **This is not the copy a status line may name.** It is behind
            // `self.tool == Tool::Mask` above AND an open tool menu, and a ctrl
            // cut drag disarms to `Tool::Sculpt`, so both gates are shut by the
            // time its status is read. The reachable surface after any masking
            // gesture is the mask card's `split off` -- see `mask_card`. Two
            // labels for one message is deliberate: this one sits among full
            // sentences, the card's among lower-case verbs.
            verb("Split off the mask", Message::BodySplitMasked),
        ]
        .spacing(theme::S1);

        if self.brush.pattern.kind != PatternKind::None {
            block = block.push(
                text(format!("Pattern: {}", self.brush.pattern.kind.label()))
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_MUTE),
            );
        }

        block.into()
    }

    /// The always visible strip of brushes down the left.
    ///
    /// A strip rather than the dropdown this replaced: choosing a brush was two
    /// clicks and a read, for something that should be one glance and one key.
    /// The numbers match the 1..7 shortcuts, so the key and the button are
    /// visibly the same thing.
    ///
    /// Down the left rather than along the top, which is what SindriCAD's
    /// ribbon would imply. That is a deliberate departure: a strip costs no
    /// viewport height, and it keeps the tools on the side the tablet hand is
    /// already on. The colours are still SindriCAD's tokens, so the two
    /// applications stay a family.
    ///
    /// # The vertical budget, and what the mask button cost to fit
    ///
    /// This column has to fit a 768-high window without scrolling — it is a
    /// plain container with no `scrollable` and no clip, so anything past the
    /// bottom is simply not there. See [`theme::ICON_TOOL`]. Adding the mask as
    /// an eleventh button put it over, and two things were subtracted to pay
    /// for it: the two-line "hold shift: smooth" hint, which the live Smooth
    /// highlight beside it and the cheat sheet at the foot of the properties
    /// panel already say twice over, and the separate CUT and MASK headings,
    /// now one MODE heading over the two buttons that share that meaning.
    ///
    /// Arithmetic over the constants, and it is **arithmetic rather than a
    /// measurement**: the mask button adds about 63 px (an 18 px icon, an 11 px
    /// label, 10 px of button padding and an 8 px gap), the hint returned 34 and
    /// the second heading 21, so the strip grew by roughly 8 px net over the
    /// version that fitted. One screenshot at 768 settles it properly and none
    /// has been taken.
    fn tool_strip(&self) -> Element<'_, Message> {
        let smoothing = self.shift;

        let brushes = BrushKind::ALL.into_iter().enumerate().fold(
            column![].spacing(theme::S2),
            |assembled, (index, kind)| {
                // While shift is held every stroke smooths, so the strip shows
                // Smooth as live. The selection underneath is untouched.
                let live =
                    if smoothing { kind == BrushKind::Smooth } else { kind == self.brush.kind };
                let (style, ink) = theme::tool_toggle(live);
                assembled.push(
                    button(
                        // The word stays under the icon, and that is the whole
                        // mitigation for seven tools that all push a surface
                        // around. SindriCAD's icons carry their labels in the
                        // ribbon for the same reason; an icon-only strip would
                        // bet the tool picker on telling clay from draw at
                        // eighteen pixels.
                        column![
                            icon::icon(icon::IconName::for_brush(kind), theme::ICON_TOOL, ink),
                            text(kind.label()).size(theme::TEXT_SIZE_SMALL),
                            text(format!("{}", index + 1)).size(theme::CAPTION_SIZE),
                        ]
                        // `align_x` alone is not centring. A column defaults to
                        // `Shrink`, so it hugs its widest child and then sits at
                        // the LEFT of the button -- and `align_x` only centres
                        // the children within that shrunken box. The result is
                        // three elements that agree with each other and with
                        // nothing else, and it reads as centred only on
                        // whichever button holds the longest word. `Fill` is
                        // what makes the box the button.
                        .width(Length::Fill)
                        .spacing(0)
                        .align_x(Alignment::Center),
                    )
                    .width(Length::Fill)
                    .style(style)
                    .on_press(Message::BrushKindChanged(kind)),
                )
            },
        );

        // The mirror toggles keep their letters and get no icon. X, Y and Z are
        // plain ASCII, so they carry none of the font-fallback risk that made
        // the rest of this worth doing -- and an axis is a thing a letter names
        // better than a picture can. A mirror-plane glyph turned per axis reads
        // for X and Y and then has to say "depth" in two dimensions for Z,
        // which is the point at which a set starts inventing puzzles.
        let mirrors =
            MirrorAxis::ALL.into_iter().fold(column![].spacing(theme::S2), |assembled, axis| {
                assembled.push(
                    button(
                        text(axis.label())
                            .size(theme::TEXT_SIZE_SMALL)
                            // Same trap as the brush buttons: a `text` is
                            // `Shrink`, so a single letter in a `Fill` button
                            // sits against its left edge.
                            .width(Length::Fill)
                            .align_x(Alignment::Center),
                    )
                    .width(Length::Fill)
                    .style(if self.symmetry.axis(axis) {
                        theme::tool_button_active
                    } else {
                        theme::tool_button
                    })
                    .on_press(Message::SymmetryAxisToggled(axis)),
                )
            });

        let (cut_style, cut_ink) = theme::tool_toggle(self.tool == Tool::Cut);
        let (mask_style, mask_ink) = theme::tool_toggle(self.tool == Tool::Mask);
        let (move_style, move_ink) = theme::tool_toggle(self.tool == Tool::Transform);

        container(
            scrollable(
                column![
                    text("TOOL").size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                    brushes,
                    text("MIRROR").size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                    mirrors,
                    text("MODE").size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                    // The live state is shown in the strip, not just in the status
                    // line, because **these are the two modes that change what a
                    // left drag does, and only one of the two is destructive.**
                    // (That sentence used to read "this is the one mode", here and
                    // in `handoff.md`; masking made both halves false.) That
                    // asymmetry is also why Escape clears the cut and not the mask:
                    // a cut is a pending destructive thing, a mask is expensive
                    // work with no undo entry until the stroke lands.
                    //
                    // The words stay for exactly that reason: "armed" versus
                    // "plane" is a state, and an icon says which tool this is, not
                    // whether it is about to go off.
                    button(
                        column![
                            icon::icon(icon::IconName::CutPlane, theme::ICON_TOOL, cut_ink),
                            text(if self.tool == Tool::Cut { "armed" } else { "plane" })
                                .size(theme::TEXT_SIZE_SMALL),
                        ]
                        .width(Length::Fill)
                        .spacing(0)
                        .align_x(Alignment::Center)
                    )
                    .width(Length::Fill)
                    .style(cut_style)
                    .on_press(Message::ToolChanged(Tool::Cut)),
                    button(
                        column![
                            icon::icon(icon::IconName::Mask, theme::ICON_TOOL, mask_ink),
                            // The same live substitution the brush buttons make for
                            // Smooth: while shift is held a mask drag blurs, so the
                            // button says what the next drag will actually do.
                            text(match (self.tool == Tool::Mask, smoothing) {
                                (true, true) => "blur",
                                (true, false) => "on",
                                (false, _) => "mask",
                            })
                            .size(theme::TEXT_SIZE_SMALL),
                        ]
                        .width(Length::Fill)
                        .spacing(0)
                        .align_x(Alignment::Center)
                    )
                    .width(Length::Fill)
                    .style(mask_style)
                    .on_press(Message::ToolChanged(Tool::Mask)),
                    // The third mode that changes what a left drag does. The word
                    // under it says whether the next release will cost the surface
                    // anything, which is the one thing about this tool a user
                    // cannot see by looking at the model.
                    button(
                        column![
                            icon::icon(icon::IconName::Gizmo, theme::ICON_TOOL, move_ink),
                            text(match self.tool == Tool::Transform {
                                true if smoothing => "free",
                                true => "snap",
                                false => "move",
                            })
                            .size(theme::TEXT_SIZE_SMALL),
                        ]
                        .width(Length::Fill)
                        .spacing(0)
                        .align_x(Alignment::Center)
                    )
                    .width(Length::Fill)
                    .style(move_style)
                    .on_press(Message::ToolChanged(Tool::Transform)),
                ]
                .spacing(theme::S3)
                .align_x(Alignment::Center),
            )
            // **The strip outgrew the window and the last button was clipped to
            // a sliver.** Its own doc comment above predicted this -- "one
            // screenshot at 768 settles it properly and none has been taken" --
            // and then the gizmo added a fourth mode button and the prediction
            // came true: Thomas found the tool only by noticing the sliver.
            //
            // Scrollable rather than smaller, for the same reason the
            // properties panel is: shrinking type or dropping the words under
            // the icons would bet the tool picker on telling clay from draw at
            // eighteen pixels, which the brush buttons above explicitly refuse
            // to do. The scrollbar is only reachable when it is needed.
            .height(Length::Fill),
        )
        .padding(theme::S3)
        // **Wide enough for the labels AND the scrollbar.** 76 was measured
        // against a strip that did not have one. Making it scrollable took a
        // scrollbar's width out of the content -- iced spends it from the
        // inside rather than overlaying -- and the labels under the icons lost
        // exactly that much: "Flatten" and "Smooth" came back clipped, which
        // reads as a rendering fault rather than as a strip that is too narrow.
        //
        // The words are the reason this column is not eighteen pixels of icon
        // in the first place, per the note above, so they set the width and the
        // scrollbar is added to it rather than taken out of it.
        .width(Length::Fixed(92.0))
        .height(Length::Fill)
        .style(theme::tool_strip)
        .into()
    }

    /// The timeline strip: stored views, a playhead, and a play button.
    ///
    /// Above the viewport rather than over it. ZBrush floats its timeline on
    /// the canvas, which costs it a strip of the model; there is room here, and
    /// a widget in the layout is a widget iced can hit-test for us rather than
    /// one this file has to hit-test itself.
    ///
    /// Built from spacers rather than drawn, because `canvas` is behind a
    /// feature this build does not enable and turning it on would pull a
    /// tessellator in for four diamonds and a line. The strip's own pixel width
    /// comes back through `sensor`, which is what turns a pointer offset into a
    /// position along it.
    fn timeline_strip(&self) -> Element<'_, Message> {
        /// Height of the clickable strip.
        const STRIP_H: f32 = 18.0;
        /// Width of a key marker, and of the playhead.
        const KEY_W: f32 = 7.0;
        const HEAD_W: f32 = 2.0;

        let width = self.timeline.width();
        // Markers laid out as a row of spacers: each one is placed by the gap
        // in front of it, so the gaps have to be *differences* along the
        // strip. Running left to right and remembering where the last one
        // ended is what keeps them from piling up at the origin.
        let mut placed = 0.0_f32;
        let mut markers = row![];
        for (index, at) in self.timeline.positions() {
            let centre = at * width;
            let gap = (centre - KEY_W * 0.5 - placed).max(0.0);
            let lit =
                self.timeline.hovered == Some(index) || self.timeline.dragged_key() == Some(index);
            markers = markers.push(space().width(Length::Fixed(gap))).push(
                container(space())
                    .width(Length::Fixed(KEY_W))
                    .height(Length::Fixed(STRIP_H))
                    .style(if lit { theme::timeline_key_lit } else { theme::timeline_key }),
            );
            placed += gap + KEY_W;
        }

        let head_x = (self.timeline.playhead * width - HEAD_W * 0.5).max(0.0);
        let playhead = row![
            space().width(Length::Fixed(head_x)),
            container(space())
                .width(Length::Fixed(HEAD_W))
                .height(Length::Fixed(STRIP_H))
                .style(theme::timeline_playhead),
        ];

        let track = container(space())
            .width(Length::Fill)
            .height(Length::Fixed(STRIP_H))
            .style(theme::timeline_track);

        let strip = mouse_area(stack![track, markers, playhead])
            .on_move(|point| Message::TimelineHover(point.x))
            .on_press(Message::TimelinePressed)
            .on_release(Message::TimelineReleased)
            // A drag that leaves the strip has to let go of its key, because
            // `on_release` only fires while the pointer is still over it.
            .on_exit(Message::TimelineLeft)
            .on_right_press(Message::TimelineRemoveKey);

        let (play_style, play_ink) = theme::tool_toggle(self.timeline.playing);
        let play = button(icon::icon(
            if self.timeline.playing { icon::IconName::Stop } else { icon::IconName::Play },
            theme::ICON_CHROME,
            play_ink,
        ))
        .padding(Padding { top: 1.0, right: 6.0, bottom: 1.0, left: 6.0 })
        .style(play_style)
        .on_press_maybe((self.timeline.keys.len() >= 2).then_some(Message::TimelinePlayToggled));

        let hint = match self.timeline.keys.len() {
            0 => "click to store a view".to_string(),
            1 => "1 key — drag to re-time, right click to remove".to_string(),
            many => format!("{many} keys — drag to re-time, right click to remove"),
        };

        row![
            play,
            sensor(strip)
                .on_show(|size| Message::TimelineResized(size.width))
                .on_resize(|size| Message::TimelineResized(size.width)),
            text(hint).size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
        ]
        .spacing(theme::S2)
        .align_y(Alignment::Center)
        .into()
    }

    fn tools(&self) -> Element<'_, Message> {
        // In mask mode the modifier means something else entirely, and it means
        // it for every brush -- the mask has no "no opposite" case, because
        // protection always has one. Reading `brush.kind.is_directional()` here
        // while masking would tell three of the eight brushes that ctrl does
        // nothing, when it is the unmask gesture.
        let invert_hint = match (self.tool, self.brush.kind.is_directional()) {
            (Tool::Mask, _) => "ctrl or alt drag unmasks",
            (_, _) if self.brush.kind == BrushKind::Paint => "ctrl or alt drag erases the paint",
            (_, true) => "ctrl or alt drag removes",
            (_, false) => "no opposite: ctrl does nothing",
        };
        // Strength means nothing to the paint brush -- a slot has no half, see
        // `BrushKind::Paint` -- so its place is taken by the thing that does:
        // which filament the stroke lays down.
        let painting = self.brush.kind == BrushKind::Paint && self.tool != Tool::Mask;

        let radius = column![
            text(format!("Radius  {:.2} mm", self.brush.radius))
                .size(theme::TEXT_SIZE_SMALL)
                .color(theme::TEXT_DIM),
            slider(
                super::MIN_RADIUS_MM..=self.max_radius(),
                self.brush.radius,
                Message::BrushRadiusChanged
            )
            .step(0.05_f32),
            checkbox(self.dynamic_radius)
                .label("scale with model")
                .on_toggle(Message::DynamicRadiusToggled)
                .text_size(theme::CAPTION_SIZE),
            text("hold s and drag to resize, u for strength")
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE),
        ]
        .spacing(theme::S2);

        let strength: Element<'_, Message> = if painting {
            self.filament_picker()
        } else {
            column![
                text(format!("Strength  {:.2}", self.brush.strength))
                    .size(theme::TEXT_SIZE_SMALL)
                    .color(theme::TEXT_DIM),
                slider(
                    super::MIN_STRENGTH..=self.max_strength(),
                    self.brush.strength,
                    Message::BrushStrengthChanged
                )
                .step(0.01_f32),
            ]
            .spacing(theme::S2)
            .into()
        };

        // Falloff goes the way strength does while painting: a slot has no
        // rim to feather, so the row would be four buttons that change nothing.
        let falloff: Element<'_, Message> =
            if painting { column![].into() } else { self.falloff_row() };

        let history = row![
            button(text("Undo").size(theme::TEXT_SIZE_SMALL))
                .style(theme::tool_button)
                .on_press_maybe(self.history.can_undo().then_some(Message::Undo)),
            button(text("Redo").size(theme::TEXT_SIZE_SMALL))
                .style(theme::tool_button)
                .on_press_maybe(self.history.can_redo().then_some(Message::Redo)),
        ]
        .spacing(theme::S2);

        container(
            scrollable(column![
                self.section(PanelSection::Bodies, || self.bodies_panel()),
                text(match self.tool {
                    Tool::Mask => "MASK".to_string(),
                    _ => self.brush.kind.label().to_uppercase(),
                })
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE),
                text(invert_hint).size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                radius,
                strength,
                falloff,
                self.section(PanelSection::Pattern, || self.pattern_panel()),
                self.section(PanelSection::Pen, || self.pen_panel()),
                self.section(PanelSection::SpaceMouse, || self.spacemouse_panel()),
                text("HISTORY").size(theme::CAPTION_SIZE).color(theme::TEXT_MUTE),
                history,
                self.section(PanelSection::Detail, || self.detail_panel()),
                self.section(PanelSection::Filament, || self.filament_panel()),
                self.section(PanelSection::Export, || self.export_panel()),
                button(text("Reset sphere").size(theme::TEXT_SIZE_SMALL))
                    .style(theme::tool_button)
                    .on_press(Message::ResetSphere),
                // `1-8`: `BrushKind::ALL` is eight since Paint landed, and the
                // line was `1-6` for a while after Move made it seven.
                //
                // The ctrl line is here because the half-space mask has no
                // button anywhere: it rides the cut's own drag, which is what
                // makes it free, and a gesture with no control on screen is a
                // gesture nobody finds.
                text(
                    "drag: sculpt\nctrl or alt drag: invert\nshift drag: smooth\nright drag: orbit\nshift right drag: pan\nwheel: zoom\n1-8: brush\nm: mask\nctrl + cut drag or loop: mask it\nhold h: show the mask\nx y z: mirror\n[ ]: radius\nctrl z, ctrl shift z: undo, redo\nctrl +, ctrl -, ctrl 0: interface scale"
                )
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE),
            ]
            .spacing(theme::S4)
            // Room for the scrollbar, which iced draws over the content rather
            // than beside it. Without this the last button of a row is clipped.
            .padding(Padding { right: theme::S4, ..Padding::ZERO })),
        )
        .padding(theme::PANEL_PADDING)
        .width(Length::Fixed(258.0))
        .height(Length::Fill)
        .style(theme::panel)
        .into()
    }

    /// SpaceMouse settings, plus the live readout.
    ///
    /// The readout is the point of this panel as much as the bindings are: a
    /// puck that is connected but silent, or one whose axes are not where the
    /// labels claim, is otherwise undiagnosable from inside the application.
    /// The pen panel exists for the same reason.
    fn spacemouse_panel(&self) -> Element<'_, Message> {
        let config = &self.spacemouse.config;
        let motion = self.spacemouse.motion();
        let full_scale = self.spacemouse.full_scale();

        let status = self.spacemouse.diagnosis();
        let header: Element<'_, Message> = match self.spacemouse.devices().first() {
            Some(device) => {
                text(device.name.clone()).size(theme::CAPTION_SIZE).color(theme::TEXT_DIM).into()
            }
            None => text(status.explain())
                .size(theme::CAPTION_SIZE)
                .color(if status == spacemouse::Diagnosis::NoDevice {
                    theme::TEXT_MUTE
                } else {
                    theme::WARN
                })
                .into(),
        };

        // One line per raw axis: name, a bar, and the number. Scaled against
        // the largest push seen, because a relative axis carries no range to
        // read from the device.
        let readout = spacemouse::Axis::ALL.into_iter().fold(
            column![].spacing(theme::S1),
            |assembled, axis| {
                let value = motion.axis(axis);
                let past_deadzone = value.abs() >= config.deadzone;
                assembled.push(
                    row![
                        text(axis.label())
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_MUTE)
                            .width(Length::Fixed(84.0)),
                        text(format!("{value:>6.0}"))
                            .size(theme::CAPTION_SIZE)
                            .color(if past_deadzone { theme::ACCENT } else { theme::TEXT_MUTE }),
                        text(format!("{:>4.0}%", value / full_scale.max(1.0) * 100.0))
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_MUTE),
                    ]
                    .spacing(theme::S2),
                )
            },
        );

        // One row per action: which axis drives it, and whether it is flipped.
        let bindings =
            PuckAction::ALL.into_iter().fold(column![].spacing(theme::S2), |assembled, action| {
                let binding = config.binding(action);
                assembled.push(
                    column![
                        text(action.label()).size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
                        row![
                            pick_list(spacemouse::Axis::ALL, Some(binding.source), move |axis| {
                                Message::SpaceMouse(SpaceMouseSetting::Binding(action, axis))
                            })
                            .text_size(theme::CAPTION_SIZE)
                            // Portioned rather than Fill, or the picker eats
                            // the row and clips the flip label off the edge.
                            .width(Length::FillPortion(2)),
                            checkbox(binding.invert)
                                .label("flip")
                                .on_toggle(move |invert| Message::SpaceMouse(
                                    SpaceMouseSetting::Invert(action, invert)
                                ))
                                .text_size(theme::CAPTION_SIZE)
                                .width(Length::FillPortion(1)),
                        ]
                        .spacing(theme::S2)
                        .align_y(Alignment::Center),
                    ]
                    .spacing(theme::S1),
                )
            });

        let buttons = (0..self.spacemouse.config.buttons.len()).fold(
            column![].spacing(theme::S2),
            |assembled, index| {
                assembled.push(
                    column![
                        text(format!("Button {}", index + 1))
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_DIM),
                        pick_list(
                            ButtonAction::ALL,
                            Some(self.spacemouse.config.buttons[index]),
                            move |action| Message::SpaceMouse(SpaceMouseSetting::Button(
                                index, action
                            ))
                        )
                        .text_size(theme::CAPTION_SIZE)
                        .width(Length::Fill),
                    ]
                    .spacing(theme::S1),
                )
            },
        );

        // Sensitivities are shown as a multiple of the ported default rather
        // than as 6e-7, which is a number nobody can reason about.
        let sensitivity =
            |label: &'static str, value: f32, default: f32, make: fn(f32) -> SpaceMouseSetting| {
                let multiple = value / default;
                column![
                    text(format!("{label}  {multiple:.2}x"))
                        .size(theme::CAPTION_SIZE)
                        .color(theme::TEXT_DIM),
                    slider(0.1..=5.0, multiple, move |m| Message::SpaceMouse(make(m * default)))
                        .step(0.05_f32)
                        .on_release(Message::SpaceMouse(SpaceMouseSetting::Save)),
                ]
                .spacing(theme::S1)
            };

        let defaults = SpaceMouseConfig::default();

        column![
            header,
            readout,
            // Where the tuned settings end up, so they can be read back and
            // pasted in as the built in defaults once they are right.
            text(
                spacemouse::Config::path()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "settings cannot be saved: no config directory".into())
            )
            .size(theme::CAPTION_SIZE)
            .color(theme::TEXT_MUTE),
            row![
                button(text("Invert all").size(theme::CAPTION_SIZE))
                    .width(Length::Fill)
                    .style(theme::tool_button)
                    .on_press(Message::SpaceMouse(SpaceMouseSetting::InvertAll)),
                button(text("Reset").size(theme::CAPTION_SIZE))
                    .width(Length::Fill)
                    .style(theme::tool_button)
                    .on_press(Message::SpaceMouse(SpaceMouseSetting::Reset)),
            ]
            .spacing(theme::S2),
            row![
                text("Mode").size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
                pick_list(
                    [spacemouse::Mode::Object, spacemouse::Mode::Camera],
                    Some(config.mode),
                    |mode| Message::SpaceMouse(SpaceMouseSetting::Mode(mode))
                )
                .text_size(theme::CAPTION_SIZE)
                .width(Length::Fill),
            ]
            .spacing(theme::S2)
            .align_y(Alignment::Center),
            column![
                text(format!("Deadzone  {:.0}", config.deadzone))
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_DIM),
                slider(0.0..=120.0, config.deadzone, |value| Message::SpaceMouse(
                    SpaceMouseSetting::Deadzone(value)
                ))
                .step(1.0_f32)
                .on_release(Message::SpaceMouse(SpaceMouseSetting::Save)),
            ]
            .spacing(theme::S1),
            sensitivity("Pan", config.pan_sens, defaults.pan_sens, SpaceMouseSetting::PanSens),
            sensitivity("Zoom", config.zoom_sens, defaults.zoom_sens, SpaceMouseSetting::ZoomSens),
            sensitivity(
                "Rotate",
                config.orbit_sens,
                defaults.orbit_sens,
                SpaceMouseSetting::OrbitSens
            ),
            bindings,
            buttons,
        ]
        .spacing(theme::S2)
        .into()
    }

    /// A collapsible block: a clickable heading, and a body built only when it
    /// is open.
    ///
    /// The body is a closure rather than an `Element` so a closed section
    /// costs nothing to lay out — `view` runs every frame.
    ///
    /// The solo badge rides here rather than inside `bodies_panel` for one
    /// reason: it has to survive the section being collapsed. Soloing a body,
    /// folding the Bodies section away and forgetting is the same predicament as
    /// soloing and scrolling away, which is what the indicator exists for.
    fn section<'a>(
        &'a self,
        which: PanelSection,
        body: impl FnOnce() -> Element<'a, Message>,
    ) -> Element<'a, Message> {
        let open = self.expanded[which as usize];
        let heading = button(
            row![
                // The caret keeps `TEXT_MUTE` through hover while the title
                // beside it lifts to `TEXT`, because `section_heading` signals
                // hover through `text_color` and an icon cannot follow that.
                // Tolerable here, unlike on the window controls, precisely
                // because there IS a word next to it still doing the job.
                icon::icon(
                    if open { icon::IconName::CaretDown } else { icon::IconName::CaretRight },
                    theme::ICON_INLINE,
                    theme::TEXT_MUTE,
                ),
                // **No colour of its own, and that is the whole of the hover.**
                // A text's own colour beats the one its button hands down
                // (`iced_core-0.14.0/src/widget/text.rs:355`), and this used to
                // set `TEXT_MUTE` here -- the colour `section_heading` gives at
                // rest anyway -- so the seven headings never lifted at all,
                // while this comment and the style's both said they did.
                text(which.title()).size(theme::CAPTION_SIZE),
            ]
            .align_y(Alignment::Center)
            .spacing(theme::S2),
        )
        .width(Length::Fill)
        .padding(0)
        .style(theme::section_heading)
        .on_press(Message::SectionToggled(which));

        let heading: Element<'a, Message> = match self.solo_badge(which) {
            // Beside the heading and not inside it. Nesting would work — a
            // `Button` forwards to its content and returns early on
            // `is_event_captured`, the same mechanism the row's eye rides — but
            // it would also make a press on the word "SOLO" fold the section
            // away, which is not what a status indicator should do.
            Some(badge) => {
                row![heading, badge].align_y(Alignment::Center).spacing(theme::S2).into()
            }
            None => heading.into(),
        };

        if open { column![heading, body()].spacing(theme::S2).into() } else { heading }
    }

    /// `SOLO: <name>  [exit]`, drawn beside the Bodies heading while the mode is
    /// on.
    ///
    /// **Persistent, and outside the scrollable.** Without it, soloing a body
    /// deep in a twenty-node tree and scrolling away leaves one body on screen,
    /// nineteen missing, and no indicator anywhere: every eye in view still
    /// reads "visible", because solo is a mask over those bits and never a write
    /// to them. The MESH POOL FULL banner is the existing pattern for a mode the
    /// viewport cannot explain by itself, and this doubles as the exit.
    ///
    /// Nothing here is computed or formatted: the name is borrowed straight out
    /// of the document, and the whole badge is skipped by an `Option` when solo
    /// is off.
    fn solo_badge(&self, which: PanelSection) -> Option<Element<'_, Message>> {
        if which != PanelSection::Bodies {
            return None;
        }
        let node = self.doc.node(self.solo?)?;
        Some(
            row![
                text("SOLO").size(theme::CAPTION_SIZE).color(theme::ACCENT),
                text(node.name.as_str()).size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
                button(icon::icon(icon::IconName::Close, theme::ICON_INLINE, theme::TEXT_MUTE))
                    .padding(Padding { top: 1.0, bottom: 1.0, left: theme::S1, right: theme::S1 })
                    .style(theme::section_heading)
                    .on_press(Message::SoloExited),
            ]
            .align_y(Alignment::Center)
            .spacing(theme::S1)
            .into(),
        )
    }

    // --- the body list -------------------------------------------------------

    /// Every body in the sculpt, the verbs that act on one, and the switch that
    /// turns the pictures off.
    ///
    /// # Nothing in a row may compute anything
    ///
    /// `view()` runs at display rate off `window::frames()`, so a row that
    /// formats a triangle count, measures a bound or diffs staleness repeats the
    /// mistake `detail_advice` is cached to avoid, multiplied by the number of
    /// bodies. Every value a row reads here is either already in a field
    /// (`shown`, `active`) or is a borrowed `&str`; nothing allocates a string
    /// and nothing walks a brick map.
    ///
    /// # A plain `column`, deliberately not a `keyed_column`
    ///
    /// `keyed::Column::draw` iterates every child with no viewport test
    /// (`iced_widget-0.14.2/src/keyed/column.rs:355-364`) where plain
    /// `Column::draw` filters on `layout.bounds().intersects(viewport)`
    /// (`column.rs:328`), and a `scrollable` passes its translated visible
    /// bounds down as that viewport. At 128 rows the keyed one pushes 128
    /// heap-boxed primitives every frame to show six. The widget state it exists
    /// to preserve does not survive the case it would be chosen for either: its
    /// diff splices on a length change and otherwise zips by index
    /// (`keyed/column.rs:228-244`), so state does not follow a row moved by a
    /// same-length reorder.
    ///
    /// # Walked tree-shaped, and every per-row number worked out ONCE
    ///
    /// The two things a folder row has to show that a body row does not -- how
    /// many bodies are inside it, and whether the active body is one of them --
    /// are both subtree questions, and asked per row they would each be a walk
    /// per row: `O(n^2)` at display rate. Both are answered here in one pass
    /// apiece, before a single row is built. Nothing in a row computes
    /// anything.
    ///
    /// The counts need one `Vec` a frame, which is the deliberate trade: one
    /// small allocation for the whole list beats one per row, and this function
    /// is already building an `Element` per visible row.
    fn bodies_panel(&self) -> Element<'_, Message> {
        /// Six rows with pictures, eight without — the same 190-odd pixels
        /// either way, so turning the pictures off buys rows rather than space.
        const VISIBLE_ROWS: f32 = 6.0;
        const VISIBLE_ROWS_BARE: f32 = 8.0;

        // Bodies per folder subtree, by node position. One backward pass with a
        // fixed accumulator; see `Document::subtree_body_counts`.
        let mut counts = Vec::new();
        self.doc.subtree_body_counts(&mut counts);
        // Which folders have the active body somewhere beneath them. A forward
        // pass over the ancestor chain, which is the same shape
        // `resolve_visibility` uses and for the same reason: preorder means the
        // chain is a fixed-size array and never a search.
        let holds_active = self.folders_holding_the_active_body();
        // The rows solo is showing, as ONE range. A subtree is a contiguous
        // preorder run, so the scope test per row is an integer comparison --
        // the same property that makes the resolver's own solo test one
        // comparison, and the reason no row has to ask the document anything.
        let scope = self.solo.and_then(|id| self.doc.subtree_of(id));
        // The row being dragged, if one is, resolved ONCE for the whole list --
        // one scan of at most `MAX_NODES` rows, the same shape as the two passes
        // above and for the same reason. Everything else about the drag was
        // worked out in `update`; see `RowDrag`.
        //
        // `folding` is only the row that is really being DRAGGED, which is not
        // the same as the row that was pressed: a press is not a drag until the
        // pointer moves, and folding on the press alone would snap a folder
        // shut on every plain click on its row.
        let folding = self
            .row_drag
            .filter(|drag| drag.under_way())
            .and_then(|drag| self.doc.index_of(drag.id));
        let (target, into, refusing) = match self.row_drag {
            Some(drag) => (drag.target, drag.into, drag.said.is_some()),
            None => (None, None, false),
        };

        let mut rows = column![].spacing(1);
        // The depth below which rows belong to a collapsed subtree and are not
        // drawn. A collapsed folder changes only what is DRAWN -- never what a
        // command does -- which is the ZBrush failure this design is written
        // against.
        let mut skip_below: Option<u8> = None;
        // Whether the drop line has been placed yet. It goes in front of the
        // first DRAWN row at or after the insertion index, which is not the
        // same as the row at that index: the gap may be behind a folded
        // subtree, and the line still has to appear somewhere the eye can see
        // it.
        let mut line_placed = false;
        for (index, node) in self.doc.nodes().iter().enumerate() {
            if let Some(depth) = skip_below {
                if node.depth() > depth {
                    continue;
                }
                skip_below = None;
            }
            let folded = folding == Some(index);
            if node.collapsed || folded {
                skip_below = Some(node.depth());
            }
            // The line, in front of the first drawn row at or after the gap.
            // One integer comparison per row, which is all a row may cost.
            if let Some(target) = target
                && into.is_none()
                && !line_placed
                && index >= target.at
            {
                rows = rows.push(drop_line(target.depth));
                line_placed = true;
            }
            let holds = holds_active.get(index).copied().unwrap_or(false);
            let facts = RowFacts {
                count: counts.get(index).copied().unwrap_or(0),
                marked: node.id == self.doc.active() || (node.collapsed && holds),
                // The active row, or any folder holding it -- collapsed or not,
                // which is where this parts company with `marked`. Solo is
                // enterable from nowhere else, and that is what keeps "the
                // active body is displayed-visible" true on the way IN with no
                // extra machinery: a click on another row selects it first.
                soloable: node.id == self.doc.active() || holds,
                soloed: self.solo == Some(node.id),
                in_scope: scope.as_ref().is_none_or(|range| range.contains(&index)),
                dragging: self.row_drag.is_some(),
                refusing,
                folded,
                drop_into: into == Some(index),
            };
            rows = rows.push(self.body_row(index, node, facts));
        }
        // A gap past the last drawn row: the block goes to the very bottom.
        if let Some(target) = target
            && into.is_none()
            && !line_placed
        {
            rows = rows.push(drop_line(target.depth));
        }

        let row_h = self.row_height();
        let visible_rows = if self.thumbnails { VISIBLE_ROWS } else { VISIBLE_ROWS_BARE };

        let verbs = row![
            button(icon::icon(icon::IconName::Plus, theme::ICON_INLINE, theme::TEXT_DIM))
                .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S3, right: theme::S3 })
                .style(if self.adding { theme::tool_button_active } else { theme::tool_button })
                .on_press(Message::PrimitiveMenuToggled),
            button(icon::icon(icon::IconName::Trash, theme::ICON_INLINE, theme::TEXT_DIM))
                .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S3, right: theme::S3 })
                .style(theme::tool_button)
                // Greyed rather than refusing on press: the last body cannot go,
                // and a button that looks pressable and is not teaches the user
                // that the application ignores them.
                .on_press_maybe((self.doc.body_count() > 1).then_some(Message::BodyDeleted)),
            // Always pressable, and REFUSING on press with the count in the
            // status line -- never greyed. Three reasons, in order of weight:
            //
            // * it is what the plan asks for by name, and what `+` beside it
            //   already does. All four of duplicate's refusals then read the
            //   same way, where greying could only ever cover two of them: the
            //   memory and mesh-pool ceilings CANNOT be greyed for, because
            //   reading them costs a walk of a brick map and a lock on the pool
            //   stats and this row is built every frame;
            // * greying here would be INVISIBLE. `theme::tool_button` returns
            //   `PANEL_2` for `Status::Disabled` exactly as it does for
            //   `Status::Active`, and the icon's colour is passed in at this
            //   call site independently of button status, so iced would draw a
            //   dead button identical to a live one. A button that looks
            //   pressable and does nothing AND says nothing is the worst of the
            //   three options, not the safe one;
            // * a greyed button says only "no". The refusal says which ceiling
            //   and how far over it, which is the only form in which any of
            //   this is useful to someone with sixty-four bodies open.
            button(icon::icon(icon::IconName::Copy, theme::ICON_INLINE, theme::TEXT_DIM))
                .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S3, right: theme::S3 })
                .style(theme::tool_button)
                .on_press(Message::BodyDuplicated),
            // Always pressable and refusing on press, for the three reasons
            // above -- and here the first of them is sharper still. Whether a
            // merge is legal is "is the next row a body at this depth", which
            // is cheap; whether it needs asking first is a walk of the source's
            // brick map, which is not, and this row is built every frame. Two
            // of merge's outcomes could be greyed for and the third could not,
            // so all three refuse the same way and each says which it is.
            button(icon::icon(icon::IconName::MergeDown, theme::ICON_INLINE, theme::TEXT_DIM))
                .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S3, right: theme::S3 })
                .style(theme::tool_button)
                .on_press(Message::BodyMergedDown),
            // Always pressable and refusing on press, for the same three
            // reasons. Whether a split would do anything cannot be known
            // without walking every voxel of the body, which is the one thing
            // a row built every frame may never do -- so there is nothing to
            // grey on, and the answer arrives as a card or as a status line.
            button(icon::icon(icon::IconName::Split, theme::ICON_INLINE, theme::TEXT_DIM))
                .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S3, right: theme::S3 })
                .style(theme::tool_button)
                .on_press(Message::BodySplit),
        ]
        .spacing(theme::S2);

        let mut stacked = column![
            // The pictures are session state and must not dirty the document.
            // Photoshop's Panel Options offers None beside three sizes and the
            // standard advice for a heavy document is None, so the switch is
            // faithful to the reference rather than a retreat from it.
            checkbox(self.thumbnails)
                .label("Thumbnails")
                .on_toggle(|_| Message::ThumbnailsToggled)
                .text_size(theme::CAPTION_SIZE),
            scrollable(rows).height(Length::Fixed(row_h * visible_rows)),
            verbs,
        ]
        .spacing(theme::S2);

        if self.adding {
            // As TEXT and not icons. Three glyphs that are not drawn, and a cube
            // at 11 px is a smudge -- the words are shorter to read than the
            // pictures would be to learn.
            let choices = brokkr_core::PrimitiveKind::ALL.into_iter().fold(
                row![].spacing(theme::S1),
                |assembled, kind| {
                    assembled.push(
                        button(text(kind.label()).size(theme::CAPTION_SIZE))
                            .width(Length::Fill)
                            .style(theme::tool_button)
                            .on_press(Message::PrimitiveAdded(kind)),
                    )
                },
            );
            stacked = stacked.push(choices);
        }

        stacked.into()
    }

    /// One row of the body list, body or folder.
    ///
    /// A body: `[marker][indent][disclosure spacer][thumbnail][name, Fill][eye]`.
    /// A folder: `[marker][indent][chevron][name, Fill][count][trash][eye]`.
    ///
    /// `count` and `marked` are worked out ONCE for the whole list by
    /// [`Brokkr::bodies_panel`], never here: both are subtree questions, and a
    /// subtree walk per row is `O(n^2)` at display rate. So is every other field
    /// of [`RowFacts`], for the same reason.
    ///
    /// # Clicking the eye must never change the active body, and it costs no
    /// code at all
    ///
    /// `MouseArea::update` (`iced_widget-0.14.2/src/mouse_area.rs:219-244`)
    /// forwards to its content first and then returns early on
    /// `shell.is_event_captured()`, and `Button` captures `ButtonPressed` when
    /// it has an `on_press` and the cursor is over it. So the eye's button eats
    /// the press and the row's `mouse_area` never sees it. **Do not "tidy" this
    /// into a row of buttons or an `on_press` on the eye's parent** -- this is
    /// Photoshop's quiet load-bearing property, the one that lets you audit
    /// visibility across twelve bodies without losing the body you were
    /// sculpting. The chevron and the folder's trash ride on the same
    /// mechanism, which is why neither needs to know the row exists.
    ///
    /// The thumbnail is INERT for the same mechanism read the other way: it is a
    /// styled `container`, which captures nothing, so the row press passes
    /// through it. It must not become a `Button` -- it is the largest target in
    /// the row, and Photoshop puts a different action on a ctrl-clicked layer
    /// thumbnail that users hit constantly.
    ///
    /// # Every row's eye means the same thing, including the active row's
    ///
    /// ZBrush's does not: clicking the selected row's eye there hides
    /// everything, and a click a few pixels lower hides just that one. That is
    /// documented behaviour and exactly the presentation this brief exists to
    /// escape.
    ///
    /// # Four eye states, two signals each
    ///
    /// `ICON_INLINE` is 11 px, where an eye with a hairline through it is a
    /// dot, so the glyph never carries a state on its own:
    ///
    /// | state | glyph | name |
    /// |---|---|---|
    /// | shown | `Eye` in `TEXT` | `TEXT` |
    /// | hidden by itself | `EyeOff` in `TEXT_MUTE` | `TEXT_MUTE` |
    /// | hidden by an ancestor folder | `Eye` in `TEXT_MUTE` | `TEXT_MUTE` |
    /// | out of the solo scope | `Eye` in `TEXT_MUTE`, row background dimmed | `TEXT_MUTE` |
    ///
    /// The last two fall out of the first two rather than being written: the
    /// glyph reads this row's OWN eye and the colour reads the RESOLVED answer,
    /// so a row whose own eye is on inside a hidden folder — or outside the solo
    /// scope — shows a bright-shaped eye in a muted colour. That is Photoshop's
    /// grey eye, and it is what says "your bit is still on; something above you
    /// is not". The fourth adds the recessed background, because it is the one
    /// state where the eye is also REFUSED, and a control that will not do what
    /// it looks like needs more than a shade of grey to say so.
    fn body_row<'a>(
        &'a self,
        index: usize,
        node: &'a brokkr_core::Node,
        facts: RowFacts,
    ) -> Element<'a, Message> {
        const THUMBNAIL: f32 = 28.0;
        /// The folder chevron's column. A body row spends it on empty space so
        /// that the two line up.
        const DISCLOSURE: f32 = 11.0;

        let active = node.id == self.doc.active();
        // Already resolved, once, by `publish_visibility`. A row must never
        // resolve it for itself: that is the walk that makes twelve rows twelve
        // walks, every frame.
        let drawn = self.shown.get(index).copied().unwrap_or(true);
        let ink = if drawn { theme::TEXT } else { theme::TEXT_MUTE };

        let eye = if node.visible { icon::IconName::Eye } else { icon::IconName::EyeOff };
        let eye_ink = if drawn { theme::TEXT } else { theme::TEXT_MUTE };

        let mut line = row![
            // **The marker is `marked` and not `active`**, and the difference
            // is the whole point of it on a folder: a collapsed folder holding
            // the active body draws the bar, because the row that would
            // otherwise carry it is not on screen. Without that, selecting a
            // body inside a folder and closing it leaves nothing anywhere
            // saying where the brush will land.
            container(space())
                .width(Length::Fixed(MARKER))
                .height(Length::Fill)
                .style(if facts.marked { theme::body_row_marker } else { theme::body_row },),
            // Everything before this point, plus the spacing either side of it,
            // is what [`row_content_x`] reproduces for the drop line. Changing
            // the marker, this indent or the spacing below moves the line too,
            // and `the_drop_line_starts_where_the_row_it_names_starts` is what
            // says so.
            space().width(Length::Fixed(f32::from(node.depth()) * INDENT_PER_DEPTH)),
        ]
        .spacing(theme::S2)
        .align_y(Alignment::Center);

        if node.is_body() {
            line = line.push(space().width(Length::Fixed(DISCLOSURE)));
            if self.thumbnails {
                // One hash lookup, which is all a row may do -- the same
                // shape as `self.shown.get(index)` above. The cell was
                // allocated in `update`, by `publish_visibility`; `view` only
                // ever reads it, so nothing here can queue a render.
                //
                // The picture sits inside the styled well rather than
                // replacing it, with a pixel of padding, so the well's border
                // still frames the cell and a body with no cell to draw --
                // past the atlas's sixty-four layers -- degrades to the flat
                // placeholder this was before there were pictures.
                let inner: Element<'_, Message> = match self.thumbs.cell(node.id) {
                    Some(cell) => iced::widget::shader(ThumbnailCell::new(cell))
                        .width(Length::Fill)
                        .height(Length::Fill)
                        .into(),
                    None => space().into(),
                };
                line = line.push(
                    container(inner)
                        .width(Length::Fixed(THUMBNAIL))
                        .height(Length::Fixed(THUMBNAIL))
                        .padding(1)
                        .style(theme::body_thumbnail),
                );
            }
        } else {
            // Folded reads as collapsed, because for the duration of the drag
            // it IS: the rows under it are not drawn, and a chevron still
            // pointing down over nothing would be the panel lying about its own
            // state.
            let chevron = if node.collapsed || facts.folded {
                icon::IconName::CaretRight
            } else {
                icon::IconName::CaretDown
            };
            line = line.push(
                button(icon::icon(chevron, theme::ICON_INLINE, theme::TEXT_MUTE))
                    .padding(0)
                    .style(theme::section_heading)
                    .on_press(Message::FolderCollapseToggled(node.id)),
            );
        }

        // At most one row is being renamed, so this is one `NodeId` compare and
        // no allocation -- the field's text is already owned by the
        // application and is handed to the widget by reference.
        let typed = match &self.renaming {
            Some((id, typed)) if *id == node.id => Some(typed),
            _ => None,
        };
        let mut line = match typed {
            Some(typed) => line.push(
                text_input("name", typed)
                    .id(super::RENAME_FIELD)
                    .on_input(Message::BodyRenameEdited)
                    .on_submit(Message::BodyRenameSubmitted)
                    .padding(Padding { top: 1.0, bottom: 1.0, left: theme::S1, right: theme::S1 })
                    .size(theme::TEXT_SIZE_SMALL)
                    .width(Length::Fill),
            ),
            None => line.push(
                text(node.name.as_str())
                    .size(theme::TEXT_SIZE_SMALL)
                    .color(ink)
                    .width(Length::Fill),
            ),
        };

        if !node.is_body() {
            line = line
                .push(
                    text(count_label(facts.count))
                        .size(theme::CAPTION_SIZE)
                        .color(theme::TEXT_MUTE),
                )
                // A folder's own delete, and NOT a mode of the verb row's. The
                // verb row names the active body, which is always a body, so a
                // collapsed folder can never swallow a body delete -- that is
                // the ZBrush hour-losing failure made unrepresentable rather
                // than remembered.
                .push(
                    button(icon::icon(icon::IconName::Trash, theme::ICON_INLINE, theme::TEXT_MUTE))
                        .padding(Padding {
                            top: 2.0,
                            bottom: 2.0,
                            left: theme::S1,
                            right: theme::S1,
                        })
                        .style(theme::section_heading)
                        .on_press(Message::FolderDeleted(node.id)),
                );
        }

        // The solo circle, on the active row and on the folders holding it and
        // nowhere else. Sixty-four rows each offering to solo is sixty-four
        // targets for one mode; one target beside the row that already means
        // "this is what I am working on" is the same idea the verb row is built
        // on. It rides the eye's capture mechanism, so pressing it does not
        // also select or rename the row.
        if facts.soloable {
            let ring = if facts.soloed { theme::ACCENT } else { theme::TEXT_MUTE };
            line = line.push(
                button(icon::icon(icon::IconName::Solo, theme::ICON_INLINE, ring))
                    .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S1, right: theme::S1 })
                    .style(theme::section_heading)
                    // A toggle, so the way in is also a way out and the button
                    // never lies about what it will do. Escape and the header
                    // indicator are the other two.
                    .on_press(if facts.soloed {
                        Message::SoloExited
                    } else {
                        Message::SoloEntered(node.id)
                    }),
            );
        }

        let line = line.push(
            button(icon::icon(eye, theme::ICON_INLINE, eye_ink))
                .padding(Padding { top: 2.0, bottom: 2.0, left: theme::S1, right: theme::S1 })
                .style(theme::section_heading)
                .on_press(Message::BodyVisibilityToggled(node.id)),
        );

        // Active outranks out-of-scope, and it has to: selecting a row solo is
        // not showing is allowed -- a view mode never vetoes a structural
        // operation -- and losing the selection marker in that state would leave
        // nothing anywhere saying where the brush will land.
        //
        // The drop target outranks BOTH, and only while the button is down: it
        // is the answer to "what happens if I let go now", and it is gone the
        // instant the pointer moves off. The row it lands on is very often the
        // active one, which is why it is an outline and not just the tint.
        let background = match (facts.drop_into, active, facts.in_scope) {
            (true, ..) => theme::body_row_drop_into,
            (false, true, _) => theme::body_row_active,
            (false, false, false) => theme::body_row_out_of_scope,
            (false, false, true) => theme::body_row,
        };

        let row_h = self.row_height();
        let area = mouse_area(
            container(line)
                .padding(Padding { top: 0.0, bottom: 0.0, left: 0.0, right: theme::S1 })
                .width(Length::Fill)
                // Fixed, so the fraction the drag reads is a fraction of a
                // height this panel chose rather than of whatever the content
                // came out at. See [`ROW_H`].
                .center_y(Length::Fixed(row_h))
                .style(background),
        )
        .on_press(Message::BodySelected(node.id))
        // A DOUBLE click renames, and it is on the ROW rather than on the name.
        // `MouseArea::update` publishes `on_press` first and then the double
        // click (`mouse_area.rs:376-392`), so this selects the row AND starts
        // the rename, which is what Photoshop does. A single click cannot be
        // the gesture: the name is `Length::Fill` and therefore the row's main
        // target, so renaming on a single click there is renaming on every
        // attempt to select.
        //
        // The two rows-within-the-row that capture the press keep their
        // meaning for free: the eye's `button` captures it, so a double click
        // on the eye toggles twice and does not rename, and once a rename is in
        // flight the `text_input` captures it, so clicking inside the field
        // does not re-select the row underneath.
        //
        // *Deliberate shortcut:* this makes a double click on the THUMBNAIL
        // rename too, where Photoshop opens layer styles. Revisit when the
        // thumbnail gains an action of its own -- increment 15 draws it, and
        // does not give it one.
        .on_double_click(Message::BodyRenameBegan(node.id));

        if !facts.dragging {
            // **No drag, no handler.** `on_move` takes a boxed closure, so
            // attaching one unconditionally is a heap allocation per visible
            // row per frame for a gesture that is not happening -- and iced
            // would publish a message on every idle pointer move over the list.
            return area.into();
        }
        // `on_enter` and `on_exit` are deliberately NOT used: the indicator is
        // decided by the FRACTION of the way down a row the pointer is, not by
        // crossing a row's edge, so the events that matter are the ones inside
        // a row rather than the ones between two.
        let area = area
            .on_move(move |point| Message::BodyRowDragged {
                over: index,
                fraction: (point.y / row_h).clamp(0.0, 1.0),
            })
            .interaction(if facts.refusing {
                // The third indicator, and the one every shipped tree drag gets
                // wrong: an illegal gap draws NOTHING, so without the cursor
                // saying so the user reads "no line yet" as "keep going".
                iced::mouse::Interaction::NotAllowed
            } else {
                iced::mouse::Interaction::Grabbing
            });
        area.into()
    }

    /// How tall one row of the body list is laid out.
    ///
    /// One answer for the panel and for the drag, because the drag divides a
    /// pointer offset by it: two copies of this number is an indicator that
    /// drifts from the pointer down a long list.
    fn row_height(&self) -> f32 {
        if self.thumbnails { ROW_H } else { ROW_H_BARE }
    }

    /// Which rows have the active body somewhere beneath them, by node
    /// position.
    ///
    /// One forward pass over the ancestor chain, which preorder makes a
    /// fixed-size array rather than a search -- the same shape
    /// `resolve_visibility` uses, and it allocates nothing: the array is
    /// [`brokkr_core::MAX_NODES`] bools on the stack.
    ///
    /// Only a COLLAPSED folder draws the marker off this, but the answer is
    /// computed for every row because knowing it per row is the expensive
    /// version: a subtree walk per row is `O(n^2)` at display rate.
    fn folders_holding_the_active_body(&self) -> [bool; brokkr_core::MAX_NODES] {
        let mut holds = [false; brokkr_core::MAX_NODES];
        let Some(active_at) = self.doc.index_of(self.doc.active()) else {
            return holds;
        };
        let mut chain = [0usize; brokkr_core::MAX_DEPTH as usize];
        for (index, node) in self.doc.nodes().iter().enumerate().take(active_at + 1) {
            let depth = usize::from(node.depth()).min(chain.len() - 1);
            chain[depth] = index;
            if index == active_at {
                for ancestor in chain.iter().take(depth) {
                    if let Some(slot) = holds.get_mut(*ancestor) {
                        *slot = true;
                    }
                }
            }
        }
        holds
    }

    /// "This body is large enough that undo may not be able to hold it."
    ///
    /// The size is in the question, because 512 MB is the reclaim allowance and
    /// a delete at or over it is exactly the delete that can be evicted before
    /// it can be undone. Modal on the same `modal_layer` as the unsaved-work
    /// prompt, for the reason documented there.
    fn delete_card<'a>(&'a self, pending: &'a super::PendingDelete) -> Element<'a, Message> {
        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let answer = |label: &'static str, message: Message, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5,
                })
                .style(style)
                .on_press(message)
        };

        let card = container(
            column![
                text(format!("Delete {}?", pending.name)).size(theme::TEXT_SIZE).color(theme::TEXT),
                text(format!(
                    "It holds {} and {:.0} MB. Undo keeps a deleted body only while it fits a \
                     {} MB allowance, so this may not be recoverable.",
                    if pending.bodies == 1 {
                        "one body".to_string()
                    } else {
                        format!("{} bodies", pending.bodies)
                    },
                    pending.bytes as f64 / (1024.0 * 1024.0),
                    brokkr_core::DEFAULT_RECLAIM_BUDGET / (1024 * 1024),
                ))
                .size(theme::CAPTION_SIZE)
                // **The sentence the answer depends on, so `TEXT_DIM`.** It was
                // `TEXT_MUTE`, 3.41:1 on this card, which is the colour of a
                // hint you may skip; "this may not be recoverable" is not one.
                // The merge and split cards below follow the same rule, and so
                // does the unsaved-work prompt, which always did.
                .color(theme::TEXT_DIM),
                row![
                    answer("Delete", Message::BodyDeleteConfirmed, theme::danger_button),
                    answer("Cancel", Message::BodyDeleteCancelled, theme::tool_button),
                ]
                .spacing(theme::S3),
            ]
            .spacing(theme::S4)
            .width(Length::Fixed(420.0)),
        )
        .padding(theme::S5)
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// "This merge records more than undo can be relied on to keep."
    ///
    /// Both halves of the size are in the question, because they are two
    /// different things a user can reason about: the bricks the merge changes
    /// are the overlap between the two bodies, and the consumed body is the
    /// whole of the one being merged down. A merge of two bodies that barely
    /// touch is nearly all the second number; one that fully overlaps is both,
    /// which is how it reaches six times the stroke budget.
    fn merge_card<'a>(&'a self, pending: &'a super::PendingMerge) -> Element<'a, Message> {
        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let answer = |label: &'static str, message: Message, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5,
                })
                .style(style)
                .on_press(message)
        };
        let mb = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);

        let card = container(
            column![
                text(format!("Merge {} into {}?", pending.source_name, pending.target_name))
                    .size(theme::TEXT_SIZE)
                    .color(theme::TEXT),
                text(format!(
                    "Undoing it means keeping {:.0} MB: {:.0} MB of the bricks it changes and \
                     {:.0} MB for {}, which the merge consumes. History keeps one gesture only \
                     while it fits a {} MB budget, so this may not be recoverable.",
                    mb(pending.bytes),
                    mb(pending.stroke_bytes),
                    mb(pending.reclaim_bytes),
                    pending.source_name,
                    brokkr_core::DEFAULT_RECLAIM_BUDGET / (1024 * 1024),
                ))
                .size(theme::CAPTION_SIZE)
                // `TEXT_DIM`: see the delete card.
                .color(theme::TEXT_DIM),
                row![
                    answer("Merge", Message::BodyMergeConfirmed, theme::danger_button),
                    answer("Cancel", Message::BodyMergeCancelled, theme::tool_button),
                ]
                .spacing(theme::S3),
            ]
            .spacing(theme::S4)
            .width(Length::Fixed(420.0)),
        )
        .padding(theme::S5)
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// "This body is N loose parts. Here is what pressing Split would leave."
    ///
    /// **The count is the whole card**, and it is why this one is raised
    /// unconditionally where the delete and merge cards are raised on a size.
    /// Nothing in the panel can tell a user whether a body is one shell or four
    /// thousand, so a split that just ran would be an operation whose result is
    /// its own first piece of information -- on a document that now has sixty
    /// new rows in it.
    ///
    /// The second line is the sweep, and it names WHICH rule did it. "The rest
    /// are specks" and "your document has room for nine more rows" send a
    /// reader to completely different remedies, and only the second one can be
    /// answered by tidying up and pressing again.
    fn split_card<'a>(&'a self, pending: &'a super::PendingSplit) -> Element<'a, Message> {
        type ButtonStyle = fn(&iced::Theme, button::Status) -> button::Style;
        let answer = |label: &'static str, message: Message, style: ButtonStyle| {
            button(text(label).size(theme::TEXT_SIZE))
                .padding(Padding {
                    top: theme::S2,
                    bottom: theme::S2,
                    left: theme::S5,
                    right: theme::S5,
                })
                .style(style)
                .on_press(message)
        };

        let plan = &pending.plan;
        let detail = if plan.has_fragments() {
            let why = if plan.capped {
                format!(
                    "the document has room for only {} more bodies out of {}",
                    plan.kept,
                    brokkr_core::MAX_BODIES,
                )
            } else {
                format!("they are all under {:.0} mm³", brokkr_core::SIGNIFICANT_MM3)
            };
            format!(
                "The largest {} become bodies of their own, down to {:.1} mm³. The other {} go \
                 into one \u{201c}{} fragments\u{201d} body, because {why}.",
                plan.kept,
                plan.smallest_kept_mm3(),
                plan.swept(),
                pending.name,
            )
        } else {
            format!(
                "Each one becomes a body of its own, the largest {:.1} mm³ and the smallest \
                 {:.1} mm³.",
                plan.parts.first().map_or(0.0, |part| part.mm3),
                plan.smallest_kept_mm3(),
            )
        };

        let card = container(
            column![
                text(format!("{} is {} loose parts.", pending.name, plan.found()))
                    .size(theme::TEXT_SIZE)
                    .color(theme::TEXT),
                // Both in `TEXT_DIM`: see the delete card. What Split will
                // leave is the whole of what this card is for.
                text(detail).size(theme::CAPTION_SIZE).color(theme::TEXT_DIM),
                text(if plan.bodies() == 1 {
                    "One body replaces it, and one undo puts it back.".to_string()
                } else {
                    format!("{} bodies replace it, and one undo puts it back.", plan.bodies())
                })
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_DIM),
                row![
                    answer("Split", Message::BodySplitConfirmed, theme::danger_button),
                    answer("Cancel", Message::BodySplitCancelled, theme::tool_button),
                ]
                .spacing(theme::S3),
            ]
            .spacing(theme::S4)
            .width(Length::Fixed(420.0)),
        )
        .padding(theme::S5)
        .style(theme::menu_card);

        modal_layer(card)
    }

    /// The surface pattern, which multiplies into whichever brush is selected.
    ///
    /// One control rather than a brush per pattern: Clay plus Scales and
    /// Inflate plus Hair are both useful, and enumerating the product of two
    /// lists is exactly the complexity the brief asks to avoid.
    fn pattern_panel(&self) -> Element<'_, Message> {
        let pattern = self.brush.pattern;

        let kinds =
            PatternKind::ALL.into_iter().fold(column![].spacing(theme::S1), |assembled, kind| {
                let (style, ink) = theme::tool_toggle(kind == pattern.kind);
                assembled.push(
                    button(
                        // A container, because a row lays its children out from
                        // its left edge and a button does not centre `Shrink`
                        // content -- so neither `row` nor `button` alone can put
                        // this pair in the middle of a full-width row.
                        container(
                            row![
                                icon::icon(
                                    icon::IconName::for_pattern(kind),
                                    theme::ICON_CHROME,
                                    ink
                                ),
                                text(kind.label()).size(theme::CAPTION_SIZE),
                            ]
                            .spacing(theme::S2)
                            .align_y(Alignment::Center),
                        )
                        .width(Length::Fill)
                        .align_x(Alignment::Center),
                    )
                    .width(Length::Fill)
                    .style(style)
                    .on_press(Message::PatternChanged(kind)),
                )
            });

        // The size and depth sliders only mean anything once a pattern is
        // chosen, so they are hidden rather than shown greyed: an empty row is
        // less to read than a disabled one.
        let settings: Element<'_, Message> = if pattern.kind == PatternKind::None {
            text("carve a pattern in with ctrl")
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE)
                .into()
        } else {
            column![
                text(format!("Feature size  {:.2} mm", pattern.scale_mm))
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_DIM),
                // The lower bound follows the voxel size: a feature finer
                // than a few voxels cannot be represented, and offering it
                // would only produce a model the exporter then refuses.
                slider(
                    (self.doc.voxel_size() * brokkr_core::MIN_SCALE_VOXELS)
                        ..=brokkr_core::MAX_SCALE_MM,
                    pattern.scale_mm.clamp(
                        self.doc.voxel_size() * brokkr_core::MIN_SCALE_VOXELS,
                        brokkr_core::MAX_SCALE_MM
                    ),
                    Message::PatternScaleChanged
                )
                .step(0.05_f32),
                text(format!("Depth  {:.2}", pattern.depth))
                    .size(theme::CAPTION_SIZE)
                    .color(theme::TEXT_DIM),
                slider(0.0..=1.0, pattern.depth, Message::PatternDepthChanged).step(0.02_f32),
                text(if pattern.kind.follows_the_stroke() {
                    "combs along the drag"
                } else {
                    "fixed in world space, so strokes reinforce"
                })
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE),
            ]
            .spacing(theme::S1)
            .into()
        };

        column![kinds, settings].spacing(theme::S2).into()
    }

    /// Resolution controls.
    ///
    /// Halving and doubling rather than a free slider: the voxel size sets
    /// memory by its inverse cube, so a dragged slider would walk a model
    /// straight past what the mesh pool holds. Two steps make the cost of each
    /// one obvious.
    fn detail_panel(&self) -> Element<'_, Message> {
        let finer = self.doc.voxel_size() / 2.0;
        let coarser = self.doc.voxel_size() * 2.0;

        column![
            text(format!("Voxel  {:.3} mm", self.doc.voxel_size()))
                .size(theme::TEXT_SIZE_SMALL)
                .color(theme::TEXT_DIM),
            row![
                button(text("finer").size(theme::TEXT_SIZE_SMALL))
                    .style(theme::tool_button)
                    .on_press_maybe((finer >= FINEST_VOXEL_MM).then_some(Message::Resample(finer))),
                button(text("coarser").size(theme::TEXT_SIZE_SMALL))
                    .style(theme::tool_button)
                    .on_press_maybe(
                        (coarser <= COARSEST_VOXEL_MM).then_some(Message::Resample(coarser))
                    ),
            ]
            .spacing(theme::S2),
            text("Print size").size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_DIM),
            row![
                text_input("longest mm", &self.working_size_field)
                    .on_input(Message::WorkingSizeTyped)
                    .on_submit(Message::WorkingSizeCommitted)
                    .size(theme::TEXT_SIZE_SMALL),
                button(text("set").size(theme::TEXT_SIZE_SMALL))
                    .style(theme::tool_button)
                    .on_press(Message::WorkingSizeCommitted),
            ]
            .spacing(theme::S2),
            // Scaling is free and changes no voxel, so the only honest thing to
            // show beside it is what the current resolution MEANS at that size.
            // Without this the field reads as a detail control, which it is not.
            text(&self.detail_advice).size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_DIM),
        ]
        .spacing(theme::S2)
        .into()
    }

    /// The four falloff curves, the live one lit.
    fn falloff_row(&self) -> Element<'_, Message> {
        column![
            text("Falloff").size(theme::TEXT_SIZE_SMALL).color(theme::TEXT_DIM),
            FalloffCurve::ALL.into_iter().fold(row![].spacing(theme::S1), |assembled, curve| {
                assembled.push(
                    button(text(curve.label()).size(theme::CAPTION_SIZE))
                        .width(Length::Fill)
                        .style(if curve == self.brush.falloff {
                            theme::tool_button_active
                        } else {
                            theme::tool_button
                        })
                        .on_press(Message::FalloffChanged(curve)),
                )
            }),
        ]
        .spacing(theme::S2)
        .into()
    }

    /// Which filament the paint brush lays down: one swatch per slot, the live
    /// one lit the way the tool strip lights its brush.
    ///
    /// Lives in the brush block and not in FILAMENT below, because it is
    /// consulted while sculpting and FILAMENT is consulted while exporting.
    fn filament_picker(&self) -> Element<'_, Message> {
        let swatches = self.palette.slots.iter().enumerate().fold(
            row![].spacing(theme::S1),
            |assembled, (index, slot)| {
                let number = (index + 1).min(usize::from(u8::MAX)) as u8;
                let live = number == self.paint_slot;
                let (style, _) = theme::tool_toggle(live);
                assembled.push(
                    button(
                        row![
                            container(text(""))
                                .width(12)
                                .height(12)
                                .style(theme::swatch(slot.swatch())),
                            text(format!("{number}")).size(theme::CAPTION_SIZE),
                        ]
                        .spacing(theme::S1)
                        .align_y(Alignment::Center),
                    )
                    .style(style)
                    .on_press(Message::PaintSlotChanged(number)),
                )
            },
        );
        let chosen = self
            .palette
            .slots
            .get(usize::from(self.paint_slot).saturating_sub(1))
            .map(|slot| slot.name.as_str())
            .unwrap_or("no such slot");
        column![
            text(format!("Filament  {}. {chosen}", self.paint_slot))
                .size(theme::TEXT_SIZE_SMALL)
                .color(theme::TEXT_DIM),
            swatches,
        ]
        .spacing(theme::S2)
        .into()
    }

    /// The filament loaded in each slot, and a way to ask the printer.
    ///
    /// **This is what the sculpt's slot numbers MEAN**, which is why it sits
    /// directly above EXPORT: it is read at the moment somebody sends a model
    /// to a printer, not while they sculpt.
    ///
    /// Read-only for now. A slot is edited by hand in `filaments.conf` or taken
    /// from the machine with the button; there is no colour picker here because
    /// the answer that matters is what is physically loaded, and the printer
    /// knows that better than a mouse does.
    fn filament_panel(&self) -> Element<'_, Message> {
        let rows = self.palette.slots.iter().enumerate().fold(
            column![].spacing(theme::S1),
            |assembled, (index, slot)| {
                assembled.push(
                    row![
                        // A fixed square rather than a Fill: this sits inside a
                        // column that is already sized by the panel, and a Fill
                        // swatch would take the whole row and push the label off.
                        container(text(""))
                            .width(14)
                            .height(14)
                            .style(theme::swatch(slot.swatch())),
                        text(format!("{}. {}", index + 1, slot.name))
                            .size(theme::TEXT_SIZE_SMALL)
                            .color(theme::TEXT),
                        text(slot.material.clone())
                            .size(theme::CAPTION_SIZE)
                            .color(theme::TEXT_MUTE),
                    ]
                    .spacing(theme::S2)
                    .align_y(iced::Alignment::Center),
                )
            },
        );

        column![
            rows,
            button(text("Sync filaments from printer").size(theme::TEXT_SIZE_SMALL))
                .style(theme::tool_button)
                .on_press(Message::PaletteSyncRequested),
            // View state, beside the colours it shows. Off draws every body as
            // bare clay and changes nothing a stroke wrote.
            checkbox(self.show_paint)
                .label("show paint")
                .on_toggle(|_| Message::ShowPaintToggled)
                .text_size(theme::CAPTION_SIZE),
        ]
        .spacing(theme::S2)
        .into()
    }

    /// Export controls, plus what the last attempt did.
    fn export_panel(&self) -> Element<'_, Message> {
        let buttons =
            ExportFormat::ALL.into_iter().fold(row![].spacing(theme::S2), |assembled, format| {
                assembled.push(
                    button(text(format.label()).size(theme::TEXT_SIZE_SMALL))
                        .style(theme::tool_button)
                        .on_press(Message::Export(format)),
                )
            });

        let status: Element<'_, Message> = if self.status.is_empty() {
            text(format!("to {}", Self::export_directory().display()))
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE)
                .into()
        } else {
            text(self.status.clone())
                .size(theme::CAPTION_SIZE)
                .color(
                    if self.status.contains("not exported") || self.status.contains("could not") {
                        theme::ERROR
                    } else {
                        theme::OK
                    },
                )
                .into()
        };

        column![buttons, status].spacing(theme::S2).into()
    }

    /// Pen controls, plus enough of a live readout that a user can tell whether
    /// their tablet is being seen at all.
    ///
    /// Without this, a tablet that is connected but unreadable looks exactly
    /// like a mouse: strokes work, they just never vary. The device name, the
    /// device's own pressure range and a live peak turn that into something
    /// answerable in a few seconds.
    fn pen_panel(&self) -> Element<'_, Message> {
        let devices = self.tablet.devices();
        let diagnosis = self.tablet.diagnosis();
        let status: Element<'_, Message> = match devices.first() {
            Some(device) => {
                let mut lines = column![
                    text(device.name.clone()).size(theme::CAPTION_SIZE).color(theme::OK),
                    text(format!("{} levels", device.pressure_max))
                        .size(theme::CAPTION_SIZE)
                        .color(theme::TEXT_MUTE),
                ]
                .spacing(1);
                // **A named device over a silent pipe is the one state this
                // panel must not leave unsaid.** The name and the level count
                // come from the descriptor and are true whether or not a
                // report ever arrives; "found, nothing received" and "the
                // pipe failed" are what tell a user whose pen does nothing
                // where to look. Reading, the two lines above are the whole
                // story and this adds nothing.
                if diagnosis != Diagnosis::Listening {
                    lines = lines.push(
                        text(self.tablet.describe()).size(theme::CAPTION_SIZE).color(theme::WARN),
                    );
                }
                lines.into()
            }
            None => text(self.tablet.describe())
                .size(theme::CAPTION_SIZE)
                .color(match diagnosis {
                    Diagnosis::PermissionDenied | Diagnosis::PipeFailed => theme::WARN,
                    _ => theme::TEXT_MUTE,
                })
                .into(),
        };

        let pen = self.tablet.state();
        let live = if pen.in_proximity {
            format!(
                "{} {:.2}  peak {:.2}\ntilt {:+.2} {:+.2}",
                if pen.eraser { "eraser" } else { "tip   " },
                pen.pressure,
                self.tablet.peak(),
                pen.tilt.x,
                pen.tilt.y
            )
        } else {
            format!("pen away   peak {:.2}", self.tablet.peak())
        };

        let capabilities = devices.first().map(|device| {
            let mut parts = Vec::new();
            if device.has_tilt {
                parts.push("tilt");
            }
            if device.has_eraser {
                parts.push("eraser");
            }
            if parts.is_empty() { "pressure only".to_string() } else { parts.join(", ") }
        });

        column![
            status,
            checkbox(self.pressure_enabled)
                .label("Pressure")
                .on_toggle(Message::PressureToggled)
                .text_size(theme::TEXT_SIZE_SMALL),
            text(format!("Curve  {:.2}", self.pressure_curve))
                .size(theme::TEXT_SIZE_SMALL)
                .color(theme::TEXT_DIM),
            slider(0.30..=3.00, self.pressure_curve, Message::PressureCurveChanged).step(0.05_f32),
            checkbox(self.tilt_enabled)
                .label("Tilt steers stroke")
                .on_toggle(Message::TiltToggled)
                .text_size(theme::TEXT_SIZE_SMALL),
            text(capabilities.unwrap_or_default())
                .size(theme::CAPTION_SIZE)
                .color(theme::TEXT_MUTE),
            row![
                text(live).size(theme::CAPTION_SIZE).font(theme::MONO).color(theme::TEXT_DIM),
                button(text("reset").size(theme::CAPTION_SIZE))
                    .style(theme::tool_button)
                    .on_press(Message::ResetPressurePeak),
            ]
            .spacing(theme::S2)
            .align_y(Alignment::Center),
        ]
        .spacing(theme::S2)
        .into()
    }
}

/// How tall an article thumbnail is drawn on its card, in logical pixels.
///
/// The picture spans the card's whole width, so only the height is fixed here;
/// `ContentFit::Cover` crops to fill it whatever the source aspect is.
///
/// **Sized down from 16:9 so four cards and the key strip fit a 768-high
/// window**, which is the size `tool_strip`'s header records as the one that
/// must keep working. At 170 the card ran about eighty pixels past the bottom
/// of the window and took the Close button with it -- seen on screen, not in a
/// test, because nothing in the suite lays this out.
const CARD_THUMB_PX: f32 = 120.0;

/// How tall the article grid may be before it scrolls, in logical pixels.
///
/// Two rows of cards at [`CARD_THUMB_PX`] come to about this. It is a bound
/// rather than a fit: a summary that wraps to a third line, or a fifth article
/// if [`crate::articles::MAX_SHOWN`] ever grows, scrolls instead of pushing the
/// footer off the screen. The page this mirrors scrolls its article column too.
const GRID_HEIGHT_PX: f32 = 440.0;

/// How wide the welcome screen's heading has to be given for its two buttons
/// to sit beside its words, in logical pixels. Given less, they go underneath.
///
/// **About where the title would start to wrap beside them.** In the face this
/// was measured in, the Noto Sans a machine without Inter falls back to, the
/// title is 237 pixels and the two buttons with the gaps 251, so 488. Narrower
/// than that the row has to break the title to keep the buttons beside it,
/// and with the buttons underneath the title has its one line down to 237.
///
/// It is a threshold and not a measurement because the widget that chooses is
/// handed a width and nothing to measure text with, and the margin is what
/// makes that safe. The row only draws one thing over another once the words
/// have less than their longest word, about 121 pixels, which is a heading
/// 372 wide. A face would have to be more than a third wider than this one
/// for a heading of 500 to get there.
///
/// On screen, in the launch window: the heading is 692 wide at 100% and about
/// 540 at 125%, a row both times and laid out as it always was; from 150%,
/// where it is about 400, the buttons are underneath.
const HEADING_ROW_PX: f32 = 500.0;

/// How many article cards sit side by side.
const GRID_COLUMNS: usize = 2;

/// How big the avatar is drawn in the account row, in logical pixels.
///
/// Smaller than the 64 asked of the server, which is deliberate: the row is
/// one line of text tall, and a picture with pixels to spare stays sharp on a
/// HiDPI output instead of being upscaled.
const AVATAR_ROW_PX: f32 = 28.0;

/// Cut a path down so it cannot push a column wider than it was given.
///
/// **iced has no ellipsis and a `Length::Fixed` column does not clip its
/// children**, so a long path is not merely ugly -- it grows the row and shoves
/// the column beside it off its own layout. Observed on the welcome screen with
/// a recent file under `/mnt/.../Meshy_AI_Dragonstone_Carver_08232143232…`,
/// which ran straight through the keys listed next to it.
///
/// The TAIL is kept, because that is the informative end of a path: the leaf
/// directory says which project, and the root says only that it is on a disk.
///
/// The title bar cuts the document's name with this as well, where the tail is
/// the right end to keep for a second reason: it carries the extension and the
/// star that says there are unsaved changes.
fn shorten(text: &str) -> String {
    /// Roughly what fits in the recent column at `TEXT_SIZE_SMALL`.
    const MAX_CHARS: usize = 34;
    let count = text.chars().count();
    if count <= MAX_CHARS {
        return text.to_string();
    }
    let tail: String = text.chars().skip(count - (MAX_CHARS - 1)).collect();
    format!("…{tail}")
}

/// Centre a modal card on a layer that dims the application and swallows the
/// presses that would otherwise reach it.
///
/// # The dimming was never the part that made it modal
///
/// Every one of the three cards used to build this shape itself, with a
/// comment saying the scrim "swallows presses". It did not. `theme::scrim` is
/// a `container` *style*, and `container::update`
/// (`iced_widget-0.14.2/src/container.rs:298`) forwards the event to its child
/// and returns — it never calls `shell.capture_event`, so a press over the
/// dimmed area travelled straight on to the shader widget underneath and
/// sculpted the model the card was asking about. `iced::widget::opaque` is the
/// piece that was missing: it captures mouse presses inside its bounds
/// (`helpers.rs:577`), and `Stack::update` walks its children topmost-first and
/// stops at the first capture (`stack.rs:249-264`), so the layers below never
/// see it.
///
/// This is a legal capture under the rule the viewport is written to: **only
/// bounds-checked events may capture**. `opaque` captures presses only, only
/// when the cursor is over it — never a move and never a release, so a drag
/// that started before the card appeared still ends properly.
///
/// The window's resize strips are stacked *above* the card in `view`, so they
/// keep working: reverse traversal reaches them first.
///
/// # A card taller than the window scrolls
///
/// Every card is a column, and a column that does not fit gives its children
/// the height still unspent in index order, so the ones that go without are
/// the last: the welcome screen's Close button and both of its ticks, and the
/// bug report's Send, Copy and Cancel. That second one is a trap and not an
/// inconvenience, because Escape deliberately does not dismiss the bug report.
/// A short window is all it takes, and a larger interface scale makes every
/// window shorter. So the card sits in [`scroll_to_fit`], and what does not
/// fit is reached by scrolling to it.
///
/// **The container between the scrollable and the card is what keeps the card
/// centred, and it has to fill.** A scrollable takes its width from its
/// content when the content fills (`iced_widget-0.14.2/src/scrollable.rs:
/// 118-130`) and then lays that content out at its own origin, with nowhere to
/// say "in the middle". The welcome card fills up to a maximum width, so put
/// straight into the scrollable it would stretch the scrollable across the
/// window and then sit flush against its left edge. The filling container
/// takes the stretch instead and centres whatever card it is given, which is
/// what `align_x` on the scrim used to do.
///
/// That container must fill and never shrink to the card. A shrinking
/// container compresses a child that fills
/// (`iced_core-0.14.0/src/layout/limits.rs:55-59`, `:160-165`), and the welcome
/// card would collapse to the natural width of its contents. The scrollable is
/// therefore as wide as the window, and its bar, when there is one, is at the
/// window's edge and not the card's.
///
/// Vertically the scrollable is only ever as tall as the card or the window,
/// whichever is less, so the scrim still centres a card that fits exactly
/// where it always was.
fn modal_layer<'a>(card: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    opaque(
        container(scroll_to_fit(container(card).width(Length::Fill).align_x(Alignment::Center)))
            .width(Length::Fill)
            .height(Length::Fill)
            .align_y(Alignment::Center)
            .style(theme::scrim),
    )
}

/// Let content scroll when it is taller than the room it is given, and cost
/// nothing when it is not.
///
/// The one way every card and menu that can outgrow its window is made to
/// scroll, so they all behave alike: the modal cards, the two menus that drop
/// from the title bar and the tool's own menu at the cursor. The bug report's
/// preview of what it sends is the one box of a fixed height that uses it, for
/// the embedded bar described next.
///
/// **The bar is embedded, which is what `spacing` asks for, and that is why
/// this is safe to wrap around things that nearly always fit.** A floating bar
/// is drawn over the content's right-hand ten pixels. An embedded one is given
/// room beside the content instead, and only while the content overflows
/// (`iced_widget-0.14.2/src/scrollable.rs:475-535`): content that fits is laid
/// out at the full width, exactly as it was before it was wrapped.
///
/// The wheel is the other thing a wrapper could have taken, and does not. A
/// scrollable captures a wheel event only when it actually scrolled
/// (`scrollable.rs:880-898`), so content that fits never keeps the wheel for
/// itself.
///
/// Whether the wheel then reaches the camera is not decided here. It is
/// decided by what the scrollable sits in, because a layer of a stack that
/// answers for the pointer hides it from every layer underneath
/// (`stack.rs:266-273`):
///
/// * the tool's own menu lets the wheel through over a caption or a gap, and
///   not over one of its buttons, which answer for the pointer themselves;
/// * the two menus that drop from the title bar and every modal card are
///   `opaque`, which answers over the whole of its box
///   (`helpers.rs:686-705`). Over those the wheel goes nowhere unless the
///   content scrolls.
fn scroll_to_fit<'a>(
    content: impl Into<Element<'a, Message>>,
) -> iced::widget::Scrollable<'a, Message> {
    scrollable(content).spacing(theme::S1)
}

#[cfg(test)]
mod tests {
    use super::*;

    use iced::advanced::Layout;
    use iced::advanced::layout::{Limits, Node};
    use iced::advanced::renderer::Headless;
    use iced::advanced::widget::{self, Operation, Tree};
    use iced::{Rectangle, Size, Vector};

    use crate::message::{PointerButton, PointerEvent};

    fn app() -> Brokkr {
        Brokkr::with_tablet(crate::tablet::Tablet::inert())
    }

    fn update(app: &mut Brokkr, message: Message) {
        drop(app.update(message));
    }

    /// A renderer with no window and no GPU behind it.
    ///
    /// iced's software renderer, asked for by name so that the GPU one is
    /// never tried (`iced_renderer-0.14.0/src/fallback.rs:685-699`,
    /// `iced_wgpu-0.14.0/src/lib.rs:918-920`). Text is measured by code the
    /// two renderers share, and in the font the window asks for: `main` hands
    /// iced `theme::FONT` as its default, and so does this. With the
    /// toolkit's own default instead, the two resolved to different faces on
    /// a machine that has no Inter -- Open Sans here and the first fallback
    /// in the window -- and every wrap in these tests was measured in a face
    /// the application never draws with. It needs neither a display nor a
    /// GPU from the machine the suite runs on.
    ///
    /// **Almost nothing here draws.** These tests say where things are and
    /// what a press reaches, and a layout is only as wide as the fonts on the
    /// machine that made it. So a number asserted below comes from a token, a
    /// fixed size or the box the layout itself gave a neighbour, and never from
    /// the width of a word or from how many lines a label took: a machine with
    /// no text font at all measures every glyph as a blank an em wide, and a
    /// label that is one line everywhere else wraps to two there.
    ///
    /// The exceptions are the few that say what colour a line of text is, and
    /// they go through [`drawn`] and [`assert_drawn_in`], which say why they
    /// can be trusted on any font and why they cannot run on a machine with
    /// none.
    fn renderer() -> iced::Renderer {
        pollster::block_on(<iced::Renderer as Headless>::new(
            theme::FONT,
            iced::Pixels(theme::TEXT_SIZE),
            Some("tiny-skia"),
        ))
        .expect("the software renderer needs no adapter")
    }

    /// Everything a laid-out tree says about itself that these tests read:
    /// each run of text with the box it was given, and each scrollable with
    /// its own box, the box of what is inside it and how far it is scrolled.
    ///
    /// Gathered by walking the tree with an `Operation`, which is the one way
    /// iced lets anything outside a widget ask where it ended up. The text is
    /// the handle: a button is found by its label, so a test names the thing a
    /// user would name and does not count children to reach it.
    #[derive(Default)]
    struct Found {
        texts: Vec<(String, Rectangle)>,
        scrollables: Vec<(Rectangle, Rectangle)>,
        /// How far each of `scrollables` is scrolled, in the same order.
        scrolled: Vec<Vector>,
    }

    impl Operation for Found {
        fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
            operate(self);
        }

        fn text(&mut self, _id: Option<&widget::Id>, bounds: Rectangle, text: &str) {
            self.texts.push((text.to_string(), bounds));
        }

        fn scrollable(
            &mut self,
            _id: Option<&widget::Id>,
            bounds: Rectangle,
            content_bounds: Rectangle,
            translation: Vector,
            _state: &mut dyn widget::operation::Scrollable,
        ) {
            self.scrollables.push((bounds, content_bounds));
            self.scrolled.push(translation);
        }
    }

    impl Found {
        /// The box of the one run of text that reads exactly `label`.
        fn text(&self, label: &str) -> Rectangle {
            let matches: Vec<Rectangle> = self
                .texts
                .iter()
                .filter(|(text, _)| text == label)
                .map(|(_, bounds)| *bounds)
                .collect();
            assert_eq!(matches.len(), 1, "{label:?} is drawn {} times", matches.len());
            matches[0]
        }

        /// The scrollable whose content holds `inside`, and is `width` wide.
        fn scrollable_around(&self, inside: Rectangle, width: f32) -> (Rectangle, Rectangle) {
            let holds = |content: &Rectangle| {
                content.x <= inside.x
                    && content.y <= inside.y
                    && inside.x + inside.width <= content.x + content.width + 0.01
                    && inside.y + inside.height <= content.y + content.height + 0.01
            };
            let matches: Vec<(Rectangle, Rectangle)> = self
                .scrollables
                .iter()
                .filter(|(bounds, content)| (bounds.width - width).abs() < 0.01 && holds(content))
                .copied()
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "{} scrollables {width} wide hold {inside:?}: {:?}",
                matches.len(),
                self.scrollables
            );
            matches[0]
        }

        /// How far down that same scrollable is scrolled.
        fn scrolled_around(&self, inside: Rectangle, width: f32) -> f32 {
            let found = self.scrollable_around(inside, width);
            let at = self
                .scrollables
                .iter()
                .position(|each| *each == found)
                .expect("it was found a moment ago");
            self.scrolled[at].y
        }
    }

    /// Lay an element out in a window of `window` layout pixels, and hand back
    /// the layout with everything [`Found`] in it.
    fn laid_out(element: &mut Element<'_, Message>, window: Size) -> (Node, Found) {
        let mut tree = Tree::new(&*element);
        laid_out_through(&mut tree, element, window)
    }

    /// The same, through a tree that is already there, reconciled with the
    /// element first.
    ///
    /// **This is what the window does between one update and the next**: it
    /// keeps the tree and diffs the new view into it
    /// (`iced_runtime-0.14.0/src/user_interface.rs:100-101`), and that is how
    /// a widget's state outlives the view that made it. A test that builds a
    /// fresh tree for every view can never see state carried from one to the
    /// next, whether it should have been or not.
    fn laid_out_through(
        tree: &mut Tree,
        element: &mut Element<'_, Message>,
        window: Size,
    ) -> (Node, Found) {
        let renderer = renderer();
        tree.diff(&*element);
        let node =
            element.as_widget_mut().layout(tree, &renderer, &Limits::new(Size::ZERO, window));
        let mut found = Found::default();
        element.as_widget_mut().operate(tree, Layout::new(&node), &renderer, &mut found);
        (node, found)
    }

    /// Send mouse events to an element laid out in `window`, one after
    /// another through one widget tree, and return what each published and
    /// whether each was captured.
    ///
    /// One tree for the whole sequence, because a button only fires on a
    /// release that follows its own press.
    fn sent(
        element: &mut Element<'_, Message>,
        window: Size,
        events: &[(iced::mouse::Event, iced::Point)],
    ) -> Vec<(Vec<Message>, bool)> {
        let renderer = renderer();
        let mut tree = Tree::new(&*element);
        let node =
            element.as_widget_mut().layout(&mut tree, &renderer, &Limits::new(Size::ZERO, window));
        events
            .iter()
            .map(|(event, at)| {
                let mut published = Vec::new();
                let mut shell = iced::advanced::Shell::new(&mut published);
                element.as_widget_mut().update(
                    &mut tree,
                    &iced::Event::Mouse(*event),
                    Layout::new(&node),
                    iced::mouse::Cursor::Available(*at),
                    &renderer,
                    &mut iced::advanced::clipboard::Null,
                    &mut shell,
                    &Rectangle::with_size(window),
                );
                let captured = shell.is_event_captured();
                (published, captured)
            })
            .collect()
    }

    /// An element as the software renderer draws it, with what [`Found`] says
    /// about its layout.
    struct Drawn {
        found: Found,
        /// RGBA, row by row, one pixel per layout pixel.
        pixels: Vec<u8>,
        width: usize,
        height: usize,
    }

    /// Lay an element out in `window`, give it one redraw with the pointer at
    /// `pointer`, and draw it over `behind`.
    ///
    /// **The redraw is where a button's look comes from.** A button works out
    /// whether it is under the pointer on every event, but only keeps the
    /// answer on a redraw (`iced_widget-0.14.2/src/button.rs:342-360`), and one
    /// that has never had one draws as disabled. So this sends exactly one,
    /// with the pointer where the test puts it, which is what the window does
    /// before every frame.
    fn drawn(
        element: &mut Element<'_, Message>,
        window: Size,
        pointer: Option<iced::Point>,
        behind: iced::Color,
    ) -> Drawn {
        let mut renderer = renderer();
        let mut tree = Tree::new(&*element);
        let node =
            element.as_widget_mut().layout(&mut tree, &renderer, &Limits::new(Size::ZERO, window));
        let cursor =
            pointer.map_or(iced::mouse::Cursor::Unavailable, iced::mouse::Cursor::Available);
        let viewport = Rectangle::with_size(window);

        let mut published = Vec::new();
        let mut shell = iced::advanced::Shell::new(&mut published);
        element.as_widget_mut().update(
            &mut tree,
            &iced::Event::Window(iced::window::Event::RedrawRequested(iced::time::Instant::now())),
            Layout::new(&node),
            cursor,
            &renderer,
            &mut iced::advanced::clipboard::Null,
            &mut shell,
            &viewport,
        );

        let mut found = Found::default();
        element.as_widget_mut().operate(&mut tree, Layout::new(&node), &renderer, &mut found);
        element.as_widget().draw(
            &tree,
            &mut renderer,
            &theme::theme(),
            &iced::advanced::renderer::Style { text_color: theme::TEXT },
            Layout::new(&node),
            cursor,
            &viewport,
        );
        let (width, height) = (window.width as u32, window.height as u32);
        let pixels = renderer.screenshot(iced::Size::new(width, height), 1.0, behind);
        assert_eq!(pixels.len(), width as usize * height as usize * 4, "not one pixel per point");
        Drawn { found, pixels, width: width as usize, height: height as usize }
    }

    impl Drawn {
        /// Every pixel any part of `area` falls on, as RGB.
        fn within(&self, area: Rectangle) -> Vec<[i64; 3]> {
            let left = area.x.floor().max(0.0) as usize;
            let top = area.y.floor().max(0.0) as usize;
            let right = ((area.x + area.width).ceil() as usize).min(self.width);
            let bottom = ((area.y + area.height).ceil() as usize).min(self.height);
            (top..bottom)
                .flat_map(|y| (left..right).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let at = (y * self.width + x) * 4;
                    let channel = |offset: usize| i64::from(self.pixels[at + offset]);
                    [channel(0), channel(1), channel(2)]
                })
                .collect()
        }

        /// The colour most of `area` is, which in a box around a line of text
        /// is the surface the text sits on: glyphs cover a small part of it.
        fn surface(&self, area: Rectangle) -> [i64; 3] {
            let mut counts = std::collections::HashMap::new();
            for pixel in self.within(area) {
                *counts.entry(pixel).or_insert(0_usize) += 1;
            }
            counts.into_iter().max_by_key(|(_, count)| *count).expect("an empty area").0
        }

        /// How much lighter than its surface `area` is, summed over every
        /// pixel and all three channels.
        fn ink(&self, area: Rectangle) -> i64 {
            let surface = self.surface(area);
            self.within(area)
                .into_iter()
                .map(|pixel| (0..3).map(|c| pixel[c] - surface[c]).sum::<i64>())
                .sum()
        }
    }

    /// Assert that the line of text whose words start with `starts` is drawn
    /// in `colour`, in `drawn`.
    ///
    /// # By A/B, against the same words drawn in that colour on purpose
    ///
    /// Reading a pixel and comparing it to the token would not work: a stem at
    /// ten pixels is rarely a whole pixel wide, so no pixel of a line of text
    /// is the colour it was drawn in, and how close any comes depends on the
    /// font. So this draws the same words a second time, in the same font and
    /// size, in the same box and over the same surface, in `colour`, and
    /// compares how much ink the two put down. The software renderer makes a
    /// glyph's coverage its alpha and blends that straight over what is under
    /// it (`iced_tiny_skia-0.14.0/src/text.rs:289-305`, drawn at `:223`), so
    /// two runs of the same glyphs in the same place differ by colour alone,
    /// pixel for pixel, and their ink is in the ratio of their colours' rise
    /// above the surface. That makes the number asserted a fraction worked out
    /// from the tokens -- `TEXT_MUTE` drawn where `TEXT_DIM` was meant comes to
    /// about 0.64 -- and the same on any font.
    ///
    /// **On none it cannot run, and says so.** A machine with no text font
    /// draws no glyphs, and both runs put down no ink at all. That fails
    /// rather than passing, with a message that names the cause.
    ///
    /// `clip` is the visible part of the line, when it is in a scrollable that
    /// shows only some of it.
    fn assert_drawn_in(
        drawn: &Drawn,
        starts: &str,
        style: (iced::Font, f32),
        colour: iced::Color,
        clip: Option<Rectangle>,
    ) {
        let (font, size) = style;
        let matches: Vec<&(String, Rectangle)> =
            drawn.found.texts.iter().filter(|(words, _)| words.starts_with(starts)).collect();
        assert_eq!(matches.len(), 1, "{starts:?} is drawn {} times", matches.len());
        let (words, bounds) = matches[0].clone();
        let area =
            clip.map_or(Some(bounds), |clip| bounds.intersection(&clip)).unwrap_or_else(|| {
                panic!("{starts:?} at {bounds:?} is not inside the area it is clipped to")
            });
        let surface = drawn.surface(area);
        let behind = iced::Color::from_rgb8(surface[0] as u8, surface[1] as u8, surface[2] as u8);

        // Tall enough for the whole of the line even where `drawn` showed
        // only part of it, so the two are wrapped and placed identically.
        let window = Size::new(
            drawn.width as f32,
            (drawn.height as f32).max((bounds.y + bounds.height).ceil() + 1.0),
        );
        let mut reference: Element<'_, Message> = container(
            text(words.clone())
                .font(font)
                .size(size)
                .color(colour)
                .width(bounds.width)
                .height(bounds.height),
        )
        .padding(Padding { left: bounds.x, top: bounds.y, ..Padding::ZERO })
        .into();
        let reference = self::drawn(&mut reference, window, None, behind);
        let placed = reference.found.texts.iter().find(|(each, _)| *each == words).map(|f| f.1);
        assert_eq!(placed, Some(bounds), "the reference for {starts:?} was not laid out alike");

        let (actual, wanted) = (drawn.ink(area), reference.ink(area));
        assert!(
            wanted > 0,
            "{starts:?} put down no ink in {colour:?}: this machine has no font to draw it in, \
             and this test cannot run without one"
        );
        let fraction = actual as f64 / wanted as f64;
        assert!(
            (fraction - 1.0).abs() < 0.03,
            "{starts:?} is drawn at {fraction:.3} of the ink {colour:?} puts down on {behind:?}"
        );
    }

    const PRESS: iced::mouse::Event = iced::mouse::Event::ButtonPressed(iced::mouse::Button::Left);
    const RELEASE: iced::mouse::Event =
        iced::mouse::Event::ButtonReleased(iced::mouse::Button::Left);

    fn centre(of: Rectangle) -> iced::Point {
        iced::Point::new(of.x + of.width / 2.0, of.y + of.height / 2.0)
    }

    /// The window the whole scale was bounded against: a 1366x768 laptop at
    /// the largest step, which is 683x384 layout pixels.
    const SMALL: Size = Size { width: 683.0, height: 384.0 };

    /// One line of text at a size, as iced measures it: the size times the
    /// default line height of 1.3.
    fn line(size: f32) -> f32 {
        size * 1.3
    }

    fn close_to(a: f32, b: f32) -> bool {
        (a - b).abs() < 0.01
    }

    /// Whether a label was given at least one whole line at its size.
    ///
    /// **This is what "not squeezed" looks like in a layout.** A column that
    /// does not fit hands its last children whatever height is left, which is
    /// none, and a label laid out in no height has a box with no height. At
    /// least, and not exactly, because a label may honestly wrap to a second
    /// line under a wider font than this machine's.
    fn has_a_whole_line(label: Rectangle, size: f32) -> bool {
        label.height >= line(size) - 0.01
    }

    /// **Minimise, maximise and close keep their size and their place whatever
    /// the file is called**, and the bar they sit in stays a bar.
    ///
    /// The three controls were the last children of one flat row, behind a
    /// name drawn whole and a status that wrapped without limit. A row gives
    /// its shrink-sized children the width still unspent in index order, so a
    /// name long enough left them none, and on an undecorated window that is
    /// no way to close it. Laid out that way with the name and the status
    /// below, in a window 683 wide, the bar came to 360 pixels tall and Close
    /// to 10.7 wide; at 512 wide minimise was 6.3 wide and the other two had
    /// no width at all.
    ///
    /// The positions are written out from the bar's own tokens -- eight pixels
    /// of padding on the right, a 14 pixel icon with seven either side, twelve
    /// between buttons -- and are the same with a sixty-character name in a
    /// narrow window as with `untitled` in a wide one, measured from the right
    /// edge. That the two agree is the whole claim. None of it depends on how
    /// wide this machine's fonts are: the controls are measured before any
    /// text is.
    #[test]
    fn a_long_name_cannot_take_the_window_controls_off_the_title_bar() {
        fn controls(app: &Brokkr, width: f32) -> (Vec<(f32, f32)>, f32) {
            let mut header = app.header();
            let (node, _) = laid_out(&mut header, Size::new(width, 768.0));
            // The bar is the header's one child, and the controls are the last
            // three of the bar's four.
            let bar = Layout::new(&node).child(0);
            let boxes: Vec<Rectangle> = bar.children().map(|child| child.bounds()).collect();
            assert_eq!(boxes.len(), 4, "the bar is not one group and three controls");
            let from_the_right =
                boxes[1..].iter().map(|b| (width - b.x, b.width)).collect::<Vec<_>>();
            (from_the_right, node.size().height)
        }
        let expected = vec![(116.0, 28.0), (76.0, 28.0), (36.0, 28.0)];

        let mut app = app();
        let (plain, plain_height) = controls(&app, 1024.0);
        assert_eq!(plain, expected, "the controls are not where the bar's tokens put them");

        app.project_path = Some(crate::paths::absolute(
            "models/a-dragon-with-a-name-long-enough-to-run-past-the-bar-v12.brokkr",
        ));
        app.unsaved = true;
        assert!(app.document_name().chars().count() >= 60, "the fixture's name is not long");
        for width in [1024.0, 512.0, 360.0] {
            let (long, height) = controls(&app, width);
            assert_eq!(long, expected, "a long name moved or squeezed a control at {width} wide");
            assert!(
                close_to(height, plain_height),
                "a long name made the bar {height} tall at {width} wide, not {plain_height}"
            );
        }

        // The name as it is drawn: cut to 34 characters, the tail kept, with
        // the star that says there is unsaved work still on the end. A name
        // kept whole on its one line and clipped would satisfy everything
        // above, and would take nearly twice the width out of what is left
        // for the status.
        {
            let mut header = app.header();
            let (_, found) = laid_out(&mut header, Size::new(1024.0, 768.0));
            // Exactly one run of text reads this, or `text` would panic.
            let _ = found.text("…h-to-run-past-the-bar-v12.brokkr*");
            assert!(
                !found.texts.iter().any(|(text, _)| text.contains("a-dragon-with")),
                "the name is drawn whole: {:?}",
                found.texts
            );
        }

        // And the status, which wraps: however much there is to say, it moves
        // no control and the bar is no taller for it.
        //
        // At 1024 the status has room to wrap and so has something to be cut
        // off. At 512, beside this name, it has no width at all -- see
        // `header` for why that is left -- and the bar is the same height
        // there without the cap doing anything. That the status does come to
        // its two lines, and what they are fitted into, is the next test's.
        app.status = "could not relaunch after the update, and here is why at length. ".repeat(40);
        for width in [1024.0, 512.0] {
            let (long, height) = controls(&app, width);
            assert_eq!(long, expected, "a long status moved or squeezed a control at {width}");
            assert!(
                close_to(height, plain_height),
                "a long status made the bar {height} tall at {width} wide, not {plain_height}"
            );
        }
    }

    /// **A status that wraps leaves the bar the height it was**, and so leaves
    /// everything under the bar where it was.
    ///
    /// The bar took its height from its tallest child. That is the mark, at
    /// 24 pixels, until the status wraps, and two lines of a caption are 26.
    /// So the bar was two pixels taller for as long as a sentence too long for
    /// one line stood in it, and the tool strip, the viewport and the panel
    /// were all two pixels lower. In a wide window at 100% few sentences are
    /// that long. At 200% on a 1280x720 screen the layout is 640 wide and
    /// most of them are: arming the gizmo there put the bar's lower edge six
    /// device pixels below where the sentence before had left it, and resized
    /// the viewport by as much.
    ///
    /// The first numbers are what the bar has always been with one line in
    /// it, written out from its tokens as the test above writes its own: six
    /// of padding above and below a 24 pixel mark, and a control of 14 with
    /// four either side, centred in that. They are here so that holding the
    /// bar still for two lines cannot be done by moving it for one.
    #[test]
    fn a_status_that_wraps_leaves_the_title_bar_the_height_it_was() {
        /// The header's height, where Close is in it from top to bottom, and
        /// the box the status was given.
        fn bar(app: &Brokkr, width: f32) -> (f32, (f32, f32), Rectangle) {
            let mut header = app.header();
            let (node, found) = laid_out(&mut header, Size::new(width, 768.0));
            let close = Layout::new(&node).child(0).child(3).bounds();
            (node.size().height, (close.y, close.height), found.text(&app.status))
        }

        let mut app = app();
        app.status = "ready".to_string();
        let (plain, close, one_line) = bar(&app, 1024.0);
        assert_eq!(plain, 36.0, "the bar is not the height it has always been");
        assert_eq!(close, (7.0, 22.0), "Close is not where the bar's tokens put it");
        assert!(
            close_to(one_line.height, line(theme::CAPTION_SIZE)),
            "the fixture's short status is not one line: {one_line:?}"
        );
        // One line of a caption is 13, centred on the same line as the mark.
        assert!(
            close_to(one_line.y, 11.5),
            "one line of status is not where it has always been: {one_line:?}"
        );
        // The group the mark is in: the mark is its tallest child while the
        // status is one line, so its box is the mark's from top to bottom.
        {
            let mut header = app.header();
            let (node, _) = laid_out(&mut header, Size::new(1024.0, 768.0));
            let group = Layout::new(&node).child(0).child(0).bounds();
            assert_eq!(
                (group.y, group.height),
                (6.0, 24.0),
                "the mark is not where it has always been"
            );
        }

        // 683 is the window the scale was bounded against, and 640 the one
        // this was seen in.
        app.status = "could not relaunch after the update, and here is why at length. ".repeat(40);
        for width in [1024.0, 683.0, 640.0] {
            let (height, moved, _) = bar(&app, width);
            assert!(
                close_to(height, plain),
                "a status that wraps made the bar {height} tall at {width} wide, not {plain}"
            );
            assert_eq!(moved, close, "a status that wraps moved Close at {width} wide");
        }

        // And it did wrap, to the two lines it is allowed and both of them
        // whole. At 1024 it has the width to, on any machine's fonts.
        let (_, _, wrapped) = bar(&app, 1024.0);
        assert!(
            close_to(wrapped.height, 2.0 * one_line.height),
            "the status was not given two whole lines at 1024 wide, so nothing here wrapped: \
             {wrapped:?}"
        );
    }

    /// **Each falloff label in the tool's menu has the whole width of its
    /// button**, and the four buttons share the row evenly.
    ///
    /// The menu is 210 wide with 12 of padding, so four buttons with a gap of
    /// four between them are 43.5 each, and 40 once the menu scrolls and its
    /// bar takes 14. A button keeps ten pixels either side of its label unless
    /// told otherwise, which left a label 23.5, and a caption that will not
    /// break is drawn past the box it is given and not squeezed into it.
    /// "Smooth" is 36.7 wide in the fallback font of the desktop this was seen
    /// on: it ran through its own button's edge and on into "Linear", at 150%
    /// and at 200% alike, and "Linear" and "Sharp" ran into their own padding.
    ///
    /// Nothing here is the width of a word. What is pinned is what the layout
    /// gave each label: the button's whole width, edge to edge across the
    /// row, with the row's gap between one and the next.
    #[test]
    fn a_falloff_label_in_the_tool_menu_has_its_whole_button() {
        let app = app();
        let mut menu = app.tool_menu(Vec2::ZERO);
        // Tall enough that the menu fits and has no scrollbar to make room
        // for.
        let (_, found) = laid_out(&mut menu, Size::new(1024.0, 1600.0));

        let inside = 210.0 - 2.0 * theme::S4;
        let each = (inside - 3.0 * theme::S1) / 4.0;
        let mut left = theme::S4;
        for curve in FalloffCurve::ALL {
            let label = found.text(curve.label());
            assert!(
                close_to(label.x, left) && close_to(label.width, each),
                "{:?} was given {} from {}, and its button is {each} from {left}",
                curve.label(),
                label.width,
                label.x
            );
            assert!(
                has_a_whole_line(label, theme::CAPTION_SIZE),
                "{:?} was squeezed to a height of {}",
                curve.label(),
                label.height
            );
            left += each + theme::S1;
        }
        assert!(
            close_to(left - theme::S1, 210.0 - theme::S4),
            "the four buttons do not end at the menu's padding"
        );
    }

    /// **The bug report's preview wraps short of its own scrollbar.**
    ///
    /// The preview is the exact payload, in a box 150 high that scrolls, and
    /// it is nearly always taller than that. Its scrollbar floated: iced draws
    /// a floating bar over the right-hand ten pixels of the content, and the
    /// content here is text wrapped to the full width. So the last character
    /// or two of every full line was under the bar, in the one place where
    /// the point is that the user can read exactly what they are sending.
    ///
    /// An embedded bar is given 14 pixels beside the content instead, ten for
    /// itself and four clear, and the text is wrapped to what is left. Before
    /// that the scrollable and its content were the same width to the pixel,
    /// which is the form of this that no font can change.
    #[test]
    fn the_report_preview_wraps_short_of_its_own_scrollbar() {
        let mut app = app();
        update(&mut app, Message::BugReportOpened);
        // Long, because a session that has done nothing has little to attach
        // and the payload of a one-line report fits the box. A real one has
        // the session's trail in it and never does.
        app.bug_report.as_mut().expect("the card opened").description =
            iced::widget::text_editor::Content::with_text(
                &"the text is too small to read\n".repeat(60),
            );
        assert!(app.assemble_report().is_some(), "no description, so no preview");

        // A window the whole card fits in, so that the only scrolling is the
        // preview's own.
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, Size::new(1024.0, 1600.0));
        let payloads: Vec<Rectangle> = found
            .texts
            .iter()
            .filter(|(text, _)| text.starts_with("{\"product\""))
            .map(|(_, bounds)| *bounds)
            .collect();
        assert_eq!(payloads.len(), 1, "the payload is drawn {} times", payloads.len());
        let payload = payloads[0];

        // The preview is the scrollable whose content is the payload and
        // nothing else. The card's own scrollable holds it too, with the rest
        // of the card.
        let previews: Vec<(Rectangle, Rectangle)> =
            found.scrollables.iter().filter(|(_, content)| *content == payload).copied().collect();
        assert_eq!(previews.len(), 1, "{} scrollables hold just the payload", previews.len());
        let (bounds, content) = previews[0];

        assert_eq!(bounds.height, 150.0, "the preview is not its fixed height");
        assert!(
            content.height > bounds.height,
            "the payload is only {} tall, so the preview has no scrollbar",
            content.height
        );
        assert!(
            close_to(bounds.width - content.width, 10.0 + theme::S1),
            "the payload is {} wide in a preview {} wide: the bar has no room of its own",
            content.width,
            bounds.width
        );
        assert!(
            bounds.x + bounds.width <= 1024.0 / 2.0 + 520.0 / 2.0 + 0.01,
            "the preview runs past the card's column: {bounds:?}"
        );
    }

    /// **A card that fits is exactly where it was before cards could scroll**,
    /// and the scale control is in the middle of the welcome screen's first
    /// row.
    ///
    /// The scrollable every card now sits in takes the full width when its
    /// content fills, and lays that content out from its own left edge. The
    /// welcome card fills, so wrapped directly it sat against the left of the
    /// window: 32 pixels out in the launch window and far worse maximised.
    /// The first numbers below are the ones that catches. The fixed-width
    /// card is the control: it never filled, and has to land in the same
    /// centre by the same route.
    #[test]
    fn a_card_that_fits_is_centred_and_the_scale_control_is_centred_in_it() {
        // The card is the scrim's scrollable's container's one child.
        fn card(node: &Node) -> Rectangle {
            Layout::new(node).child(1).child(0).child(0).child(0).bounds()
        }

        let mut app = app();
        app.adopt_import(crate::message::Imported {
            volume: brokkr_core::Volume::new(0.5),
            report: brokkr_core::voxelise::VoxeliseReport::default(),
            source: std::path::PathBuf::from("lying-down.obj"),
            elapsed_ms: 0.0,
            resting_up: Some(brokkr_core::Facing::Back),
        });
        assert!(app.orient_prompt.is_some(), "the fixture raised no card");
        let mut view = app.view();
        let (node, _) = laid_out(&mut view, Size::new(1024.0, 768.0));
        let fixed = card(&node);
        assert_eq!((fixed.x, fixed.width), (302.0, 420.0), "the 420 card is not centred");
        assert!(
            close_to(fixed.y + fixed.height / 2.0, 384.0),
            "the 420 card is not half way down: {fixed:?}"
        );
        drop(view);

        // Tall windows, so that the welcome card fits in both whatever the
        // fonts on this machine make of its text.
        let mut app = self::app();
        app.welcome = true;
        for (width, left) in [(1024.0, 32.0), (2000.0, 520.0)] {
            let mut view = app.view();
            let (node, found) = laid_out(&mut view, Size::new(width, 1600.0));
            let welcome = card(&node);
            assert_eq!(
                (welcome.x, welcome.width),
                (left, 960.0),
                "the welcome card is not centred in a window {width} wide"
            );
            assert!(
                close_to(welcome.y + welcome.height / 2.0, 800.0),
                "the welcome card is not half way down: {welcome:?}"
            );

            // The control: 44, 6, 56, 6, 44, about the card's own centre line.
            let centre = width / 2.0;
            let smaller = found.text("A-");
            let larger = found.text("A+");
            assert_eq!((smaller.x, smaller.width), (centre - 78.0, 44.0), "A- is off centre");
            assert_eq!((larger.x, larger.width), (centre + 34.0, 44.0), "A+ is off centre");
            let readout = found.text("100%");
            assert!(
                close_to(readout.x + readout.width / 2.0, centre),
                "the readout is not between the buttons: {readout:?}"
            );
            // In the card's first row: its padding, and the three pixels the
            // button keeps above its glyph.
            assert!(close_to(larger.y, welcome.y + theme::S5 + 3.0), "A+ is not in the first row");
            assert!(close_to(larger.height, line(theme::TITLE_SIZE)), "A+ is not title sized");
        }
    }

    /// **A card taller than its window scrolls, and its last row is whole.**
    ///
    /// The bug report with a description typed is the tallest of the fixed
    /// cards, and the one that was a trap: its buttons are the column's last
    /// row, a column that does not fit gives its last children nothing, and
    /// Escape does not close this card.
    ///
    /// Three things are pinned. The scrollable is the height of the window
    /// and no more, with more than that inside it. Each of the three buttons
    /// has a whole line of text, where the same card laid out without the
    /// scrollable gave all three a height of nothing. And the card is centred
    /// in what the scrollbar leaves, the bar being 10 wide and 4 clear of the
    /// content at the window's edge.
    #[test]
    fn a_card_taller_than_its_window_scrolls_and_keeps_its_buttons() {
        let mut app = app();
        update(&mut app, Message::BugReportOpened);
        app.bug_report.as_mut().expect("the card opened").description =
            iced::widget::text_editor::Content::with_text("the text is too small to read");
        assert!(app.assemble_report().is_some(), "no description, so no preview and a short card");

        let mut view = app.view();
        let (node, found) = laid_out(&mut view, SMALL);
        let cancel = found.text("Cancel");
        let (bounds, content) = found.scrollable_around(cancel, SMALL.width);
        assert_eq!(
            (bounds.x, bounds.y, bounds.height),
            (0.0, 0.0, SMALL.height),
            "the card's scrollable is not the window, top to bottom"
        );
        assert!(
            content.height > SMALL.height + 20.0,
            "the card is only {} tall, so nothing here scrolled",
            content.height
        );
        for label in ["Send", "Copy", "Cancel"] {
            let button = found.text(label);
            assert!(
                has_a_whole_line(button, theme::TEXT_SIZE),
                "{label} was squeezed to a height of {}",
                button.height
            );
            assert!(
                button.y + button.height <= content.y + content.height,
                "{label} is past the end of what scrolls"
            );
        }

        let card = Layout::new(&node).child(1).child(0).child(0).child(0).bounds();
        let beside_the_bar = SMALL.width - 10.0 - theme::S1;
        assert_eq!(card.width, 520.0 + 2.0 * theme::S5, "the card changed width to fit");
        assert_eq!(card.x, (beside_the_bar - card.width) / 2.0, "the card is not centred");

        // The control: the same card in a window that holds it does not
        // scroll and gives the bar no room.
        let (node, found) = laid_out(&mut view, Size::new(1024.0, 1600.0));
        let (bounds, content) = found.scrollable_around(found.text("Cancel"), 1024.0);
        assert_eq!(bounds.height, content.height, "a card that fits was given a scrollbar");
        let card = Layout::new(&node).child(1).child(0).child(0).child(0).bounds();
        assert_eq!(
            card.x,
            (1024.0 - card.width) / 2.0,
            "room was left for a bar that is not there"
        );
    }

    /// **The welcome screen's scale control stays on screen when the rest of
    /// the card does not**, and Close is still reachable below it.
    ///
    /// This is the first screen a first run shows. With the articles loaded
    /// it is about twice the height of a small laptop's window at the largest
    /// step, and the control that undoes that has to be in the part that is
    /// showing.
    ///
    /// The articles are in the fixture because they are what makes it tall:
    /// their grid is a fixed 440 pixels, more than this window by itself.
    /// Without them the card measured 366.5 here and fitted.
    #[test]
    fn the_welcome_screen_scrolls_with_the_scale_control_still_showing() {
        let mut app = app();
        app.welcome = true;
        app.feed = crate::articles::Feed::Ready(
            (1..=4)
                .map(|number| crate::articles::Article {
                    title: format!("Article {number}"),
                    link: format!("https://tinkeratlas.com/articles/{number}"),
                    summary: "What somebody made, and how.".to_string(),
                    date: "2026-12-01".to_string(),
                    thumbnail: None,
                })
                .collect(),
        );
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, SMALL);

        let close = found.text("Close");
        let (bounds, content) = found.scrollable_around(close, SMALL.width);
        assert_eq!(bounds.height, SMALL.height, "the welcome card's scrollable is not the window");
        assert!(content.height > SMALL.height, "the welcome card fitted, so nothing scrolled");
        assert!(has_a_whole_line(close, theme::TEXT_SIZE), "Close was squeezed: {close:?}");

        for label in ["A-", "A+"] {
            let button = found.text(label);
            assert!(
                button.y >= 0.0 && button.y + button.height <= 60.0,
                "{label} is not in the first sixty pixels of the window: {button:?}"
            );
            assert_eq!(button.width, 44.0, "{label} was squeezed");
        }
    }

    /// **Both menus that drop from the title bar stay inside the window**, the
    /// File menu by scrolling and the Help menu by putting the scale first.
    ///
    /// A full recent list makes the File menu about 500 pixels tall, hanging
    /// from 40 pixels down a 384 pixel window. What used to be past the edge
    /// was not drawn: Save, Save As and every export.
    #[test]
    fn the_title_bar_menus_stay_inside_a_small_window() {
        let mut app = app();
        let mut recent = crate::recent::Recent::load_from(None);
        for index in 0..10 {
            recent.record(&crate::paths::absolute(&format!("models/sculpt-{index}.brokkr")));
        }
        app.recent = recent;

        // The menu card is 190 wide with 6 of padding, 40 down and 96 across.
        update(&mut app, Message::TopMenuToggled(TopMenu::File));
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, SMALL);
        let last = found.text("Check the printer");
        let (bounds, content) = found.scrollable_around(last, 178.0);
        assert_eq!((bounds.x, bounds.y), (102.0, 46.0), "the File menu moved");
        assert_eq!(
            bounds.y + bounds.height,
            SMALL.height - theme::S2,
            "the File menu does not end at the window's edge, less its own padding"
        );
        assert!(content.height > bounds.height, "the File menu fitted, so nothing scrolled");
        assert!(
            has_a_whole_line(last, theme::TEXT_SIZE_SMALL),
            "the last entry was squeezed: {last:?}"
        );
        drop(view);

        // The control, and the reason the recent list matters: without it the
        // same menu in the same window fits and does not scroll.
        app.recent = crate::recent::Recent::load_from(None);
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, SMALL);
        let (bounds, content) = found.scrollable_around(found.text("Check the printer"), 178.0);
        assert_eq!(bounds.height, content.height, "a File menu that fits was made to scroll");
        drop(view);

        // Help: the label, then the buttons, 148 across.
        update(&mut app, Message::TopMenuToggled(TopMenu::Help));
        assert_eq!(app.top_menu, Some(TopMenu::Help));
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, SMALL);
        let label = found.text("Interface scale");
        assert_eq!((label.x, label.y), (154.0, 46.0), "the scale is not the Help menu's first row");
        assert!(
            has_a_whole_line(label, theme::TEXT_SIZE_SMALL),
            "the label was squeezed: {label:?}"
        );
        let smaller = found.text("A-");
        let larger = found.text("A+");
        // Directly under the label, wherever the label ends: the column's
        // spacing, and the three pixels the button keeps above its glyph.
        // The label's height is read and not assumed to be one line. With no
        // text font on the machine it is two, and the buttons are then one
        // line lower and exactly as right.
        let row = label.y + label.height + theme::S1 + 3.0;
        assert_eq!((smaller.x, smaller.width), (154.0, 44.0));
        assert_eq!((larger.x, larger.width), (266.0, 44.0));
        assert!(close_to(smaller.y, row) && close_to(larger.y, row), "the buttons moved");
    }

    /// **Whatever replaces a scrolled menu opens at its own top.**
    ///
    /// A card and both title bar menus are each one scrollable to the widget
    /// tree, and a tree keeps a widget's state while the same kind of widget
    /// stays at the same place. When they shared a place, a menu scrolled to
    /// its end handed the distance on to whatever one press put there
    /// instead. "Welcome screen", pressed at the foot of a Help menu in a
    /// short window, raised the welcome card scrolled as far as the menu had
    /// been, with its first row -- the scale control -- above the top of the
    /// window.
    ///
    /// **One tree is carried through, as the window carries it.** With a
    /// fresh tree for each view there is no state to inherit and this passes
    /// whatever the layers are. The first assertion of each half is that the
    /// menu did scroll, and the third is that what replaced it had room to
    /// stay scrolled: without both, a zero proves nothing.
    #[test]
    fn whatever_replaces_a_scrolled_menu_opens_at_its_own_top() {
        // Short enough that the Help menu scrolls, with nothing else changed.
        const SHORT: Size = Size { width: 683.0, height: 280.0 };
        const TO_THE_END: iced::mouse::Event = iced::mouse::Event::WheelScrolled {
            delta: iced::mouse::ScrollDelta::Lines { x: 0.0, y: -100.0 },
        };

        /// Turn the wheel a long way down over `at`, through the tree the
        /// window would be holding.
        fn scroll_to_the_end(tree: &mut Tree, view: &mut Element<'_, Message>, at: iced::Point) {
            let renderer = renderer();
            let node =
                view.as_widget_mut().layout(tree, &renderer, &Limits::new(Size::ZERO, SHORT));
            let mut published = Vec::new();
            let mut shell = iced::advanced::Shell::new(&mut published);
            view.as_widget_mut().update(
                tree,
                &iced::Event::Mouse(TO_THE_END),
                Layout::new(&node),
                iced::mouse::Cursor::Available(at),
                &renderer,
                &mut iced::advanced::clipboard::Null,
                &mut shell,
                &Rectangle::with_size(SHORT),
            );
        }

        // Help, scrolled to its end, and then the welcome screen from it.
        let mut app = app();
        update(&mut app, Message::TopMenuToggled(TopMenu::Help));
        let mut view = app.view();
        let mut tree = Tree::new(&view);
        let (_, found) = laid_out_through(&mut tree, &mut view, SHORT);
        let label = found.text("Interface scale");
        scroll_to_the_end(&mut tree, &mut view, centre(label));
        let (_, found) = laid_out_through(&mut tree, &mut view, SHORT);
        assert!(
            found.scrolled_around(label, 178.0) > 20.0,
            "the Help menu did not scroll, so it has nothing to hand on"
        );
        drop(view);

        update(&mut app, Message::WelcomeOpened);
        assert!(app.welcome && app.top_menu.is_none(), "the fixture did not swap the two");
        let mut view = app.view();
        let (_, found) = laid_out_through(&mut tree, &mut view, SHORT);
        let larger = found.text("A+");
        let (bounds, content) = found.scrollable_around(larger, SHORT.width);
        assert!(
            content.height > bounds.height + 20.0,
            "the welcome card fits, so it could not have stayed scrolled"
        );
        assert_eq!(
            found.scrolled_around(larger, SHORT.width),
            0.0,
            "the welcome card opened scrolled by what the Help menu left behind"
        );
        drop(view);

        // File, scrolled to its end, and then Help beside it.
        let mut app = self::app();
        let mut recent = crate::recent::Recent::load_from(None);
        for index in 0..10 {
            recent.record(&crate::paths::absolute(&format!("models/sculpt-{index}.brokkr")));
        }
        app.recent = recent;
        update(&mut app, Message::TopMenuToggled(TopMenu::File));
        let mut view = app.view();
        let mut tree = Tree::new(&view);
        let (_, found) = laid_out_through(&mut tree, &mut view, SHORT);
        let last = found.text("Check the printer");
        scroll_to_the_end(&mut tree, &mut view, iced::Point::new(last.x + 20.0, 120.0));
        let (_, found) = laid_out_through(&mut tree, &mut view, SHORT);
        assert!(
            found.scrolled_around(last, 178.0) > 20.0,
            "the File menu did not scroll, so it has nothing to hand on"
        );
        drop(view);

        update(&mut app, Message::TopMenuToggled(TopMenu::Help));
        assert_eq!(app.top_menu, Some(TopMenu::Help), "the fixture did not swap the two");
        let mut view = app.view();
        let (_, found) = laid_out_through(&mut tree, &mut view, SHORT);
        let label = found.text("Interface scale");
        let (bounds, content) = found.scrollable_around(label, 178.0);
        assert!(
            content.height > bounds.height + 20.0,
            "the Help menu fits, so it could not have stayed scrolled"
        );
        assert_eq!(
            found.scrolled_around(label, 178.0),
            0.0,
            "the Help menu opened scrolled by what the File menu left behind"
        );
    }

    /// **The tool's own menu scrolls inside a viewport shorter than it is.**
    ///
    /// In mask mode it ends with the generators and the masked split, and the
    /// generators are offered nowhere else. In a small window at the largest
    /// scale the viewport is about 300 pixels of a menu nearly twice that.
    #[test]
    fn the_tool_menu_scrolls_inside_a_short_viewport() {
        let mut app = app();
        update(&mut app, Message::ToolChanged(Tool::Mask));

        // Where the viewport really is in this window, so the menu is opened
        // by a press that could have happened.
        let mut view = app.view();
        let (node, _) = laid_out(&mut view, SMALL);
        // body, its second row, that row's middle column, the scene under the
        // timeline.
        let viewport = Layout::new(&node).child(0).child(1).child(1).child(1).bounds();
        drop(view);
        assert!(
            viewport.width > 200.0 && viewport.height > 200.0 && viewport.height < 400.0,
            "that is not the viewport: {viewport:?}"
        );

        let size = iced::Vector::new(viewport.width, viewport.height);
        let position = iced::Vector::new(size.x / 2.0, size.y / 2.0);
        update(
            &mut app,
            Message::Pointer(PointerEvent::Pressed {
                button: PointerButton::Right,
                position,
                size,
            }),
        );
        update(&mut app, Message::Pointer(PointerEvent::Released { button: PointerButton::Right }));
        assert!(app.menu.is_some(), "the right click did not open the tool menu");

        let mut view = app.view();
        let (_, found) = laid_out(&mut view, SMALL);
        let last = found.text("Split off the mask");
        // 210 wide with 12 of padding.
        let (bounds, content) = found.scrollable_around(last, 186.0);
        assert!(content.height > bounds.height, "the menu fitted, so nothing scrolled");
        assert!(
            close_to(bounds.y, viewport.y + theme::S4)
                && close_to(bounds.y + bounds.height, viewport.y + viewport.height - theme::S4),
            "the menu is not the height of the viewport, less its padding: {bounds:?} in \
             {viewport:?}"
        );
        assert!(
            bounds.x >= viewport.x && bounds.x + bounds.width <= viewport.x + viewport.width,
            "the menu hangs off the side of the viewport: {bounds:?} in {viewport:?}"
        );
        assert!(
            has_a_whole_line(last, theme::CAPTION_SIZE),
            "the last row of the menu was squeezed: {last:?}"
        );
    }

    /// **A press on a menu's card stops at the card**, and a press on the
    /// scale buttons does what the button says and nothing else.
    ///
    /// The card used to be a plain container, which forwards a press it has
    /// no use for. Beside a caption that meant the timeline strip under the
    /// card stored a view, or the viewport under it took the press as the one
    /// that closes the menu. The scale buttons made that matter: each press
    /// moves the layout under a pointer that stays where it is, so the next
    /// press is as likely to land beside a button as on it.
    ///
    /// Each "nothing happened" has its control, at the same point with the
    /// menu shut, so the point is seen to be over something that listens.
    ///
    /// **The wheel stops at the card as well**, and by a different route: it
    /// is not captured, the viewport is simply never shown a pointer that is
    /// over an opaque layer above it. So the camera does not zoom behind an
    /// open menu, as it does not behind a modal card.
    #[test]
    fn a_press_on_the_help_menu_goes_no_further_than_the_menu() {
        use crate::interface::ScaleStep;

        const WHEEL: iced::mouse::Event = iced::mouse::Event::WheelScrolled {
            delta: iced::mouse::ScrollDelta::Lines { x: 0.0, y: 1.0 },
        };

        let window = Size::new(1024.0, 768.0);
        let stored_a_view =
            |published: &[Message]| published.iter().any(|m| matches!(m, Message::TimelinePressed));
        let reached_the_viewport = |published: &[Message]| {
            published.iter().any(|m| matches!(m, Message::Pointer(PointerEvent::Pressed { .. })))
        };
        let zoomed = |published: &[Message]| {
            published.iter().any(|m| matches!(m, Message::Pointer(PointerEvent::Scrolled { .. })))
        };

        let mut app = app();
        update(&mut app, Message::TopMenuToggled(TopMenu::Help));
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, window);

        // Two places inside the card with nothing on them: beside the first
        // caption, which is over the timeline strip, and beside the licence
        // line, which is over the viewport. And one beside the card, 190 wide,
        // on the same line.
        let label = found.text("Interface scale");
        let licence = found.text("AGPL-3.0-only");
        let over_the_timeline = iced::Point::new(label.x + 160.0, centre(label).y);
        let over_the_viewport = iced::Point::new(licence.x + 160.0, centre(licence).y);
        let beside_the_card = iced::Point::new(licence.x + 260.0, centre(licence).y);

        for (what, at) in [("the timeline", over_the_timeline), ("the viewport", over_the_viewport)]
        {
            let (published, captured) = sent(&mut view, window, &[(PRESS, at)]).remove(0);
            assert!(captured, "a press on the card, over {what}, was not captured");
            assert!(published.is_empty(), "a press on the card reached {what}: {published:?}");
        }

        // Beside the card the press still goes through, which is how a menu
        // is closed by clicking away from it.
        let (published, _) = sent(&mut view, window, &[(PRESS, beside_the_card)]).remove(0);
        assert!(reached_the_viewport(&published), "a press beside the menu went nowhere");

        // The wheel, at the same two points: nothing behind the card, and the
        // camera beside it.
        let (published, _) = sent(&mut view, window, &[(WHEEL, over_the_viewport)]).remove(0);
        assert!(published.is_empty(), "the wheel over the card reached {published:?}");
        let (published, _) = sent(&mut view, window, &[(WHEEL, beside_the_card)]).remove(0);
        assert!(zoomed(&published), "the wheel beside the menu went nowhere: {published:?}");

        // The button that can step sends its step, once, on the release.
        let larger = centre(found.text("A+"));
        let mut click = sent(&mut view, window, &[(PRESS, larger), (RELEASE, larger)]);
        let (on_release, _) = click.remove(1);
        let (on_press, captured) = click.remove(0);
        assert!(captured && on_press.is_empty(), "the press itself did something: {on_press:?}");
        assert!(
            matches!(on_release[..], [Message::InterfaceScaleStepped(ScaleStep::Larger)]),
            "A+ sent {on_release:?}"
        );

        // The one that cannot -- this is the default scale, so there is
        // nothing smaller -- sends nothing, and the press still stops here.
        let smaller = centre(found.text("A-"));
        let mut click = sent(&mut view, window, &[(PRESS, smaller), (RELEASE, smaller)]);
        let (on_release, _) = click.remove(1);
        let (on_press, captured) = click.remove(0);
        assert!(captured, "a press on the unavailable A- fell through the card");
        assert!(
            !on_press.iter().chain(&on_release).any(|m| matches!(
                m,
                Message::InterfaceScaleStepped(_)
                    | Message::TimelinePressed
                    | Message::Pointer(PointerEvent::Pressed { .. })
            )),
            "the unavailable A- did something: {on_press:?} {on_release:?}"
        );
        drop(view);

        // The controls: the same two points, with no menu over them.
        update(&mut app, Message::TopMenuToggled(TopMenu::Help));
        assert_eq!(app.top_menu, None, "the fixture did not close the menu");
        let mut view = app.view();
        let (published, _) = sent(&mut view, window, &[(PRESS, over_the_timeline)]).remove(0);
        assert!(stored_a_view(&published), "that point is not over the timeline: {published:?}");
        let (published, _) = sent(&mut view, window, &[(PRESS, over_the_viewport)]).remove(0);
        assert!(reached_the_viewport(&published), "that point is not over the viewport");
        let (published, _) = sent(&mut view, window, &[(WHEEL, over_the_viewport)]).remove(0);
        assert!(zoomed(&published), "the wheel at that point does not zoom: {published:?}");
        drop(view);

        // And at the other end of the table it is A+ that has nothing to
        // send. Both are clicked, and of the two only the step down arrives.
        // (A release over a button that is not listening carries on to the
        // viewport, which hears every release wherever it lands; that is not
        // a step, and is not counted as one.)
        for _ in 0..4 {
            update(&mut app, Message::InterfaceScaleStepped(ScaleStep::Larger));
        }
        update(&mut app, Message::TopMenuToggled(TopMenu::Help));
        let mut view = app.view();
        let (_, found) = laid_out(&mut view, window);
        // Exactly one run of text reads this, or `text` would have panicked.
        let _ = found.text("200%");
        let larger = centre(found.text("A+"));
        let smaller = centre(found.text("A-"));
        let events = [(PRESS, larger), (RELEASE, larger), (PRESS, smaller), (RELEASE, smaller)];
        let steps: Vec<ScaleStep> = sent(&mut view, window, &events)
            .into_iter()
            .flat_map(|(published, _)| published)
            .filter_map(|message| match message {
                Message::InterfaceScaleStepped(step) => Some(step),
                _ => None,
            })
            .collect();
        assert_eq!(steps, [ScaleStep::Smaller], "at the largest scale the two buttons sent these");
    }

    /// **The scrim still swallows a press beside a card**, now that the card
    /// sits in a scrollable.
    ///
    /// The capture is `opaque` around the whole layer. Putting a scrollable
    /// between it and the card is the kind of edit that moves it inside by
    /// accident, and then only the card's own height would be modal.
    #[test]
    fn a_press_beside_a_card_that_can_scroll_still_stops_at_the_scrim() {
        let window = Size::new(1024.0, 768.0);
        let mut app = app();
        update(&mut app, Message::BugReportOpened);

        let mut view = app.view();
        let (node, _) = laid_out(&mut view, window);
        let card = Layout::new(&node).child(1).child(0).child(0).child(0).bounds();
        // Level with the card and to its left, and then well above it: the
        // second is outside the scrollable altogether, which is only as tall
        // as the card.
        let beside = iced::Point::new(card.x - 60.0, card.y + card.height / 2.0);
        let above = iced::Point::new(card.x + 20.0, card.y - 60.0);
        for at in [beside, above] {
            let (published, captured) = sent(&mut view, window, &[(PRESS, at)]).remove(0);
            assert!(captured, "a press at {at:?}, beside the card, was not captured");
            assert!(published.is_empty(), "a press beside the card reached {published:?}");
        }
        drop(view);

        // The control: both points are over the viewport, and without the
        // card a press there is the start of a stroke.
        update(&mut app, Message::BugReportDismissed);
        assert!(app.bug_report.is_none(), "the fixture did not close the card");
        let mut view = app.view();
        for at in [beside, above] {
            let (published, _) = sent(&mut view, window, &[(PRESS, at)]).remove(0);
            assert!(
                published
                    .iter()
                    .any(|m| matches!(m, Message::Pointer(PointerEvent::Pressed { .. }))),
                "{at:?} is not over the viewport, so it proved nothing: {published:?}"
            );
        }
    }

    /// The drop line lands ON the depth it names, not between two depths.
    ///
    /// **The one thing about this panel a headless test can still check and the
    /// eye cannot easily.** The line and the rows are laid out by different
    /// widgets: the rows get their offset from a marker, an indent and the
    /// `row`'s own spacing, and the line gets it from a single space. When they
    /// disagree the failure is 6 px of ambiguity in the only signal that
    /// distinguishes "stay in the folder" from "come out" -- exactly the
    /// complaint section 3 of the plan is written against, and small enough to
    /// survive a visual pass.
    ///
    /// The expectation is spelled out from `body_row`'s children rather than
    /// calling [`row_content_x`] twice: this fails if either side moves.
    #[test]
    fn the_drop_line_starts_where_the_row_it_names_starts() {
        for depth in 0..brokkr_core::MAX_DEPTH {
            // `row![marker, indent].spacing(S2)`, walked left to right: the
            // marker, the spacing after it, the indent, and the spacing before
            // the first real column.
            let mut row_content = MARKER;
            row_content += theme::S2;
            row_content += f32::from(depth) * INDENT_PER_DEPTH;
            row_content += theme::S2;

            assert_eq!(
                row_content_x(depth),
                row_content,
                "the drop line at depth {depth} does not start where a depth-{depth} row does"
            );
        }

        // And one step per level, so no two depths can draw in the same place.
        assert_eq!(row_content_x(1) - row_content_x(0), INDENT_PER_DEPTH);
    }

    /// The box a label takes with `width` to itself and nothing beside it: one
    /// line where that is room for one, and wrapped only as far as the width
    /// forces where it is not.
    ///
    /// **This is how a test says "not squeezed" without knowing a font.** The
    /// same words at the same size, measured by the same renderer. A label in
    /// a card that comes to this box was offered that whole width, and one
    /// that comes to anything narrower or taller was offered less, whatever
    /// the glyphs on this machine measure.
    fn alone(label: &str, size: f32, width: f32) -> Size {
        let mut only: Element<'_, Message> = text(label).size(size).into();
        let (node, _) = laid_out(&mut only, Size::new(width, f32::INFINITY));
        node.size()
    }

    /// **The welcome screen's heading keeps its words whole in a narrow
    /// window**, by putting its two buttons under them at the right-hand end,
    /// and in a window with room it is the row it always was.
    ///
    /// The row measured the buttons first and gave the words what was left.
    /// In the launch window at 200%, a layout 512 wide, that was 7.5 pixels:
    /// the title's box came to 7.5 by 78 where the same title with the
    /// heading to itself takes 121 by 52, the subtitle's to one word a line,
    /// and both were drawn out of their boxes and under "Join TinkerAtlas".
    /// That was seen on screen. At 175%, 585 wide, the words had 52 pixels
    /// and the title was three lines there as well.
    ///
    /// **No two boxes ever overlapped, which is why this compares sizes.** A
    /// label's box is cut to the width it was offered whatever its glyphs
    /// need, so the broken heading laid out as four tidy boxes side by side
    /// and only drew as a pile. What gives it away is a box smaller than the
    /// words in it. So every label here has to come to the box it takes
    /// [`alone`] in the width it should have been offered, and a label that
    /// does, in a box that touches no other, is drawn over nothing.
    ///
    /// Each width is laid out with the articles and without. The articles
    /// make the card scroll, and the scrollbar takes fourteen pixels from the
    /// heading: 230 and 244 at 200%, and the two buttons side by side are 245
    /// in the face this was written in, so there the second goes under the
    /// first. Whether it does is asked of the boxes and not assumed.
    ///
    /// The wide half is every place the row put anything, written out from
    /// the row's own tokens: the words at the left, "Visit TinkerAtlas"
    /// ending where the card's padding starts, "Join TinkerAtlas" one gap to
    /// its left, both centred on the words. It held before the heading could
    /// change shape, at 100% and at 125%, and has to go on holding.
    #[test]
    fn the_welcome_heading_puts_its_buttons_under_its_words_in_a_narrow_window() {
        const TITLE: &str = "Welcome to BrokkrSculpt";
        const SUBTITLE: &str = "A sculpting tool for people who print what they make.";
        const JOIN: &str = "Join TinkerAtlas";
        const VISIT: &str = "Visit TinkerAtlas";

        /// What the layout says about the heading: the two edges it was given
        /// to work between, where it ends, and the box of each of its labels.
        struct Heading {
            left: f32,
            right: f32,
            bottom: f32,
            title: Rectangle,
            subtitle: Rectangle,
            join: Rectangle,
            visit: Rectangle,
        }

        impl Heading {
            fn given(&self) -> f32 {
                self.right - self.left
            }
        }

        /// The launch window at some scale when there are articles to make it
        /// scroll, and a window tall enough for the whole card when not.
        fn heading(width: f32, articles: bool) -> Heading {
            let mut app = app();
            app.welcome = true;
            if articles {
                app.feed = crate::articles::Feed::Ready(
                    (1..=4)
                        .map(|number| crate::articles::Article {
                            title: format!("Article {number}"),
                            link: format!("https://tinkeratlas.com/articles/{number}"),
                            summary: "What somebody made, and how.".to_string(),
                            date: "2026-12-01".to_string(),
                            thumbnail: None,
                        })
                        .collect(),
                );
            }
            let height = if articles { width * 0.75 } else { 1600.0 };
            let mut view = app.view();
            let (node, found) = laid_out(&mut view, Size::new(width, height));
            let card = Layout::new(&node).child(1).child(0).child(0).child(0).bounds();

            // The line under the heading starts at the same left edge and
            // sits one of the column's gaps below it. The right edge is the
            // card's, less its padding.
            let under = found.text("Latest from TinkerAtlas");
            assert!(
                close_to(under.x, card.x + theme::S5 + 220.0 + theme::S5),
                "the right-hand column does not start where the card's sizes put it: {under:?}"
            );
            Heading {
                left: under.x,
                right: card.x + card.width - theme::S5,
                bottom: under.y - theme::S3,
                title: found.text(TITLE),
                subtitle: found.text(SUBTITLE),
                join: found.text(JOIN),
                visit: found.text(VISIT),
            }
        }

        /// One of the two buttons, from the box of its label: the label and
        /// the padding the card puts round it.
        fn button_around(label: Rectangle) -> Rectangle {
            Rectangle {
                x: label.x - theme::S4,
                y: label.y - theme::S2,
                width: label.width + 2.0 * theme::S4,
                height: label.height + 2.0 * theme::S2,
            }
        }

        fn the_size_of(found: Rectangle, whole: Size) -> bool {
            close_to(found.width, whole.width) && close_to(found.height, whole.height)
        }

        // Narrow: the launch window at 200%, 175% and 150%.
        for width in [512.0, 585.0, 683.0] {
            for articles in [true, false] {
                let at = format!("{width} wide, articles {articles}");
                let heading = heading(width, articles);
                let given = heading.given();
                assert!(given < HEADING_ROW_PX, "{given} is no narrow heading, at {at}");

                // Every label has the whole width, the buttons' less their
                // padding.
                assert!(
                    the_size_of(heading.title, alone(TITLE, theme::TITLE_SIZE, given)),
                    "the title was squeezed at {at}: {:?}",
                    heading.title
                );
                assert!(
                    the_size_of(heading.subtitle, alone(SUBTITLE, theme::TEXT_SIZE, given)),
                    "the subtitle was squeezed at {at}: {:?}",
                    heading.subtitle
                );
                for (label, found) in [(JOIN, heading.join), (VISIT, heading.visit)] {
                    let whole = alone(label, theme::TEXT_SIZE, given - 2.0 * theme::S4);
                    assert!(the_size_of(found, whole), "{label} was squeezed at {at}: {found:?}");
                }

                // The words from the left edge down, and the buttons under
                // them from the right: side by side where the two fit, and
                // one under the other where they do not. Either way the last
                // thing on the last line is Visit, ending where the row ends
                // it.
                let title = heading.title;
                let subtitle = heading.subtitle;
                let join = button_around(heading.join);
                let visit = button_around(heading.visit);
                assert!(close_to(title.x, heading.left), "the title moved at {at}: {title:?}");
                assert!(
                    close_to(subtitle.x, heading.left)
                        && close_to(subtitle.y, title.y + title.height + theme::S1),
                    "the subtitle is not under the title at {at}: {subtitle:?}"
                );
                assert!(
                    close_to(join.y, subtitle.y + subtitle.height + theme::S2),
                    "Join is not under the words at {at}: {join:?}"
                );
                assert!(
                    close_to(visit.x + visit.width, heading.right),
                    "Visit does not end at the card's padding at {at}: {visit:?}"
                );
                let beside = join.width + theme::S2 + visit.width <= given;
                let expected = if beside {
                    (visit.x - theme::S2, join.y)
                } else {
                    (heading.right, join.y + join.height + theme::S2)
                };
                assert!(
                    close_to(join.x + join.width, expected.0) && close_to(visit.y, expected.1),
                    "Join ends at {} and Visit is {} down, not {expected:?}, at {at}, beside {beside}",
                    join.x + join.width,
                    visit.y
                );
                // As tall as what is in it, which a heading left to fill
                // downwards is not: inside the card's scrollable it came out
                // with a title of no height.
                assert!(
                    close_to(heading.bottom, visit.y + visit.height),
                    "the heading ends at {} and its last button at {}, at {at}",
                    heading.bottom,
                    visit.y + visit.height
                );

                // Inside the heading, and clear of one another.
                let boxes = [
                    ("the title", title),
                    ("the subtitle", subtitle),
                    (JOIN, join),
                    (VISIT, visit),
                ];
                for (index, (name, each)) in boxes.iter().enumerate() {
                    assert!(
                        each.x >= heading.left - 0.01
                            && each.x + each.width <= heading.right + 0.01,
                        "{name} leaves the heading at {at}: {each:?}"
                    );
                    for (other_name, other) in &boxes[index + 1..] {
                        assert!(
                            !each.intersects(other),
                            "{name} and {other_name} overlap at {at}: {each:?} {other:?}"
                        );
                    }
                }
            }
        }

        // Wide: the launch window at 125% and at 100%.
        for width in [819.0, 1024.0] {
            for articles in [true, false] {
                let at = format!("{width} wide, articles {articles}");
                let heading = heading(width, articles);
                let given = heading.given();
                assert!(given >= HEADING_ROW_PX, "{given} is no wide heading, at {at}");

                // The buttons whole, at the far end, one gap apart.
                for (label, found) in [(JOIN, heading.join), (VISIT, heading.visit)] {
                    let whole = alone(label, theme::TEXT_SIZE, given);
                    assert!(the_size_of(found, whole), "{label} was squeezed at {at}: {found:?}");
                }
                let join = button_around(heading.join);
                let visit = button_around(heading.visit);
                assert!(
                    close_to(visit.x + visit.width, heading.right),
                    "Visit does not end at the card's padding at {at}: {visit:?}"
                );
                assert!(
                    close_to(join.x + join.width + theme::S2, visit.x),
                    "Join is not one gap left of Visit at {at}: {join:?}"
                );

                // The words in everything the buttons leave, from the left.
                let title = heading.title;
                let subtitle = heading.subtitle;
                let left_over = given - 2.0 * theme::S2 - join.width - visit.width;
                assert!(
                    close_to(title.x, heading.left)
                        && the_size_of(title, alone(TITLE, theme::TITLE_SIZE, left_over)),
                    "the title is not what the row made it at {at}: {title:?}"
                );
                assert!(
                    close_to(subtitle.x, heading.left)
                        && close_to(subtitle.y, title.y + title.height + theme::S1)
                        && the_size_of(subtitle, alone(SUBTITLE, theme::TEXT_SIZE, left_over)),
                    "the subtitle is not what the row made it at {at}: {subtitle:?}"
                );

                // The buttons centred on the words, and the heading as tall
                // as the words, which are the taller.
                let words_end = subtitle.y + subtitle.height;
                let middle = (title.y + words_end) / 2.0;
                for (name, button) in [(JOIN, join), (VISIT, visit)] {
                    assert!(
                        close_to(button.y + button.height / 2.0, middle),
                        "{name} is not centred on the words at {at}: {button:?}"
                    );
                }
                assert!(
                    close_to(heading.bottom, words_end),
                    "the heading ends at {} and its words at {words_end}, at {at}",
                    heading.bottom
                );
            }
        }
    }

    /// **A build on offer takes nothing from Close.**
    ///
    /// The welcome screen's last row is two ticks, the offer and Close. The
    /// offer was a shrink-sized button ahead of Close in the row, a row hands
    /// out width in that order, and the offer's label is a sentence. With a
    /// build on offer in a window 585 wide Close was left 4 pixels, and at
    /// 512 none: its label was laid out in a box of no width and drawn past
    /// the edge of the card. Those are the launch window at 175% and 200%,
    /// and a build on offer is what anybody a release behind sees.
    ///
    /// **The comparison is the same row with nothing on offer**, in the same
    /// window, so what this machine's fonts make of the two ticks does not
    /// come into it: whatever they leave Close, an offer has to leave it the
    /// same, in the same place.
    ///
    /// And the offer is half way between the second tick and Close, which is
    /// where the two spaces either side of it used to hold it. In a window
    /// with room for the row that is the whole of where it was.
    #[test]
    fn a_build_on_offer_takes_nothing_from_close() {
        /// The second tick, Close's label and the offer's, if there is one.
        fn foot(width: f32, on_offer: bool) -> (Rectangle, Rectangle, Option<Rectangle>) {
            let mut app = app();
            app.welcome = true;
            if on_offer {
                app.offer = Some(crate::update::Offer {
                    build: 1044,
                    running: 1043,
                    known_bad: false,
                    requires_reinstall: false,
                    payload: None,
                    seq: 1,
                    key_epoch: 0,
                });
            }
            let mut view = app.view();
            let (_, found) = laid_out(&mut view, Size::new(width, 1600.0));
            // The offer's label is the one run of text that names its build.
            let offers: Vec<Rectangle> = found
                .texts
                .iter()
                .filter(|(text, _)| text.contains("1044"))
                .map(|(_, bounds)| *bounds)
                .collect();
            assert_eq!(offers.len(), usize::from(on_offer), "the offer is drawn {offers:?}");
            (found.text("Check for updates"), found.text("Close"), offers.first().copied())
        }

        for width in [512.0, 585.0, 1024.0] {
            let (_, plain, _) = foot(width, false);
            let (_, close, _) = foot(width, true);
            assert!(
                close_to(close.x, plain.x)
                    && close_to(close.width, plain.width)
                    && close_to(close.height, plain.height),
                "at {width} wide an offer made Close {close:?}, from {plain:?}"
            );
        }

        // Where the offer is, in the window the card was drawn for. Its
        // button and Close's from their labels and their padding, and the gap
        // the row puts either side of the offer.
        let (tick, close, offer) = foot(1024.0, true);
        let offer = offer.expect("counted a moment ago");
        let from = tick.x + tick.width + theme::S3;
        let to = close.x - theme::S5 - theme::S3;
        let (left, right) = (offer.x - theme::S4, offer.x + offer.width + theme::S4);
        assert!(
            left >= from - 0.01 && right <= to + 0.01,
            "the offer runs from {left} to {right}, outside {from} to {to}"
        );
        assert!(
            close_to((left + right) / 2.0, (from + to) / 2.0),
            "the offer is not half way between the tick and Close: {offer:?}"
        );
    }

    /// **A section heading lifts to `TEXT` under the pointer, and rests in
    /// `TEXT_MUTE` as it always did.**
    ///
    /// The style said so and the comment on the heading said so, and neither
    /// was true on screen: the title set `TEXT_MUTE` as its own colour, and a
    /// text's own colour beats the one its button hands down. A test of the
    /// style alone passed throughout, which is why this one draws it.
    #[test]
    fn a_section_heading_lifts_to_text_under_the_pointer_and_rests_where_it_was() {
        let app = app();
        let which = PanelSection::Export;
        let window = Size::new(258.0, 80.0);
        let caption = (theme::FONT, theme::CAPTION_SIZE);

        let mut view = app.section(which, || text("inside").into());
        let rest = drawn(&mut view, window, None, theme::PANEL);
        assert_drawn_in(&rest, which.title(), caption, theme::TEXT_MUTE, None);

        let over = centre(rest.found.text(which.title()));
        let mut view = app.section(which, || text("inside").into());
        let lit = drawn(&mut view, window, Some(over), theme::PANEL);
        assert_drawn_in(&lit, which.title(), caption, theme::TEXT, None);
    }

    /// **Every sentence a decision on a card rests on is drawn in `TEXT_DIM`.**
    ///
    /// What a delete, a merge and a split will cost, what an imported model's
    /// orientation was guessed from, and what a bug report sends and to whom.
    /// Each was `TEXT_MUTE`, 3.41:1 on a card, which is under the 4.5:1 a line
    /// of text needs and is the colour this application gives a hint you may
    /// skip. The cards are raised the way the application raises them, so a
    /// sentence that moved to another line of a card is still found.
    #[test]
    fn the_sentences_a_decision_rests_on_are_drawn_in_text_dim() {
        use brokkr_core::PrimitiveKind;

        let caption = (theme::FONT, theme::CAPTION_SIZE);
        let window = Size::new(1024.0, 1600.0);
        let check = |mut view: Element<'_, Message>, starts: &[&str]| {
            let drawn = drawn(&mut view, window, None, theme::BG);
            for starts in starts {
                assert_drawn_in(&drawn, starts, caption, theme::TEXT_DIM, None);
            }
        };
        // Two bodies with the upper one active, as `app.rs`'s own tests raise
        // the delete and merge prompts.
        let two_bodies = || {
            let mut brokkr = app();
            update(&mut brokkr, Message::PrimitiveAdded(PrimitiveKind::Cube));
            let upper = brokkr.doc.nodes()[0].id;
            update(&mut brokkr, Message::BodySelected(upper));
            brokkr
        };

        let mut brokkr = two_bodies();
        brokkr.delete_prompt_bytes = 0;
        update(&mut brokkr, Message::BodyDeleted);
        let pending = brokkr.pending_delete.as_ref().expect("the delete prompt was not raised");
        check(brokkr.delete_card(pending), &["It holds "]);

        let mut brokkr = two_bodies();
        brokkr.merge_prompt_bytes = 0;
        update(&mut brokkr, Message::BodyMergedDown);
        let pending = brokkr.pending_merge.as_ref().expect("the merge prompt was not raised");
        check(brokkr.merge_card(pending), &["Undoing it means keeping "]);

        // One body in two loose parts: the cube is placed clear of the ball
        // and merged into it.
        let mut brokkr = two_bodies();
        update(&mut brokkr, Message::BodyMergedDown);
        update(&mut brokkr, Message::BodySplit);
        let pending = brokkr.pending_split.as_ref().expect("the split preview was not raised");
        let mut view = brokkr.split_card(pending);
        let (_, found) = laid_out(&mut view, window);
        // Both lines are worded by the plan, so they are found by what they
        // say rather than by how they start: the volumes, and the undo.
        let line = |saying: &str| {
            let lines: Vec<String> = found
                .texts
                .iter()
                .filter(|(words, _)| words.contains(saying))
                .map(|(words, _)| words.clone())
                .collect();
            assert_eq!(lines.len(), 1, "{saying:?} is on {} lines of the split card", lines.len());
            lines[0].clone()
        };
        let (volumes, undo) = (line("mm³"), line("one undo puts it back"));
        check(brokkr.split_card(pending), &[&volumes, &undo]);

        let brokkr = app();
        check(brokkr.orient_prompt_card(brokkr_core::Facing::Back), &["It stands on a flat base"]);

        // With a description typed, which is what adds the payload preview.
        let mut brokkr = app();
        update(&mut brokkr, Message::BugReportOpened);
        brokkr.bug_report.as_mut().expect("the card opened").description =
            iced::widget::text_editor::Content::with_text("the text is too small to read");
        assert!(brokkr.assemble_report().is_some(), "no description, so no preview");
        let mut view = brokkr.bug_report_card(brokkr.bug_report.as_ref().expect("still open"));
        let drawn = drawn(&mut view, window, None, theme::BG);
        assert_drawn_in(
            &drawn,
            "Sent anonymously to tinkeratlas.com",
            caption,
            theme::TEXT_DIM,
            None,
        );
        // The payload is in a box that shows only its first 150 pixels, and
        // those are what is compared.
        let payload = drawn
            .found
            .texts
            .iter()
            .find(|(words, _)| words.starts_with("{\"product\""))
            .map(|(_, bounds)| *bounds)
            .expect("no payload in the preview");
        let (preview, _) = drawn
            .found
            .scrollables
            .iter()
            .copied()
            .find(|(_, content)| *content == payload)
            .expect("no scrollable holds the payload alone");
        assert_drawn_in(
            &drawn,
            "{\"product\"",
            (theme::MONO, theme::CAPTION_SIZE),
            theme::TEXT_DIM,
            Some(preview),
        );
    }

    /// **The menus rest in `TEXT_DIM` and lift to `TEXT` under the pointer**:
    /// File and Help in the bar, and the entries of both menus, a recent file
    /// among them.
    ///
    /// All of them rested in `TEXT_MUTE`, 3.41:1 on the menu and 3.67:1 on
    /// the bar, because they borrowed the section headings' style. Each now
    /// has `theme::menu_item`, and this says it reached the screen.
    #[test]
    fn the_menus_rest_in_text_dim_and_lift_to_text_under_the_pointer() {
        fn both_ways<'a>(view: impl Fn() -> Element<'a, Message>, label: &str) {
            let window = Size::new(1024.0, 768.0);
            let small = (theme::FONT, theme::TEXT_SIZE_SMALL);
            let rest = drawn(&mut view(), window, None, theme::BG);
            assert_drawn_in(&rest, label, small, theme::TEXT_DIM, None);
            let over = centre(rest.found.text(label));
            let lit = drawn(&mut view(), window, Some(over), theme::BG);
            assert_drawn_in(&lit, label, small, theme::TEXT, None);
        }

        let mut brokkr = app();
        // Recorded into a list with no file behind it, so nothing is written
        // anywhere.
        let mut recent = crate::recent::Recent::load_from(None);
        recent.record(&crate::paths::absolute("models/a-recent-sculpt.brokkr"));
        brokkr.recent = recent;

        for label in ["File", "Help"] {
            both_ways(|| brokkr.header(), label);
        }
        for label in ["Open…", "Save As…", "a-recent-sculpt.brokkr"] {
            both_ways(|| brokkr.top_menu_panel(TopMenu::File), label);
        }
        for label in ["Welcome screen", "Report a bug…"] {
            both_ways(|| brokkr.top_menu_panel(TopMenu::Help), label);
        }
    }
}
