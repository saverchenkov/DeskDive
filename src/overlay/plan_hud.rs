//! Floating dual-brain Plan & Execution Visualizer HUD.
//!
//! Renders an obsidian glass overlay (matching DeskDive's native visual
//! language) showing the Cloud Supervisor's structured plan, thinking, and
//! steering alongside the Local Executor's live thinking and recent actions.
//!
//! Three interactive states:
//! - **Expanded**: full checklist timeline, Cloud Supervisor thinking/steer,
//!   and Local Executor live thought + compact action trail.
//! - **Collapsed**: sleek two-line pill with the active step and local thought.
//! - **Hidden**: unobtrusive corner restore chip (or disabled completely when
//!   `ui.plan_hud = "hidden"` in `deskdive.toml`).
//!
//! On Windows, the layered window is created with `WDA_EXCLUDEFROMCAPTURE`
//! (invisible to screenshots so neither model sees it), `WS_EX_NOACTIVATE`
//! (never steals focus), and `PILL_PROPERTY` (clicks do not trigger DeskDive's
//! physical-takeover pause).

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use cosmic_text::{
    Align, Attrs, Buffer, Color, FontSystem, Metrics, Shaping, SwashCache, Weight, Wrap,
};
use tiny_skia::{FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};

use crate::{config::PlanHudMode, desktop::Rect};

// DeskDive obsidian-glass palette (harmonized with `overlay::render`).
const SURFACE: Color = Color::rgba(19, 20, 24, 244);
const SURFACE_CHIP: Color = Color::rgba(19, 20, 24, 236);
const INK: Color = Color::rgb(244, 241, 234);
const INK_SECONDARY: Color = Color::rgb(186, 183, 176);
const INK_MUTED: Color = Color::rgb(134, 132, 126);
const INK_DONE: Color = Color::rgb(112, 111, 106);

const HAIRLINE: Color = Color::rgba(255, 255, 255, 28);
const DIVIDER: Color = Color::rgba(255, 255, 255, 17);
const SHEEN: Color = Color::rgba(255, 255, 255, 16);
const HOVER_WASH: Color = Color::rgba(255, 255, 255, 24);
const RAIL: Color = Color::rgba(255, 255, 255, 26);

const SKY: Color = Color::rgb(125, 211, 252);
const EMERALD: Color = Color::rgb(52, 211, 153);
const AMBER: Color = Color::rgb(251, 191, 36);
const CORAL: Color = Color::rgb(248, 113, 113);

const MAX_VISIBLE_STEPS: usize = 6;
const MAX_VISIBLE_ACTIONS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanStepStatus {
    Done,
    Active,
    Pending,
    Stalled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanStep {
    pub id: u32,
    pub text: String,
    pub status: PlanStepStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionOutcomeKind {
    Verified,
    Executed,
    Uncertain,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionLogItem {
    pub action: String,
    pub outcome: String,
    pub kind: ActionOutcomeKind,
}

#[derive(Clone, Debug)]
pub struct PlanHudSnapshot {
    pub planner_label: String,
    pub executor_label: String,
    pub objective: String,
    pub cloud_reviewing: bool,
    pub cloud_revision: u64,
    pub cloud_verdict: String,
    pub cloud_thinking: String,
    pub cloud_subgoal: String,
    pub cloud_guidance: String,
    pub last_steered_at: Option<Instant>,
    pub plan: Vec<PlanStep>,
    pub local_active: bool,
    pub local_thinking: String,
    pub recent_actions: Vec<ActionLogItem>,
    pub total_steps: u64,
    pub stall_streak: u32,
}

impl Default for PlanHudSnapshot {
    fn default() -> Self {
        Self {
            planner_label: "Cloud".into(),
            executor_label: "Local".into(),
            objective: String::new(),
            cloud_reviewing: false,
            cloud_revision: 0,
            cloud_verdict: String::new(),
            cloud_thinking: String::new(),
            cloud_subgoal: String::new(),
            cloud_guidance: String::new(),
            last_steered_at: None,
            plan: Vec::new(),
            local_active: false,
            local_thinking: String::new(),
            recent_actions: Vec::new(),
            total_steps: 0,
            stall_streak: 0,
        }
    }
}

impl PlanHudSnapshot {
    pub fn progress_counts(&self) -> (usize, usize) {
        let total = self.plan.len();
        let done = self
            .plan
            .iter()
            .filter(|s| s.status == PlanStepStatus::Done)
            .count();
        (done, total)
    }

    pub fn active_step_index_and_text(&self) -> (Option<usize>, String) {
        if let Some((idx, step)) = self
            .plan
            .iter()
            .enumerate()
            .find(|(_, s)| matches!(s.status, PlanStepStatus::Active | PlanStepStatus::Stalled))
        {
            return (Some(idx + 1), step.text.clone());
        }
        if let Some((idx, step)) = self
            .plan
            .iter()
            .enumerate()
            .find(|(_, s)| s.status == PlanStepStatus::Pending)
        {
            return (Some(idx + 1), step.text.clone());
        }
        if !self.cloud_subgoal.trim().is_empty() {
            return (None, self.cloud_subgoal.trim().to_owned());
        }
        if !self.objective.trim().is_empty() {
            return (None, self.objective.trim().to_owned());
        }
        (None, "Ready for dual-brain task".into())
    }

    pub fn local_summary_line(&self) -> String {
        let thought = clean_single_line(&self.local_thinking);
        if !thought.is_empty() {
            return thought;
        }
        if let Some(last) = self.recent_actions.last() {
            return format!("{} · {}", last.action, short_outcome(&last.outcome));
        }
        if self.local_active {
            "Evaluating screen…".into()
        } else {
            "Standing by".into()
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HoverTarget {
    #[default]
    None,
    Toggle,
    Hide,
    Restore,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanHudHitZones {
    pub drag_header: Option<Rect>,
    pub toggle_button: Option<Rect>,
    pub hide_button: Option<Rect>,
    pub restore_chip: Option<Rect>,
}

impl PlanHudHitZones {
    pub fn hover_at(&self, x: i32, y: i32) -> HoverTarget {
        if self.toggle_button.is_some_and(|r| r.contains(x, y)) {
            HoverTarget::Toggle
        } else if self.hide_button.is_some_and(|r| r.contains(x, y)) {
            HoverTarget::Hide
        } else if self.restore_chip.is_some_and(|r| r.contains(x, y)) {
            HoverTarget::Restore
        } else {
            HoverTarget::None
        }
    }
}

fn alpha(c: Color, factor: f32) -> Color {
    let a = (f32::from(c.a()) * factor.clamp(0.0, 1.0)).round() as u8;
    Color::rgba(c.r(), c.g(), c.b(), a)
}

fn mix_color(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let lerp = |x: u8, y: u8| (f32::from(x) * (1.0 - t) + f32::from(y) * t).round() as u8;
    Color::rgba(
        lerp(a.r(), b.r()),
        lerp(a.g(), b.g()),
        lerp(a.b(), b.b()),
        lerp(a.a(), b.a()),
    )
}

fn paint(color: Color) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color_rgba8(color.r(), color.g(), color.b(), color.a());
    p.anti_alias = true;
    p
}

fn fill_path(pixels: &mut Pixmap, path: &Path, color: Color) {
    pixels.fill_path(
        path,
        &paint(color),
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

fn stroke_path(pixels: &mut Pixmap, path: &Path, color: Color, width: f32) {
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    };
    pixels.stroke_path(path, &paint(color), &stroke, Transform::identity(), None);
}

fn fill_rect_f(pixels: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, color: Color) {
    if let Some(r) = tiny_skia::Rect::from_xywh(x, y, w, h) {
        pixels.fill_rect(r, &paint(color), Transform::identity(), None);
    }
}

fn clean_single_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn short_outcome(outcome: &str) -> &str {
    match outcome {
        "verified_confirmed" => "verified",
        "verified_uncertain" => "uncertain",
        "verified_contradicted" => "mismatch",
        "applied_unverified" => "unverified",
        "still_exported" => "saved",
        "block_result" => "done",
        other => other,
    }
}

struct WrappedBlock {
    buffer: Buffer,
    height: u32,
}

fn shape_wrapped(
    fonts: &mut FontSystem,
    text: &str,
    width: u32,
    font_px: f32,
    line_px: f32,
    weight: Weight,
    max_lines: usize,
) -> WrappedBlock {
    let cleaned = clean_single_line(text);
    let mut buffer = Buffer::new_empty(Metrics::new(font_px, line_px));
    let max_h = line_px * max_lines.max(1) as f32;
    buffer.set_size(Some(width.max(1) as f32), Some(max_h + 1.0));
    buffer.set_wrap(Wrap::Word);
    buffer.set_ellipsize(cosmic_text::Ellipsize::End(
        cosmic_text::EllipsizeHeightLimit::Lines(max_lines.max(1)),
    ));
    buffer.set_text(
        &cleaned,
        &Attrs::new().weight(weight),
        Shaping::Advanced,
        Some(Align::Left),
    );
    buffer.shape_until_scroll(fonts, false);
    let lines = buffer.layout_runs().count().clamp(1, max_lines.max(1));
    let height = (lines as f32 * line_px).ceil() as u32;
    WrappedBlock { buffer, height }
}

fn draw_line(
    (fonts, cache): (&mut FontSystem, &mut SwashCache),
    pixels: &mut Pixmap,
    rect: Rect,
    text: &str,
    color: Color,
    font_px: f32,
    weight: Weight,
    align: Align,
) -> i32 {
    super::render::draw_text(
        (fonts, cache),
        pixels,
        rect,
        &clean_single_line(text),
        color,
        (font_px, weight, align),
        false,
    )
}

fn measure_line_w(fonts: &mut FontSystem, text: &str, font_px: f32, weight: Weight) -> u32 {
    let mut buffer = Buffer::new_empty(Metrics::new(font_px, (font_px * 1.4).ceil()));
    buffer.set_wrap(Wrap::None);
    buffer.set_text(
        text,
        &Attrs::new().weight(weight),
        Shaping::Advanced,
        Some(Align::Left),
    );
    buffer.shape_until_scroll(fonts, false);
    buffer
        .layout_runs()
        .next()
        .map_or(0, |r| r.line_w.ceil() as u32)
}

fn draw_card_shell(pixels: &mut Pixmap, radius: f32, s: f32, rim_color: Color, fill_color: Color) {
    let w = pixels.width();
    let h = pixels.height();
    let full = Rect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let Some(outer) = super::render::rounded(full, radius) else {
        return;
    };
    fill_path(pixels, &outer, fill_color);

    // Delicate top-edge specular sheen inside the rounded surface.
    let sheen_x = radius.max(10.0 * s);
    let sheen_w = (w as f32 - 2.0 * sheen_x).max(0.0);
    if sheen_w > 4.0 {
        fill_rect_f(pixels, sheen_x, 1.0 * s, sheen_w, 1.0 * s, SHEEN);
    }

    // Crisp 1px inset hairline rim.
    let inset_px = (0.75 * s).max(0.75);
    let inner_rect = Rect {
        x: 1,
        y: 1,
        width: w.saturating_sub(2),
        height: h.saturating_sub(2),
    };
    if let Some(rim_path) = super::render::rounded(inner_rect, (radius - 1.0).max(2.0)) {
        stroke_path(pixels, &rim_path, rim_color, inset_px);
    }
}

fn draw_chevron_icon(pixels: &mut Pixmap, rect: Rect, up: bool, color: Color, s: f32) {
    let cx = rect.x as f32 + rect.width as f32 * 0.5;
    let cy = rect.y as f32 + rect.height as f32 * 0.5;
    let dx = 4.0 * s;
    let dy = 2.2 * s;
    let mut pb = PathBuilder::new();
    if up {
        pb.move_to(cx - dx, cy + dy);
        pb.line_to(cx, cy - dy);
        pb.line_to(cx + dx, cy + dy);
    } else {
        pb.move_to(cx - dx, cy - dy);
        pb.line_to(cx, cy + dy);
        pb.line_to(cx + dx, cy - dy);
    }
    if let Some(p) = pb.finish() {
        stroke_path(pixels, &p, color, 1.5 * s);
    }
}

fn draw_close_icon(pixels: &mut Pixmap, rect: Rect, color: Color, s: f32) {
    let cx = rect.x as f32 + rect.width as f32 * 0.5;
    let cy = rect.y as f32 + rect.height as f32 * 0.5;
    let d = 3.4 * s;
    let mut pb = PathBuilder::new();
    pb.move_to(cx - d, cy - d);
    pb.line_to(cx + d, cy + d);
    pb.move_to(cx + d, cy - d);
    pb.line_to(cx - d, cy + d);
    if let Some(p) = pb.finish() {
        stroke_path(pixels, &p, color, 1.5 * s);
    }
}

fn draw_icon_button(
    pixels: &mut Pixmap,
    rect: Rect,
    hovered: bool,
    s: f32,
    draw_glyph: impl FnOnce(&mut Pixmap, Rect, Color, f32),
) {
    if hovered {
        let cx = rect.x as f32 + rect.width as f32 * 0.5;
        let cy = rect.y as f32 + rect.height as f32 * 0.5;
        let r = (rect.width.min(rect.height) as f32 * 0.5).max(4.0);
        if let Some(circle) = PathBuilder::from_circle(cx, cy, r) {
            fill_path(pixels, &circle, HOVER_WASH);
        }
    }
    let ink = if hovered { INK } else { INK_MUTED };
    draw_glyph(pixels, rect, ink, s);
}

fn draw_status_dot(pixels: &mut Pixmap, cx: f32, cy: f32, r: f32, color: Color, halo: f32) {
    if halo > 0.02
        && let Some(glow) = PathBuilder::from_circle(cx, cy, r * (1.65 + 0.30 * halo))
    {
        fill_path(pixels, &glow, alpha(color, 0.22 * halo));
    }
    if let Some(dot) = PathBuilder::from_circle(cx, cy, r) {
        fill_path(pixels, &dot, color);
    }
}

fn draw_step_badge(
    pixels: &mut Pixmap,
    cx: f32,
    cy: f32,
    status: PlanStepStatus,
    pulse: f32,
    s: f32,
) {
    let r = 6.2 * s;
    match status {
        PlanStepStatus::Done => {
            if let Some(bg) = PathBuilder::from_circle(cx, cy, r) {
                fill_path(pixels, &bg, alpha(EMERALD, 0.20));
                stroke_path(pixels, &bg, alpha(EMERALD, 0.88), 1.25 * s);
            }
            let mut ck = PathBuilder::new();
            ck.move_to(cx - 2.6 * s, cy + 0.2 * s);
            ck.line_to(cx - 0.6 * s, cy + 2.3 * s);
            ck.line_to(cx + 2.9 * s, cy - 2.1 * s);
            if let Some(p) = ck.finish() {
                stroke_path(pixels, &p, EMERALD, 1.55 * s);
            }
        }
        PlanStepStatus::Active => {
            if let Some(halo) = PathBuilder::from_circle(cx, cy, r + (2.0 + 1.4 * pulse) * s) {
                fill_path(pixels, &halo, alpha(SKY, 0.14 + 0.10 * pulse));
            }
            if let Some(ring) = PathBuilder::from_circle(cx, cy, r) {
                fill_path(pixels, &ring, alpha(SKY, 0.18));
                stroke_path(pixels, &ring, SKY, 1.5 * s);
            }
            if let Some(core) = PathBuilder::from_circle(cx, cy, 2.3 * s) {
                fill_path(pixels, &core, SKY);
            }
        }
        PlanStepStatus::Pending => {
            if let Some(ring) = PathBuilder::from_circle(cx, cy, r - 0.5 * s) {
                fill_path(pixels, &ring, SURFACE);
                stroke_path(pixels, &ring, alpha(INK, 0.24), 1.2 * s);
            }
        }
        PlanStepStatus::Stalled => {
            if let Some(ring) = PathBuilder::from_circle(cx, cy, r) {
                fill_path(pixels, &ring, alpha(AMBER, 0.18));
                stroke_path(pixels, &ring, AMBER, 1.45 * s);
            }
            if let Some(core) = PathBuilder::from_circle(cx, cy, 2.1 * s) {
                fill_path(pixels, &core, AMBER);
            }
        }
    }
}

fn steer_pulse_strength(snapshot: &PlanHudSnapshot, now: Instant) -> f32 {
    if snapshot.cloud_reviewing {
        return 0.72;
    }
    let Some(steered) = snapshot.last_steered_at else {
        return 0.0;
    };
    let elapsed = now.saturating_duration_since(steered).as_secs_f32();
    (1.0 - elapsed / 2.2).clamp(0.0, 1.0)
}

fn border_color_for(snapshot: &PlanHudSnapshot, now: Instant) -> Color {
    let steer = steer_pulse_strength(snapshot, now);
    if steer > 0.02 {
        return mix_color(HAIRLINE, alpha(SKY, 0.58), steer);
    }
    if snapshot.stall_streak >= 2 {
        return alpha(AMBER, 0.45);
    }
    if snapshot.cloud_verdict == "done" {
        return alpha(EMERALD, 0.42);
    }
    HAIRLINE
}

fn draw_progress_hairline(
    pixels: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    rounded_ends: bool,
    snapshot: &PlanHudSnapshot,
    phase: f32,
) {
    let draw_bar = |pixels: &mut Pixmap, bx: f32, bw: f32, color: Color| {
        if bw <= 0.5 {
            return;
        }
        if rounded_ends {
            let r = Rect {
                x: bx.round() as i32,
                y: y.round() as i32,
                width: bw.round().max(1.0) as u32,
                height: h.round().max(1.0) as u32,
            };
            if let Some(p) = super::render::rounded(r, h * 0.5) {
                fill_path(pixels, &p, color);
            }
        } else {
            fill_rect_f(pixels, bx, y, bw, h, color);
        }
    };
    draw_bar(pixels, x, w, Color::rgba(255, 255, 255, 14));
    let (done, total) = snapshot.progress_counts();
    if snapshot.cloud_reviewing {
        // Subtle sweeping sky-cyan indicator while Cloud Supervisor thinks.
        let seg_w = (w * 0.28).max(24.0);
        let travel = (w - seg_w).max(0.0);
        let pos = x + travel * (0.5 - 0.5 * (phase * std::f32::consts::TAU).cos());
        draw_bar(pixels, pos, seg_w, alpha(SKY, 0.85));
    } else if total > 0 {
        let ratio = (done as f32 / total as f32).clamp(0.0, 1.0);
        let fill_w = (w * ratio).max(if done > 0 { 8.0 } else { 0.0 });
        let accent = if done == total || snapshot.cloud_verdict == "done" {
            EMERALD
        } else {
            SKY
        };
        draw_bar(pixels, x, fill_w, alpha(accent, 0.85));
    }
}

/// Pure renderer for all three states (`Expanded`, `Collapsed`, `Hidden` chip).
/// Returns a premultiplied RGBA `Pixmap` and clickable hit-test zones.
pub fn render_plan_card(
    fonts: &mut FontSystem,
    cache: &mut SwashCache,
    snapshot: &PlanHudSnapshot,
    mode: PlanHudMode,
    scale: f32,
    hover: HoverTarget,
    now: Instant,
    anim_phase: f32,
) -> (Pixmap, PlanHudHitZones) {
    let s = scale.clamp(0.75, 2.5);
    let pulse = 0.5 + 0.5 * (anim_phase * std::f32::consts::TAU).sin();
    match mode {
        PlanHudMode::Hidden => render_hidden_chip(snapshot, s, hover, now, pulse),
        PlanHudMode::Collapsed => {
            render_collapsed_pill(fonts, cache, snapshot, s, hover, now, anim_phase, pulse)
        }
        PlanHudMode::Expanded => {
            render_expanded_card(fonts, cache, snapshot, s, hover, now, anim_phase, pulse)
        }
    }
}

fn render_hidden_chip(
    snapshot: &PlanHudSnapshot,
    s: f32,
    hover: HoverTarget,
    now: Instant,
    pulse: f32,
) -> (Pixmap, PlanHudHitZones) {
    let px = |v: f32| (v * s).round() as u32;
    let w = px(50.0).max(28);
    let h = px(28.0).max(20);
    let mut pixels = Pixmap::new(w, h).expect("plan hud chip pixmap");
    let rim = if hover == HoverTarget::Restore {
        alpha(SKY, 0.6)
    } else {
        border_color_for(snapshot, now)
    };
    draw_card_shell(&mut pixels, 14.0 * s, s, rim, SURFACE_CHIP);

    let cy = h as f32 * 0.5;
    let cloud_halo = if snapshot.cloud_reviewing {
        0.5 + 0.5 * pulse
    } else {
        steer_pulse_strength(snapshot, now)
    };
    let local_color = if snapshot.stall_streak >= 2 {
        AMBER
    } else {
        EMERALD
    };
    let local_halo = if snapshot.local_active {
        0.45 + 0.45 * pulse
    } else {
        0.0
    };
    draw_status_dot(&mut pixels, w as f32 * 0.33, cy, 3.0 * s, SKY, cloud_halo);
    draw_status_dot(
        &mut pixels,
        w as f32 * 0.67,
        cy,
        3.0 * s,
        local_color,
        local_halo,
    );

    let hits = PlanHudHitZones {
        restore_chip: Some(Rect {
            x: 0,
            y: 0,
            width: w,
            height: h,
        }),
        ..Default::default()
    };
    (pixels, hits)
}

#[allow(clippy::too_many_arguments)]
fn render_collapsed_pill(
    fonts: &mut FontSystem,
    cache: &mut SwashCache,
    snapshot: &PlanHudSnapshot,
    s: f32,
    hover: HoverTarget,
    now: Instant,
    anim_phase: f32,
    pulse: f32,
) -> (Pixmap, PlanHudHitZones) {
    let px = |v: f32| (v * s).round() as u32;
    let w = px(368.0);
    let h = px(74.0);
    let pad_x = px(15.0);
    let btn_sz = px(22.0);
    let btn_gap = px(4.0);

    let mut pixels = Pixmap::new(w, h).expect("plan hud collapsed pixmap");
    draw_card_shell(
        &mut pixels,
        14.0 * s,
        s,
        border_color_for(snapshot, now),
        SURFACE,
    );

    // Top row: active step title + step count + Expand / Hide vector icons.
    let hide_btn = Rect {
        x: (w - pad_x - btn_sz) as i32,
        y: px(10.0) as i32,
        width: btn_sz,
        height: btn_sz,
    };
    let toggle_btn = Rect {
        x: hide_btn.x - (btn_sz + btn_gap) as i32,
        y: hide_btn.y,
        width: btn_sz,
        height: btn_sz,
    };

    let (done, total) = snapshot.progress_counts();
    let count_label = if total > 0 {
        format!("{done}/{total}")
    } else if snapshot.cloud_revision > 0 {
        format!("r{}", snapshot.cloud_revision)
    } else {
        String::new()
    };
    let count_w = if count_label.is_empty() {
        0
    } else {
        measure_line_w(fonts, &count_label, 11.0 * s, Weight::MEDIUM) + px(10.0)
    };
    let count_x = toggle_btn.x - count_w as i32;
    if !count_label.is_empty() {
        draw_line(
            (fonts, cache),
            &mut pixels,
            Rect {
                x: count_x,
                y: px(12.0) as i32,
                width: count_w.saturating_sub(px(6.0)),
                height: px(18.0),
            },
            &count_label,
            INK_MUTED,
            11.0 * s,
            Weight::MEDIUM,
            Align::Right,
        );
    }

    let (_, step_text) = snapshot.active_step_index_and_text();
    let dot_x = pad_x as f32 + 4.0 * s;
    let row1_cy = 21.0 * s;
    let cloud_halo = if snapshot.cloud_reviewing {
        0.55 + 0.45 * pulse
    } else {
        steer_pulse_strength(snapshot, now)
    };
    draw_status_dot(
        &mut pixels,
        dot_x,
        row1_cy,
        3.4 * s,
        if snapshot.cloud_verdict == "done" {
            EMERALD
        } else {
            SKY
        },
        cloud_halo,
    );

    let title_x = (pad_x + px(15.0)) as i32;
    let title_w = (count_x - title_x - px(6.0) as i32).max(20) as u32;
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: title_x,
            y: px(11.0) as i32,
            width: title_w,
            height: px(20.0),
        },
        &step_text,
        INK,
        13.0 * s,
        Weight::SEMIBOLD,
        Align::Left,
    );

    // Bottom row: local executor live short thought + optional subtle cloud sync tag.
    let row2_cy = 46.5 * s;
    let local_color = if snapshot.stall_streak >= 2 {
        AMBER
    } else {
        EMERALD
    };
    draw_status_dot(
        &mut pixels,
        dot_x,
        row2_cy,
        2.8 * s,
        local_color,
        if snapshot.local_active {
            0.4 + 0.5 * pulse
        } else {
            0.0
        },
    );

    let sync_tag = if snapshot.cloud_reviewing {
        Some(format!("{} syncing", snapshot.planner_label))
    } else if steer_pulse_strength(snapshot, now) > 0.1 {
        Some("steered".into())
    } else {
        None
    };
    let tag_w = sync_tag.as_deref().map_or(0, |t| {
        measure_line_w(fonts, t, 10.5 * s, Weight::MEDIUM) + px(10.0)
    });
    let local_w = (w as i32 - title_x - pad_x as i32 - tag_w as i32).max(20) as u32;
    let local_line = snapshot.local_summary_line();
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: title_x,
            y: px(37.0) as i32,
            width: local_w,
            height: px(19.0),
        },
        &local_line,
        INK_SECONDARY,
        11.5 * s,
        Weight::NORMAL,
        Align::Left,
    );
    if let Some(tag) = sync_tag {
        draw_line(
            (fonts, cache),
            &mut pixels,
            Rect {
                x: (w - pad_x - tag_w) as i32,
                y: px(38.0) as i32,
                width: tag_w,
                height: px(18.0),
            },
            &tag,
            alpha(SKY, 0.9),
            10.5 * s,
            Weight::MEDIUM,
            Align::Right,
        );
    }

    draw_icon_button(
        &mut pixels,
        toggle_btn,
        hover == HoverTarget::Toggle,
        s,
        |p, r, c, sc| draw_chevron_icon(p, r, false, c, sc),
    );
    draw_icon_button(
        &mut pixels,
        hide_btn,
        hover == HoverTarget::Hide,
        s,
        draw_close_icon,
    );

    // Micro-progress hairline neatly inset above the bottom edge.
    let bar_inset = 15.0 * s;
    draw_progress_hairline(
        &mut pixels,
        bar_inset,
        h as f32 - 6.0 * s,
        (w as f32 - 2.0 * bar_inset).max(12.0),
        2.0 * s,
        true,
        snapshot,
        anim_phase,
    );

    let hits = PlanHudHitZones {
        drag_header: Some(Rect {
            x: 0,
            y: 0,
            width: toggle_btn.x.max(0) as u32,
            height: h,
        }),
        toggle_button: Some(toggle_btn),
        hide_button: Some(hide_btn),
        restore_chip: None,
    };
    (pixels, hits)
}

#[allow(clippy::too_many_arguments)]
fn render_expanded_card(
    fonts: &mut FontSystem,
    cache: &mut SwashCache,
    snapshot: &PlanHudSnapshot,
    s: f32,
    hover: HoverTarget,
    now: Instant,
    anim_phase: f32,
    pulse: f32,
) -> (Pixmap, PlanHudHitZones) {
    let px = |v: f32| (v * s).round() as u32;
    let w = px(398.0);
    let pad_x = px(18.0);
    let inner_w = w.saturating_sub(pad_x * 2);
    let btn_sz = px(22.0);
    let btn_gap = px(4.0);

    // Pre-shape wrapped text blocks so card height adapts tightly with zero dead space.
    let header_h = px(40.0);
    let progress_h = px(2.0);

    let visible_steps = snapshot.plan.len().min(MAX_VISIBLE_STEPS);
    let extra_steps = snapshot.plan.len().saturating_sub(MAX_VISIBLE_STEPS);
    let step_row_h = px(27.0);
    let plan_section_h = if visible_steps > 0 {
        px(10.0)
            + visible_steps as u32 * step_row_h
            + if extra_steps > 0 { px(18.0) } else { 0 }
            + px(10.0)
    } else {
        px(40.0)
    };

    let guidance_text = if !snapshot.cloud_guidance.trim().is_empty() {
        snapshot.cloud_guidance.trim().to_owned()
    } else if !snapshot.cloud_subgoal.trim().is_empty() {
        snapshot.cloud_subgoal.trim().to_owned()
    } else if snapshot.cloud_reviewing {
        format!("{} is analyzing the screen…", snapshot.planner_label)
    } else {
        "Waiting for first cloud review…".into()
    };
    let guidance_block = shape_wrapped(
        fonts,
        &guidance_text,
        inner_w,
        12.5 * s,
        17.5 * s,
        Weight::MEDIUM,
        2,
    );

    let thinking_clean = clean_single_line(&snapshot.cloud_thinking);
    let thinking_block = (!thinking_clean.is_empty()).then(|| {
        shape_wrapped(
            fonts,
            &thinking_clean,
            inner_w.saturating_sub(px(10.0)),
            11.5 * s,
            16.0 * s,
            Weight::NORMAL,
            2,
        )
    });

    let supervisor_section_h = px(11.0)
        + px(18.0) // micro-header
        + px(4.0)
        + guidance_block.height
        + thinking_block
            .as_ref()
            .map_or(0, |b| px(6.0) + b.height)
        + px(11.0);

    let local_msg = snapshot.local_summary_line();
    let local_block = shape_wrapped(
        fonts,
        &local_msg,
        inner_w,
        12.0 * s,
        17.0 * s,
        Weight::NORMAL,
        2,
    );
    let action_count = snapshot.recent_actions.len().min(MAX_VISIBLE_ACTIONS);
    let action_row_h = px(18.0);
    let local_section_h = px(11.0)
        + px(18.0) // micro-header
        + px(4.0)
        + local_block.height
        + if action_count > 0 {
            px(6.0) + action_count as u32 * action_row_h
        } else {
            0
        }
        + px(13.0);

    let total_h = header_h + progress_h + plan_section_h + supervisor_section_h + local_section_h;
    let mut pixels = Pixmap::new(w, total_h).expect("plan hud expanded pixmap");
    draw_card_shell(
        &mut pixels,
        14.0 * s,
        s,
        border_color_for(snapshot, now),
        SURFACE,
    );

    // ── Header (draggable) ───────────────────────────────────────────────
    let hide_btn = Rect {
        x: (w - pad_x - btn_sz) as i32,
        y: px(9.0) as i32,
        width: btn_sz,
        height: btn_sz,
    };
    let toggle_btn = Rect {
        x: hide_btn.x - (btn_sz + btn_gap) as i32,
        y: hide_btn.y,
        width: btn_sz,
        height: btn_sz,
    };

    let header_cy = header_h as f32 * 0.5;
    let mut cursor_x = pad_x as f32;

    // Cloud dot + planner label
    let cloud_halo = if snapshot.cloud_reviewing {
        0.55 + 0.45 * pulse
    } else {
        steer_pulse_strength(snapshot, now)
    };
    draw_status_dot(
        &mut pixels,
        cursor_x + 3.5 * s,
        header_cy,
        3.2 * s,
        SKY,
        cloud_halo,
    );
    cursor_x += 12.0 * s;

    let planner_w = measure_line_w(fonts, &snapshot.planner_label, 12.0 * s, Weight::SEMIBOLD);
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: cursor_x.round() as i32,
            y: px(11.0) as i32,
            width: planner_w + px(4.0),
            height: px(18.0),
        },
        &snapshot.planner_label,
        INK,
        12.0 * s,
        Weight::SEMIBOLD,
        Align::Left,
    );
    cursor_x += planner_w as f32 + 8.0 * s;

    // Subtle separator dot
    if let Some(sep) = PathBuilder::from_circle(cursor_x, header_cy, 1.3 * s) {
        fill_path(&mut pixels, &sep, alpha(INK, 0.25));
    }
    cursor_x += 8.0 * s;

    // Local dot + executor label
    let local_color = if snapshot.stall_streak >= 2 {
        AMBER
    } else {
        EMERALD
    };
    draw_status_dot(
        &mut pixels,
        cursor_x + 3.0 * s,
        header_cy,
        3.0 * s,
        local_color,
        if snapshot.local_active {
            0.4 + 0.5 * pulse
        } else {
            0.0
        },
    );
    cursor_x += 11.0 * s;

    let exec_w = measure_line_w(fonts, &snapshot.executor_label, 12.0 * s, Weight::MEDIUM);
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: cursor_x.round() as i32,
            y: px(11.0) as i32,
            width: exec_w + px(4.0),
            height: px(18.0),
        },
        &snapshot.executor_label,
        INK_SECONDARY,
        12.0 * s,
        Weight::MEDIUM,
        Align::Left,
    );

    // Right-aligned step progress counter
    let (done, total) = snapshot.progress_counts();
    let meta = if total > 0 {
        format!("{done} / {total}")
    } else if snapshot.cloud_revision > 0 {
        format!("rev {}", snapshot.cloud_revision)
    } else {
        String::new()
    };
    if !meta.is_empty() {
        let meta_w = measure_line_w(fonts, &meta, 11.0 * s, Weight::MEDIUM) + px(6.0);
        draw_line(
            (fonts, cache),
            &mut pixels,
            Rect {
                x: toggle_btn.x - meta_w as i32 - px(6.0) as i32,
                y: px(11.0) as i32,
                width: meta_w,
                height: px(18.0),
            },
            &meta,
            INK_MUTED,
            11.0 * s,
            Weight::MEDIUM,
            Align::Right,
        );
    }

    draw_icon_button(
        &mut pixels,
        toggle_btn,
        hover == HoverTarget::Toggle,
        s,
        |p, r, c, sc| draw_chevron_icon(p, r, true, c, sc),
    );
    draw_icon_button(
        &mut pixels,
        hide_btn,
        hover == HoverTarget::Hide,
        s,
        draw_close_icon,
    );

    // ── Progress hairline ────────────────────────────────────────────────
    draw_progress_hairline(
        &mut pixels,
        1.0,
        header_h as f32,
        (w as f32 - 2.0).max(1.0),
        progress_h as f32,
        false,
        snapshot,
        anim_phase,
    );

    // ── Section 1: Plan Timeline ─────────────────────────────────────────
    let mut y = (header_h + progress_h) as i32;
    if visible_steps > 0 {
        y += px(10.0) as i32;
        let rail_x = pad_x as f32 + 10.0 * s;

        // Connected vertical rail behind the step circles.
        if visible_steps > 1 {
            let first_cy = y as f32 + step_row_h as f32 * 0.5;
            let last_cy = first_cy + (visible_steps - 1) as f32 * step_row_h as f32;
            fill_rect_f(
                &mut pixels,
                rail_x - 0.5 * s,
                first_cy + 6.5 * s,
                1.0 * s,
                (last_cy - first_cy - 13.0 * s).max(0.0),
                RAIL,
            );
        }

        for step in snapshot.plan.iter().take(MAX_VISIBLE_STEPS) {
            let is_active = matches!(
                step.status,
                PlanStepStatus::Active | PlanStepStatus::Stalled
            );
            if is_active {
                let row_rect = Rect {
                    x: (pad_x - px(8.0)) as i32,
                    y: y + px(1.0) as i32,
                    width: inner_w + px(16.0),
                    height: step_row_h.saturating_sub(px(2.0)),
                };
                if let Some(bg) = super::render::rounded(row_rect, 7.0 * s) {
                    let wash = if step.status == PlanStepStatus::Stalled {
                        alpha(AMBER, 0.09)
                    } else {
                        alpha(SKY, 0.08)
                    };
                    fill_path(&mut pixels, &bg, wash);
                }
                // Crisp 2.5px left accent pill on active row
                let pill_rect = Rect {
                    x: (pad_x - px(8.0)) as i32,
                    y: y + px(5.0) as i32,
                    width: px(2.5).max(2),
                    height: step_row_h.saturating_sub(px(10.0)),
                };
                if let Some(pill) = super::render::rounded(pill_rect, 1.5 * s) {
                    fill_path(
                        &mut pixels,
                        &pill,
                        if step.status == PlanStepStatus::Stalled {
                            AMBER
                        } else {
                            SKY
                        },
                    );
                }
            }

            let row_cy = y as f32 + step_row_h as f32 * 0.5;
            draw_step_badge(&mut pixels, rail_x, row_cy, step.status, pulse, s);

            let text_x = (pad_x + px(26.0)) as i32;
            let text_w = inner_w.saturating_sub(px(28.0));
            let (color, weight) = match step.status {
                PlanStepStatus::Done => (INK_DONE, Weight::NORMAL),
                PlanStepStatus::Active => (INK, Weight::SEMIBOLD),
                PlanStepStatus::Pending => (INK_SECONDARY, Weight::NORMAL),
                PlanStepStatus::Stalled => (AMBER, Weight::SEMIBOLD),
            };
            draw_line(
                (fonts, cache),
                &mut pixels,
                Rect {
                    x: text_x,
                    y: y + px(4.0) as i32,
                    width: text_w,
                    height: step_row_h.saturating_sub(px(6.0)),
                },
                &step.text,
                color,
                12.5 * s,
                weight,
                Align::Left,
            );

            y += step_row_h as i32;
        }

        if extra_steps > 0 {
            draw_line(
                (fonts, cache),
                &mut pixels,
                Rect {
                    x: (pad_x + px(22.0)) as i32,
                    y: y + px(1.0) as i32,
                    width: inner_w.saturating_sub(px(22.0)),
                    height: px(16.0),
                },
                &format!("+{extra_steps} more steps"),
                INK_MUTED,
                11.0 * s,
                Weight::NORMAL,
                Align::Left,
            );
            y += px(18.0) as i32;
        }
        y += px(10.0) as i32;
    } else {
        let placeholder = if !snapshot.objective.trim().is_empty() {
            snapshot.objective.trim()
        } else {
            "Awaiting plan from Cloud Supervisor…"
        };
        draw_line(
            (fonts, cache),
            &mut pixels,
            Rect {
                x: pad_x as i32,
                y: y + px(10.0) as i32,
                width: inner_w,
                height: px(20.0),
            },
            placeholder,
            INK_SECONDARY,
            12.5 * s,
            Weight::MEDIUM,
            Align::Left,
        );
        y += px(40.0) as i32;
    }

    // ── Section 2: Cloud Supervisor Thinking & Steering ──────────────────
    fill_rect_f(
        &mut pixels,
        pad_x as f32,
        y as f32,
        inner_w as f32,
        1.0,
        DIVIDER,
    );
    y += px(11.0) as i32;

    let sup_label = if snapshot.cloud_revision > 0 {
        format!("SUPERVISOR · REV {}", snapshot.cloud_revision)
    } else {
        "SUPERVISOR".into()
    };
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: pad_x as i32,
            y,
            width: inner_w / 2 + px(40.0),
            height: px(16.0),
        },
        &sup_label,
        alpha(SKY, 0.88),
        10.0 * s,
        Weight::SEMIBOLD,
        Align::Left,
    );

    let (verdict_text, verdict_color) = if snapshot.cloud_reviewing {
        ("SYNCING", SKY)
    } else {
        match snapshot.cloud_verdict.as_str() {
            "on_track" => ("ON TRACK", EMERALD),
            "steer" => ("STEERING", SKY),
            "done" => ("DONE", EMERALD),
            _ => ("STANDBY", INK_MUTED),
        }
    };
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: (pad_x + inner_w / 2) as i32,
            y,
            width: inner_w / 2,
            height: px(16.0),
        },
        verdict_text,
        alpha(verdict_color, 0.92),
        10.0 * s,
        Weight::SEMIBOLD,
        Align::Right,
    );
    y += px(22.0) as i32;

    let mut guidance_buf = guidance_block.buffer;
    super::render::draw_buffer(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: pad_x as i32,
            y,
            width: inner_w,
            height: guidance_block.height,
        },
        INK,
        &mut guidance_buf,
    );
    y += guidance_block.height as i32;

    if let Some(mut think) = thinking_block {
        y += px(6.0) as i32;
        fill_rect_f(
            &mut pixels,
            pad_x as f32 + 1.0,
            y as f32 + 2.0 * s,
            2.0 * s,
            (think.height as f32 - 4.0 * s).max(6.0),
            alpha(SKY, 0.36),
        );
        super::render::draw_buffer(
            (fonts, cache),
            &mut pixels,
            Rect {
                x: (pad_x + px(10.0)) as i32,
                y,
                width: inner_w.saturating_sub(px(10.0)),
                height: think.height,
            },
            INK_MUTED,
            &mut think.buffer,
        );
        y += think.height as i32;
    }
    y += px(11.0) as i32;

    // ── Section 3: Local Executor Live Thinking & Action Trail ───────────
    fill_rect_f(
        &mut pixels,
        pad_x as f32,
        y as f32,
        inner_w as f32,
        1.0,
        DIVIDER,
    );
    y += px(11.0) as i32;

    let (exec_status, exec_color) = if snapshot.stall_streak >= 2 {
        ("STALLED", AMBER)
    } else if snapshot.local_active {
        ("ACTING", EMERALD)
    } else {
        ("IDLE", INK_MUTED)
    };
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: pad_x as i32,
            y,
            width: inner_w / 2 + px(40.0),
            height: px(16.0),
        },
        "LOCAL EXECUTOR",
        alpha(exec_color, 0.90),
        10.0 * s,
        Weight::SEMIBOLD,
        Align::Left,
    );
    draw_line(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: (pad_x + inner_w / 2) as i32,
            y,
            width: inner_w / 2,
            height: px(16.0),
        },
        exec_status,
        alpha(exec_color, 0.92),
        10.0 * s,
        Weight::SEMIBOLD,
        Align::Right,
    );
    y += px(22.0) as i32;

    let mut local_buf = local_block.buffer;
    super::render::draw_buffer(
        (fonts, cache),
        &mut pixels,
        Rect {
            x: pad_x as i32,
            y,
            width: inner_w,
            height: local_block.height,
        },
        INK,
        &mut local_buf,
    );
    y += local_block.height as i32;

    if action_count > 0 {
        y += px(6.0) as i32;
        let skip = snapshot.recent_actions.len().saturating_sub(action_count);
        for item in snapshot.recent_actions.iter().skip(skip) {
            let dot_color = match item.kind {
                ActionOutcomeKind::Verified => EMERALD,
                ActionOutcomeKind::Executed => SKY,
                ActionOutcomeKind::Uncertain => AMBER,
                ActionOutcomeKind::Failed => CORAL,
            };
            draw_status_dot(
                &mut pixels,
                pad_x as f32 + 3.5 * s,
                y as f32 + action_row_h as f32 * 0.5,
                2.2 * s,
                alpha(dot_color, 0.9),
                0.0,
            );
            let outcome_txt = short_outcome(&item.outcome);
            let outcome_w = measure_line_w(fonts, outcome_txt, 10.5 * s, Weight::MEDIUM) + px(6.0);
            let act_x = (pad_x + px(12.0)) as i32;
            let act_w = inner_w.saturating_sub(px(14.0) + outcome_w);
            draw_line(
                (fonts, cache),
                &mut pixels,
                Rect {
                    x: act_x,
                    y: y + px(1.0) as i32,
                    width: act_w,
                    height: action_row_h.saturating_sub(px(2.0)),
                },
                &item.action,
                INK_MUTED,
                11.0 * s,
                Weight::NORMAL,
                Align::Left,
            );
            draw_line(
                (fonts, cache),
                &mut pixels,
                Rect {
                    x: (pad_x + inner_w - outcome_w) as i32,
                    y: y + px(1.0) as i32,
                    width: outcome_w,
                    height: action_row_h.saturating_sub(px(2.0)),
                },
                outcome_txt,
                alpha(dot_color, 0.85),
                10.5 * s,
                Weight::MEDIUM,
                Align::Right,
            );
            y += action_row_h as i32;
        }
    }

    let hits = PlanHudHitZones {
        drag_header: Some(Rect {
            x: 0,
            y: 0,
            width: toggle_btn.x.max(0) as u32,
            height: header_h,
        }),
        toggle_button: Some(toggle_btn),
        hide_button: Some(hide_btn),
        restore_chip: None,
    };
    (pixels, hits)
}

// ── Live Overlay Window Handle ───────────────────────────────────────────────

#[derive(Clone)]
pub struct PlanHudHandle {
    state: Arc<Mutex<PlanHudSnapshot>>,
    #[cfg(target_os = "windows")]
    inner: Option<Arc<win32_host::Win32PlanHud>>,
}

impl PlanHudHandle {
    /// Start a live floating Plan Visualizer HUD (or return a no-op handle if
    /// `initial_mode == PlanHudMode::Hidden` or during unit tests).
    pub fn start(
        initial_mode: PlanHudMode,
        planner_label: String,
        executor_label: String,
        hud_scale: Option<f32>,
    ) -> Self {
        let initial = PlanHudSnapshot {
            planner_label,
            executor_label,
            ..Default::default()
        };
        let state = Arc::new(Mutex::new(initial));
        #[cfg(target_os = "windows")]
        let inner = if initial_mode == PlanHudMode::Hidden || cfg!(test) {
            None
        } else {
            win32_host::Win32PlanHud::spawn(Arc::clone(&state), initial_mode, hud_scale)
                .map(Arc::new)
                .ok()
        };
        #[cfg(not(target_os = "windows"))]
        let _ = (initial_mode, hud_scale);

        Self {
            state,
            #[cfg(target_os = "windows")]
            inner,
        }
    }

    /// Create an in-memory handle without spawning any native window.
    #[cfg(test)]
    pub fn headless(planner_label: String, executor_label: String) -> Self {
        Self {
            state: Arc::new(Mutex::new(PlanHudSnapshot {
                planner_label,
                executor_label,
                ..Default::default()
            })),
            #[cfg(target_os = "windows")]
            inner: None,
        }
    }

    pub fn update(&self, mutate: impl FnOnce(&mut PlanHudSnapshot)) {
        if let Ok(mut guard) = self.state.lock() {
            mutate(&mut guard);
        }
        #[cfg(target_os = "windows")]
        if let Some(host) = &self.inner {
            host.notify();
        }
    }

    pub fn snapshot(&self) -> PlanHudSnapshot {
        self.state.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

#[cfg(target_os = "windows")]
mod win32_host {
    use super::*;
    use std::{
        cell::RefCell,
        io,
        ptr::{null, null_mut},
        sync::atomic::{AtomicBool, AtomicIsize, Ordering},
        thread::{self, JoinHandle},
        time::Duration,
    };

    use windows_sys::{
        Win32::{
            Foundation::{
                ERROR_CLASS_ALREADY_EXISTS, GetLastError, HWND, LPARAM, LRESULT, POINT, RECT, SIZE,
                SetLastError, WPARAM,
            },
            Graphics::Gdi::{AC_SRC_ALPHA, AC_SRC_OVER, BLENDFUNCTION, ClientToScreen},
            System::LibraryLoader::GetModuleHandleW,
            UI::{
                HiDpi::GetDpiForWindow,
                Input::KeyboardAndMouse::{
                    GetCapture, ReleaseCapture, SetCapture, TME_LEAVE, TRACKMOUSEEVENT,
                    TrackMouseEvent,
                },
                WindowsAndMessaging::*,
            },
        },
        core::{PCWSTR, w},
    };

    use crate::desktop::win32::{PILL_PROPERTY, gdi::Dib, is_own_input};

    const CLASS: PCWSTR = w!("DeskDive.PlanHud");
    const WM_PLAN_WAKE: u32 = WM_APP + 21;
    const WM_PLAN_QUIT: u32 = WM_APP + 22;
    const WM_MOUSELEAVE: u32 = 0x02A3;
    const ANIM_TIMER_ID: usize = 1;

    struct WindowState {
        mode: PlanHudMode,
        last_visible_mode: PlanHudMode,
        hover: HoverTarget,
        hits: PlanHudHitZones,
        origin: (i32, i32),
        dragging: Option<((i32, i32), (i32, i32))>,
        tracking: bool,
        dirty: bool,
    }

    impl WindowState {
        fn new(mode: PlanHudMode) -> Self {
            Self {
                mode,
                last_visible_mode: if mode == PlanHudMode::Hidden {
                    PlanHudMode::Expanded
                } else {
                    mode
                },
                hover: HoverTarget::None,
                hits: PlanHudHitZones::default(),
                origin: (24, 24),
                dragging: None,
                tracking: false,
                dirty: true,
            }
        }
    }

    thread_local! {
        static WIN_STATE: RefCell<Option<WindowState>> = const { RefCell::new(None) };
    }

    pub(super) struct Win32PlanHud {
        hwnd: AtomicIsize,
        closed: AtomicBool,
        thread: Mutex<Option<JoinHandle<()>>>,
    }

    impl Win32PlanHud {
        pub(super) fn spawn(
            shared: Arc<Mutex<PlanHudSnapshot>>,
            initial_mode: PlanHudMode,
            hud_scale: Option<f32>,
        ) -> io::Result<Self> {
            let (ready_tx, ready_rx) = std::sync::mpsc::channel::<io::Result<isize>>();
            let handle = thread::Builder::new()
                .name("deskdive-plan-hud".into())
                .spawn(move || run_window_loop(shared, initial_mode, hud_scale, ready_tx))?;
            let hwnd = ready_rx
                .recv()
                .map_err(|_| io::Error::other("Plan HUD thread exited early"))??;
            Ok(Self {
                hwnd: AtomicIsize::new(hwnd),
                closed: AtomicBool::new(false),
                thread: Mutex::new(Some(handle)),
            })
        }

        pub(super) fn notify(&self) {
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            let raw = self.hwnd.load(Ordering::Acquire);
            if raw != 0 {
                unsafe {
                    PostMessageW(raw as HWND, WM_PLAN_WAKE, 0, 0);
                }
            }
        }
    }

    impl Drop for Win32PlanHud {
        fn drop(&mut self) {
            self.closed.store(true, Ordering::Release);
            let raw = self.hwnd.swap(0, Ordering::AcqRel);
            if raw != 0 {
                unsafe {
                    PostMessageW(raw as HWND, WM_PLAN_QUIT, 0, 0);
                }
            }
            if let Ok(mut slot) = self.thread.lock()
                && let Some(join) = slot.take()
            {
                let _ = join.join();
            }
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        let x = i32::from(lp as i16);
        let y = i32::from((lp >> 16) as i16);
        match msg {
            WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
            WM_PLAN_WAKE => {
                WIN_STATE.with_borrow_mut(|s| {
                    if let Some(st) = s {
                        st.dirty = true;
                    }
                });
                return 0;
            }
            WM_PLAN_QUIT => {
                unsafe { DestroyWindow(hwnd) };
                return 0;
            }
            WM_DESTROY => {
                unsafe { PostQuitMessage(0) };
                return 0;
            }
            WM_TIMER if wp == ANIM_TIMER_ID => {
                WIN_STATE.with_borrow_mut(|s| {
                    if let Some(st) = s {
                        st.dirty = true;
                    }
                });
                return 0;
            }
            WM_MOUSEMOVE if !is_own_input() => {
                WIN_STATE.with_borrow_mut(|slot| {
                    let Some(st) = slot else { return };
                    if !st.tracking {
                        let mut tme = TRACKMOUSEEVENT {
                            cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                            dwFlags: TME_LEAVE,
                            hwndTrack: hwnd,
                            dwHoverTime: 0,
                        };
                        if unsafe { TrackMouseEvent(&mut tme) } != 0 {
                            st.tracking = true;
                        }
                    }
                    if let Some((start_cursor, start_origin)) = st.dragging {
                        let mut pt = POINT { x, y };
                        if unsafe { ClientToScreen(hwnd, &mut pt) } != 0 {
                            st.origin = (
                                start_origin.0 + (pt.x - start_cursor.0),
                                start_origin.1 + (pt.y - start_cursor.1),
                            );
                            st.dirty = true;
                        }
                        return;
                    }
                    let next_hover = st.hits.hover_at(x, y);
                    if next_hover != st.hover {
                        st.hover = next_hover;
                        st.dirty = true;
                    }
                });
                return 0;
            }
            WM_MOUSELEAVE => {
                WIN_STATE.with_borrow_mut(|slot| {
                    if let Some(st) = slot {
                        st.tracking = false;
                        if st.hover != HoverTarget::None {
                            st.hover = HoverTarget::None;
                            st.dirty = true;
                        }
                    }
                });
                return 0;
            }
            WM_LBUTTONDOWN if !is_own_input() => {
                WIN_STATE.with_borrow_mut(|slot| {
                    let Some(st) = slot else { return };
                    match st.hits.hover_at(x, y) {
                        HoverTarget::Toggle => {
                            st.mode = match st.mode {
                                PlanHudMode::Expanded => PlanHudMode::Collapsed,
                                PlanHudMode::Collapsed => PlanHudMode::Expanded,
                                PlanHudMode::Hidden => st.last_visible_mode,
                            };
                            st.last_visible_mode = st.mode;
                            st.hover = HoverTarget::None;
                            st.dirty = true;
                        }
                        HoverTarget::Hide => {
                            if st.mode != PlanHudMode::Hidden {
                                st.last_visible_mode = st.mode;
                            }
                            st.mode = PlanHudMode::Hidden;
                            st.hover = HoverTarget::None;
                            st.dirty = true;
                        }
                        HoverTarget::Restore => {
                            st.mode = st.last_visible_mode;
                            st.hover = HoverTarget::None;
                            st.dirty = true;
                        }
                        HoverTarget::None => {
                            if st.hits.drag_header.is_some_and(|r| r.contains(x, y)) {
                                let mut pt = POINT { x, y };
                                if unsafe { ClientToScreen(hwnd, &mut pt) } != 0 {
                                    st.dragging = Some(((pt.x, pt.y), st.origin));
                                    unsafe { SetCapture(hwnd) };
                                }
                            }
                        }
                    }
                });
                return 0;
            }
            WM_LBUTTONUP => {
                WIN_STATE.with_borrow_mut(|slot| {
                    if let Some(st) = slot {
                        st.dragging = None;
                    }
                });
                if unsafe { GetCapture() } == hwnd {
                    unsafe { ReleaseCapture() };
                }
                return 0;
            }
            WM_CAPTURECHANGED => {
                WIN_STATE.with_borrow_mut(|slot| {
                    if let Some(st) = slot {
                        st.dragging = None;
                    }
                });
                return 0;
            }
            _ => {}
        }
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    fn create_protected_window() -> io::Result<HWND> {
        let instance = unsafe { GetModuleHandleW(null()) };
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: instance,
            lpszClassName: CLASS,
            hCursor: unsafe { LoadCursorW(null_mut(), IDC_ARROW) },
            ..Default::default()
        };
        if unsafe { RegisterClassW(&wc) } == 0
            && unsafe { GetLastError() } != ERROR_CLASS_ALREADY_EXISTS
        {
            return Err(io::Error::last_os_error());
        }
        // Create hidden plain popup first, set WDA_EXCLUDEFROMCAPTURE, then add WS_EX_LAYERED
        // (same Windows 10/11 compatibility sequence as DeskDive's primary overlay).
        let base_ex = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST;
        let hwnd = unsafe {
            CreateWindowExW(
                base_ex,
                CLASS,
                null(),
                WS_POPUP,
                24,
                24,
                1,
                1,
                null_mut(),
                null_mut(),
                instance,
                null(),
            )
        };
        if hwnd.is_null() {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            SetLastError(0);
            let _ = SetWindowLongW(hwnd, GWL_EXSTYLE, (base_ex | WS_EX_LAYERED) as i32);
            // Register with DeskDive's mouse hook as an overlay surface so clicks
            // on expand/collapse/hide never trigger PhysicalTakeover.
            let _ = SetPropW(hwnd, PILL_PROPERTY, 1usize as _);
        }
        Ok(hwnd)
    }

    fn upload_layered(hwnd: HWND, dib: &mut Option<Dib>, pixmap: &Pixmap, origin: (i32, i32)) {
        let size = (pixmap.width(), pixmap.height());
        if dib.as_ref().is_none_or(|d| d.size != size) {
            match Dib::new(size.0, size.1) {
                Ok(new_dib) => *dib = Some(new_dib),
                Err(_) => return,
            }
        }
        let full = [Rect {
            x: 0,
            y: 0,
            width: size.0,
            height: size.1,
        }];
        let Some(Ok(Some((dc, dirty_rect)))) =
            dib.as_mut().map(|d| d.upload_rects(pixmap.data(), &full))
        else {
            return;
        };
        let dirty = RECT {
            left: dirty_rect.x,
            top: dirty_rect.y,
            right: dirty_rect.x + dirty_rect.width as i32,
            bottom: dirty_rect.y + dirty_rect.height as i32,
        };
        let loc = POINT {
            x: origin.0,
            y: origin.1,
        };
        let sz = SIZE {
            cx: size.0 as i32,
            cy: size.1 as i32,
        };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        let src_pt = POINT::default();
        let info = UPDATELAYEREDWINDOWINFO {
            cbSize: size_of::<UPDATELAYEREDWINDOWINFO>() as u32,
            pptDst: &loc,
            psize: &sz,
            hdcSrc: dc,
            pptSrc: &src_pt,
            pblend: &blend,
            dwFlags: ULW_ALPHA,
            prcDirty: &dirty,
            ..Default::default()
        };
        unsafe {
            let _ = UpdateLayeredWindowIndirect(hwnd, &info);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
            );
        }
    }

    fn run_window_loop(
        shared: Arc<Mutex<PlanHudSnapshot>>,
        initial_mode: PlanHudMode,
        hud_scale: Option<f32>,
        ready_tx: std::sync::mpsc::Sender<io::Result<isize>>,
    ) {
        let hwnd = match create_protected_window() {
            Ok(h) => h,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };
        WIN_STATE.with_borrow_mut(|slot| {
            *slot = Some(WindowState::new(initial_mode));
        });
        let _ = ready_tx.send(Ok(hwnd as isize));

        let mut fonts = super::super::render::font_system();
        let mut cache = SwashCache::new();
        let mut dib: Option<Dib> = None;
        let started = Instant::now();
        let mut timer_active = false;

        let render_now = |fonts: &mut FontSystem,
                          cache: &mut SwashCache,
                          dib: &mut Option<Dib>,
                          timer_active: &mut bool| {
            let snap = shared.lock().map(|g| g.clone()).unwrap_or_default();
            let now = Instant::now();
            let dpi = unsafe { GetDpiForWindow(hwnd) };
            let scale = hud_scale.unwrap_or_else(|| {
                if dpi > 0 {
                    (dpi as f32 / 96.0).clamp(1.0, 2.5)
                } else {
                    1.0
                }
            });
            let anim_phase = (now.saturating_duration_since(started).as_secs_f32() / 1.8).fract();

            let (mode, hover, origin) = WIN_STATE.with_borrow(|slot| {
                let st = slot.as_ref().unwrap();
                (st.mode, st.hover, st.origin)
            });

            let (pixmap, hits) =
                render_plan_card(fonts, cache, &snap, mode, scale, hover, now, anim_phase);
            upload_layered(hwnd, dib, &pixmap, origin);

            let wants_anim = snap.cloud_reviewing
                || snap.local_active
                || steer_pulse_strength(&snap, now) > 0.02;
            if wants_anim && !*timer_active {
                unsafe { SetTimer(hwnd, ANIM_TIMER_ID, 66, None) };
                *timer_active = true;
            } else if !wants_anim && *timer_active {
                unsafe { KillTimer(hwnd, ANIM_TIMER_ID) };
                *timer_active = false;
            }

            WIN_STATE.with_borrow_mut(|slot| {
                if let Some(st) = slot {
                    st.hits = hits;
                    st.dirty = false;
                }
            });
        };

        render_now(&mut fonts, &mut cache, &mut dib, &mut timer_active);

        let mut msg: MSG = unsafe { std::mem::zeroed() };
        loop {
            let ret = unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) };
            if ret <= 0 {
                break;
            }
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            // Drain any additional queued messages before repainting once.
            while unsafe { PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) } != 0 {
                if msg.message == WM_QUIT {
                    break;
                }
                unsafe {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            let needs_draw = WIN_STATE.with_borrow(|slot| slot.as_ref().is_some_and(|s| s.dirty));
            if needs_draw {
                render_now(&mut fonts, &mut cache, &mut dib, &mut timer_active);
            }
        }

        if timer_active {
            unsafe { KillTimer(hwnd, ANIM_TIMER_ID) };
        }
        unsafe {
            RemovePropW(hwnd, PILL_PROPERTY);
        }
        WIN_STATE.with_borrow_mut(|slot| *slot = None);
        let _ = Duration::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot() -> PlanHudSnapshot {
        PlanHudSnapshot {
            planner_label: "Helium".into(),
            executor_label: "Qwen4".into(),
            objective: "Play Monster Truck slingshot level to finish".into(),
            cloud_reviewing: false,
            cloud_revision: 3,
            cloud_verdict: "steer".into(),
            cloud_thinking: "Truck missed the ramp because pull distance was too shallow; aim lower-left for steeper launch arc.".into(),
            cloud_subgoal: "Pull slingshot further down-left and release".into(),
            cloud_guidance: "Drag from truck center (0.28, 0.62) down-left to (0.14, 0.78) to clear the first gap.".into(),
            last_steered_at: Some(Instant::now()),
            plan: vec![
                PlanStep {
                    id: 1,
                    text: "Focus YouTube Playables game canvas".into(),
                    status: PlanStepStatus::Done,
                },
                PlanStep {
                    id: 2,
                    text: "Click Play to enter Stage 1".into(),
                    status: PlanStepStatus::Done,
                },
                PlanStep {
                    id: 3,
                    text: "Pull truck back on slingshot & launch".into(),
                    status: PlanStepStatus::Active,
                },
                PlanStep {
                    id: 4,
                    text: "Collect mid-air boost rings".into(),
                    status: PlanStepStatus::Pending,
                },
                PlanStep {
                    id: 5,
                    text: "Cross finish ramp and claim stars".into(),
                    status: PlanStepStatus::Pending,
                },
            ],
            local_active: true,
            local_thinking: "Dragging slingshot handle from (0.28, 0.62) toward lower-left anchor for stronger launch.".into(),
            recent_actions: vec![
                ActionLogItem {
                    action: "click((0.502,0.610), Left, x1)".into(),
                    outcome: "verified_confirmed".into(),
                    kind: ActionOutcomeKind::Verified,
                },
                ActionLogItem {
                    action: "drag((0.280,0.620) -> (0.210,0.660))".into(),
                    outcome: "verified_uncertain".into(),
                    kind: ActionOutcomeKind::Uncertain,
                },
                ActionLogItem {
                    action: "drag((0.280,0.620) -> (0.140,0.780))".into(),
                    outcome: "executed".into(),
                    kind: ActionOutcomeKind::Executed,
                },
            ],
            total_steps: 7,
            stall_streak: 0,
        }
    }

    #[test]
    fn renders_all_three_modes_with_valid_hit_zones() {
        let mut fonts = super::super::render::font_system();
        let mut cache = SwashCache::new();
        let snap = sample_snapshot();
        let now = Instant::now();

        let (expanded, exp_hits) = render_plan_card(
            &mut fonts,
            &mut cache,
            &snap,
            PlanHudMode::Expanded,
            1.25,
            HoverTarget::None,
            now,
            0.25,
        );
        assert!(expanded.width() >= 450 && expanded.height() >= 340);
        let toggle = exp_hits.toggle_button.expect("toggle button");
        let hide = exp_hits.hide_button.expect("hide button");
        assert_eq!(
            exp_hits.hover_at(toggle.x + 4, toggle.y + 4),
            HoverTarget::Toggle
        );
        assert_eq!(exp_hits.hover_at(hide.x + 4, hide.y + 4), HoverTarget::Hide);
        assert!(expanded.data().iter().any(|&b| b != 0));

        let (collapsed, col_hits) = render_plan_card(
            &mut fonts,
            &mut cache,
            &snap,
            PlanHudMode::Collapsed,
            1.25,
            HoverTarget::Toggle,
            now,
            0.25,
        );
        assert!(collapsed.width() >= 400 && collapsed.height() <= 110);
        assert!(col_hits.toggle_button.is_some() && col_hits.hide_button.is_some());

        let (chip, chip_hits) = render_plan_card(
            &mut fonts,
            &mut cache,
            &snap,
            PlanHudMode::Hidden,
            1.25,
            HoverTarget::Restore,
            now,
            0.25,
        );
        assert!(chip.width() <= 80 && chip.height() <= 50);
        let restore = chip_hits.restore_chip.expect("restore chip");
        assert_eq!(
            chip_hits.hover_at(restore.x + 4, restore.y + 4),
            HoverTarget::Restore
        );

        // Optional visual preview export for design review when env var is set.
        if let Ok(dir) = std::env::var("DESKDIVE_PLAN_HUD_PREVIEW_DIR") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let save = |pm: &Pixmap, name: &str| {
                let mut raw = Vec::with_capacity(pm.data().len());
                for px in pm.pixels() {
                    let c = px.demultiply();
                    raw.extend_from_slice(&[c.red(), c.green(), c.blue(), c.alpha()]);
                }
                if let Some(img) = image::RgbaImage::from_raw(pm.width(), pm.height(), raw) {
                    let _ = img.save(dir.join(name));
                }
            };
            save(&expanded, "plan_hud_expanded.png");
            save(&collapsed, "plan_hud_collapsed.png");
            save(&chip, "plan_hud_hidden_chip.png");
        }
    }
}
