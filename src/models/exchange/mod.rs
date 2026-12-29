//! Shared request and session lifecycles.
pub(super) mod bounded;
pub(super) mod interactive;
pub mod usage;

#[cfg(test)]
pub(crate) use bounded::tests::reply as http_reply;

use super::{
    ConnectionId, ModelError,
    brain::{PromptEpoch, history::EpochId},
};
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;

pub use crate::context::{ContextHandover, HttpProjection, LiveContext};
pub use crate::surface::pacing::{CapturePriority, FramePacer};
use crate::{
    control::{ProposalOrigin, RefusalCode, ResultMsg, StepRef, Update},
    decimal,
    desktop::{
        MonitorInfo, NormPoint, Observation, ObservationRef, PointerState, Rect, WindowInfo,
    },
    models::brain::transport::invalid_response,
    surface::frame::FrameSequence,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(remote = "EpochId")]
struct PromptEpochId(#[serde(with = "decimal")] u64);

/// Stream-local counters are independent of the Session's committed Turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExchangeRef {
    pub connection_id: ConnectionId,
    #[serde(with = "PromptEpochId")]
    pub prompt_epoch: EpochId,
    #[serde(with = "decimal")]
    pub stream_turn: u64,
    #[serde(with = "decimal")]
    pub exchange_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameRecipient {
    Inference(ExchangeRef),
    Client(crate::host::ClientId),
    FrameTap(crate::host::ClientId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameView {
    Clean,
    Decorated,
    CleanPostPointing,
}

/// Recipient-specific delivery receipt, distinct from the legacy FrameGate ACK.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameDelivery {
    pub recipient: FrameRecipient,
    pub frame: FrameSequence,
    pub source: ObservationRef,
    pub view: FrameView,
    pub acknowledged_baseline: Option<FrameSequence>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingVisualContinuation {
    pub step: StepRef,
    pub exchange: ExchangeRef,
    pub expected: ObservationRef,
    pub scene_revision: u64,
    pub deadline: Instant,
}

/// Local correlation only. Never transmit Owner authority in a handover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseBinding {
    pub exchange: ExchangeRef,
    pub origin: ProposalOrigin,
}

/// Read-only, local metadata for one open Brain stream, including warm reuse.
/// Only the role projection may cross a provider handover boundary.
#[derive(Clone)]
pub struct ExchangeSnapshot {
    pub handover: Arc<ContextHandover>,
    pub response: ResponseBinding,
    pub surface: crate::surface::SurfaceBindingRef,
    pub deadline: Option<Instant>,
    pub playback_precision: super::PlaybackPrecision,
    pub playback: Option<super::PlaybackKey>,
    /// Monotonic counter bumped when an interrupted spoken turn replaces committed history.
    pub heard_revision: u64,
    /// The latest settled tool only. Require both its command ID and origin.
    pub tool: Option<(String, StepRef)>,
}

#[derive(Clone)]
pub struct ExchangeContext {
    state: watch::Receiver<ExchangeSnapshot>,
    tool_delta: watch::Sender<u64>,
    correction_reset: mpsc::Sender<oneshot::Sender<()>>,
    position: Arc<dyn Fn() -> Option<crate::audio::PlaybackPosition> + Send + Sync>,
}

tokio::task_local! {
    static OPENING: ExchangeContext;
}

impl ExchangeContext {
    /// Capture synchronously in Brain::open, before constructing the async
    /// producer. Standalone streams have no Owner-issued execution lineage.
    pub fn current() -> Option<Self> {
        OPENING.try_with(Clone::clone).ok()
    }

    pub fn latest(&self) -> Option<ExchangeSnapshot> {
        self.state.has_changed().ok()?;
        Some(self.state.borrow().clone())
    }

    pub fn playback_position(&self) -> Option<crate::audio::PlaybackPosition> {
        (self.position)()
    }

    pub(in crate::models) fn notify_tool_delta(&self) {
        self.tool_delta.send_modify(|n| *n = n.saturating_add(1));
    }

    async fn reset_for_correction(&self) -> Result<(), ModelError> {
        // The producer runs inside events.next(). Repoll the event queue before
        // making the reset ready, even if the whole batch arrived in one read.
        tokio::task::yield_now().await;
        let (ack, done) = oneshot::channel();
        self.correction_reset
            .send(ack)
            .await
            .map_err(|_| ModelError::Cancelled)?;
        done.await.map_err(|_| ModelError::Cancelled)
    }

    #[cfg(test)]
    pub(crate) fn open<T>(
        initial: ExchangeSnapshot,
        position: impl Fn() -> Option<crate::audio::PlaybackPosition> + Send + Sync + 'static,
        open: impl FnOnce() -> T,
    ) -> (watch::Sender<ExchangeSnapshot>, T) {
        let (tx, _, _, out) = Self::open_with_tool_delta(initial, position, open);
        (tx, out)
    }

    pub(crate) fn open_with_tool_delta<T>(
        initial: ExchangeSnapshot,
        position: impl Fn() -> Option<crate::audio::PlaybackPosition> + Send + Sync + 'static,
        open: impl FnOnce() -> T,
    ) -> (
        watch::Sender<ExchangeSnapshot>,
        watch::Receiver<u64>,
        mpsc::Receiver<oneshot::Sender<()>>,
        T,
    ) {
        let (tx, state) = watch::channel(initial);
        let (tool_delta, tool_delta_rx) = watch::channel(0u64);
        let (correction_reset, correction_rx) = mpsc::channel(1);
        (
            tx,
            tool_delta_rx,
            correction_rx,
            OPENING.sync_scope(
                Self {
                    state,
                    tool_delta,
                    correction_reset,
                    position: Arc::new(position),
                },
                open,
            ),
        )
    }
}

impl ResponseBinding {
    /// Retire the response and its deferred continuation before emitting
    /// Interrupted to Owner. Only then may the caller attempt upstream cancel.
    pub fn retire(
        &self,
        active: &mut Option<Self>,
        pending: &mut Option<PendingVisualContinuation>,
    ) -> bool {
        if active.as_ref() != Some(self) {
            return false;
        }
        *active = None;
        *pending = None;
        true
    }
}

#[derive(Default)]
struct ToolBatch {
    pending: HashMap<String, Update>,
    results: Vec<(Update, ResultMsg)>,
}

/// Sibling results may arrive out of order, even across overlapping batches.
/// Only settled batches advance the refusal streak, in proposal order.
#[derive(Default)]
pub(super) struct ToolBatches {
    queue: VecDeque<ToolBatch>,
    refused: u8,
}

impl ToolBatches {
    pub(super) fn admit(&mut self, pending: HashMap<String, Update>) {
        if !pending.is_empty() {
            self.queue.push_back(ToolBatch {
                pending,
                results: Vec::new(),
            });
        }
    }

    /// A withdrawal removes the call without counting it as a refusal.
    pub(super) fn settle(
        &mut self,
        id: &str,
        result: Option<&ResultMsg>,
    ) -> Result<bool, ModelError> {
        let Some((batch, update)) = self
            .queue
            .iter_mut()
            .find_map(|batch| batch.pending.remove(id).map(|update| (batch, update)))
        else {
            return Ok(false);
        };
        if let Some(result) = result {
            batch.results.push((update, result.clone()));
        }
        while self.queue.front().is_some_and(|b| b.pending.is_empty()) {
            let batch = self.queue.pop_front().unwrap();
            ResultMsg::check_refused_batch(
                &mut self.refused,
                batch
                    .results
                    .iter()
                    .map(|(update, result)| (update, result)),
            )?;
        }
        Ok(true)
    }
}

pub(super) struct CleanSource {
    pub(super) id: u64,
    pub(super) revision: u64,
    bounds: Rect,
    raster: (u32, u32),
    monitors: Vec<MonitorInfo>,
    window: Option<WindowInfo>,
    pointer: Option<PointerState>,
    pixels: std::sync::Weak<image::RgbaImage>,
}

impl CleanSource {
    pub(super) fn capture(observation: &Observation, revision: u64) -> Self {
        Self {
            id: observation.observation_id,
            revision,
            bounds: observation.bounds,
            raster: observation.frame.dimensions(),
            monitors: observation.monitors.clone(),
            window: observation.active_window.clone(),
            pointer: observation.pointer,
            pixels: Arc::downgrade(&observation.frame),
        }
    }

    fn same_scene(&self, other: &Self) -> bool {
        self.revision == other.revision
            && self.bounds == other.bounds
            && self.raster == other.raster
            && self.monitors == other.monitors
            && self.window == other.window
            && self.pointer == other.pointer
    }

    pub(super) fn same_source(&self, other: &Self) -> bool {
        self.id == other.id && self.same_scene(other) && self.pixels.ptr_eq(&other.pixels)
    }

    fn matches(&self, observation: &Observation, revision: u64) -> bool {
        self.id == observation.observation_id
            && self.revision == revision
            && self.bounds == observation.bounds
            && self.monitors == observation.monitors
            && self.window == observation.active_window
            && self.pointer == observation.pointer
            && self.pixels.ptr_eq(&Arc::downgrade(&observation.frame))
    }
}

pub(super) fn draw_pointing(
    view: &mut image::RgbaImage,
    point: NormPoint,
) -> Result<(), ModelError> {
    let (width, height) = view.dimensions();
    let (cx, cy) = point
        .to_pixel(crate::desktop::Rect {
            x: 0,
            y: 0,
            width,
            height,
        })
        .map_err(|_| invalid_response())?;
    for dy in -12..=12 {
        for dx in -12..=12 {
            let radius = dx * dx + dy * dy;
            let color = match radius {
                0..=4 | 81..=121 => [255, 57, 56, 255],
                64..=80 | 122..=144 => [255; 4],
                _ => continue,
            };
            if let Some(pixel) = view.get_pixel_mut_checked((cx + dx) as u32, (cy + dy) as u32) {
                *pixel = image::Rgba(color);
            }
        }
    }
    Ok(())
}

/// Burn a subtle 0.1..0.9 normalized coordinate grid, 4-edge ruler labels,
/// and a live red cursor bullseye with exact `(x,y)` coordinates onto the
/// encoded frame sent to the live model (never shown on the user's screen).
pub(super) fn draw_coordinate_grid(
    view: &mut image::RgbaImage,
    cursor: Option<NormPoint>,
) -> Result<(), ModelError> {
    let (width, height) = view.dimensions();
    if width < 64 || height < 64 {
        if let Some(pt) = cursor {
            draw_pointing(view, pt)?;
        }
        return Ok(());
    }

    let scale: u32 = if width >= 1100 { 2 } else { 1 };

    // 1. Subtle dual-contrast 0.1..0.9 hairlines (visible over both light and dark UIs).
    for step in 1..=9 {
        let frac = f64::from(step) / 10.0;
        let gx = ((f64::from(width - 1) * frac).round() as u32).min(width - 1);
        for y in 0..height {
            blend_pixel(view, gx, y, [255, 255, 255], 70);
            if gx + 1 < width {
                blend_pixel(view, gx + 1, y, [0, 0, 0], 54);
            }
        }
        let gy = ((f64::from(height - 1) * frac).round() as u32).min(height - 1);
        for x in 0..width {
            blend_pixel(view, x, gy, [255, 255, 255], 70);
            if gy + 1 < height {
                blend_pixel(view, x, gy + 1, [0, 0, 0], 54);
            }
        }
    }

    // 2. Short 0.05 half-ticks along all four edges.
    let tick_len = 6 * scale;
    for half in 0..10 {
        let frac = (f64::from(half) + 0.5) / 10.0;
        let tx = ((f64::from(width - 1) * frac).round() as u32).min(width - 1);
        for dy in 0..tick_len.min(height) {
            blend_pixel(view, tx, dy, [255, 240, 120], 170);
            blend_pixel(view, tx, height - 1 - dy, [255, 240, 120], 170);
        }
        let ty = ((f64::from(height - 1) * frac).round() as u32).min(height - 1);
        for dx in 0..tick_len.min(width) {
            blend_pixel(view, dx, ty, [255, 240, 120], 170);
            blend_pixel(view, width - 1 - dx, ty, [255, 240, 120], 170);
        }
    }

    // 3. High-contrast ruler labels (0.1..0.9) along top, bottom, left, and right edges.
    let pad = 3 * scale;
    let label_w = 3 * (6 * scale) - scale + pad * 2;
    let label_h = 7 * scale + pad * 2;
    let edge_margin = 4 * scale;
    for step in 1..=9 {
        let frac = f64::from(step) / 10.0;
        let text = format!("0.{step}");
        let gx = ((f64::from(width - 1) * frac).round() as u32).min(width - 1);
        let lx = gx
            .saturating_sub(label_w / 2)
            .min(width.saturating_sub(label_w));
        draw_badge(
            view,
            lx,
            edge_margin,
            &text,
            scale,
            [10, 12, 16],
            205,
            [255, 242, 130],
            None,
        );
        draw_badge(
            view,
            lx,
            height.saturating_sub(label_h + edge_margin),
            &text,
            scale,
            [10, 12, 16],
            205,
            [255, 242, 130],
            None,
        );

        let gy = ((f64::from(height - 1) * frac).round() as u32).min(height - 1);
        let ly = gy
            .saturating_sub(label_h / 2)
            .min(height.saturating_sub(label_h));
        draw_badge(
            view,
            edge_margin,
            ly,
            &text,
            scale,
            [10, 12, 16],
            205,
            [255, 242, 130],
            None,
        );
        draw_badge(
            view,
            width.saturating_sub(label_w + edge_margin),
            ly,
            &text,
            scale,
            [10, 12, 16],
            205,
            [255, 242, 130],
            None,
        );
    }

    // 4. Live red cursor bullseye + exact (x,y) coordinate tag right beside it.
    if let Some(pt) = cursor {
        draw_pointing(view, pt)?;
        let (cx, cy) = pt
            .to_pixel(crate::desktop::Rect {
                x: 0,
                y: 0,
                width,
                height,
            })
            .map_err(|_| invalid_response())?;
        let tag = format!("{:.2},{:.2}", pt.x.clamp(0.0, 1.0), pt.y.clamp(0.0, 1.0));
        let tag_w = (tag.len() as u32) * (6 * scale) - scale + pad * 2;
        let offset = 15 * scale as i32;
        let tx = if cx + offset + tag_w as i32 + 4 < width as i32 {
            (cx + offset).max(0) as u32
        } else {
            (cx - offset - tag_w as i32).max(0) as u32
        };
        let ty = if cy - (label_h as i32) - 4 >= 0 {
            (cy - (label_h as i32) - 4) as u32
        } else {
            ((cy + offset) as u32).min(height.saturating_sub(label_h))
        };
        draw_badge(
            view,
            tx,
            ty,
            &tag,
            scale,
            [18, 12, 14],
            230,
            [255, 255, 255],
            Some([255, 57, 56]),
        );
    }

    Ok(())
}

#[inline]
fn blend_pixel(view: &mut image::RgbaImage, x: u32, y: u32, rgb: [u8; 3], alpha: u8) {
    if let Some(p) = view.get_pixel_mut_checked(x, y) {
        let a = u16::from(alpha);
        let inv = 255u16 - a;
        p.0[0] = ((u16::from(rgb[0]) * a + u16::from(p.0[0]) * inv) / 255) as u8;
        p.0[1] = ((u16::from(rgb[1]) * a + u16::from(p.0[1]) * inv) / 255) as u8;
        p.0[2] = ((u16::from(rgb[2]) * a + u16::from(p.0[2]) * inv) / 255) as u8;
        p.0[3] = 255;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_badge(
    view: &mut image::RgbaImage,
    x: u32,
    y: u32,
    text: &str,
    scale: u32,
    bg: [u8; 3],
    bg_alpha: u8,
    fg: [u8; 3],
    border: Option<[u8; 3]>,
) {
    let pad = 3 * scale;
    let w = (text.len() as u32) * (6 * scale) - scale + pad * 2;
    let h = 7 * scale + pad * 2;
    for dy in 0..h {
        for dx in 0..w {
            let is_border = border.is_some()
                && (dx < scale || dy < scale || dx + scale >= w || dy + scale >= h);
            if is_border {
                blend_pixel(view, x + dx, y + dy, border.unwrap(), 240);
            } else {
                blend_pixel(view, x + dx, y + dy, bg, bg_alpha);
            }
        }
    }
    for (idx, ch) in text.chars().enumerate() {
        let glyph = glyph_5x7(ch);
        let gx = x + pad + (idx as u32) * (6 * scale);
        let gy = y + pad;
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            blend_pixel(
                                view,
                                gx + col * scale + sx,
                                gy + (row as u32) * scale + sy,
                                fg,
                                255,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110, 0b01100,
        ],
        _ => [0; 7],
    }
}

impl FrameDelivery {
    pub(super) fn inference(
        exchange: ExchangeRef,
        frame: FrameSequence,
        surface_id: u64,
        observation_id: u64,
        view: FrameView,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            recipient: FrameRecipient::Inference(exchange),
            frame,
            source: ObservationRef {
                surface_id,
                observation_id: observation_id.try_into().map_err(|_| invalid_response())?,
            },
            view,
            acknowledged_baseline: None,
        })
    }

    fn is_baseline_for(
        self,
        exchange: ExchangeRef,
        offered: FrameSequence,
        surface_id: u64,
    ) -> bool {
        self.view != FrameView::Decorated
            && self.recipient == FrameRecipient::Inference(exchange)
            && self.source.surface_id == surface_id
            && self.acknowledged_baseline.is_none()
            && self.frame.stream_generation == offered.stream_generation
            && self.frame.sequence < offered.sequence
    }

    /// Convert a successful recipient ACK into the legacy clean FrameGate
    /// receipt. Supply the last clean upload only after checking unchanged
    /// pixels, mapping and scene. A cue clear always requires an actual upload.
    pub fn inference_ack(
        self,
        exchange: ExchangeRef,
        offered: FrameSequence,
        unchanged_base: Option<Self>,
    ) -> Option<crate::frame::FrameDelivery> {
        use crate::frame::FrameDelivery as Ack;
        if self.recipient != FrameRecipient::Inference(exchange)
            || self.frame != offered
            || self.view == FrameView::Decorated
        {
            return None;
        }
        let observation_id = self.source.observation_id.get();
        match self.acknowledged_baseline {
            None => Some(Ack::Sent(observation_id)),
            Some(sequence) => {
                let base = unchanged_base?;
                (self.view == FrameView::Clean
                    && base.frame == sequence
                    && base.is_baseline_for(exchange, offered, self.source.surface_id))
                .then_some(Ack::Unchanged {
                    observation_id,
                    last_sent_observation_id: base.source.observation_id.get(),
                })
            }
        }
    }
}

impl PendingVisualContinuation {
    pub fn new(
        step: StepRef,
        exchange: ExchangeRef,
        expected: ObservationRef,
        scene_revision: u64,
        now: Instant,
        turn_deadline: Instant,
    ) -> Self {
        Self {
            step,
            exchange,
            expected,
            scene_revision,
            deadline: turn_deadline.min(now + std::time::Duration::from_secs(1)),
        }
    }

    /// Poll independently of microphone and socket input. Ignore unrelated or
    /// obsolete ACKs. A retired binding never resumes on a later speech stop.
    pub fn ready(
        &self,
        now: Instant,
        active: &ResponseBinding,
        scene_revision: u64,
        offered: FrameSequence,
        delivery: Option<FrameDelivery>,
        unchanged_base: Option<FrameDelivery>,
    ) -> Result<bool, RefusalCode> {
        if self.exchange != active.exchange
            || self.step.origin != active.origin
            || self.scene_revision != scene_revision
        {
            return Err(RefusalCode::FrameDeliveryUnavailable);
        }
        if now >= self.deadline {
            return Err(RefusalCode::FrameDeliveryTimeout);
        }
        Ok(delivery.is_some_and(|ack| {
            ack.source == self.expected
                && ack
                    .inference_ack(self.exchange, offered, unchanged_base)
                    .is_some()
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleOperation {
    InstallSnapshot,
    Drain,
    FrameDelivery,
    Pointing,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LifecycleCapabilities {
    pub install_snapshot: bool,
    pub drain: bool,
    pub frame_delivery: bool,
    pub pointing: bool,
}

impl LifecycleCapabilities {
    pub fn require(self, operation: LifecycleOperation) -> Result<(), ModelError> {
        match operation {
            LifecycleOperation::InstallSnapshot if self.install_snapshot => Ok(()),
            LifecycleOperation::Drain if self.drain => Ok(()),
            LifecycleOperation::FrameDelivery if self.frame_delivery => Ok(()),
            LifecycleOperation::Pointing if self.pointing => Ok(()),
            _ => Err(ModelError::Unsupported(operation)),
        }
    }
}

/// Correlate installation with the projected revision, and retire an old
/// context only on its own drain ACK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleAck {
    Installed {
        epoch: PromptEpoch,
        context_revision: u64,
    },
    Drained(PromptEpoch),
    Delivered(FrameDelivery),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{control::ExecutionEpoch, host::ClientId};
    use std::time::Duration;

    #[test]
    fn continuation_needs_a_current_clean_ack_and_retires_locally() {
        let now = Instant::now();
        let exchange = ExchangeRef {
            connection_id: ConnectionId(3),
            prompt_epoch: EpochId(4),
            stream_turn: 5,
            exchange_id: 6,
        };
        let active = ResponseBinding {
            exchange,
            origin: ProposalOrigin {
                session_id: "s".into(),
                epoch: ExecutionEpoch(1),
                generation_id: 2,
                turn_id: 8,
            },
        };
        let step = StepRef {
            origin: active.origin.clone(),
            proposal_id: 9,
            step_index: 0,
        };
        let source = ObservationRef {
            surface_id: 1,
            observation_id: 10.try_into().unwrap(),
        };
        let offered = FrameSequence {
            stream_generation: 2,
            sequence: 11,
        };
        let clean = FrameDelivery {
            recipient: FrameRecipient::Inference(exchange),
            frame: offered,
            source,
            view: FrameView::Clean,
            acknowledged_baseline: None,
        };
        let pending = PendingVisualContinuation::new(
            step,
            exchange,
            source,
            12,
            now,
            now + Duration::from_secs(2),
        );
        assert_eq!(pending.deadline, now + Duration::from_secs(1));
        let ready = |ack| pending.ready(now, &active, 12, offered, Some(ack), None);
        assert_eq!(ready(clean), Ok(true));
        assert_eq!(
            ready(FrameDelivery {
                view: FrameView::CleanPostPointing,
                ..clean
            }),
            Ok(true)
        );
        for ack in [
            FrameDelivery {
                view: FrameView::Decorated,
                ..clean
            },
            FrameDelivery {
                recipient: FrameRecipient::FrameTap(ClientId(uuid::Uuid::nil())),
                ..clean
            },
            FrameDelivery {
                frame: FrameSequence {
                    stream_generation: 1,
                    ..offered
                },
                ..clean
            },
            FrameDelivery {
                recipient: FrameRecipient::Inference(ExchangeRef {
                    stream_turn: 4,
                    ..exchange
                }),
                ..clean
            },
        ] {
            assert_eq!(ready(ack), Ok(false));
        }
        let base = FrameDelivery {
            frame: FrameSequence {
                sequence: 10,
                ..offered
            },
            source: ObservationRef {
                observation_id: 9.try_into().unwrap(),
                ..source
            },
            ..clean
        };
        let unchanged = FrameDelivery {
            acknowledged_baseline: Some(base.frame),
            ..clean
        };
        assert_eq!(ready(unchanged), Ok(false));
        assert_eq!(
            pending.ready(now, &active, 12, offered, Some(unchanged), Some(base)),
            Ok(true)
        );
        assert_eq!(
            pending.ready(pending.deadline, &active, 12, offered, Some(clean), None),
            Err(RefusalCode::FrameDeliveryTimeout)
        );
        let mut current = Some(active.clone());
        let mut pending = Some(pending);
        let mut stale = active.clone();
        stale.origin.generation_id -= 1;
        assert!(!stale.retire(&mut current, &mut pending));
        assert!(current.is_some() && pending.is_some());
        assert!(active.retire(&mut current, &mut pending));
        assert!(current.is_none() && pending.is_none());
    }
}
