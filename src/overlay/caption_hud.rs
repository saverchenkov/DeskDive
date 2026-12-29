//! Skydive-style floating on-screen caption overlay for silent assistant replies.
//!
//! Displays the model's live response as a sleek, click-through emerald pill
//! centered beneath the top DeskDive bar so the user can read updates visually
//! without spoken voice output. Auto-hides after `CAPTION_TTL` of inactivity.
//!
//! On Windows, the layered window uses `WDA_EXCLUDEFROMCAPTURE` (never appears
//! in model screenshots), `WS_EX_NOACTIVATE` (never steals focus), and
//! `WS_EX_TRANSPARENT` (100% click-through so games and apps remain unobstructed).

use std::{
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use cosmic_text::{Attrs, Buffer, Color, FontSystem, Metrics, Shaping, SwashCache, Weight, Wrap};
use tiny_skia::{FillRule, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};

const CAPTION_TTL: Duration = Duration::from_secs(8);
const MAX_LINES: usize = 3;

// Skydive-inspired high-legibility emerald pill palette.
const PILL_FILL: Color = Color::rgba(36, 206, 94, 246);
const PILL_BORDER: Color = Color::rgba(6, 46, 22, 92);
const PILL_SHEEN: Color = Color::rgba(255, 255, 255, 64);
const DOT_FILL: Color = Color::rgba(34, 197, 94, 250);
const DOT_HALO: Color = Color::rgba(34, 197, 94, 72);
const TEXT_INK: Color = Color::rgb(9, 20, 12);
const SHADOW_COLOR: Color = Color::rgba(0, 0, 0, 48);

#[derive(Clone, Debug, Default)]
struct CaptionState {
    text: String,
    updated_at: Option<Instant>,
    visible: bool,
}

struct CaptionHost {
    state: Arc<Mutex<CaptionState>>,
    #[cfg(target_os = "windows")]
    inner: Option<win32_host::Host>,
}

static GLOBAL_CAPTION: OnceLock<CaptionHost> = OnceLock::new();

fn host() -> &'static CaptionHost {
    GLOBAL_CAPTION.get_or_init(|| {
        let state = Arc::new(Mutex::new(CaptionState::default()));
        #[cfg(target_os = "windows")]
        let inner = if cfg!(test) {
            None
        } else {
            win32_host::Host::spawn(Arc::clone(&state)).ok()
        };
        CaptionHost {
            state,
            #[cfg(target_os = "windows")]
            inner,
        }
    })
}

/// Update the floating Skydive-style caption pill with the latest assistant message.
pub fn show(text: &str) {
    let cleaned = normalize_caption(text);
    if cleaned.is_empty() {
        return;
    }
    let h = host();
    if let Ok(mut guard) = h.state.lock() {
        guard.text = cleaned;
        guard.updated_at = Some(Instant::now());
        guard.visible = true;
    }
    #[cfg(target_os = "windows")]
    if let Some(inner) = &h.inner {
        inner.notify();
    }
}

/// Immediately hide the floating caption pill.
pub fn clear() {
    let Some(h) = GLOBAL_CAPTION.get() else {
        return;
    };
    if let Ok(mut guard) = h.state.lock() {
        guard.text.clear();
        guard.visible = false;
        guard.updated_at = None;
    }
    #[cfg(target_os = "windows")]
    if let Some(inner) = &h.inner {
        inner.notify();
    }
}

fn normalize_caption(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(320));
    let mut space = false;
    for ch in raw.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !out.is_empty() {
                space = true;
            }
        } else {
            if space {
                out.push(' ');
                space = false;
            }
            out.push(ch);
            if out.len() >= 280 {
                out.push('…');
                break;
            }
        }
    }
    out
}

pub(crate) fn render_caption_pixmap(
    fonts: &mut FontSystem,
    cache: &mut SwashCache,
    text: &str,
    scale: f32,
) -> Option<Pixmap> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let s = scale.clamp(0.75, 3.0);
    let px = |v: f32| (v * s).round().max(1.0) as u32;

    let max_pill_w = px(620.0);
    let min_pill_w = px(200.0);
    let pad_x = px(20.0);
    let pad_y = px(13.0);
    let shadow_pad = px(8.0);
    let dot_gap = px(12.0);
    let dot_d = px(16.0);
    let font_size = 15.5 * s;
    let line_height = 21.5 * s;

    let max_text_w = max_pill_w.saturating_sub(pad_x * 2) as f32;
    let mut buffer = Buffer::new_empty(Metrics::new(font_size, line_height));
    buffer.set_size(Some(max_text_w), Some(line_height * MAX_LINES as f32 + 1.0));
    buffer.set_wrap(Wrap::WordOrGlyph);
    buffer.set_ellipsize(cosmic_text::Ellipsize::End(
        cosmic_text::EllipsizeHeightLimit::Lines(MAX_LINES),
    ));
    buffer.set_text(
        text,
        &Attrs::new().weight(Weight::MEDIUM),
        Shaping::Advanced,
        Some(cosmic_text::Align::Left),
    );
    buffer.shape_until_scroll(fonts, false);

    let mut line_count = 0usize;
    let mut widest = 0.0f32;
    for run in buffer.layout_runs() {
        if line_count >= MAX_LINES {
            break;
        }
        widest = widest.max(run.line_w);
        line_count += 1;
    }
    if line_count == 0 {
        return None;
    }

    let text_w = widest.ceil() as u32;
    let pill_w = (text_w + pad_x * 2).clamp(min_pill_w, max_pill_w);
    let text_h = (line_count as f32 * line_height).ceil() as u32;
    let pill_h = text_h + pad_y * 2;
    let radius = (pill_h as f32 * 0.5).min(24.0 * s);

    let total_w = shadow_pad * 2 + pill_w + dot_gap + dot_d;
    let total_h = shadow_pad * 2 + pill_h + px(4.0);

    let mut pixmap = Pixmap::new(total_w, total_h)?;
    let pill_x = shadow_pad as f32;
    let pill_y = shadow_pad as f32;

    // Soft drop shadow beneath the pill.
    if let Some(shadow) = rounded_rect(
        pill_x,
        pill_y + 3.0 * s,
        pill_w as f32,
        pill_h as f32,
        radius,
    ) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(
            SHADOW_COLOR.r(),
            SHADOW_COLOR.g(),
            SHADOW_COLOR.b(),
            SHADOW_COLOR.a(),
        );
        paint.anti_alias = true;
        pixmap.fill_path(
            &shadow,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    // Main emerald pill body.
    if let Some(body) = rounded_rect(pill_x, pill_y, pill_w as f32, pill_h as f32, radius) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(PILL_FILL.r(), PILL_FILL.g(), PILL_FILL.b(), PILL_FILL.a());
        paint.anti_alias = true;
        pixmap.fill_path(
            &body,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );

        // Crisp subtle top inner sheen.
        if let Some(sheen) = rounded_rect(
            pill_x + 1.0 * s,
            pill_y + 1.0 * s,
            (pill_w as f32 - 2.0 * s).max(1.0),
            (pill_h as f32 - 2.0 * s).max(1.0),
            (radius - 1.0 * s).max(1.0),
        ) {
            let mut stroke_paint = Paint::default();
            stroke_paint.set_color_rgba8(
                PILL_SHEEN.r(),
                PILL_SHEEN.g(),
                PILL_SHEEN.b(),
                PILL_SHEEN.a(),
            );
            stroke_paint.anti_alias = true;
            let stroke = Stroke {
                width: 1.0 * s,
                ..Default::default()
            };
            pixmap.stroke_path(&sheen, &stroke_paint, &stroke, Transform::identity(), None);
        }

        // Subtle outer border for contrast against bright backgrounds.
        let mut border_paint = Paint::default();
        border_paint.set_color_rgba8(
            PILL_BORDER.r(),
            PILL_BORDER.g(),
            PILL_BORDER.b(),
            PILL_BORDER.a(),
        );
        border_paint.anti_alias = true;
        let border_stroke = Stroke {
            width: 1.0 * s,
            ..Default::default()
        };
        pixmap.stroke_path(
            &body,
            &border_paint,
            &border_stroke,
            Transform::identity(),
            None,
        );
    }

    // Skydive-style emerald status dot to the right of the pill.
    let dot_cx = pill_x + pill_w as f32 + dot_gap as f32 + dot_d as f32 * 0.5;
    let dot_cy = pill_y + pill_h as f32 * 0.5;
    if let Some(halo) = PathBuilder::from_circle(dot_cx, dot_cy, dot_d as f32 * 0.5) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(DOT_HALO.r(), DOT_HALO.g(), DOT_HALO.b(), DOT_HALO.a());
        paint.anti_alias = true;
        pixmap.fill_path(
            &halo,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }
    if let Some(dot) = PathBuilder::from_circle(dot_cx, dot_cy, dot_d as f32 * 0.34) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(DOT_FILL.r(), DOT_FILL.g(), DOT_FILL.b(), DOT_FILL.a());
        paint.anti_alias = true;
        pixmap.fill_path(&dot, &paint, FillRule::Winding, Transform::identity(), None);
    }

    // Render wrapped caption lines inside the pill.
    let text_x = (pill_x + pad_x as f32).round() as i32;
    let text_y = (pill_y + pad_y as f32).round() as i32;
    let max_y = (pill_y + (pill_h - pad_y) as f32).round() as i32;
    draw_buffer(
        &mut pixmap,
        fonts,
        cache,
        &buffer,
        text_x,
        text_y,
        max_y,
        TEXT_INK,
    );

    Some(pixmap)
}

fn rounded_rect(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<Path> {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let k = 0.552_284_8 * r;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

#[allow(clippy::too_many_arguments)]
fn draw_buffer(
    pixmap: &mut Pixmap,
    fonts: &mut FontSystem,
    cache: &mut SwashCache,
    buffer: &Buffer,
    origin_x: i32,
    origin_y: i32,
    clip_bottom: i32,
    color: Color,
) {
    let width = pixmap.width() as i32;
    let height = pixmap.height() as i32;
    let data = pixmap.data_mut();
    let (cr, cg, cb, ca) = (color.r(), color.g(), color.b(), color.a());

    for (idx, run) in buffer.layout_runs().enumerate() {
        if idx >= MAX_LINES {
            break;
        }
        for glyph in run.glyphs.iter() {
            let physical = glyph.physical((origin_x as f32, origin_y as f32 + run.line_y), 1.0);
            cache.with_pixels(fonts, physical.cache_key, color, |gx, gy, gcolor| {
                let px = physical.x + gx;
                let py = physical.y + gy;
                if px < 0 || py < 0 || px >= width || py >= height || py >= clip_bottom {
                    return;
                }
                let a = (u16::from(gcolor.a()) * u16::from(ca) / 255) as u8;
                if a == 0 {
                    return;
                }
                let offset = ((py as usize) * (width as usize) + (px as usize)) * 4;
                blend_premul(data, offset, cr, cg, cb, a);
            });
        }
    }
}

#[inline]
fn blend_premul(data: &mut [u8], offset: usize, sr: u8, sg: u8, sb: u8, sa: u8) {
    let inv = 255u16 - u16::from(sa);
    let src_r = u16::from(sr) * u16::from(sa) / 255;
    let src_g = u16::from(sg) * u16::from(sa) / 255;
    let src_b = u16::from(sb) * u16::from(sa) / 255;
    data[offset] = (src_r + u16::from(data[offset]) * inv / 255).min(255) as u8;
    data[offset + 1] = (src_g + u16::from(data[offset + 1]) * inv / 255).min(255) as u8;
    data[offset + 2] = (src_b + u16::from(data[offset + 2]) * inv / 255).min(255) as u8;
    data[offset + 3] = (u16::from(sa) + u16::from(data[offset + 3]) * inv / 255).min(255) as u8;
}

#[cfg(target_os = "windows")]
mod win32_host {
    use super::*;
    use std::{
        cell::RefCell,
        io,
        ptr::{null, null_mut},
        sync::atomic::{AtomicIsize, Ordering},
        thread::{self, JoinHandle},
    };

    use windows_sys::{
        Win32::{
            Foundation::{
                ERROR_CLASS_ALREADY_EXISTS, GetLastError, HWND, LPARAM, LRESULT, POINT, RECT, SIZE,
                SetLastError, WPARAM,
            },
            Graphics::Gdi::{AC_SRC_ALPHA, AC_SRC_OVER, BLENDFUNCTION},
            System::LibraryLoader::GetModuleHandleW,
            UI::{HiDpi::GetDpiForWindow, WindowsAndMessaging::*},
        },
        core::{PCWSTR, w},
    };

    use crate::desktop::{
        Rect,
        win32::{PILL_PROPERTY, gdi::Dib},
    };

    const CLASS: PCWSTR = w!("DeskDive.CaptionHud");
    const WM_CAPTION_WAKE: u32 = WM_APP + 31;
    const WM_CAPTION_QUIT: u32 = WM_APP + 32;
    const TIMER_ID: usize = 1;

    thread_local! {
        static DIRTY: RefCell<bool> = const { RefCell::new(false) };
    }

    pub struct Host {
        hwnd: Arc<AtomicIsize>,
        _thread: Option<JoinHandle<()>>,
    }

    impl Host {
        pub fn spawn(state: Arc<Mutex<CaptionState>>) -> io::Result<Self> {
            let hwnd_slot = Arc::new(AtomicIsize::new(0));
            let ready_slot = Arc::clone(&hwnd_slot);
            let (tx, rx) = std::sync::mpsc::sync_channel::<io::Result<()>>(1);
            let handle = thread::Builder::new()
                .name("deskdive-caption-hud".into())
                .spawn(move || run_loop(state, ready_slot, tx))?;
            match rx.recv() {
                Ok(Ok(())) => Ok(Self {
                    hwnd: hwnd_slot,
                    _thread: Some(handle),
                }),
                Ok(Err(e)) => Err(e),
                Err(_) => Err(io::Error::other("caption hud thread exited")),
            }
        }

        pub fn notify(&self) {
            let raw = self.hwnd.load(Ordering::Acquire);
            if raw != 0 {
                unsafe {
                    PostMessageW(raw as HWND, WM_CAPTION_WAKE, 0, 0);
                }
            }
        }
    }

    impl Drop for Host {
        fn drop(&mut self) {
            let raw = self.hwnd.load(Ordering::Acquire);
            if raw != 0 {
                unsafe {
                    PostMessageW(raw as HWND, WM_CAPTION_QUIT, 0, 0);
                }
            }
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
            WM_CAPTION_WAKE => {
                DIRTY.with_borrow_mut(|d| *d = true);
                return 0;
            }
            WM_TIMER if wp == TIMER_ID => {
                DIRTY.with_borrow_mut(|d| *d = true);
                return 0;
            }
            WM_CAPTION_QUIT => {
                unsafe { DestroyWindow(hwnd) };
                return 0;
            }
            WM_DESTROY => {
                unsafe { PostQuitMessage(0) };
                return 0;
            }
            _ => {}
        }
        unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
    }

    fn create_window() -> io::Result<HWND> {
        let instance = unsafe { GetModuleHandleW(null()) };
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: instance,
            lpszClassName: CLASS,
            ..Default::default()
        };
        if unsafe { RegisterClassW(&wc) } == 0
            && unsafe { GetLastError() } != ERROR_CLASS_ALREADY_EXISTS
        {
            return Err(io::Error::last_os_error());
        }
        let base_ex = WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_TRANSPARENT;
        let hwnd = unsafe {
            CreateWindowExW(
                base_ex,
                CLASS,
                null(),
                WS_POPUP,
                0,
                0,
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
        let src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        let info = UPDATELAYEREDWINDOWINFO {
            cbSize: size_of::<UPDATELAYEREDWINDOWINFO>() as u32,
            hdcDst: null_mut(),
            pptDst: &loc,
            psize: &sz,
            hdcSrc: dc,
            pptSrc: &src,
            crKey: 0,
            pblend: &blend,
            dwFlags: ULW_ALPHA,
            prcDirty: &dirty,
        };
        unsafe {
            let _ = UpdateLayeredWindowIndirect(hwnd, &info);
        }
    }

    fn run_loop(
        state: Arc<Mutex<CaptionState>>,
        hwnd_slot: Arc<AtomicIsize>,
        ready: std::sync::mpsc::SyncSender<io::Result<()>>,
    ) {
        let hwnd = match create_window() {
            Ok(h) => h,
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };
        hwnd_slot.store(hwnd as isize, Ordering::Release);
        unsafe {
            SetTimer(hwnd, TIMER_ID, 500, None);
        }
        let _ = ready.send(Ok(()));

        let mut fonts = FontSystem::new();
        let mut cache = SwashCache::new();
        let mut dib: Option<Dib> = None;
        let mut shown = false;
        let mut last_rendered = String::new();
        let mut msg = MSG::default();

        while unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) } > 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let dirty = DIRTY.with_borrow_mut(|d| std::mem::replace(d, false));
            if !dirty {
                continue;
            }
            let snapshot = state.lock().map(|g| g.clone()).unwrap_or_default();
            let expired = snapshot
                .updated_at
                .is_none_or(|t| t.elapsed() >= CAPTION_TTL);
            if !snapshot.visible || snapshot.text.is_empty() || expired {
                if shown {
                    unsafe {
                        ShowWindow(hwnd, SW_HIDE);
                    }
                    shown = false;
                    last_rendered.clear();
                }
                continue;
            }
            if shown && snapshot.text == last_rendered {
                continue;
            }
            let dpi = unsafe { GetDpiForWindow(hwnd) };
            let scale = if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 };
            let Some(pixmap) = render_caption_pixmap(&mut fonts, &mut cache, &snapshot.text, scale)
            else {
                continue;
            };
            let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN) }.max(800);
            let origin_x = (screen_w - pixmap.width() as i32) / 2;
            let origin_y = (78.0 * scale).round() as i32;
            upload_layered(hwnd, &mut dib, &pixmap, (origin_x, origin_y));
            if !shown {
                unsafe {
                    ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                }
                shown = true;
            }
            last_rendered = snapshot.text;
        }
        unsafe {
            KillTimer(hwnd, TIMER_ID);
        }
        hwnd_slot.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_skydive_style_caption_pixmap() {
        let mut fonts = FontSystem::new();
        let mut cache = SwashCache::new();
        let pixmap = render_caption_pixmap(
            &mut fonts,
            &mut cache,
            "1. Dragging the thief's arm around the wooden post to grab the tent.",
            1.25,
        )
        .expect("caption pixmap");
        assert!(pixmap.width() > 250);
        assert!(pixmap.height() > 40);
    }
}
