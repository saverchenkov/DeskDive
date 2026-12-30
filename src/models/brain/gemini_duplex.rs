//! Gemini Live Interactions API (`v1beta/interactions/live`) wire codec for
//! `gemini-live-duplex-1` (true full-duplex voice + 1 FPS screen video + parallel
//! async tools) and `gemini-live-1` (voice + text + 1 FPS screen video + tools).

use std::collections::HashMap;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use url::Url;

use super::{
    ModelError, ProfileConfig, media, tools,
    transport::{Socket, invalid_response, receive_live as receive, send},
};
use crate::{
    config::EpochSnapshot,
    models::{
        ContinuationTrigger, ImagePrerequisite, InteractiveCapabilities, UsageScope,
        exchange::interactive::{
            AudioPolicy, Completion, Event, Frames, InteractiveWire, Outbound, ToolCall,
            instruction_parts, negotiate,
        },
    },
};

pub(in crate::models) const INTERACTIONS_PATH: &str = "/v1beta/interactions/live";
/// Target chunk size (100 ms @ 16 kHz mono) for `input.audio.append` frames.
const MIC_COALESCE_SAMPLES: usize = 1600;
/// Peak amplitude below which a 40 ms output frame is treated as idle comfort noise.
const SILENCE_PEAK_THRESHOLD: u16 = 24;
/// Allow ~240 ms (6 × 40 ms) of natural intra-sentence silence before suppressing
/// Duplex 1's continuous idle comfort-noise stream.
const SILENCE_TAIL_FRAMES: u8 = 6;
/// Max bytes per logged JSON/transcript field so records never hit `logging::record`'s
/// 256-byte per-field / 352-byte per-event inline budget.
const LOG_TEXT_CHUNK_BYTES: usize = 220;
pub(super) const LOG_JSON_MAX_BYTES: usize = 200;
/// Maximum consecutive self-motivating continuation nudges before yielding.
pub(super) const MAX_AUTONOMOUS_NUDGES: u8 = 20;
pub(super) const DIRECT_CONTROL_GUIDANCE: &str = "You have full direct mouse and keyboard control on the user's desktop via the provided tools (click, drag, drag_path, move, scroll, key, text, semantic_action, arrow, circle, label, annotate). Never say you cannot control the mouse or interact with apps or games; act directly using normalized [0,1] coordinates from the live 1 FPS screen feed. Every live video frame has a subtle 0.1-0.9 coordinate grid with yellow edge ruler labels (top/bottom = x, left/right = y) and a red bullseye + exact (x,y) coordinate tag at your current cursor — ALWAYS read target coordinates directly off the grid lines and adjust precisely using the cursor's (x,y) tag if a click misses. For curved or multi-segment drags around obstacles without releasing the mouse button, use drag_path with 3 to 16 waypoints. For walking or moving a character with WASD or arrow keys in games, ALWAYS use key with hold_ms (e.g. key(chord=[\"w\"], hold_ms=700)) instead of clicking on-screen WASD hints. BE ULTRA-QUIET AND ACTION-FIRST: act silently via tool calls without narrating routine steps, thinking, aiming, or waiting. Never emit filler like 'I'm looking', 'I'm waiting', or 'Trying again'. Only speak a brief 3-10 word message when a task finishes, is blocked, or needs user input (your messages are shown silently on screen, never read aloud).";
pub(super) const GROUNDED_CONTROL_GUIDANCE: &str = "You have full direct mouse and keyboard control on the user's desktop via the provided tools (click, drag, drag_path, move, scroll, key, text, semantic_action, arrow, circle, label, annotate, task_done). Never say you cannot control the mouse or interact with apps or games. A dedicated precision grounding model locates exact pixels for click, move, scroll, and drag: ALWAYS pass a clear, specific visual description with approximate location in {\"query\": \"...\"} (e.g. {\"query\": \"green right-arrow button at bottom right of game\"} or {\"query\": \"purple menu icon at top left of game\"}). NEVER call inspect unless you need an immediate fresh screenshot — every tool result already includes the updated screenshot automatically. For curved or multi-segment drags around obstacles without releasing the mouse button, use drag_path with 3 to 16 normalized [0,1] waypoints read off the subtle 0.1-0.9 coordinate grid and yellow edge ruler labels (top/bottom = x, left/right = y; red bullseye + (x,y) tag marks your current cursor). For walking or moving a character with WASD or arrow keys in games, ALWAYS use key with hold_ms (e.g. key(chord=[\"w\"], hold_ms=700) or hold_ms=1000) instead of clicking on-screen WASD hints. BE ULTRA-QUIET AND ACTION-FIRST: act silently via tool calls without narrating routine steps, thinking, aiming, or waiting. KEEP GOING AUTONOMOUSLY until the user's objective is visually confirmed complete — do not stop after one move or call task_done early; only call task_done when the entire goal is finished or genuinely blocked.";

pub(super) fn task_done_declaration() -> Value {
    json!({
        "type": "function",
        "name": "task_done",
        "description": "Call this ONLY when the user's requested objective is visually confirmed complete on screen, or when you are genuinely blocked and need user input.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise 3-10 word status summary shown to the user."
                },
                "needs_user": {
                    "type": "boolean",
                    "description": "Set true only if blocked and requiring user intervention."
                }
            },
            "required": ["summary"]
        }
    })
}

pub(super) fn is_stop_phrase(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    matches!(
        lower.trim_end_matches(['.', '!', '?']),
        "stop"
            | "cancel"
            | "pause"
            | "nevermind"
            | "never mind"
            | "done"
            | "quit"
            | "hold on"
            | "wait"
            | "that's enough"
            | "stop it"
            | "stop now"
    )
}

fn format_target_label(val: &Value) -> Option<String> {
    if let Some(q) = val
        .as_str()
        .or_else(|| val.get("query").and_then(Value::as_str))
    {
        let trimmed = q.trim();
        if !trimmed.is_empty() {
            let short: String = trimmed.chars().take(34).collect();
            return Some(if trimmed.chars().count() > 34 {
                format!("\"{short}…\"")
            } else {
                format!("\"{short}\"")
            });
        }
    }
    format_point_pct(val).map(|p| format!("({p})"))
}

fn format_point_pct(val: &Value) -> Option<String> {
    let pt = val.get("point").unwrap_or(val);
    let x = pt.get("x")?.as_f64()?;
    let y = pt.get("y")?.as_f64()?;
    Some(format!("{:.0}%, {:.0}%", x * 100.0, y * 100.0))
}

pub(super) fn describe_tool_action(name: &str, args: &Value) -> String {
    match name {
        "click" => {
            let loc = args
                .get("target")
                .and_then(format_target_label)
                .unwrap_or_else(|| "target".into());
            let btn = match args.get("button").and_then(Value::as_str) {
                Some("right") => "Right-click",
                Some("middle") => "Middle-click",
                _ => match args.get("count").and_then(Value::as_u64) {
                    Some(2) => "Double-click",
                    _ => "Click",
                },
            };
            if let Some(ms) = args.get("hold_ms").and_then(Value::as_u64) {
                format!("Hold {btn} {loc} · {ms}ms")
            } else {
                format!("{btn} {loc}")
            }
        }
        "drag" => {
            let from = args
                .get("from")
                .and_then(format_target_label)
                .unwrap_or_else(|| "?".into());
            let to = args
                .get("to")
                .and_then(format_target_label)
                .unwrap_or_else(|| "?".into());
            format!("Drag {from} → {to}")
        }
        "drag_path" => {
            let pts = args.get("points").and_then(Value::as_array);
            let n = pts.map_or(0, Vec::len);
            let span = pts
                .and_then(|p| {
                    let a = p.first().and_then(format_point_pct)?;
                    let b = p.last().and_then(format_point_pct)?;
                    Some(format!(" ({a} → {b})"))
                })
                .unwrap_or_default();
            let dur = args
                .get("duration_ms")
                .and_then(Value::as_u64)
                .map(|ms| format!(" · {:.1}s", ms as f64 / 1000.0))
                .unwrap_or_default();
            format!("Drag path · {n} pts{span}{dur}")
        }
        "move" => {
            let loc = args
                .get("target")
                .and_then(format_point_pct)
                .unwrap_or_else(|| "target".into());
            format!("Move ({loc})")
        }
        "scroll" => {
            let delta = args.get("delta").and_then(Value::as_i64).unwrap_or(0);
            let dir = if delta < 0 { "down" } else { "up" };
            format!("Scroll {dir} · {} ticks", delta.unsigned_abs())
        }
        "key" => {
            let chord = args
                .get("chord")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("+")
                })
                .unwrap_or_else(|| "key".into());
            if let Some(ms) = args.get("hold_ms").and_then(Value::as_u64) {
                format!("Hold key {chord} · {ms}ms")
            } else {
                format!("Key {chord}")
            }
        }
        "text" => {
            let raw = args.get("text").and_then(Value::as_str).unwrap_or("");
            let preview: String = raw.chars().take(28).collect();
            if raw.chars().count() > 28 {
                format!("Type \"{preview}…\"")
            } else {
                format!("Type \"{preview}\"")
            }
        }
        "wait" => {
            let ms = args.get("ms").and_then(Value::as_u64).unwrap_or(0);
            if ms >= 1000 {
                format!("Wait {:.1}s", ms as f64 / 1000.0)
            } else {
                format!("Wait {ms}ms")
            }
        }
        "inspect" => "Inspect screen".into(),
        "semantic_action" => {
            let intent = args
                .get("intent")
                .and_then(Value::as_str)
                .unwrap_or("action");
            let target = args.get("target").and_then(Value::as_str).unwrap_or("");
            let short_target: String = target
                .trim_start_matches("https://")
                .trim_start_matches("http://")
                .trim_start_matches("www.")
                .chars()
                .take(36)
                .collect();
            match intent {
                "open_url" => format!("Open {short_target}"),
                "launch_app" => format!("Launch {short_target}"),
                "focus_window" => format!("Focus {short_target}"),
                "clipboard_paste" => "Paste text".into(),
                _ => format!("{intent} {short_target}"),
            }
        }
        "arrow" | "circle" | "box" | "label" | "annotate" => "Annotate screen".into(),
        "clear" => "Clear annotations".into(),
        other => format!("Action: {other}"),
    }
}

pub(super) fn compact_json_for_log(value: &Value, max_bytes: usize) -> String {
    let raw = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    if raw.len() <= max_bytes {
        return raw;
    }
    let limit = max_bytes.saturating_sub(3);
    let mut end = limit.min(raw.len());
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + 3);
    out.push_str(&raw[..end]);
    out.push_str("...");
    out
}

/// Emit a concise live line to stderr when `DESKDIVE_CONSOLE_EVENTS=1` is set
/// (kept silent in `--json` and unit-test runs).
pub(crate) fn console_event(tag: &str, msg: impl std::fmt::Display) {
    if cfg!(test) {
        return;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        std::env::var("DESKDIVE_CONSOLE_EVENTS")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
    });
    if enabled {
        println!("[{tag}] {msg}");
    }
}

pub(super) fn log_transcript(source: &str, text: &str) {
    let mut rest = text.trim();
    if rest.is_empty() {
        return;
    }
    let is_user = source == "user";
    console_event(if is_user { "you" } else { "model" }, rest);
    while !rest.is_empty() {
        let split = if rest.len() <= LOG_TEXT_CHUNK_BYTES {
            rest.len()
        } else {
            let mut end = LOG_TEXT_CHUNK_BYTES;
            while end > 0 && !rest.is_char_boundary(end) {
                end -= 1;
            }
            rest[..end]
                .rfind(char::is_whitespace)
                .filter(|&idx| idx > 0)
                .unwrap_or(end)
        };
        let chunk = rest[..split].trim();
        if !chunk.is_empty() {
            if is_user {
                tracing::info!(target: "deskdive::models::duplex", text = chunk, "USER_SAID");
            } else {
                tracing::info!(target: "deskdive::models::duplex", text = chunk, "MODEL_SAID");
            }
        }
        rest = rest[split..].trim_start();
    }
}

/// Models routed over Google's Live Interactions API (`v1beta/interactions/live`)
/// True when the configured Gemini Live model must route through the `v1beta`
/// Live Interactions API (`gemini-live-duplex-1`). `gemini-live-1` routes over
/// `BidiGenerateContent` so every `toolResponse` can carry native `parts.inlineData`
/// post-action screenshots without triggering duplicate turns.
pub(in crate::models) fn is_interactions_model(model: &str) -> bool {
    let bare = model.strip_prefix("models/").unwrap_or(model);
    bare.starts_with("gemini-live-duplex")
}

pub(in crate::models) fn endpoint(base: &str) -> Result<Url, ModelError> {
    let mut url = super::transport::parse_endpoint(base)?;
    if !matches!(url.scheme(), "ws" | "wss") {
        return Err(ModelError::Config(
            "Gemini Live endpoint must use ws:// or wss://".into(),
        ));
    }
    let path = url.path().trim_end_matches('/');
    let prefix = path.strip_suffix(INTERACTIONS_PATH).unwrap_or(path);
    url.set_path(&format!("{prefix}{INTERACTIONS_PATH}"));
    Ok(url)
}

fn interactions_tools(tools_list: Vec<Value>) -> Vec<Value> {
    tools_list
        .into_iter()
        .filter_map(|mut decl| {
            tools::strip_additional_properties(&mut decl);
            let obj = decl.as_object_mut()?;
            let name = obj.remove("name")?;
            let description = obj.remove("description").unwrap_or_else(|| json!(""));
            let parameters = obj
                .remove("parameters")
                .unwrap_or_else(|| json!({"type":"object","properties":{}}));
            Some(json!({
                "type": "function",
                "name": name,
                "description": description,
                "parameters": parameters
            }))
        })
        .collect()
}

pub(in crate::models) fn probe_setup_payload(model: &str, profile: &ProfileConfig) -> Value {
    let bare = model.strip_prefix("models/").unwrap_or(model);
    let mut setup = json!({
        "event_type": "interaction.create",
        "model": bare,
        "store": false
    });
    if let Some(gen_cfg) = generation_config(profile) {
        setup["generation_config"] = gen_cfg;
    }
    setup
}

fn generation_config(profile: &ProfileConfig) -> Option<Value> {
    let mut cfg = serde_json::Map::new();
    cfg.insert(
        "audio_config".into(),
        json!({"input_stream": "audio/pcm;rate=16000"}),
    );
    if let Some(voice) = profile
        .voice
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        cfg.insert(
            "speech_config".into(),
            json!([{"voice": voice, "language": "en-US"}]),
        );
    }
    if let Some(temp) = profile.temperature {
        cfg.insert("temperature".into(), json!(temp));
    }
    if let Some(top_p) = profile.top_p {
        cfg.insert("top_p".into(), json!(top_p));
    }
    (!cfg.is_empty()).then_some(Value::Object(cfg))
}

fn interactions_usage(usage: &Value) -> Value {
    let input_total = usage["total_input_tokens"].as_u64().unwrap_or(0);
    let output_total = usage["total_output_tokens"].as_u64().unwrap_or(0);
    let mut text_in = 0u64;
    let mut image_in = 0u64;
    let mut audio_in = 0u64;
    for entry in usage["input_tokens_by_modality"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let tokens = entry["tokens"].as_u64().unwrap_or(0);
        match entry["modality"]
            .as_str()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("text") => text_in = text_in.saturating_add(tokens),
            Some("image" | "video") => image_in = image_in.saturating_add(tokens),
            Some("audio") => audio_in = audio_in.saturating_add(tokens),
            _ => {}
        }
    }
    let mut text_out = 0u64;
    let mut audio_out = 0u64;
    for entry in usage["output_tokens_by_modality"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let tokens = entry["tokens"].as_u64().unwrap_or(0);
        match entry["modality"]
            .as_str()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("text") => text_out = text_out.saturating_add(tokens),
            Some("audio") => audio_out = audio_out.saturating_add(tokens),
            _ => {}
        }
    }
    json!({
        "input_tokens": input_total,
        "output_tokens": output_total,
        "text_input_tokens": text_in,
        "image_input_tokens": image_in,
        "audio_input_tokens": audio_in,
        "text_output_tokens": text_out,
        "audio_output_tokens": audio_out,
    })
}

#[derive(Clone)]
pub(in crate::models) struct GeminiDuplex {
    model: String,
    is_duplex: bool,
    mute_output: bool,
    generation_config: Option<Value>,
    transcript_buffers: HashMap<String, (String, String)>,
    turn_active: bool,
    pending_mic: Vec<i16>,
    silent_out_streak: u8,
    spoke_recently: bool,
    video_frames_sent: u64,
    latest_frame_b64: Option<String>,
    active_goal: Option<String>,
    autonomous_nudges: u8,
}

impl GeminiDuplex {
    pub(in crate::models) fn new(model: &str, profile: &ProfileConfig) -> Self {
        let bare = model.strip_prefix("models/").unwrap_or(model).to_owned();
        let is_duplex = bare.to_ascii_lowercase().contains("duplex");
        Self {
            model: bare,
            is_duplex,
            mute_output: profile.mute_output.unwrap_or(false),
            generation_config: generation_config(profile),
            transcript_buffers: HashMap::new(),
            turn_active: false,
            pending_mic: Vec::with_capacity(MIC_COALESCE_SAMPLES * 2),
            silent_out_streak: 0,
            spoke_recently: false,
            video_frames_sent: 0,
            latest_frame_b64: None,
            active_goal: None,
            autonomous_nudges: 0,
        }
    }

    fn record_user_utterance(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.starts_with("[AUTO-CONTINUE") {
            return;
        }
        if is_stop_phrase(trimmed) {
            self.active_goal = None;
            self.autonomous_nudges = 0;
        } else if trimmed.chars().count() >= 4 {
            self.active_goal = Some(trimmed.chars().take(200).collect());
            self.autonomous_nudges = 0;
        }
    }

    fn flush_transcript(&mut self, id: &str) -> Option<String> {
        let (source, text) = self.transcript_buffers.remove(id)?;
        log_transcript(&source, &text);
        if source == "user" {
            self.record_user_utterance(&text);
        }
        Some(source)
    }

    fn flush_all_transcripts(&mut self) {
        let entries: Vec<(String, (String, String))> = self.transcript_buffers.drain().collect();
        for (_id, (source, text)) in entries {
            log_transcript(&source, &text);
            if source == "user" {
                self.record_user_utterance(&text);
            }
        }
    }

    fn request(
        &self,
        prefix: &EpochSnapshot,
        tools_list: Option<Vec<Value>>,
        base: Option<&str>,
    ) -> Value {
        let mut setup = json!({
            "event_type": "interaction.create",
            "model": self.model,
            "store": false
        });
        let has_tools = tools_list.as_ref().is_some_and(|l| !l.is_empty());
        let grounded = tools_list.as_ref().is_some_and(|l| {
            l.iter().any(|t| {
                t["name"] == "click"
                    && t["parameters"]["properties"]["target"]["properties"]
                        .get("query")
                        .is_some()
                    && t["parameters"]["properties"]["target"]["properties"]
                        .get("point")
                        .is_none()
            })
        });
        let mut parts = instruction_parts(prefix, false, base);
        if has_tools {
            parts.push(if grounded {
                GROUNDED_CONTROL_GUIDANCE.into()
            } else {
                DIRECT_CONTROL_GUIDANCE.into()
            });
        }
        let instructions = parts.join("\n\n");
        if !instructions.trim().is_empty() {
            setup["system_instruction"] = json!(instructions);
        }
        if let Some(list) = tools_list.filter(|l| !l.is_empty()) {
            let mut mapped = interactions_tools(list);
            if !self.is_duplex {
                mapped.push(task_done_declaration());
            }
            if !mapped.is_empty() {
                setup["tools"] = Value::Array(mapped);
            }
        }
        if let Some(gen_cfg) = &self.generation_config {
            setup["generation_config"] = gen_cfg.clone();
        }
        setup
    }
}

impl InteractiveWire for GeminiDuplex {
    fn setup<'a>(
        &'a mut self,
        socket: &'a mut Socket,
        prefix: &'a EpochSnapshot,
        tools: Option<Vec<Value>>,
        base: Option<&'a str>,
    ) -> crate::models::wire::Setup<'a> {
        Box::pin(async move {
            let brain = tools.is_some();
            let setup = self.request(prefix, tools, base);
            send(socket, setup.clone()).await?;
            let ack = receive(socket).await?.ok_or_else(invalid_response)?;
            if ack["event_type"] == "error" {
                let message = ack["error"]["message"]
                    .as_str()
                    .unwrap_or("Gemini Live Interactions setup error");
                return Err(ModelError::Protocol(message.into()));
            }
            if ack["event_type"] != "interaction.created" {
                return Err(ModelError::Protocol(
                    "Expected Gemini interaction.created".into(),
                ));
            }
            self.transcript_buffers.clear();
            self.turn_active = false;
            self.pending_mic.clear();
            self.silent_out_streak = 0;
            self.spoke_recently = false;
            self.video_frames_sent = 0;
            self.latest_frame_b64 = None;
            self.active_goal = None;
            self.autonomous_nudges = 0;
            let interaction_id = ack["interaction_id"].as_str().unwrap_or("");
            let tools_enabled = setup.get("tools").is_some();
            tracing::info!(
                target: "deskdive::models::duplex",
                model = %self.model,
                interaction_id,
                tools_enabled,
                "SESSION_STARTED"
            );
            // Declare 16 kHz mono PCM input stream explicitly after session creation.
            send(
                socket,
                json!({
                    "event_type": "input.audio.start",
                    "mime_type": "audio/pcm;rate=16000"
                }),
            )
            .await?;
            let session_meta = json!({
                "id": ack["interaction_id"],
                "capabilities": {
                    "no_store": true
                }
            });
            negotiate(
                &session_meta,
                InteractiveCapabilities {
                    audio_input: true,
                    audio_output: !self.mute_output,
                    vision: brain,
                    tools: setup.get("tools").is_some(),
                    max_fps: Some(1),
                    image_prerequisite: brain.then_some(ImagePrerequisite::None),
                    continuation: brain.then_some(ContinuationTrigger::ToolResponse),
                    usage: UsageScope::Live,
                    no_store: true,
                    native_duplex: self.is_duplex,
                    ..Default::default()
                },
            )
        })
    }

    fn audio_policy(&self) -> AudioPolicy {
        AudioPolicy::Continuous
    }

    fn interrupted(&mut self) {
        self.flush_all_transcripts();
        self.active_goal = None;
        self.autonomous_nudges = 0;
        crate::overlay::caption_hud::clear();
        self.turn_active = false;
    }

    fn encode(&mut self, message: Outbound<'_>) -> Frames {
        match message {
            Outbound::Text(text) => {
                if self.is_duplex {
                    if !text.trim().is_empty() {
                        tracing::warn!(
                            target: "deskdive::models::brain::gemini_duplex",
                            model = %self.model,
                            "gemini-live-duplex-1 accepts continuous voice and 1 FPS video only; ignoring discrete text prompt (use microphone or gemini-live-1 for text prompts)"
                        );
                    }
                    Frames::default()
                } else {
                    if !text.trim_start().starts_with("[AUTO-CONTINUE") {
                        log_transcript("user", text);
                        self.record_user_utterance(text);
                    }
                    let mut content = Vec::with_capacity(2);
                    if let Some(frame) = &self.latest_frame_b64 {
                        content.push(json!({
                            "type": "image",
                            "mime_type": "image/jpeg",
                            "data": frame
                        }));
                    }
                    content.push(json!({"type": "text", "text": text}));
                    json!({
                        "event_type": "input",
                        "content": content
                    })
                    .into()
                }
            }
            Outbound::Audio(pcm) => {
                self.pending_mic.extend(pcm);
                if self.pending_mic.len() < MIC_COALESCE_SAMPLES {
                    return Frames::default();
                }
                let drained: Vec<i16> = self.pending_mic.drain(..).collect();
                let bytes: Vec<_> = drained.into_iter().flat_map(i16::to_le_bytes).collect();
                json!({
                    "event_type": "input.audio.append",
                    "data": STANDARD.encode(bytes)
                })
                .into()
            }
            Outbound::Image(data) => {
                self.video_frames_sent = self.video_frames_sent.saturating_add(1);
                if !self.is_duplex {
                    self.latest_frame_b64 = Some(data.to_owned());
                }
                if self.video_frames_sent == 1 || self.video_frames_sent.is_multiple_of(5) {
                    tracing::info!(
                        target: "deskdive::models::duplex",
                        frame = self.video_frames_sent,
                        jpeg_b64_bytes = data.len(),
                        "VIDEO_FRAME_SENT"
                    );
                }
                json!({
                    "event_type": "input.video.append",
                    "mime_type": "image/jpeg",
                    "data": data
                })
                .into()
            }
            Outbound::Answers { items, .. } => {
                let mut frames = Vec::with_capacity(items.len() + 1);
                // On gemini-live-1, mid-turn `input.video.append` is not ingested until the
                // turn ends, while embedding large images inside `function_result.result.items`
                // causes model hallucination loops. Sending a discrete `input` image event
                // right before the plain JSON `function_result` gives instant, stable vision.
                let attach_image = !self.is_duplex && !items.is_empty() && self.latest_frame_b64.is_some();
                if attach_image
                    && let Some(frame) = &self.latest_frame_b64
                {
                    frames.push(json!({
                        "event_type": "input",
                        "content": [{
                            "type": "image",
                            "mime_type": "image/jpeg",
                            "data": frame
                        }]
                    }));
                }
                for answer in items {
                    let is_error = answer.output.get("error").is_some_and(|e| !e.is_null());
                    let result_summary = compact_json_for_log(&answer.output, LOG_JSON_MAX_BYTES);
                    tracing::info!(
                        target: "deskdive::models::duplex",
                        call_id = answer.id,
                        tool = answer.name,
                        is_error,
                        with_image = attach_image,
                        result = %result_summary,
                        "TOOL_RESULT"
                    );
                    frames.push(json!({
                        "event_type": "function_result",
                        "call_id": answer.id,
                        "name": answer.name,
                        "is_error": is_error,
                        "result": answer.output
                    }));
                }
                Frames {
                    now: frames,
                    after_screen: None,
                }
            }
            Outbound::Commit
            | Outbound::Respond
            | Outbound::AudioVideo { .. }
            | Outbound::PlaybackAck { .. }
            | Outbound::Playback { .. }
            | Outbound::Truncate { .. } => Frames::default(),
        }
    }

    fn decode(
        &mut self,
        value: Value,
        stale: &dyn Fn(Option<&str>) -> bool,
    ) -> Result<Vec<Event>, ModelError> {
        let mut events = Vec::new();
        let eligible = !stale(None);
        match value["event_type"].as_str().unwrap_or_default() {
            "error" => {
                let message = value["error"]["message"]
                    .as_str()
                    .unwrap_or("Gemini Live Interactions error");
                return Err(ModelError::Protocol(message.into()));
            }
            "go_away" | "session.go_away" => {
                events.push(Event::Rotate);
            }
            "output.audio.start" => {
                if eligible {
                    self.turn_active = true;
                    events.push(Event::Progress);
                }
            }
            "output.audio.append" => {
                if self.mute_output {
                    return Ok(events);
                }
                if eligible
                    && let Some(data) = value["data"].as_str()
                    && !data.is_empty()
                {
                    let pcm = media::pcm(data)?;
                    if self.is_duplex {
                        let audible = pcm
                            .iter()
                            .any(|&s| s.unsigned_abs() > SILENCE_PEAK_THRESHOLD);
                        if audible {
                            self.spoke_recently = true;
                            self.silent_out_streak = 0;
                        } else {
                            self.silent_out_streak = self.silent_out_streak.saturating_add(1);
                            if !self.spoke_recently || self.silent_out_streak > SILENCE_TAIL_FRAMES
                            {
                                self.spoke_recently = false;
                                return Ok(events);
                            }
                        }
                    }
                    self.turn_active = true;
                    events.push(Event::Audio { pcm, item: None });
                }
            }
            "output.audio.stop" => {}
            "output.transcript.start" => {
                if let Some(id) = value["transcript_id"].as_str() {
                    let source = value["source"].as_str().unwrap_or("model").to_owned();
                    self.transcript_buffers
                        .insert(id.to_owned(), (source, String::new()));
                }
            }
            "output.transcript.delta" => {
                let text = value["text"].as_str().unwrap_or_default();
                if !text.is_empty() {
                    let explicit_source = value["source"].as_str();
                    let key = value["transcript_id"].as_str().map_or_else(
                        || format!("__{}__", explicit_source.unwrap_or("model")),
                        str::to_owned,
                    );
                    let entry = self.transcript_buffers.entry(key).or_insert_with(|| {
                        (explicit_source.unwrap_or("model").to_owned(), String::new())
                    });
                    entry.1.push_str(text);
                    if entry.0 == "user" {
                        events.push(Event::Transcript(text.into()));
                    } else if eligible {
                        self.turn_active = true;
                        crate::overlay::caption_hud::show(&entry.1);
                        events.push(Event::Text(text.into()));
                    }
                }
            }
            "output.transcript.stop" => {
                if let Some(id) = value["transcript_id"].as_str()
                    && let Some(source) = self.flush_transcript(id)
                    && source == "user"
                {
                    events.push(Event::Committed);
                }
            }
            "function_call" => {
                if eligible {
                    let id = value["call_id"]
                        .as_str()
                        .or_else(|| value["id"].as_str())
                        .unwrap_or_default();
                    let name = value["name"].as_str().unwrap_or_default();
                    if !name.is_empty() {
                        self.flush_all_transcripts();
                        let args = value
                            .get("arguments")
                            .or_else(|| value.get("args"))
                            .filter(|v| !v.is_null())
                            .cloned()
                            .unwrap_or_else(|| json!({}));
                        if name == "inspect"
                            && !self.is_duplex
                            && let Some(frame) = &self.latest_frame_b64
                        {
                            self.turn_active = true;
                            tracing::info!(
                                target: "deskdive::models::duplex",
                                call_id = id,
                                tool = "inspect",
                                "INSPECT_DIRECT_FRAME"
                            );
                            events.push(Event::DirectReply(json!({
                                "event_type": "input",
                                "content": [{
                                    "type": "image",
                                    "mime_type": "image/jpeg",
                                    "data": frame
                                }]
                            })));
                            events.push(Event::DirectReply(json!({
                                "event_type": "function_result",
                                "call_id": id,
                                "name": "inspect",
                                "is_error": false,
                                "result": {"status": "ok", "note": "Fresh desktop screenshot sent."}
                            })));
                            return Ok(events);
                        }
                        if name == "task_done" {
                            let summary = args
                                .get("summary")
                                .and_then(Value::as_str)
                                .unwrap_or("Task complete.");
                            let needs_user = args
                                .get("needs_user")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            self.active_goal = None;
                            self.autonomous_nudges = 0;
                            self.turn_active = true;
                            crate::overlay::caption_hud::show(summary);
                            tracing::info!(
                                target: "deskdive::models::duplex",
                                needs_user,
                                summary,
                                "TASK_DONE"
                            );
                            events.push(Event::DirectReply(json!({
                                "event_type": "function_result",
                                "call_id": id,
                                "name": "task_done",
                                "is_error": false,
                                "result": {"status": "completed"}
                            })));
                            return Ok(events);
                        }
                        self.turn_active = true;
                        let args_summary = compact_json_for_log(&args, LOG_JSON_MAX_BYTES);
                        crate::overlay::caption_hud::show_action(&describe_tool_action(
                            name, &args,
                        ));
                        tracing::info!(
                            target: "deskdive::models::duplex",
                            call_id = id,
                            tool = name,
                            args = %args_summary,
                            "TOOL_CALL"
                        );
                        events.push(Event::Calls(vec![ToolCall {
                            id: id.into(),
                            name: name.into(),
                            args: Ok(args),
                        }]));
                    }
                }
            }
            "function_call_cancellation" => {
                let ids: Vec<String> = value["call_ids"]
                    .as_array()
                    .or_else(|| value["ids"].as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect();
                if !ids.is_empty() {
                    tracing::info!(
                        target: "deskdive::models::duplex",
                        count = ids.len(),
                        "TOOL_CANCELLED"
                    );
                    events.push(Event::Withdraw(ids));
                }
            }
            "interaction.status_update" => {
                if let Some(usage) = value.get("usage").filter(|u| u.is_object()) {
                    events.push(Event::Usage(interactions_usage(usage)));
                }
                match value["status"].as_str().unwrap_or_default() {
                    "in_progress" => {
                        if eligible {
                            events.push(Event::Progress);
                        }
                    }
                    "cancelled" => {
                        self.flush_all_transcripts();
                        tracing::info!(
                            target: "deskdive::models::duplex",
                            status = "cancelled",
                            "TURN_STATUS"
                        );
                        self.turn_active = false;
                        events.push(Event::Interrupted);
                    }
                    "failed" => {
                        self.flush_all_transcripts();
                        tracing::warn!(
                            target: "deskdive::models::duplex",
                            status = "failed",
                            "TURN_STATUS"
                        );
                        self.turn_active = false;
                        events.push(Event::Done {
                            id: None,
                            usage: Value::Null,
                            status: Completion::Failed,
                        });
                    }
                    "idle" | "completed" => {
                        self.flush_all_transcripts();
                        if std::mem::take(&mut self.turn_active) {
                            if !self.is_duplex
                                && let Some(goal) = self.active_goal.clone()
                                && self.autonomous_nudges < MAX_AUTONOMOUS_NUDGES
                            {
                                self.autonomous_nudges = self.autonomous_nudges.saturating_add(1);
                                let step = self.autonomous_nudges;
                                tracing::info!(
                                    target: "deskdive::models::duplex",
                                    nudge = step,
                                    goal = %goal,
                                    "AUTO_CONTINUE"
                                );
                                let prompt = format!(
                                    "[AUTO-CONTINUE {step}/{MAX_AUTONOMOUS_NUDGES}] Active goal: \"{goal}\". Check the latest live frame. If visually complete or blocked, call task_done now; otherwise immediately execute the next desktop action without waiting or asking."
                                );
                                events.push(Event::AutoContinue(prompt));
                            } else {
                                events.push(Event::Done {
                                    id: None,
                                    usage: Value::Null,
                                    status: Completion::Completed,
                                });
                            }
                        }
                    }
                    // "requires_action" waits for client function_result; keep turn open.
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::exchange::interactive::Answer;

    #[test]
    fn routes_interactions_models_to_v1beta_interactions_live() {
        assert!(is_interactions_model("gemini-live-duplex-1"));
        assert!(!is_interactions_model("models/gemini-live-1"));
        assert!(!is_interactions_model("gemini-4-live"));
        assert!(!is_interactions_model("gemini-3.8-live"));

        let url = endpoint("wss://generativelanguage.googleapis.com").unwrap();
        assert_eq!(
            url.as_str(),
            "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        );
    }

    #[test]
    fn encodes_duplex_and_live1_events_matching_live_server_schema() {
        let mut profile = ProfileConfig::default();
        profile.voice = Some("Puck".into());
        let mut duplex = GeminiDuplex::new("gemini-live-duplex-1", &profile);
        let req = duplex.request(
            &EpochSnapshot {
                execution_mode: crate::control::ExecutionMode::Standard,
                anchors: Default::default(),
                summary: String::new(),
                memory: Default::default(),
            },
            Some(vec![json!({
                "name": "click",
                "description": "Click screen.",
                "parameters": {"type": "object", "additionalProperties": false, "properties": {}}
            })]),
            Some("You are DeskDive."),
        );
        assert_eq!(req["event_type"], "interaction.create");
        assert_eq!(req["model"], "gemini-live-duplex-1");
        assert_eq!(req["store"], false);
        assert_eq!(req["tools"][0]["type"], "function");
        assert_eq!(req["tools"][0]["name"], "click");
        assert!(
            req["tools"][0]["parameters"]
                .get("additionalProperties")
                .is_none()
        );
        assert_eq!(
            req["generation_config"]["speech_config"][0]["voice"],
            "Puck"
        );
        assert_eq!(
            req["generation_config"]["audio_config"]["input_stream"],
            "audio/pcm;rate=16000"
        );
        assert!(
            req["system_instruction"]
                .as_str()
                .unwrap()
                .contains("full direct mouse and keyboard control")
        );

        // Duplex 1 drops discrete mid-session text (avoids 1007 disconnect).
        assert!(duplex.encode(Outbound::Text("hello")).now.is_empty());

        // Mic frames coalesce to 100 ms (1600 samples @ 16 kHz) before sending.
        assert!(duplex.encode(Outbound::Audio(vec![0; 320])).now.is_empty());
        let audio = duplex.encode(Outbound::Audio(vec![100; 1280])).now;
        assert_eq!(audio[0]["event_type"], "input.audio.append");
        assert!(audio[0]["data"].as_str().is_some());

        let video = duplex.encode(Outbound::Image("abc")).now;
        assert_eq!(video[0]["event_type"], "input.video.append");
        assert_eq!(video[0]["mime_type"], "image/jpeg");
        assert_eq!(video[0]["data"], "abc");

        let ans = duplex
            .encode(Outbound::Answers {
                items: vec![Answer {
                    id: "call_1",
                    name: "click",
                    output: json!({"status": "executed"}),
                    correction: false,
                }],
                complete: true,
            })
            .now;
        assert_eq!(ans[0]["event_type"], "function_result");
        assert_eq!(ans[0]["call_id"], "call_1");
        assert_eq!(ans[0]["name"], "click");
        assert_eq!(ans[0]["is_error"], false);

        // gemini-live-1 supports discrete text via `input`.
        let mut live1 = GeminiDuplex::new("gemini-live-1", &profile);
        let txt = live1.encode(Outbound::Text("hi")).now;
        assert_eq!(txt[0]["event_type"], "input");
        assert_eq!(txt[0]["content"][0]["text"], "hi");
    }

    #[test]
    fn decodes_function_call_audio_transcript_usage_and_idle() {
        let mut wire = GeminiDuplex::new("gemini-live-duplex-1", &ProfileConfig::default());
        let not_stale = |_: Option<&str>| false;

        let evs = wire
            .decode(
                json!({
                    "event_type": "function_call",
                    "call_id": "call_99",
                    "name": "click",
                    "arguments": {"target": {"point": {"x": 0.5, "y": 0.5}}}
                }),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&evs[0], Event::Calls(c) if c[0].id == "call_99" && c[0].name == "click"));

        let _ = wire
            .decode(
                json!({
                    "event_type": "output.transcript.start",
                    "transcript_id": "tr_1",
                    "source": "model"
                }),
                &not_stale,
            )
            .unwrap();
        let evs = wire
            .decode(
                json!({
                    "event_type": "output.transcript.delta",
                    "transcript_id": "tr_1",
                    "text": "Clicking center."
                }),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&evs[0], Event::Text(t) if t == "Clicking center."));

        // Pure idle silence frames are suppressed on Duplex 1.
        let silent_b64 = STANDARD.encode([1u8, 0u8, 2u8, 0u8]);
        let evs = wire
            .decode(
                json!({
                    "event_type": "output.audio.append",
                    "data": silent_b64
                }),
                &not_stale,
            )
            .unwrap();
        assert!(evs.is_empty());

        // Audible frames (peak > 24) pass through cleanly.
        let audible_b64 = STANDARD.encode(
            500i16
                .to_le_bytes()
                .into_iter()
                .chain(600i16.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let evs = wire
            .decode(
                json!({
                    "event_type": "output.audio.append",
                    "data": audible_b64
                }),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&evs[0], Event::Audio { pcm, .. } if pcm == &vec![500i16, 600i16]));

        let evs = wire
            .decode(
                json!({
                    "event_type": "interaction.status_update",
                    "status": "idle",
                    "usage": {
                        "total_input_tokens": 100,
                        "total_output_tokens": 25,
                        "input_tokens_by_modality": [{"modality": "audio", "tokens": 100}],
                        "output_tokens_by_modality": [{"modality": "audio", "tokens": 25}]
                    }
                }),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&evs[0], Event::Usage(u) if u["audio_input_tokens"] == 100));
        assert!(matches!(
            &evs[1],
            Event::Done {
                status: Completion::Completed,
                ..
            }
        ));
    }

    #[test]
    fn compacts_long_json_and_flushes_buffered_transcripts() {
        let long = json!({"note": "a".repeat(250)});
        let compact = compact_json_for_log(&long, LOG_JSON_MAX_BYTES);
        assert!(compact.len() <= LOG_JSON_MAX_BYTES);
        assert!(compact.ends_with("..."));

        let mut wire = GeminiDuplex::new("gemini-live-duplex-1", &ProfileConfig::default());
        let not_stale = |_: Option<&str>| false;
        let _ = wire
            .decode(
                json!({"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}),
                &not_stale,
            )
            .unwrap();
        let _ = wire
            .decode(
                json!({"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Open Chrome"}),
                &not_stale,
            )
            .unwrap();
        assert_eq!(wire.transcript_buffers["u1"].1, "Open Chrome");
        let evs = wire
            .decode(
                json!({"event_type": "output.transcript.stop", "transcript_id": "u1"}),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&evs[0], Event::Committed));
        assert!(!wire.transcript_buffers.contains_key("u1"));

        // mute_output suppresses speaker audio while preserving text captions.
        let mut muted_profile = ProfileConfig::default();
        muted_profile.mute_output = Some(true);
        let mut muted = GeminiDuplex::new("gemini-live-duplex-1", &muted_profile);
        let audible_b64 = STANDARD.encode(
            500i16
                .to_le_bytes()
                .into_iter()
                .chain(600i16.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        assert!(
            muted
                .decode(
                    json!({"event_type": "output.audio.append", "data": audible_b64}),
                    &not_stale,
                )
                .unwrap()
                .is_empty()
        );
        let text_evs = muted
            .decode(
                json!({"event_type": "output.transcript.delta", "source": "model", "text": "Dragging around post."}),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&text_evs[0], Event::Text(t) if t == "Dragging around post."));
    }

    #[test]
    fn live1_self_motivates_until_task_done() {
        let mut live1 = GeminiDuplex::new("gemini-live-1", &ProfileConfig::default());
        let not_stale = |_: Option<&str>| false;

        // Grounded click schema selects GROUNDED_CONTROL_GUIDANCE and injects task_done.
        let req = live1.request(
            &EpochSnapshot {
                execution_mode: crate::control::ExecutionMode::Standard,
                anchors: Default::default(),
                summary: String::new(),
                memory: Default::default(),
            },
            Some(vec![json!({
                "name": "click",
                "description": "Click",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"]
                        }
                    }
                }
            })]),
            None,
        );
        assert!(
            req["system_instruction"]
                .as_str()
                .unwrap()
                .contains("dedicated precision grounding model")
        );
        assert!(
            req["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == "task_done")
        );

        // User gives a goal.
        let _ = live1.encode(Outbound::Text("Solve level 194"));
        assert_eq!(live1.active_goal.as_deref(), Some("Solve level 194"));

        // Model acts once and goes idle without calling task_done -> AutoContinue!
        let _ = live1
            .decode(
                json!({"event_type": "function_call", "call_id": "c1", "name": "click", "arguments": {"target": {"query": "retry"}}}),
                &not_stale,
            )
            .unwrap();
        let evs = live1
            .decode(
                json!({"event_type": "interaction.status_update", "status": "idle"}),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&evs[0], Event::AutoContinue(p) if p.contains("Solve level 194")));
        assert_eq!(live1.autonomous_nudges, 1);

        // Model calls task_done -> clears goal, emits DirectReply, next idle emits Done!
        let done_evs = live1
            .decode(
                json!({
                    "event_type": "function_call",
                    "call_id": "c2",
                    "name": "task_done",
                    "arguments": {"summary": "Level 194 cleared!"}
                }),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(&done_evs[0], Event::DirectReply(v) if v["name"] == "task_done"));
        assert!(live1.active_goal.is_none());

        let final_evs = live1
            .decode(
                json!({"event_type": "interaction.status_update", "status": "idle"}),
                &not_stale,
            )
            .unwrap();
        assert!(matches!(
            &final_evs[0],
            Event::Done {
                status: Completion::Completed,
                ..
            }
        ));
    }

    #[test]
    fn live1_embeds_latest_frame_in_function_results_and_inspect_direct_reply() {
        let mut live1 = GeminiDuplex::new("gemini-live-1", &ProfileConfig::default());
        let not_stale = |_: Option<&str>| false;

        // Feed a video frame -> cached for multimodal function results & text turns.
        let _ = live1.encode(Outbound::Image("JPEG_B64_FRAME"));

        // Text turns carry the latest frame alongside text.
        let txt = live1.encode(Outbound::Text("Continue playing")).now;
        assert_eq!(txt[0]["event_type"], "input");
        assert_eq!(txt[0]["content"][0]["type"], "image");
        assert_eq!(txt[0]["content"][0]["data"], "JPEG_B64_FRAME");
        assert_eq!(txt[0]["content"][1]["text"], "Continue playing");

        // Tool results emit a discrete `input` image right before the plain `function_result`.
        let ans = live1
            .encode(Outbound::Answers {
                items: vec![Answer {
                    id: "call_7",
                    name: "click",
                    output: json!({"status": "verified"}),
                    correction: false,
                }],
                complete: true,
            })
            .now;
        assert_eq!(ans.len(), 2);
        assert_eq!(ans[0]["event_type"], "input");
        assert_eq!(ans[0]["content"][0]["type"], "image");
        assert_eq!(ans[0]["content"][0]["data"], "JPEG_B64_FRAME");
        assert_eq!(ans[1]["event_type"], "function_result");
        assert_eq!(ans[1]["result"]["status"], "verified");

        // inspect is short-circuited locally with an `input` image + plain `function_result`.
        let inspect_evs = live1
            .decode(
                json!({
                    "event_type": "function_call",
                    "call_id": "call_8",
                    "name": "inspect",
                    "arguments": {"target": {"query": "game window"}}
                }),
                &not_stale,
            )
            .unwrap();
        assert_eq!(inspect_evs.len(), 2);
        assert!(matches!(
            &inspect_evs[0],
            Event::DirectReply(v)
                if v["event_type"] == "input"
                    && v["content"][0]["type"] == "image"
                    && v["content"][0]["data"] == "JPEG_B64_FRAME"
        ));
        assert!(matches!(
            &inspect_evs[1],
            Event::DirectReply(v) if v["event_type"] == "function_result" && v["name"] == "inspect"
        ));
    }
}
