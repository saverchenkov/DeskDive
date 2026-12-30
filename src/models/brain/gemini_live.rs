//! Gemini Live setup, media and function response framing.
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use url::Url;

use super::{
    ModelError, MotorMode, ProfileConfig,
    gemini_duplex::{
        DIRECT_CONTROL_GUIDANCE, GROUNDED_CONTROL_GUIDANCE, LOG_JSON_MAX_BYTES,
        MAX_AUTONOMOUS_NUDGES, compact_json_for_log, console_event, describe_tool_action,
        is_stop_phrase, log_transcript, task_done_declaration,
    },
    media, tools,
    transport::{Socket, Transport, invalid_response, receive_live as receive, send},
};
pub(in crate::models) use crate::models::exchange::interactive::Live;
use crate::{
    config::EpochSnapshot,
    models::{
        ContinuationTrigger, ImagePrerequisite, InteractiveCapabilities, Pcm, UsageScope,
        exchange::{
            interactive::{
                AudioPolicy, Completion, Event, Frames, InteractiveWire, Outbound, ToolCall,
                instruction_parts, negotiate,
            },
            usage::gemini_usage,
        },
    },
};

const API_PATH: &str =
    "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

pub(in crate::models) fn endpoint(base: &str) -> Result<Url, ModelError> {
    let mut url = super::transport::parse_endpoint(base)?;
    if !matches!(url.scheme(), "ws" | "wss") {
        return Err(ModelError::Config(
            "Gemini Live endpoint must use ws:// or wss://".into(),
        ));
    }
    let path = url.path().trim_end_matches('/');
    let prefix = path.strip_suffix(API_PATH).unwrap_or(path);
    url.set_path(&format!("{prefix}{API_PATH}"));
    Ok(url)
}

pub(in crate::models) fn route(profile: &ProfileConfig) -> Result<(Url, &str), ModelError> {
    let model = profile.model.as_deref().unwrap_or("gemini-4-live");
    let bare = model.strip_prefix("models/").unwrap_or(model);
    let url = if super::gemini_duplex::is_interactions_model(bare) {
        super::gemini_duplex::endpoint(profile.endpoint_url()?)?
    } else {
        endpoint(profile.endpoint_url()?)?
    };
    Ok((url, bare))
}

#[derive(Clone, Default)]
struct LiveEnhancements {
    mute_output: bool,
    latest_frame_b64: Option<String>,
    video_frames_sent: u64,
    user_transcript: String,
    model_transcript: String,
    active_goal: Option<String>,
    autonomous_nudges: u8,
    pending_tool_calls: bool,
}

#[derive(Clone, Default)]
struct GeminiLive {
    model: String,
    stable_prefix: bool,
    generation_config: Value,
    // None once output transcription owns the current turn.
    fallback: Option<String>,
    live: LiveEnhancements,
}

/// Only `original` leaves the resolution up to Gemini Live.
pub(in crate::models) fn generation_config(vision: media::Vision) -> Result<Value, ModelError> {
    let mut config = json!({"responseModalities":["AUDIO"]});
    match vision.validate()?.image_detail.as_str() {
        "low" => config["mediaResolution"] = json!("MEDIA_RESOLUTION_LOW"),
        "original" => {}
        "auto" | "high" => config["mediaResolution"] = json!("MEDIA_RESOLUTION_HIGH"),
        _ => unreachable!("validated vision detail"),
    }
    Ok(config)
}

impl GeminiLive {
    fn record_user_utterance(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.starts_with("[AUTO-CONTINUE") {
            return;
        }
        if is_stop_phrase(trimmed) {
            self.live.active_goal = None;
            self.live.autonomous_nudges = 0;
            self.live.pending_tool_calls = false;
        } else if trimmed.chars().count() >= 4 {
            self.live.active_goal = Some(trimmed.chars().take(200).collect());
            self.live.autonomous_nudges = 0;
        }
    }

    fn flush_user_transcript(&mut self) {
        let text = std::mem::take(&mut self.live.user_transcript);
        if !text.trim().is_empty() {
            log_transcript("user", &text);
            self.record_user_utterance(&text);
        }
    }

    fn flush_model_transcript(&mut self) {
        let text = std::mem::take(&mut self.live.model_transcript);
        if !text.trim().is_empty() {
            log_transcript("model", &text);
        }
    }

    fn request(
        &self,
        prefix: &EpochSnapshot,
        tools: Option<Vec<Value>>,
        base: Option<&str>,
    ) -> Value {
        let mut setup = json!({
            "model":self.model, "generationConfig":self.generation_config,
            "inputAudioTranscription":{}, "outputAudioTranscription":{}
        });
        let has_tools = tools.as_ref().is_some_and(|list| !list.is_empty());
        let grounded = tools.as_ref().is_some_and(|l| {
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
        let mut parts: Vec<_> = instruction_parts(prefix, self.stable_prefix, base)
            .into_iter()
            .map(|text| json!({"text":text}))
            .collect();
        if has_tools {
            parts.push(json!({"text": if grounded {
                GROUNDED_CONTROL_GUIDANCE
            } else {
                DIRECT_CONTROL_GUIDANCE
            }}));
        }
        if !parts.is_empty() {
            setup["systemInstruction"] = json!({"parts":parts});
        }
        if let Some(tools) = tools.filter(|list| !list.is_empty()) {
            let mut decls = gemini_declarations(tools);
            let mut done = task_done_declaration();
            if let Some(obj) = done.as_object_mut() {
                obj.remove("type");
            }
            tools::strip_additional_properties(&mut done);
            decls.push(done);
            setup["tools"] = json!([{"functionDeclarations":decls}]);
        }
        setup
    }
}

impl Live {
    pub(in crate::models) fn new(
        profile: &ProfileConfig,
        key: Option<&str>,
    ) -> Result<Self, ModelError> {
        Self::with_motor(
            profile,
            key,
            MotorMode::Unspecified,
            media::Vision::default(),
        )
    }

    pub(in crate::models) fn with_motor(
        profile: &ProfileConfig,
        key: Option<&str>,
        motor: MotorMode,
        vision: media::Vision,
    ) -> Result<Self, ModelError> {
        let (url, model) = route(profile)?;
        let transport = Transport::new(url.as_str(), key, "x-goog-api-key")?;
        if super::gemini_duplex::is_interactions_model(model) {
            let wire = super::gemini_duplex::GeminiDuplex::new(model, profile);
            return Ok(Self::with_wire(transport, wire, motor, false, profile));
        }
        let wire = GeminiLive {
            model: format!("models/{model}"),
            stable_prefix: profile
                .cache
                .as_ref()
                .is_some_and(|c| c.gemini_prefix == Some(true)),
            fallback: Some(String::new()),
            generation_config: super::gemini_http::generation_config(profile, Some(vision))?,
            live: LiveEnhancements {
                mute_output: profile.mute_output.unwrap_or(false),
                ..Default::default()
            },
        };
        Ok(Self::with_wire(transport, wire, motor, false, profile))
    }
}

fn gemini_declarations(mut tools: Vec<Value>) -> Vec<Value> {
    for decl in &mut tools {
        tools::strip_additional_properties(decl);
    }
    tools
}

impl InteractiveWire for GeminiLive {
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
            send(socket, json!({"setup":setup})).await?;
            let ack = receive(socket).await?.ok_or_else(invalid_response)?;
            if !ack["setupComplete"].is_object() {
                return Err(ModelError::Protocol("Expected Gemini setupComplete".into()));
            }
            self.live.latest_frame_b64 = None;
            self.live.video_frames_sent = 0;
            self.live.user_transcript.clear();
            self.live.model_transcript.clear();
            self.live.active_goal = None;
            self.live.autonomous_nudges = 0;
            self.live.pending_tool_calls = false;
            let tools_enabled = setup.get("tools").is_some();
            tracing::info!(
                target: "deskdive::models::duplex",
                model = %self.model,
                transport = "bidi",
                tools_enabled,
                "SESSION_STARTED"
            );
            console_event(
                "session",
                format!("Connected ({}, bidi, tools={tools_enabled})", self.model),
            );
            negotiate(
                &ack["setupComplete"],
                InteractiveCapabilities {
                    audio_input: true,
                    audio_output: !self.live.mute_output,
                    vision: brain,
                    tools: tools_enabled,
                    max_fps: brain.then_some(1),
                    image_prerequisite: brain.then_some(ImagePrerequisite::None),
                    continuation: brain.then_some(ContinuationTrigger::ToolResponse),
                    usage: UsageScope::Live,
                    ..Default::default()
                },
            )
        })
    }

    fn audio_policy(&self) -> AudioPolicy {
        AudioPolicy::Continuous
    }

    fn stall_nudge(&mut self) -> Option<String> {
        if self.live.pending_tool_calls || self.live.autonomous_nudges >= MAX_AUTONOMOUS_NUDGES {
            return None;
        }
        let goal = self.live.active_goal.clone()?;
        self.live.autonomous_nudges = self.live.autonomous_nudges.saturating_add(1);
        let step = self.live.autonomous_nudges;
        console_event(
            "auto",
            format!("{step}/{MAX_AUTONOMOUS_NUDGES} resuming after silence: {goal}"),
        );
        tracing::info!(
            target: "deskdive::models::duplex",
            nudge = step,
            reason = "silent_stall",
            goal = %goal,
            "AUTO_CONTINUE"
        );
        Some(format!(
            "[AUTO-CONTINUE {step}/{MAX_AUTONOMOUS_NUDGES}] Active goal: \"{goal}\". Check the attached current desktop screenshot. If visually complete or blocked, call task_done now; otherwise immediately execute the next desktop action without waiting."
        ))
    }

    fn interrupted(&mut self) {
        self.flush_user_transcript();
        self.flush_model_transcript();
        self.live.active_goal = None;
        self.live.autonomous_nudges = 0;
        self.live.pending_tool_calls = false;
        crate::overlay::caption_hud::clear();
    }

    fn encode(&mut self, message: Outbound<'_>) -> Frames {
        match message {
            Outbound::Text(text) => {
                if !text.trim_start().starts_with("[AUTO-CONTINUE") {
                    log_transcript("user", text);
                    self.record_user_utterance(text);
                }
                if let Some(frame) = &self.live.latest_frame_b64 {
                    json!({
                        "clientContent": {
                            "turns": [{
                                "role": "user",
                                "parts": [
                                    {"inlineData": {"mimeType": "image/jpeg", "data": frame}},
                                    {"text": text}
                                ]
                            }],
                            "turnComplete": true
                        }
                    })
                } else {
                    json!({"realtimeInput":{"text":text}})
                }
            }
            Outbound::Audio(pcm) => {
                let bytes: Vec<_> = pcm.into_iter().flat_map(i16::to_le_bytes).collect();
                json!({"realtimeInput":{"audio":{"mimeType":"audio/pcm;rate=16000","data":STANDARD.encode(bytes)}}})
            }
            Outbound::Image(data) => {
                self.live.latest_frame_b64 = Some(data.to_owned());
                self.live.video_frames_sent = self.live.video_frames_sent.saturating_add(1);
                if self.live.video_frames_sent == 1 || self.live.video_frames_sent.is_multiple_of(5)
                {
                    tracing::info!(
                        target: "deskdive::models::duplex",
                        frame = self.live.video_frames_sent,
                        jpeg_b64_bytes = data.len(),
                        "VIDEO_FRAME_SENT"
                    );
                }
                json!({"realtimeInput":{"video":{"mimeType":"image/jpeg","data":data}}})
            }
            Outbound::Commit => json!({"realtimeInput":{"audioStreamEnd":true}}),
            Outbound::Answers { items, .. } => {
                self.live.pending_tool_calls = false;
                let last_idx = items.len().saturating_sub(1);
                let responses: Vec<_> = items
                    .into_iter()
                    .enumerate()
                    .map(|(idx, answer)| {
                        let attach_image =
                            idx == last_idx && self.live.latest_frame_b64.is_some();
                        let result_summary =
                            compact_json_for_log(&answer.output, LOG_JSON_MAX_BYTES);
                        tracing::info!(
                            target: "deskdive::models::duplex",
                            call_id = answer.id,
                            tool = answer.name,
                            with_image = attach_image,
                            result = %result_summary,
                            "TOOL_RESULT"
                        );
                        let status = answer
                            .output
                            .get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("ok");
                        let detail = answer
                            .output
                            .get("reason")
                            .and_then(Value::as_str)
                            .map(|r| format!(" ({r})"))
                            .or_else(|| {
                                answer
                                    .output
                                    .get("elapsed_ms")
                                    .and_then(Value::as_u64)
                                    .map(|ms| format!(" ({ms}ms)"))
                            })
                            .unwrap_or_default();
                        console_event("result", format!("{} -> {status}{detail}", answer.name));
                        let response = if answer.correction {
                            answer.output
                        } else {
                            json!({"result":answer.output})
                        };
                        let mut entry = json!({
                            "id": answer.id,
                            "name": answer.name,
                            "response": response
                        });
                        if attach_image
                            && let Some(frame) = &self.live.latest_frame_b64
                        {
                            entry["parts"] = json!([{
                                "inlineData": {
                                    "mimeType": "image/jpeg",
                                    "data": frame
                                }
                            }]);
                        }
                        entry
                    })
                    .collect();
                json!({"toolResponse":{"functionResponses":responses}})
            }
            Outbound::Respond => unreachable!("Gemini generates its own response"),
            Outbound::AudioVideo { .. } | Outbound::PlaybackAck { .. }
            | Outbound::Playback { .. } | Outbound::Truncate { .. } => return Frames::default(),
        }.into()
    }

    fn decode(
        &mut self,
        value: Value,
        stale: &dyn Fn(Option<&str>) -> bool,
    ) -> Result<Vec<Event>, ModelError> {
        let mut events = Vec::new();
        if value.get("goAway").is_some() {
            events.push(Event::Rotate);
        }
        if let Some(usage) = value.get("usageMetadata") {
            events.push(Event::Usage(gemini_usage(usage)));
        }
        let content = &value["serverContent"];
        let eligible = content["interrupted"] != true && !stale(None);
        if content["interrupted"] == true {
            self.fallback = Some(String::new());
            events.push(Event::Interrupted);
        }
        let withdrawn = value["toolCallCancellation"]["ids"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|id| id.as_str().map(String::from).ok_or_else(invalid_response))
            .collect::<Result<Vec<_>, _>>()?;
        let mut calls = Vec::new();
        let mut direct_replies = Vec::new();
        if eligible && let Some(call) = value.get("toolCall") {
            self.flush_user_transcript();
            self.flush_model_transcript();
            for call in call["functionCalls"]
                .as_array()
                .filter(|calls| !calls.is_empty())
                .ok_or_else(|| {
                    ModelError::Protocol("Expected a nonempty functionCalls array".into())
                })?
            {
                let id = call["id"].as_str().unwrap_or_default();
                if withdrawn.iter().any(|old| old == id) {
                    continue;
                }
                let name = call["name"].as_str().unwrap_or_default();
                let args = if name == "save_screenshot" {
                    call["args"].clone()
                } else {
                    call.get("args")
                        .filter(|v| !v.is_null())
                        .cloned()
                        .unwrap_or_else(|| json!({}))
                };
                if name == "task_done" {
                    let summary = args
                        .get("summary")
                        .and_then(Value::as_str)
                        .unwrap_or("Task complete.");
                    let needs_user = args
                        .get("needs_user")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    self.live.active_goal = None;
                    self.live.autonomous_nudges = 0;
                    crate::overlay::caption_hud::show(summary);
                    console_event("done", summary);
                    tracing::info!(
                        target: "deskdive::models::duplex",
                        needs_user,
                        summary,
                        "TASK_DONE"
                    );
                    direct_replies.push(json!({
                        "toolResponse": {
                            "functionResponses": [{
                                "id": id,
                                "name": "task_done",
                                "response": {"result": {"status": "completed"}}
                            }]
                        }
                    }));
                    continue;
                }
                if name == "inspect"
                    && let Some(frame) = &self.live.latest_frame_b64
                {
                    console_event("screen", "Sent fresh screenshot (0ms)");
                    tracing::info!(
                        target: "deskdive::models::duplex",
                        call_id = id,
                        tool = "inspect",
                        "INSPECT_DIRECT_FRAME"
                    );
                    direct_replies.push(json!({
                        "toolResponse": {
                            "functionResponses": [{
                                "id": id,
                                "name": "inspect",
                                "response": {"result": {"status": "ok"}},
                                "parts": [{
                                    "inlineData": {
                                        "mimeType": "image/jpeg",
                                        "data": frame
                                    }
                                }]
                            }]
                        }
                    }));
                    continue;
                }
                let args_summary = compact_json_for_log(&args, LOG_JSON_MAX_BYTES);
                let action_label = describe_tool_action(name, &args);
                crate::overlay::caption_hud::show_action(&action_label);
                console_event("action", &action_label);
                tracing::info!(
                    target: "deskdive::models::duplex",
                    call_id = id,
                    tool = name,
                    args = %args_summary,
                    "TOOL_CALL"
                );
                calls.push(ToolCall {
                    id: id.into(),
                    name: name.into(),
                    args: Ok(args),
                });
            }
        }
        if !withdrawn.is_empty() {
            events.push(Event::Withdraw(withdrawn));
        }
        for reply in direct_replies {
            events.push(Event::DirectReply(reply));
        }
        if !calls.is_empty() {
            self.live.pending_tool_calls = true;
            events.push(Event::Calls(calls));
        }
        if let Some(text) = content["inputTranscription"]["text"].as_str() {
            self.live.user_transcript.push_str(text);
            events.push(Event::Transcript(text.into()));
        }
        if content["inputTranscription"]["finished"] == true && content["interrupted"] != true {
            self.flush_user_transcript();
            events.push(Event::Committed);
        }
        if eligible {
            for part in content["modelTurn"]["parts"]
                .as_array()
                .into_iter()
                .flatten()
            {
                if part["thought"] == true {
                    continue;
                }
                if let Some(data) = part.get("inlineData") {
                    if !self.live.mute_output {
                        events.push(Event::Audio {
                            pcm: decode_audio(data)?,
                            item: None,
                        });
                    }
                }
                if let Some(text) = part["text"].as_str().filter(|text| !text.is_empty())
                    && let Some(fallback) = &mut self.fallback
                {
                    fallback.push_str(text);
                    if content["turnComplete"] != true {
                        events.push(Event::Progress);
                    }
                }
            }
            if let Some(text) = content["outputTranscription"]["text"]
                .as_str()
                .filter(|s| !s.is_empty())
            {
                self.fallback = None;
                self.live.model_transcript.push_str(text);
                crate::overlay::caption_hud::show(&self.live.model_transcript);
                events.push(Event::Text(text.into()));
            }
        }
        if content["turnComplete"] == true {
            self.flush_user_transcript();
            if let Some(text) = self.fallback.replace(String::new())
                && eligible
                && !text.is_empty()
            {
                self.live.model_transcript.push_str(&text);
                crate::overlay::caption_hud::show(&self.live.model_transcript);
                events.push(Event::Text(text));
            }
            self.flush_model_transcript();
            if eligible
                && !self.live.pending_tool_calls
                && let Some(goal) = self.live.active_goal.clone()
                && self.live.autonomous_nudges < MAX_AUTONOMOUS_NUDGES
            {
                self.live.autonomous_nudges = self.live.autonomous_nudges.saturating_add(1);
                let step = self.live.autonomous_nudges;
                console_event(
                    "auto",
                    format!("{step}/{MAX_AUTONOMOUS_NUDGES} continuing: {goal}"),
                );
                tracing::info!(
                    target: "deskdive::models::duplex",
                    nudge = step,
                    goal = %goal,
                    "AUTO_CONTINUE"
                );
                let prompt = format!(
                    "[AUTO-CONTINUE {step}/{MAX_AUTONOMOUS_NUDGES}] Active goal: \"{goal}\". Check the attached current desktop screenshot. If visually complete or blocked, call task_done now; otherwise immediately execute the next desktop action without waiting or asking."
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
        Ok(events)
    }
}

fn is_pcm_24k(mime: &str) -> bool {
    let mut parts = mime.split(';');
    let Some(kind) = parts.next() else {
        return false;
    };
    if !kind.trim().eq_ignore_ascii_case("audio/pcm") {
        return false;
    }
    for param in parts {
        let param = param.trim();
        if param.is_empty() {
            continue;
        }
        let Some((key, value)) = param.split_once('=') else {
            return false;
        };
        if !key.trim().eq_ignore_ascii_case("rate") || value.trim() != "24000" {
            return false;
        }
    }
    true
}

fn decode_audio(data: &Value) -> Result<Pcm, ModelError> {
    let mime = data["mimeType"].as_str().ok_or_else(invalid_response)?;
    if !is_pcm_24k(mime) {
        return Err(ModelError::Protocol("Expected 24 kHz PCM audio".into()));
    }
    media::pcm(data["data"].as_str().ok_or_else(invalid_response)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        control::ExecutionMode,
        models::brain::{base_instructions, history},
    };

    fn pcm(mime: &str, bytes: &[u8]) -> Value {
        json!({ "mimeType": mime, "data": STANDARD.encode(bytes) })
    }

    #[test]
    fn spoken_transcript_wins_across_packets_and_thought_media_is_private() {
        let mut wire = GeminiLive {
            model: "models/live".into(),
            stable_prefix: false,
            fallback: Some(String::new()),
            generation_config: json!({}),
            ..Default::default()
        };
        let mut text = String::new();
        for content in [
            json!({"modelTurn":{"parts":[{"thought":true,"text":"private","inlineData":pcm("audio/pcm", &[1,0])},{"text":"draft"}]}}),
            json!({"modelTurn":{"parts":[{"text":"same"}]},"outputTranscription":{"text":"spoken"}}),
            json!({"modelTurn":{"parts":[{"text":"duplicate"}]},"turnComplete":true}),
        ] {
            for event in wire
                .decode(json!({"serverContent":content}), &|_| false)
                .unwrap()
            {
                match event {
                    Event::Text(delta) => text.push_str(&delta),
                    Event::Audio { .. } => panic!("thought audio leaked"),
                    _ => {}
                }
            }
        }
        assert_eq!(text, "spoken");
        let events = wire.decode(json!({"serverContent":{"modelTurn":{"parts":[{"text":"fallback"}]},"turnComplete":true}}), &|_| false).unwrap();
        assert!(
            matches!(&events[..], [Event::Text(text), Event::Done { .. }] if text == "fallback")
        );
    }

    #[test]
    fn withdrawal_precedes_new_calls_and_suppresses_the_same_id() {
        let mut wire = GeminiLive {
            model: "models/live".into(),
            stable_prefix: false,
            fallback: Some(String::new()),
            generation_config: json!({}),
            ..Default::default()
        };
        let events = wire.decode(json!({
            "toolCallCancellation":{"ids":["old"]},
            "toolCall":{"functionCalls":[{"id":"old","name":"click"},{"id":"new","name":"inspect"}]}
        }), &|_| false).unwrap();
        assert!(
            matches!(&events[..], [Event::Withdraw(ids), Event::Calls(calls)] if ids == &["old"] && calls.len()==1 && calls[0].id=="new")
        );
    }

    #[test]
    fn tool_free_brain_keeps_instructions_but_speech_never_receives_them() {
        let wire = GeminiLive {
            model: "models/live".into(),
            stable_prefix: false,
            fallback: Some(String::new()),
            generation_config: generation_config(media::Vision::default()).unwrap(),
            ..Default::default()
        };
        let prefix = EpochSnapshot {
            execution_mode: ExecutionMode::Guide,
            anchors: Default::default(),
            summary: "previous turn".into(),
            memory: None,
        };
        let base = base_instructions(MotorMode::Direct, prefix.execution_mode, false);
        let brain = wire.request(&prefix, Some(Vec::new()), Some(&base));
        let speech = wire.request(&prefix, None, None);
        assert!(
            brain["systemInstruction"]["parts"][0]["text"]
                .as_str()
                .unwrap()
                .contains("previous turn")
        );
        assert!(speech.get("systemInstruction").is_none());
        assert!(brain.get("tools").is_none() && speech.get("tools").is_none());
    }

    #[test]
    fn audio_is_little_endian_16_bit_samples_in_order() {
        let bytes = [0x01, 0x00, 0xff, 0xff, 0x00, 0x80, 0xff, 0x7f];
        for mime in ["audio/pcm;rate=24000", "audio/pcm"] {
            let samples = decode_audio(&pcm(mime, &bytes)).unwrap();
            assert_eq!(samples, [1, -1, i16::MIN, i16::MAX]);
        }
        assert!(decode_audio(&pcm("audio/pcm", &[])).unwrap().is_empty());
    }

    #[test]
    fn a_half_sample_is_rejected_instead_of_silently_dropped() {
        for len in [1, 3, 101] {
            assert!(
                decode_audio(&pcm("audio/pcm", &vec![0; len])).is_err(),
                "{len}"
            );
        }
    }

    #[test]
    fn other_formats_and_malformed_events_are_protocol_errors() {
        let bad = [
            pcm("audio/pcm;rate=16000", &[0, 0]),
            json!({ "data": "AAA=" }),
            json!({ "mimeType": "audio/pcm" }),
            json!({ "mimeType": "audio/pcm", "data": "not base64!" }),
        ];
        for data in bad {
            assert!(
                matches!(decode_audio(&data), Err(ModelError::Protocol(_))),
                "{data}"
            );
        }
    }

    #[test]
    fn gemini_declarations_omit_additional_properties_across_modes() {
        fn has_additional_properties(value: &Value) -> bool {
            match value {
                Value::Object(map) => {
                    map.contains_key("additionalProperties")
                        || map.values().any(has_additional_properties)
                }
                Value::Array(items) => items.iter().any(has_additional_properties),
                _ => false,
            }
        }

        for motor in [
            super::super::MotorMode::Direct,
            super::super::MotorMode::Grounded,
            super::super::MotorMode::Unspecified,
        ] {
            for mode in [
                ExecutionMode::Standard,
                ExecutionMode::StepConfirm,
                ExecutionMode::DryRun,
                ExecutionMode::Guide,
            ] {
                let decls =
                    gemini_declarations(history::declarations_for_mode(motor, mode, true, true));
                assert!(!decls.is_empty());
                for decl in &decls {
                    assert!(
                        !has_additional_properties(decl),
                        "unexpected additionalProperties in Gemini declaration {motor:?}/{mode:?}: {decl}"
                    );
                }
            }
        }
    }

    #[test]
    fn decode_audio_accepts_spaced_and_case_insensitive_24k_pcm_mime() {
        let bytes = [0x01, 0x00, 0xff, 0xff];
        for mime in [
            "audio/pcm; rate=24000",
            "Audio/PCM; RATE=24000",
            "audio/pcm; rate = 24000",
        ] {
            let samples = decode_audio(&pcm(mime, &bytes)).unwrap();
            assert_eq!(samples, [1, -1], "{mime}");
        }
        for bad in [
            "audio/pcm; rate=16000",
            "audio/pcm; rate=24000; channels=2",
            "audio/wav; rate=24000",
        ] {
            assert!(
                matches!(
                    decode_audio(&pcm(bad, &bytes)),
                    Err(ModelError::Protocol(_))
                ),
                "{bad}"
            );
        }
    }

    #[test]
    fn decode_treats_null_tool_call_args_as_empty_object() {
        let mut wire = GeminiLive {
            model: "models/gemini-4-live".into(),
            stable_prefix: false,
            fallback: Some(String::new()),
            generation_config: generation_config(media::Vision::default()).unwrap(),
            ..Default::default()
        };
        let events = wire
            .decode(
                json!({
                    "toolCall": {
                        "functionCalls": [
                            {"id": "c1", "name": "clear", "args": null}
                        ]
                    }
                }),
                &|_| false,
            )
            .unwrap();
        assert_eq!(events.len(), 1);
        match &events[0] {
            Event::Calls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "c1");
                assert_eq!(calls[0].name, "clear");
                assert_eq!(calls[0].args.as_ref().unwrap(), &json!({}));
            }
            _ => panic!("expected tool call event"),
        }
    }

    #[test]
    fn setup_sends_instructions_by_session_kind_and_mode() {
        let wire = GeminiLive {
            model: "models/gemini-4-live".into(),
            stable_prefix: true,
            fallback: Some(String::new()),
            generation_config: generation_config(media::Vision::default()).unwrap(),
            ..Default::default()
        };
        let prefix = crate::models::exchange::interactive::tests::snapshot_with_memory();
        let instructions = |setup: &Value| {
            setup["systemInstruction"]["parts"][0]["text"]
                .as_str()
                .map(str::to_owned)
        };
        for motor in [MotorMode::Direct, MotorMode::Grounded] {
            for mode in [
                ExecutionMode::Standard,
                ExecutionMode::StepConfirm,
                ExecutionMode::DryRun,
                ExecutionMode::Guide,
            ] {
                let base = base_instructions(motor, mode, true);
                let setup = wire.request(&prefix, Some(vec![json!({"name":"click"})]), Some(&base));
                let text = instructions(&setup).unwrap();
                assert!(text.starts_with(&base), "{motor:?} {mode:?}");
                assert!(text.contains("Reference data only"), "{motor:?} {mode:?}");
                assert!(setup["tools"].is_array());
            }
        }
        // A conversational Brain without tools still gets instructions.
        let base = base_instructions(MotorMode::Direct, ExecutionMode::Standard, false);
        let setup = wire.request(&prefix, Some(Vec::new()), Some(&base));
        assert!(instructions(&setup).unwrap().starts_with(&base));
        assert!(setup.get("tools").is_none());
        // A transcription-only session gets no instructions and no memory.
        let setup = wire.request(&prefix, None, None);
        assert!(setup.get("systemInstruction").is_none());
        assert!(setup.get("tools").is_none());
        assert!(!setup.to_string().contains("remember this"));
    }

    #[test]
    fn vision_detail_defaults_to_high_and_omits_original() {
        let config = |detail: &str| {
            generation_config(media::Vision {
                image_detail: detail.into(),
                ..Default::default()
            })
        };
        for detail in ["auto", "high"] {
            assert_eq!(
                config(detail).unwrap(),
                json!({"responseModalities":["AUDIO"],"mediaResolution":"MEDIA_RESOLUTION_HIGH"})
            );
        }
        assert_eq!(
            config("low").unwrap()["mediaResolution"],
            "MEDIA_RESOLUTION_LOW"
        );
        assert_eq!(
            config("original").unwrap(),
            json!({"responseModalities":["AUDIO"]})
        );
        assert!(matches!(config("invalid"), Err(ModelError::Config(_))));
    }

    #[test]
    fn bidi_live1_attaches_inline_image_to_tool_responses_and_self_motivates() {
        use crate::models::exchange::interactive::Answer;
        let mut wire = GeminiLive {
            model: "models/gemini-live-1".into(),
            fallback: Some(String::new()),
            live: LiveEnhancements {
                mute_output: true,
                ..Default::default()
            },
            ..Default::default()
        };
        // Cache latest frame via Outbound::Image
        let _ = wire.encode(Outbound::Image("FRESH_JPEG_B64"));

        // Text prompt carries both inlineData image and text via clientContent
        let txt = wire.encode(Outbound::Text("Play Gym Boss")).now;
        assert_eq!(txt[0]["clientContent"]["turns"][0]["parts"][0]["inlineData"]["data"], "FRESH_JPEG_B64");
        assert_eq!(txt[0]["clientContent"]["turns"][0]["parts"][1]["text"], "Play Gym Boss");
        assert_eq!(wire.live.active_goal.as_deref(), Some("Play Gym Boss"));

        // Tool response carries multimodal parts.inlineData!
        let ans = wire
            .encode(Outbound::Answers {
                items: vec![Answer {
                    id: "c1",
                    name: "click",
                    output: json!({"status": "verified"}),
                    correction: false,
                }],
                complete: true,
            })
            .now;
        assert_eq!(
            ans[0]["toolResponse"]["functionResponses"][0]["parts"][0]["inlineData"]["data"],
            "FRESH_JPEG_B64"
        );

        // inspect returns DirectReply with inlineData immediately
        let insp = wire
            .decode(
                json!({"toolCall": {"functionCalls": [{"id": "c2", "name": "inspect", "args": {}}]}}),
                &|_| false,
            )
            .unwrap();
        assert!(matches!(
            &insp[0],
            Event::DirectReply(v)
                if v["toolResponse"]["functionResponses"][0]["parts"][0]["inlineData"]["data"] == "FRESH_JPEG_B64"
        ));

        // turnComplete without task_done -> AutoContinue!
        let cont = wire
            .decode(json!({"serverContent": {"turnComplete": true}}), &|_| false)
            .unwrap();
        assert!(matches!(&cont[0], Event::AutoContinue(p) if p.contains("Play Gym Boss")));

        // task_done clears active_goal -> next turnComplete emits Done
        let done_call = wire
            .decode(
                json!({"toolCall": {"functionCalls": [{"id": "c3", "name": "task_done", "args": {"summary": "Cleared!"}}]}}),
                &|_| false,
            )
            .unwrap();
        assert!(matches!(&done_call[0], Event::DirectReply(_)));
        assert!(wire.live.active_goal.is_none());
        let done_ev = wire
            .decode(json!({"serverContent": {"turnComplete": true}}), &|_| false)
            .unwrap();
        assert!(matches!(&done_ev[0], Event::Done { .. }));
    }
}
