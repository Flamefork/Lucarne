use super::*;
use crate::{
    ParseSelection,
    agent_session::{Body, Session},
};

// Read the same records via the public history parser and the normalized watch path.
fn project(id: &str, data: &str, selection: ParseSelection) -> (Session, Box<[WatchEvent]>) {
    let source = watch_provider(id);
    let history = source
        .parse_agent_session_bytes(data.as_bytes().to_vec(), selection)
        .unwrap();
    let batch = source
        .parse_watch_reader(Path::new("events.jsonl"), &mut data.as_bytes(), selection)
        .unwrap();
    let events =
        normalize_provider_watch_events(source, batch.events, &mut ProviderWatchState::default());
    (history, events)
}

#[cfg(feature = "claude")]
#[test]
fn message_source_and_stop_reason_are_independent_of_phase() {
    let rows = r#"{"type":"user","timestamp":"2026-05-01T10:00:00Z","isMeta":true,"origin":{"kind":"peer"},"message":{"role":"user","content":"start"}}
{"type":"assistant","timestamp":"2026-05-01T10:00:01Z","message":{"role":"assistant","content":"partial","stop_reason":"max_tokens"}}"#;
    let (history, watch) = project("claude", rows, ParseSelection::empty().with_messages());
    let Body::Prompt(input) = &history.events[0].body else {
        panic!("missing prompt")
    };
    let Body::Response(answer) = &history.events[1].body else {
        panic!("missing response")
    };
    let [
        WatchEvent::UserMessage(user),
        WatchEvent::AssistantMessage(message),
        WatchEvent::TurnCompleted(done),
    ] = &*watch
    else {
        panic!("unexpected watch events")
    };
    assert_eq!(input.origin_kind.as_deref(), Some("peer"));
    assert_eq!(input.is_meta, Some(true));
    assert_eq!(user.origin_kind, input.origin_kind);
    assert_eq!(user.is_meta, input.is_meta);
    assert_eq!(answer.phase, None);
    assert_eq!(message.phase.as_deref(), Some("final_answer"));
    assert_eq!(answer.stop_reason.as_deref(), Some("max_tokens"));
    assert_eq!(message.stop_reason, answer.stop_reason);
    assert_eq!(done.stop_reason, answer.stop_reason);
}

#[cfg(feature = "claude")]
#[test]
fn queued_input_uses_nested_origin_and_preserves_prompt_shape() {
    let rows = r#"{"type":"attachment","origin":{"kind":"peer"},"isMeta":false,"attachment":{"type":"queued_command","origin":{"kind":"human"},"prompt":"hold\n\"now\""}}
{"type":"attachment","attachment":{"type":"queued_command","origin":{"kind":"other-source"},"prompt":[{"type":"text","text":"part"}]}}
{"type":"attachment","attachment":{"type":"file","name":"readme","prompt":"not queued","origin":{"kind":"human"}}}"#;
    let (history, watch) = project("claude", rows, ParseSelection::full());
    assert_eq!(history.events.len(), 3);
    assert_eq!(watch.len(), 3);
    let values: Vec<serde_json::Value> = history
        .events
        .iter()
        .zip(watch.iter())
        .map(|(event, update)| {
            let (Body::Snapshot(s), WatchEvent::Snapshot(w)) = (&event.body, update) else {
                panic!("expected a snapshot only")
            };
            assert_eq!(s.kind, "attachment");
            assert_eq!(s.value_json, w.value_json);
            assert!(update.user_text().is_none());
            serde_json::from_str(&s.value_json).unwrap()
        })
        .collect();
    assert_eq!(values[0]["origin_kind"], "human");
    assert_eq!(values[0]["is_meta"], false);
    assert_eq!(values[0]["prompt"], "hold\n\"now\"");
    assert_eq!(values[1]["origin_kind"], "other-source");
    assert_eq!(values[1]["prompt"][0]["text"], "part");
    assert_eq!(
        values[2],
        serde_json::json!({"attachment_type":"file","name":"readme","species":null})
    );
    let (messages, notifications) = project(
        "claude",
        rows,
        ParseSelection::empty().with_meta().with_messages(),
    );
    assert!(messages.events.is_empty());
    assert!(notifications.is_empty());
}

#[cfg(feature = "claude")]
#[test]
fn unstructured_origins_and_streaming_replies_leave_details_unset() {
    let rows = r#"{"type":"user","origin":"human","message":{"role":"user","content":"start"}}
{"type":"assistant","message":{"role":"assistant","content":"partial","stop_reason":null}}"#;
    let (history, watch) = project("claude", rows, ParseSelection::full());
    let Body::Prompt(input) = &history.events[0].body else {
        panic!("missing prompt")
    };
    assert!(input.origin_kind.is_none() && input.is_meta.is_none());
    let [
        WatchEvent::UserMessage(user),
        WatchEvent::AssistantMessage(answer),
    ] = &*watch
    else {
        panic!("unexpected watch events")
    };
    assert!(user.origin_kind.is_none() && user.is_meta.is_none());
    assert_eq!(answer.stop_reason, None);
    assert_eq!(answer.phase.as_deref(), Some("intermediate"));
}

#[cfg(feature = "codex")]
#[test]
fn task_started_uses_only_the_nested_turn_attribution() {
    let rows = r#"{"type":"event_msg","payload":{"type":"task_started","turn_id":"t1","turn_attribution":{"turn_id":"t1","turn_trigger":"queue"},"model_context_window":8192}}
{"type":"event_msg","payload":{"type":"task_started","turn_id":"t2","turn_trigger":"composer","turn_attribution":null}}
{"type":"event_msg","payload":{"type":"task_started","turn_id":"t3","turn_attribution":{"turn_trigger":"future-trigger"}}}
{"type":"event_msg","payload":{"type":"task_started","turn_id":"t4","turn_attribution":["queue"]}}"#;
    let (history, watch) = project("codex", rows, ParseSelection::full());
    assert_eq!(history.events.len(), 4);
    assert_eq!(watch.len(), 4);
    for (i, trigger) in [Some("queue"), None, Some("future-trigger"), None]
        .into_iter()
        .enumerate()
    {
        let (Body::State(s), WatchEvent::State(w)) = (&history.events[i].body, &watch[i]) else {
            panic!("expected task start")
        };
        assert_eq!(s.kind, "task_started");
        assert_eq!(s.value_json, w.value_json);
        let value: serde_json::Value =
            serde_json::from_str(s.value_json.as_deref().unwrap()).unwrap();
        assert_eq!(
            value.get("turn_trigger").map(|v| v.as_str().unwrap()),
            trigger
        );
        if i == 0 {
            assert_eq!(value["model_context_window"], 8192);
        }
    }
    let (messages, notifications) = project(
        "codex",
        rows,
        ParseSelection::empty().with_meta().with_messages(),
    );
    assert!(messages.events.is_empty());
    assert!(notifications.is_empty());
}

#[cfg(feature = "pi")]
#[test]
fn pi_preserves_original_stop_reason_beside_normalized_phase() {
    let rows = r#"{"type":"session","version":3,"id":"example","timestamp":"2026-05-01T10:00:00Z","cwd":"/work"}
{"type":"message","id":"a","timestamp":"2026-05-01T10:00:01Z","message":{"role":"assistant","content":[{"type":"text","text":"call"}],"stopReason":"toolUse"}}"#;
    let (history, watch) = project("pi", rows, ParseSelection::empty().with_messages());
    let Body::Response(response) = &history.events[0].body else {
        panic!("missing response")
    };
    let [WatchEvent::AssistantMessage(message)] = &*watch else {
        panic!("expected one message")
    };
    assert_eq!(response.phase.as_deref(), Some("tool_use"));
    assert_eq!(message.phase, response.phase);
    assert_eq!(response.stop_reason.as_deref(), Some("toolUse"));
    assert_eq!(message.stop_reason, response.stop_reason);
}

#[cfg(feature = "claude")]
#[test]
fn an_array_is_not_an_origin_object() {
    let rows = r#"{"type":"user","origin":["human"],"message":{"role":"user","content":"start"}}"#;
    let (history, _) = project("claude", rows, ParseSelection::full());
    let Body::Prompt(input) = &history.events[0].body else {
        panic!("missing prompt")
    };
    assert_eq!(input.origin_kind, None);
}

#[cfg(feature = "claude")]
#[test]
fn unknown_rows_do_not_acquire_new_payloads() {
    let rows = r#"{"type":"future","origin":{"kind":"peer","extra":"unrelated"},"attachment":{"type":"file","origin":{"kind":"peer"},"prompt":"unrelated"}}"#;
    let (history, _) = project("claude", rows, ParseSelection::full());
    let Body::Unknown(other) = &history.events[0].body else {
        panic!("missing unknown entry")
    };
    let raw: serde_json::Value = serde_json::from_str(&other.raw_json).unwrap();
    assert!(raw.get("origin").is_none());
    assert!(raw["attachment"].get("prompt").is_none());
    assert!(raw["attachment"].get("origin").is_none());
}
