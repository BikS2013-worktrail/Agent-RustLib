//! What each provider is asked, and how its answers are understood.

mod common;

use agent_rustlib::catalog;
use agent_rustlib::entry::{Picture, ToolCall};
use agent_rustlib::llm::{Delta, Failure, Message, Model, PROVIDERS, Prepared, Reply, Request};
use common::*;
use serde_json::{Value, json};

fn request(messages: Vec<Message>) -> Request {
    Request {
        system: "SYS".into(),
        messages,
        tools: vec![one_tool()],
        cache_key: "sess".into(),
        max_output: None,
    }
}

/// The same conversation was given to pi-ai 1.5.2 for every model of the catalogue (recorded for untype).
#[test]
fn every_model_of_the_catalogue_is_asked_as_it_was_recorded() {
    let recorded: Vec<Value> = serde_json::from_str(include_str!("fixtures/requests.json")).unwrap();
    let mut count = 0;
    for shape in &recorded {
        let provider = match shape["provider"].as_str().unwrap() {
            "azure" => "azure-openai",
            "google" => "gemini",
            other => other,
        };
        for name in shape["models"].as_array().unwrap() {
            let name = name.as_str().unwrap();
            let profile = catalog::find(provider, name).unwrap();
            let mut s = settings(provider, name, "http://x");
            (s.as_in_catalog, s.max_output_tokens, s.context_window) = (true, profile.max_tokens, profile.context);
            let mut second = result("c2", "R2");
            let mut first = result("c1", "R1");
            if let (Message::Tool { picture, .. }, Message::Tool { is_error, .. }) = (&mut first, &mut second) {
                *is_error = true;
                *picture = Some(Picture {
                    media_type: "image/png".into(),
                    data: "PNG".into(),
                });
            }
            let messages = vec![
                Message::User("U".into()),
                answer("T", vec![call("c1", json!({"a": 1})), call("c2", json!({"a": 2}))], None),
                first,
                second,
            ];
            let prepared = Model::new(s).unwrap().prepare(&request(messages));
            let mut sent = prepared.body.clone();
            let body = sent.as_object_mut().unwrap();
            let max = match body.get_mut("generationConfig") {
                Some(g) => g.as_object_mut().unwrap().remove("maxOutputTokens"),
                None => body.remove("max_tokens").or_else(|| body.remove("max_output_tokens")),
            };
            assert_eq!(max, Some(json!(profile.max_tokens)), "{name}");
            if provider != "gemini" {
                assert_eq!(body.remove("model"), Some(json!(name)));
            }
            assert_eq!(sent, shape["body"], "{provider}/{name}");
            let betas: Vec<&str> = shape["betas"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            assert_eq!(betas_of(&prepared), betas.join(","), "{name}");
            count += 1;
        }
    }
    assert_eq!(count, PROVIDERS.iter().map(|p| catalog::models(p).len()).sum::<usize>());
}

fn betas_of(p: &Prepared) -> String {
    p.header("anthropic-beta").unwrap_or_default().to_string()
}

#[test]
fn the_effort_of_the_settings_takes_the_form_the_model_knows() {
    let body = |provider: &str, name: &str, thinking: &str| {
        let mut s = settings(provider, name, "http://x");
        s.thinking = thinking.into();
        Model::new(s).unwrap().prepare(&request(vec![Message::User("U".into())])).body
    };
    // A model that takes an effort, one that takes a budget, one that does not think.
    let adaptive = body("anthropic", "claude-opus-4-7", "low");
    assert_eq!(
        (&adaptive["output_config"]["effort"], &adaptive["thinking"]["type"]),
        (&json!("low"), &json!("adaptive"))
    );
    let old = catalog::models("anthropic")
        .iter()
        .find(|m| m.settings["thinking"]["budget_tokens"].is_u64())
        .unwrap();
    assert!(body("anthropic", &old.id, "low")["thinking"]["budget_tokens"].is_u64());
    assert_eq!(body("openai", "gpt-5.4-mini", "medium")["reasoning"]["effort"], "medium");
    let plain = catalog::models("openai").iter().find(|m| m.settings.is_empty()).unwrap();
    assert_eq!(body("openai", &plain.id, "high").get("reasoning"), None);
    assert_eq!(
        body("gemini", "gemini-3.5-flash", "max")["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "high"
    );
    for (provider, name) in [
        ("anthropic", "claude-opus-4-7"),
        ("openai", "gpt-5.4-mini"),
        ("gemini", "gemini-3.5-flash"),
        ("openai", "unknown"),
    ] {
        let off = body(provider, name, "off");
        assert!(
            off.get("thinking").is_none() && off.get("reasoning").is_none() && off["generationConfig"].get("thinkingConfig").is_none(),
            "{name}"
        );
    }
    // Another model does not answer in the place of the chosen one, unless the catalogue is taken as it is.
    let fable = settings("anthropic", "claude-fable-5", "http://x");
    let p = Model::new(fable.clone())
        .unwrap()
        .prepare(&request(vec![Message::User("U".into())]));
    assert!(p.body.get("fallbacks").is_none() && !betas_of(&p).contains("fallback"));
    // A model that is not known is asked in the general form of its provider.
    assert_eq!(body("anthropic", "claude-next", "minimal")["output_config"]["effort"], "low");
    assert_eq!(body("ollama", "any", "low")["reasoning_effort"], "low");
}

#[test]
fn what_is_missing_is_named() {
    let mut s = settings("anthropic", "claude-opus-4-7", "http://x");
    s.vars.remove("ANTHROPIC_API_KEY");
    (s.thinking, s.timeout_secs) = ("much".into(), 0);
    let e = Model::new(s).err().unwrap().to_string();
    for part in ["ANTHROPIC_API_KEY is not set", "'much' is not one of", "The timeout is not set"] {
        assert!(e.contains(part), "{e}");
    }
    let mut s = settings("anthropic", "claude-next", "http://x");
    s.as_in_catalog = true;
    assert!(Model::new(s).err().unwrap().to_string().contains("The catalogue has no model"));
}

#[test]
fn an_address_of_ones_own_is_used_as_it_is() {
    let url = |change: &[(&str, &str)]| {
        let mut s = settings("azure-openai", "gpt-5.1", "https://r.openai.azure.com/openai/v1/");
        s.vars.extend(change.iter().map(|(k, v)| (k.to_string(), v.to_string())));
        Model::new(s).unwrap().prepare(&request(vec![])).url().to_string()
    };
    assert_eq!(url(&[]), "https://r.openai.azure.com/openai/v1/responses");
    assert_eq!(
        url(&[("AZURE_OPENAI_BASE_URL", "http://127.0.0.1:1/v9/")]),
        "http://127.0.0.1:1/v9/responses"
    );
}

// ---------------------------------------------------------------- answers

async fn ask(provider: &str, name: &str, reply: impl Fn() -> common::Reply + Send + Sync + 'static) -> (Result<Reply, Failure>, String) {
    let server = server(move |_, _| reply()).await;
    let m = model(provider, name, &server.address);
    let mut shown = String::new();
    let mut on = |d: Delta| {
        if let Delta::Text(t) = d {
            shown.push_str(&t);
        }
    };
    let got = m.send(&m.prepare(&request(vec![Message::User("Q".into())])), &mut on).await;
    (got, shown)
}

async fn events(provider: &str, name: &str, list: Vec<Value>) -> (Result<Reply, Failure>, String) {
    ask(provider, name, move || ok(&list)).await
}

async fn claude(blocks: &[Value], stop: Value) -> (Result<Reply, Failure>, String) {
    let usage = json!({"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 3});
    let mut list = vec![
        json!({"type": "message_start", "message": {"usage": usage}}),
        json!({"type": "ping"}),
    ];
    list.extend(blocks.iter().cloned());
    list.push(json!({"type": "message_delta", "delta": stop, "usage": {"output_tokens": 9}}));
    list.push(json!({"type": "message_stop"}));
    events("azure-anthropic", "claude-sonnet-5-5", list).await
}

fn start(index: u64, block: Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": block})
}

fn delta(index: u64, delta: Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

fn again(f: &Failure) -> bool {
    f.retry.is_some()
}

#[tokio::test]
async fn claude_answers_with_thinking_text_and_calls() {
    // U+2028 and U+0085 stand unescaped in JSON; they end no line.
    let text = "Ας δω\u{2028}το\u{85} κείμενο";
    let blocks = [
        start(0, json!({"type": "thinking", "thinking": "", "signature": ""})),
        delta(0, json!({"type": "thinking_delta", "thinking": "hm"})),
        delta(0, json!({"type": "signature_delta", "signature": "S1"})),
        start(1, json!({"type": "text", "text": ""})),
        delta(1, json!({"type": "text_delta", "text": text})),
        start(2, json!({"type": "tool_use", "id": "t1", "name": "f", "input": {}})),
        delta(2, json!({"type": "input_json_delta", "partial_json": "{\"a\""})),
        delta(2, json!({"type": "input_json_delta", "partial_json": ":1}"})),
        start(3, json!({"type": "tool_use", "id": "t2", "name": "f", "input": {}})),
        start(4, json!({"type": "tool_use", "id": "t3", "name": "f", "input": {}})),
        delta(4, json!({"type": "input_json_delta", "partial_json": "{\"a\":"})),
    ];
    let (reply, shown) = claude(&blocks, json!({"stop_reason": "tool_use"})).await;
    let reply = reply.unwrap();
    assert_eq!((shown.as_str(), reply.text.as_str(), reply.thinking.as_str()), (text, text, "hm"));
    assert_eq!(
        (reply.stop.as_str(), reply.usage.input, reply.usage.output, reply.usage.cache_read),
        ("toolUse", 5, 9, 3)
    );
    let arguments: Vec<&Value> = reply.calls.iter().map(|c| &c.arguments).collect();
    assert_eq!(
        arguments,
        [&json!({"a": 1}), &json!({}), &json!("{\"a\":")],
        "broken arguments are kept for the tool to refuse"
    );
    let raw = reply.raw.clone().unwrap();
    assert_eq!(raw.content[0], json!({"type": "thinking", "thinking": "hm", "signature": "S1"}));
    assert_eq!((&raw.content[2]["input"], &raw.content[4]["input"]), (&json!({"a": 1}), &json!({})));

    // Its own blocks go back unchanged; another model gets text and calls.
    let content = |name: &str| {
        let messages = vec![
            Message::User("Q".into()),
            answer(&reply.text, reply.calls.clone(), Some(raw.clone())),
        ];
        model("azure-anthropic", name, "http://x").prepare(&request(messages)).body["messages"][1]["content"].clone()
    };
    assert_eq!(
        content("claude-sonnet-5-5").as_array().unwrap()[..4],
        raw.content.as_array().unwrap()[..4]
    );
    assert_eq!(content("claude-opus-5-5")[0]["type"], "text");
}

#[tokio::test]
async fn claude_stops_for_other_reasons() {
    let text = [
        start(0, json!({"type": "text", "text": ""})),
        delta(0, json!({"type": "text_delta", "text": "half"})),
    ];
    let cut = [
        text.to_vec(),
        vec![start(1, json!({"type": "tool_use", "id": "t", "name": "f", "input": {}}))],
    ]
    .concat();
    let reply = claude(&cut, json!({"stop_reason": "max_tokens"})).await.0.unwrap();
    assert_eq!(
        (reply.stop.as_str(), reply.text.as_str(), reply.calls.len()),
        ("length", "half", 0),
        "the cut call is not run"
    );
    let why = json!({"stop_reason": "refusal", "stop_details": {"explanation": "no"}});
    let refused = claude(&[], why).await.0.unwrap();
    assert_eq!((refused.stop.as_str(), refused.why.as_deref()), ("refusal", Some("no")));

    let (broken, shown) = events("anthropic", "claude-sonnet-5-5", text.to_vec()).await;
    assert!(again(&broken.unwrap_err()) && shown == "half", "without its end it is tried again");
    let busy = json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}});
    assert!(again(&events("anthropic", "claude-sonnet-5-5", vec![busy]).await.0.unwrap_err()));
    for (line, passes) in [
        ("529 x", true),
        ("500 x", true),
        ("429 x", true),
        ("400 x", false),
        ("401 x", false),
        ("302 x", false),
    ] {
        for (provider, name) in [("anthropic", "claude-sonnet-5-5"), ("openai", "gpt-5.1")] {
            let f = ask(provider, name, move || status(line, "why")).await.0.unwrap_err();
            assert_eq!(
                (again(&f), f.http_status),
                (passes, line[..3].parse().ok()),
                "{provider} {line}: {}",
                f.message
            );
        }
    }
    let f = ask("openai", "gpt-5.1", || status("429 x", "why")).await.0.unwrap_err();
    assert_eq!(f.retry.unwrap().unwrap().as_secs(), 7);
    let spent = ask("openai", "gpt-5.1", || status("429 x", "insufficient_quota")).await.0;
    assert!(!again(&spent.unwrap_err()), "spent money does not come back in a minute");
}

#[tokio::test]
async fn the_thinking_of_a_model_that_was_replaced_is_not_sent_back() {
    let blocks = [
        start(0, json!({"type": "thinking", "thinking": "", "signature": "A"})),
        start(1, json!({"type": "text", "text": "x"})),
        start(2, json!({"type": "tool_use", "id": "t1", "name": "f", "input": {}})),
        start(3, json!({"type": "fallback"})),
        start(4, json!({"type": "thinking", "thinking": "", "signature": "B"})),
        start(5, json!({"type": "tool_use", "id": "t2", "name": "f", "input": {}})),
    ];
    let reply = claude(&blocks, json!({"stop_reason": "tool_use"})).await.0.unwrap();
    let raw = reply.raw.unwrap().content;
    let kinds: Vec<&str> = raw.as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["text", "fallback", "thinking", "tool_use"]);
    assert_eq!(reply.calls.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["t2"]);
}

#[tokio::test]
async fn openai_answers() {
    let done = |item: Value| json!({"type": "response.output_item.done", "item": item});
    let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "E"});
    let message = json!({"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": "Hi there"}]});
    let function = json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{\"a\":1}"});
    let text = |text: &str| json!({"type": "response.output_text.delta", "output_index": 1, "delta": text});
    let usage = json!({"input_tokens": 9, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 4}});
    let end = json!({"type": "response.completed", "response": {"usage": usage}});
    let list = vec![
        done(reasoning.clone()),
        text("Hi "),
        text("there"),
        done(message.clone()),
        done(function.clone()),
        end,
    ];
    let (reply, shown) = events("openai", "gpt-5.1", list).await;
    let reply = reply.unwrap();
    assert_eq!(
        (shown.as_str(), reply.text.as_str(), reply.stop.as_str()),
        ("Hi there", "Hi there", "toolUse")
    );
    assert_eq!(
        reply.calls,
        [ToolCall {
            id: "call_1".into(),
            name: "f".into(),
            arguments: json!({"a": 1})
        }]
    );
    assert_eq!(reply.raw.unwrap().content, json!([reasoning, message, function]));
    assert_eq!((reply.usage.input, reply.usage.cache_read), (5, 4));

    let incomplete = |why: &str| json!({"type": "response.incomplete", "response": {"incomplete_details": {"reason": why}}});
    let bare = json!({"type": "reasoning", "id": "rs_1", "summary": []});
    let list = vec![done(bare), done(message), incomplete("max_output_tokens")];
    let reply = events("openai", "gpt-5.1", list).await.0.unwrap();
    let raw = reply.raw.unwrap().content;
    assert_eq!(
        (reply.stop.as_str(), raw.as_array().unwrap().len(), raw[0].get("id")),
        ("length", 1, None),
        "nothing that points to thinking that is gone"
    );
    assert_eq!(
        events("openai", "gpt-5.1", vec![incomplete("content_filter")])
            .await
            .0
            .unwrap()
            .stop,
        "refusal"
    );
    let failed = json!({"type": "response.failed", "response": {"error": {"code": "server_error", "message": "oops"}}});
    let f = events("openai", "gpt-5.1", vec![failed]).await.0.unwrap_err();
    assert!(f.message == "server_error: oops" && again(&f));
    assert!(again(&events("openai", "gpt-5.1", vec![text("x")]).await.0.unwrap_err()));
}

#[tokio::test]
async fn gemini_answers() {
    let chunk = |parts: Value| json!({"candidates": [{"content": {"role": "model", "parts": parts}}]});
    let end = |reason: &str| json!({"candidates": [{"finishReason": reason}], "usageMetadata": {"promptTokenCount": 5}});
    let list = vec![
        chunk(json!([{"text": "thin", "thought": true}])),
        chunk(json!([{"text": "king", "thought": true}, {"text": "Hi "}])),
        chunk(json!([{"text": "there", "thoughtSignature": "S1"}])),
        chunk(
            json!([{"functionCall": {"name": "f", "args": {"a": 1}, "id": "g1"}, "thoughtSignature": "S2"}, {"functionCall": {"name": "f"}}]),
        ),
        chunk(json!([{"text": ""}])),
        end("STOP"),
    ];
    let (reply, shown) = events("gemini", "gemini-3.5-flash", list.clone()).await;
    let reply = reply.unwrap();
    assert_eq!(
        (shown.as_str(), reply.text.as_str(), reply.thinking.as_str()),
        ("Hi there", "Hi there", "thinking")
    );
    let raw = reply.raw.clone().unwrap();
    assert_eq!(raw.content.as_array().unwrap().len(), 4);
    assert_eq!(raw.content[1], json!({"text": "Hi there", "thoughtSignature": "S1"}));
    assert_eq!((reply.calls[0].id.as_str(), reply.usage.input), ("g1", 5));
    // The call that had no id is answered without one.
    let results = reply.calls.iter().map(|c| result(&c.id, "R"));
    let messages = [Message::User("Q".into()), answer("", reply.calls.clone(), Some(raw))]
        .into_iter()
        .chain(results)
        .collect();
    let body = model("gemini", "gemini-3.5-flash", "http://x").prepare(&request(messages)).body;
    let parts = &body["contents"][2]["parts"];
    assert_eq!(
        (&parts[0]["functionResponse"]["id"], parts[1]["functionResponse"].get("id")),
        (&json!("g1"), None)
    );

    let unsafe_ = events("gemini", "gemini-3.5-flash", vec![end("SAFETY")]).await.0.unwrap();
    assert_eq!(
        (unsafe_.stop.as_str(), unsafe_.why.as_deref()),
        ("refusal", Some("the model stopped: SAFETY"))
    );
    assert!(again(
        &events("gemini", "gemini-3.5-flash", list[..3].to_vec()).await.0.unwrap_err()
    ));
}

#[tokio::test]
async fn a_model_of_ones_own_answers() {
    let list = vec![
        json!({"choices": [{"delta": {"reasoning": "hm"}}]}),
        json!({"choices": [{"delta": {"content": "Hi"}}]}),
        json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{\"a\""}}]}}]}),
        json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}}]}),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        json!({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}),
    ];
    for provider in ["ollama", "litellm", "mlx"] {
        let reply = events(provider, "any", list.clone()).await.0.unwrap();
        assert_eq!(
            (reply.text.as_str(), reply.thinking.as_str(), reply.stop.as_str(), reply.usage.input),
            ("Hi", "hm", "toolUse", 7)
        );
        assert_eq!(reply.calls[0].arguments, json!({"a": 1}));
        assert!(!reply.calls[0].id.is_empty());
    }
    assert!(again(&events("ollama", "any", list[..2].to_vec()).await.0.unwrap_err()));
}

#[tokio::test]
async fn deepseek_is_sent_its_thinking_again() {
    let list = vec![
        json!({"choices": [{"delta": {"reasoning_content": "hm"}}]}),
        json!({"choices": [{"delta": {"content": "Hi", "tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f", "arguments": "{\"a\":1}"}}]}}]}),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "prompt_cache_hit_tokens": 5}}),
    ];
    let reply = events("deepseek", "deepseek-flash", list.clone()).await.0.unwrap();
    assert_eq!((reply.stop.as_str(), reply.usage.input, reply.usage.cache_read), ("toolUse", 4, 5));

    // With its thinking to the same model; without it, but never without the field, to another and after a cut answer.
    let picture = Picture {
        media_type: "image/png".into(),
        data: "AA==".into(),
    };
    let asked = |name: &str, effort: &str| {
        let mut s = common::settings("deepseek", name, "http://x");
        let mut keyless = s.clone();
        keyless.vars.remove("DEEPSEEK_API_KEY");
        assert!(Model::new(keyless).is_err(), "the key is asked for");
        s.vars.remove("DEEPSEEK_BASE_URL");
        s.thinking = effort.into();
        let messages = vec![
            Message::User("q".into()),
            answer("Hi", reply.calls.clone(), reply.raw.clone()),
            Message::Tool {
                call_id: "c1".into(),
                name: "f".into(),
                text: "seen".into(),
                is_error: false,
                picture: Some(picture.clone()),
            },
            Message::User("next".into()),
        ];
        Model::new(s).unwrap().prepare(&request(messages))
    };
    let p = asked("deepseek-flash", "medium");
    assert_eq!(p.url(), "https://api.deepseek.com/chat/completions");
    let m = &p.body["messages"];
    assert_eq!(
        (&m[2]["reasoning_content"], &m[2]["tool_calls"][0]["function"]["arguments"]),
        (&json!("hm"), &json!("{\"a\":1}"))
    );
    assert_eq!(
        (&m[3]["content"], &m[4]["content"][1]["image_url"]["url"]),
        (&json!("seen"), &json!("data:image/png;base64,AA=="))
    );
    assert_eq!((&m[5]["content"], m.as_array().unwrap().len()), (&json!("next"), 6));
    assert_eq!(
        (&p.body["thinking"]["type"], &p.body["reasoning_effort"]),
        (&json!("enabled"), &json!("high"))
    );

    let p = asked("deepseek-v4-pro", "off");
    let m = &p.body["messages"];
    assert_eq!((&m[2]["reasoning_content"], m.as_array().unwrap().len()), (&json!(""), 5));
    assert!(m[3]["content"].as_str().unwrap().contains("image omitted"));
    assert_eq!(
        (&p.body["thinking"]["type"], p.body.get("reasoning_effort")),
        (&json!("disabled"), None)
    );
}
