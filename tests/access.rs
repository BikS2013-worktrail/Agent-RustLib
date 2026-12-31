//! Entering with tokens in the place of keys (Entra ID, Google), Vertex AI, and answers of a form that was asked.

mod common;

use agent_rustlib::catalog;
use agent_rustlib::llm::{
    Failure, Form, Message, Model, ModelSettings, PROVIDERS, Prepared, Reply, Request, VERTEX_ANTHROPIC, VERTEX_GEMINI, needs_with,
};
use common::*;
use serde_json::{Value, json};
use std::time::Duration;

fn request() -> Request {
    Request {
        system: "SYS".into(),
        messages: vec![Message::User("Q".into())],
        tools: vec![],
        cache_key: "s".into(),
        max_output: None,
    }
}

fn form() -> Form {
    Form {
        name: "answer".into(),
        schema: json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}),
    }
}

/// Settings without any key, entered as `vars` say.
fn keyless(provider: &str, model: &str, address: &str, vars: &[(&str, &str)]) -> ModelSettings {
    let mut s = settings(provider, model, address);
    s.vars.retain(|k, _| !k.ends_with("_KEY"));
    s.vars.extend(vars.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    s
}

fn vertex(address: &str) -> [(&str, &str); 6] {
    [
        ("GOOGLE_AUTH", "token"),
        ("CLOUDSDK_AUTH_ACCESS_TOKEN", "TOK"),
        ("GOOGLE_CLOUD_PROJECT", "bank-1"),
        ("GOOGLE_CLOUD_LOCATION", "global"),
        ("GOOGLE_VERTEX_BASE_URL", address),
        ("ANTHROPIC_VERTEX_BASE_URL", address),
    ]
}

fn events(provider: &str, text: &str) -> common::Reply {
    ok(&match provider {
        "azure-openai" => vec![
            json!({"type": "response.output_text.delta", "output_index": 0, "delta": text}),
            json!({"type": "response.output_item.done", "item": {"type": "message", "content": [{"type": "output_text", "text": text}]}}),
            json!({"type": "response.completed", "response": {"usage": {}}}),
        ],
        VERTEX_GEMINI => vec![json!({"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]})],
        _ => vec![
            json!({"type": "message_start", "message": {"usage": {}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}),
            json!({"type": "message_stop"}),
        ],
    })
}

async fn send(m: &Model, p: &Prepared) -> Result<Reply, Failure> {
    m.send(p, &mut |_| {}).await
}

fn token(answer: Value) -> common::Reply {
    common::Reply {
        status: "200 OK",
        body: answer.to_string(),
        retry_after: 0,
        pace: Duration::ZERO,
    }
}

const AZURE: [(&str, &str); 2] = [("azure-openai", "gpt-5.1"), ("azure-anthropic", "claude-opus-4-7")];

#[tokio::test]
async fn azure_is_entered_with_a_key_or_with_a_token_never_both() {
    for (provider, name) in AZURE {
        let s = server(move |_, _| events(provider, "Hi")).await;
        let m = model(provider, name, &s.address);
        send(&m, &m.prepare(&request())).await.unwrap();
        let entra = [("AZURE_AUTH", "entra-token"), ("AZURE_OPENAI_AD_TOKEN", "TOK")];
        let m = Model::new(keyless(provider, name, &s.address, &entra)).unwrap();
        let p = m.prepare(&request());
        assert_eq!(
            (p.header("authorization"), p.header("api-key")),
            (None, None),
            "the log does not see the token"
        );
        assert_eq!(send(&m, &p).await.unwrap().text, "Hi");
        // A key that is there too is not sent.
        let mut both = settings(provider, name, &s.address);
        both.vars.extend(entra.map(|(k, v)| (k.to_string(), v.to_string())));
        let m = Model::new(both).unwrap();
        send(&m, &m.prepare(&request())).await.unwrap();
        let asked = s.asked.lock().unwrap();
        let key = |head: &str| head.contains("api-key: k");
        let bearer = |head: &str| head.contains("authorization: bearer tok");
        let seen: Vec<(bool, bool)> = asked.iter().map(|(h, _)| (key(h), bearer(h))).collect();
        assert_eq!(seen, [(true, false), (false, true), (false, true)], "{provider}: {asked:?}");
    }
}

#[tokio::test]
async fn a_token_is_asked_for_once_and_again_when_it_ends() {
    for (way, seconds, times) in [
        ("entra-secret", json!(3599), 1),
        ("entra-secret", json!(200), 2),
        ("entra-identity", json!("3599"), 1),
    ] {
        let s = server(move |_, _| token(json!({"access_token": "T/1", "expires_in": seconds}))).await;
        let models = server(|_, _| events("azure-openai", "Hi")).await;
        let vars = [
            ("AZURE_AUTH", way),
            ("AZURE_TENANT_ID", "ten"),
            ("AZURE_CLIENT_ID", "app"),
            ("AZURE_CLIENT_SECRET", "a&b"),
            ("AZURE_AUTHORITY_HOST", &s.address),
            ("AZURE_POD_IDENTITY_AUTHORITY_HOST", &s.address),
        ];
        let m = Model::new(keyless("azure-openai", "gpt-5.1", &models.address, &vars)).unwrap();
        for _ in 0..2 {
            send(&m, &m.prepare(&request())).await.unwrap();
        }
        let asked = s.asked.lock().unwrap();
        assert_eq!(asked.len(), times, "{way}");
        let (head, body) = &asked[0];
        if way == "entra-secret" {
            assert!(head.starts_with("post /ten/oauth2/v2.0/token "), "{head}");
            assert_eq!(
                body,
                "grant_type=client_credentials&client_id=app&client_secret=a%26b&scope=https%3A%2F%2Fai.azure.com%2F.default"
            );
        } else {
            assert!(
                head.contains("&resource=https%3a%2f%2fai.azure.com&client_id=app ") && head.contains("metadata: true"),
                "{head}"
            );
        }
        assert!(
            models
                .asked
                .lock()
                .unwrap()
                .iter()
                .all(|(h, _)| h.contains("authorization: bearer t/1"))
        );
    }
}

#[tokio::test]
async fn why_no_token_was_given_is_told() {
    let refused = json!({"error": "invalid_client", "error_description": "AADSTS7000215: wrong secret"}).to_string();
    for (line, body, passes, words) in [
        ("401 x", refused.as_str(), false, "AADSTS7000215"),
        ("503 x", "", true, "HTTP 503"),
        ("200 OK", r#"{"access_token": "SECRET"}"#, false, "not understood"),
    ] {
        let body = body.to_string();
        let s = server(move |_, _| status(line, &body)).await;
        let vars = [
            ("AZURE_AUTH", "entra-secret"),
            ("AZURE_TENANT_ID", "t"),
            ("AZURE_CLIENT_ID", "a"),
            ("AZURE_CLIENT_SECRET", "s"),
            ("AZURE_AUTHORITY_HOST", &s.address),
        ];
        let m = Model::new(keyless("azure-openai", "gpt-5.1", "http://127.0.0.1:1", &vars)).unwrap();
        let f = send(&m, &m.prepare(&request())).await.unwrap_err();
        assert!(f.message.contains(words) && !f.message.contains("SECRET"), "{}", f.message);
        assert_eq!(f.retry.is_some(), passes);
    }
}

#[test]
fn what_each_way_needs_is_named() {
    let problem = |provider: &str, vars: &[(&str, &str)]| Model::new(keyless(provider, "m", "http://x", vars)).err().unwrap().to_string();
    assert!(problem("azure-openai", &[]).contains("AZURE_OPENAI_API_KEY is not set"));
    let e = problem("azure-openai", &[("AZURE_AUTH", "entra-secret"), ("AZURE_CLIENT_ID", "a")]);
    assert!(
        e.contains("AZURE_TENANT_ID") && e.contains("AZURE_CLIENT_SECRET") && !e.contains("API_KEY"),
        "{e}"
    );
    assert!(problem("azure-anthropic", &[("AZURE_AUTH", "entra")]).contains("not one of: key, entra-cli"));
    for provider in [VERTEX_GEMINI, VERTEX_ANTHROPIC] {
        let e = problem(provider, &[]);
        assert!(
            ["GOOGLE_AUTH", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"]
                .iter()
                .all(|n| e.contains(n)),
            "{e}"
        );
        let mut vars = vertex("http://x");
        vars[3].1 = "evil.com/";
        assert!(problem(provider, &vars).contains("not a name of Google Cloud"));
    }
    let entra = [("AZURE_AUTH".to_string(), "entra-cli".to_string())].into();
    assert_eq!(
        needs_with("azure-openai", &entra),
        ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"]
    );
}

#[tokio::test]
async fn vertex_gives_gemini_and_claude() {
    for (provider, name, path) in [
        (
            VERTEX_GEMINI,
            "gemini-3.5-flash",
            "/v1/projects/bank-1/locations/global/publishers/google/models/gemini-3.5-flash:streamgeneratecontent?alt=sse",
        ),
        (
            VERTEX_ANTHROPIC,
            "claude-haiku-4-5@20251001",
            "/projects/bank-1/locations/global/publishers/anthropic/models/claude-haiku-4-5@20251001:streamrawpredict",
        ),
    ] {
        let s = server(move |_, _| events(provider, "{\"ok\": true}")).await;
        let m = Model::new(keyless(provider, name, &s.address, &vertex(&s.address))).unwrap();
        assert!(m.profile().is_some(), "{name} is known");
        let reply = send(&m, &m.prepare_as(&request(), &form()).unwrap()).await.unwrap();
        assert_eq!(reply.value().unwrap(), json!({"ok": true}));
        let (head, body) = s.asked.lock().unwrap()[0].clone();
        assert!(head.contains(path) && head.contains("authorization: bearer tok"), "{head}");
        if provider == VERTEX_ANTHROPIC {
            assert!(body["anthropic_version"].is_string() && body.get("model").is_none());
        }
    }
    let url = |place| {
        let mut vars = vertex("");
        vars[3].1 = place;
        let m = Model::new(keyless(VERTEX_GEMINI, "g", "", &vars)).unwrap();
        m.prepare(&request()).url().split("/v1/").next().unwrap().to_string()
    };
    assert_eq!(url("global"), "https://aiplatform.googleapis.com");
    assert_eq!(url("eu"), "https://aiplatform.eu.rep.googleapis.com");
    assert_eq!(url("europe-west4"), "https://europe-west4-aiplatform.googleapis.com");
    let claude = catalog::models(VERTEX_ANTHROPIC);
    assert!(
        claude
            .iter()
            .all(|p| p.id != "claude-haiku-4-5" && p.settings.get("fallbacks").is_none())
    );
}

#[test]
fn an_answer_is_asked_in_a_form_as_each_provider_takes_it() {
    let form = form();
    for (provider, name, at) in [
        ("openai", "gpt-5.1", "/text/format/schema"),
        ("azure-openai", "gpt-5.1", "/text/format/schema"),
        ("anthropic", "claude-opus-4-7", "/output_config/format/schema"),
        ("azure-anthropic", "claude-haiku-4-5", "/output_config/format/schema"),
        ("gemini", "gemini-3.5-flash", "/generationConfig/responseJsonSchema"),
        ("ollama", "any", "/response_format/json_schema/schema"),
        ("litellm", "any", "/response_format/json_schema/schema"),
    ] {
        let m = model(provider, name, "http://x");
        let plain = m.prepare(&request());
        assert_eq!(plain.body.pointer(at), None);
        let body = m.prepare_as(&request(), &form).unwrap().body;
        assert_eq!(body.pointer(at), Some(&form.schema), "{provider}");
        if name == "claude-opus-4-7" {
            assert_eq!(body["output_config"]["effort"], "high", "beside the effort, not in its place");
        }
    }
    for provider in ["mlx", "deepseek"] {
        assert!(model(provider, "any", "http://x").prepare_as(&request(), &form).is_err());
    }
    assert!(!PROVIDERS.contains(&VERTEX_GEMINI), "applications show that list");
    let reply = |stop: &str, text: &str| Reply {
        stop: stop.into(),
        text: text.into(),
        ..Reply::default()
    };
    assert!(reply("length", "{\"ok\": true}").value().unwrap_err().contains("cut"));
    assert!(reply("refusal", "").value().is_err() && reply("stop", "yes").value().is_err());
}
