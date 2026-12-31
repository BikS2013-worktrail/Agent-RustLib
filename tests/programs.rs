//! Tokens of the programs `az` and `gcloud`, with stand-ins for both on the path. One test: the path is of the process.
#![cfg(unix)]

mod common;

use agent_rustlib::llm::{Message, Model, Request, VERTEX_GEMINI};
use common::*;
use serde_json::json;
use std::os::unix::fs::PermissionsExt;

#[test]
fn a_token_comes_from_the_program_the_user_signed_in_with() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, script: &str| {
        let file = dir.path().join(name);
        std::fs::write(
            &file,
            format!("#!/bin/sh\necho \"$@\" >> {}/{name}.log\n{script}\n", dir.path().display()),
        )
        .unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    write("az", "echo '{\"accessToken\": \"AZ1\", \"expires_on\": 99999999999}'");
    write("gcloud", "echo 'ERROR: run gcloud auth application-default login' >&2; exit 1");
    // SAFETY: the only test of this program, before any thread is started.
    unsafe { std::env::set_var("PATH", dir.path()) };
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let s = server(|_, _| {
            ok(&[
                json!({"type": "response.output_text.delta", "output_index": 0, "delta": "x"}),
                json!({"type": "response.completed", "response": {}}),
            ])
        })
        .await;
        let model = |provider: &str, vars: &[(&str, &str)]| {
            let mut settings = settings(provider, "m", &s.address);
            settings.vars.extend(vars.iter().map(|(k, v)| (k.to_string(), v.to_string())));
            Model::new(settings).unwrap()
        };
        let request = Request {
            system: String::new(),
            messages: vec![Message::User("Q".into())],
            tools: vec![],
            cache_key: "s".into(),
            max_output: None,
        };
        let m = model("azure-openai", &[("AZURE_AUTH", "entra-cli"), ("AZURE_TENANT_ID", "ten")]);
        for _ in 0..2 {
            m.send(&m.prepare(&request), &mut |_| {}).await.unwrap();
        }
        assert!(s.asked.lock().unwrap().iter().all(|(h, _)| h.contains("authorization: bearer az1")));
        let log = std::fs::read_to_string(dir.path().join("az.log")).unwrap();
        assert_eq!(
            log, "account get-access-token --scope https://ai.azure.com/.default --output json --tenant ten\n",
            "asked once"
        );

        let m = model(
            VERTEX_GEMINI,
            &[
                ("GOOGLE_AUTH", "gcloud"),
                ("GOOGLE_CLOUD_PROJECT", "p"),
                ("GOOGLE_CLOUD_LOCATION", "eu"),
            ],
        );
        let f = m.send(&m.prepare(&request), &mut |_| {}).await.unwrap_err();
        assert!(
            f.message.contains("application-default login") && f.retry.is_none(),
            "{}",
            f.message
        );
    });
}
