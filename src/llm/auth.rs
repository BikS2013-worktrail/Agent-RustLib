//! Tokens in the place of keys: Microsoft Entra ID for Azure, Google's credentials for Vertex AI.
//!
//! How a token is found is said by `AZURE_AUTH` and `GOOGLE_AUTH`; nothing is tried in turn, so that it is never in doubt
//! who asks. A token is kept in memory until shortly before it ends, and is never part of a `Prepared` request, which
//! applications write to their log.

use super::{Failure, Got, explain, network};
use serde_json::Value;
use std::collections::HashMap;
use std::time::{Duration, Instant};

const AZURE_SCOPE: &str = "https://ai.azure.com/.default";
/// The same for the metadata service, which takes the resource.
const AZURE_RESOURCE: &str = "https://ai.azure.com";
/// Renewed this long before it ends: a long answer begins with a token that holds.
const EARLY: Duration = Duration::from_secs(300);
/// gcloud does not say when a token ends. It gives one that holds for five minutes at least.
const UNSAID: Duration = Duration::from_secs(240);
const PROGRAM_WAIT: Duration = Duration::from_secs(60);

/// The setting that says how a provider is entered, its values, and what each of them needs.
type Ways = (&'static str, &'static [(&'static str, &'static [&'static str])]);

const AZURE: Ways = (
    "AZURE_AUTH",
    &[
        ("key", &[]),
        ("entra-cli", &[]),
        ("entra-secret", &["AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET"]),
        ("entra-identity", &[]),
        ("entra-token", &["AZURE_OPENAI_AD_TOKEN"]),
    ],
);
const GOOGLE: Ways = (
    "GOOGLE_AUTH",
    &[("gcloud", &[]), ("metadata", &[]), ("token", &["CLOUDSDK_AUTH_ACCESS_TOKEN"])],
);

fn ways(provider: &str) -> Option<Ways> {
    match provider {
        "azure-openai" | "azure-anthropic" => Some(AZURE),
        super::VERTEX_GEMINI | super::VERTEX_ANTHROPIC => Some(GOOGLE),
        _ => None,
    }
}

fn set<'a>(vars: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    vars.get(name).map(|v| v.trim()).filter(|v| !v.is_empty())
}

/// The variables a provider cannot do without, as it is entered by these settings. `needs` says those of the keys.
pub fn needs_with(provider: &str, vars: &HashMap<String, String>) -> Vec<&'static str> {
    let mut names = super::needs(provider).to_vec();
    if let Some((_, known)) = ways(provider)
        && let Some(way) = way(provider, vars)
    {
        if way != "key" {
            names.retain(|n| !matches!(*n, "AZURE_OPENAI_API_KEY" | "AZURE_AI_INFERENCE_KEY"));
        }
        names.extend(known.iter().filter(|(name, _)| *name == way).flat_map(|(_, needs)| *needs));
    }
    names
}

/// How the settings say to enter. Azure without a word is entered with its key, as it always was.
fn way<'a>(provider: &str, vars: &'a HashMap<String, String>) -> Option<&'a str> {
    let (name, _) = ways(provider)?;
    set(vars, name).or((name == "AZURE_AUTH").then_some("key"))
}

enum Source {
    Fixed(String),
    Program(&'static str, Vec<String>),
    Get(String, (&'static str, &'static str)),
    Post(String, String),
}

/// Gives the token of a request.
pub(super) struct Tokens {
    source: Source,
    http: reqwest::Client,
    kept: tokio::sync::Mutex<Option<(String, Instant)>>,
}

impl Tokens {
    /// None where a key is used.
    pub(super) fn of(provider: &str, vars: &HashMap<String, String>, http: &reqwest::Client) -> std::result::Result<Option<Self>, String> {
        let (Some((name, known)), Some(way)) = (ways(provider), way(provider, vars)) else {
            return Ok(None);
        };
        let var = |name: &str| set(vars, name).unwrap_or_default().to_string();
        let or = |name: &str, usual: &str| super::base(set(vars, name).unwrap_or(usual)).to_string();
        let source = match way {
            "key" => return Ok(None),
            "entra-token" => Source::Fixed(var("AZURE_OPENAI_AD_TOKEN")),
            "token" => Source::Fixed(var("CLOUDSDK_AUTH_ACCESS_TOKEN")),
            "entra-cli" => {
                let mut args: Vec<String> = ["account", "get-access-token", "--scope", AZURE_SCOPE, "--output", "json"]
                    .map(String::from)
                    .to_vec();
                if let Some(tenant) = set(vars, "AZURE_TENANT_ID") {
                    args.extend(["--tenant".into(), tenant.into()]);
                }
                Source::Program("az", args)
            }
            "gcloud" => Source::Program(
                "gcloud",
                ["auth", "application-default", "print-access-token"].map(String::from).to_vec(),
            ),
            "entra-secret" => Source::Post(
                format!(
                    "{}/{}/oauth2/v2.0/token",
                    or("AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com"),
                    escape(&var("AZURE_TENANT_ID"))
                ),
                format!(
                    "grant_type=client_credentials&client_id={}&client_secret={}&scope={}",
                    escape(&var("AZURE_CLIENT_ID")),
                    escape(&var("AZURE_CLIENT_SECRET")),
                    escape(AZURE_SCOPE)
                ),
            ),
            "entra-identity" => {
                let mut url = format!(
                    "{}/metadata/identity/oauth2/token?api-version=2018-02-01&resource={}",
                    or("AZURE_POD_IDENTITY_AUTHORITY_HOST", "http://169.254.169.254"),
                    escape(AZURE_RESOURCE)
                );
                // Of a machine with several identities.
                if let Some(id) = set(vars, "AZURE_CLIENT_ID") {
                    url += &format!("&client_id={}", escape(id));
                }
                Source::Get(url, ("Metadata", "true"))
            }
            "metadata" => {
                let host = or("GCE_METADATA_HOST", "metadata.google.internal");
                let url = format!("http://{host}/computeMetadata/v1/instance/service-accounts/default/token");
                Source::Get(url, ("Metadata-Flavor", "Google"))
            }
            other => {
                let names: Vec<&str> = known.iter().map(|(n, _)| *n).collect();
                return Err(format!("{name} '{other}' is not one of: {}.", names.join(", ")));
            }
        };
        Ok(Some(Self {
            source,
            http: http.clone(),
            kept: tokio::sync::Mutex::default(),
        }))
    }

    /// The token kept, or a new one. Requests that ask together wait for the same one.
    pub(super) async fn token(&self) -> Got<String> {
        let mut kept = self.kept.lock().await;
        if let Some((token, until)) = kept.as_ref()
            && Instant::now() < *until
        {
            return Ok(token.clone());
        }
        let (token, holds) = match &self.source {
            Source::Fixed(token) => return Ok(token.clone()),
            Source::Program(program, args) => from_program(program, args.clone()).await?,
            Source::Get(url, (name, value)) => self.asked(self.http.get(url).header(*name, *value)).await?,
            Source::Post(url, form) => {
                let q = self
                    .http
                    .post(url)
                    .header("content-type", "application/x-www-form-urlencoded")
                    .body(form.clone());
                self.asked(q).await?
            }
        };
        *kept = Some((token.clone(), Instant::now() + holds));
        Ok(token)
    }

    async fn asked(&self, q: reqwest::RequestBuilder) -> Got<(String, Duration)> {
        let res = q.send().await.map_err(network)?;
        let status = res.status().as_u16();
        let text = res.text().await.map_err(network)?;
        let answer: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if status != 200 {
            let why = answer["error_description"].as_str().map_or_else(|| explain(&text), String::from);
            return Err(Failure::status(status, format!("No token was given: HTTP {status}: {why}"), None));
        }
        let token = answer["access_token"].as_str().filter(|t| !t.is_empty());
        // The metadata service of Azure writes its numbers as texts.
        let seconds = &answer["expires_in"];
        let seconds = seconds.as_u64().or_else(|| seconds.as_str()?.parse().ok());
        match (token, seconds) {
            (Some(token), Some(s)) => Ok((token.into(), Duration::from_secs(s).saturating_sub(EARLY))),
            // What came is not shown: it may hold the token.
            _ => Err(Failure::last("The answer of the token service was not understood.")),
        }
    }
}

async fn from_program(program: &'static str, args: Vec<String>) -> Got<(String, Duration)> {
    let run = tokio::task::spawn_blocking(move || {
        std::process::Command::new(program)
            .args(args)
            .stdin(std::process::Stdio::null())
            .output()
    });
    let out = tokio::time::timeout(PROGRAM_WAIT, run)
        .await
        .map_err(|_| Failure::again(format!("{program} did not give a token within a minute.")))?
        .map_err(|e| Failure::last(format!("{program}: {e}")))?
        .map_err(|e| Failure::last(format!("{program} could not be started: {e}")))?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(Failure::last(format!("{program} gave no token: {}", crate::cut(why.trim(), 400).0)));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let (token, holds) = match serde_json::from_str::<Value>(&text) {
        Ok(v) if v.is_object() => {
            let left = v["expires_on"].as_i64().map(|end| end - crate::now_ms() / 1000);
            let left = left.map_or(UNSAID, |s| Duration::from_secs(s.max(0) as u64).saturating_sub(EARLY));
            (v["accessToken"].as_str().unwrap_or_default().to_string(), left)
        }
        _ => (text.trim().to_string(), UNSAID),
    };
    if token.is_empty() || token.contains(char::is_whitespace) {
        return Err(Failure::last(format!("The answer of {program} was not understood.")));
    }
    Ok((token, holds))
}

fn escape(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}
