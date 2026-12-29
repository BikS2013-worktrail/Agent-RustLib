//! The models that are known, by provider, with what each is and what it is sent.
//!
//! `catalog.json` was made for untype from the catalogue of pi-ai 1.5.2 (MIT) with the settings that library sent for
//! each model. A new model is added there by hand. A model that is not here can be used too: it is then asked in the
//! general form of its provider.

use serde::Deserialize;
use serde_json::{Map, Value};
use std::sync::LazyLock;

/// What is known of a model.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Profile {
    pub id: String,
    pub name: String,
    /// Tokens of the question and the answer together.
    pub context: u64,
    /// Tokens of an answer at most.
    pub max_tokens: u64,
    /// It can look at pictures.
    pub images: bool,
    /// Sent with every request: thinking, effort.
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// Claude: values of `anthropic-beta`.
    #[serde(default)]
    pub betas: Vec<String>,
    /// OpenAI: the instructions are a `developer` message, not `system`.
    #[serde(default)]
    pub developer: bool,
    /// Gemini: calls and their results are matched by id.
    #[serde(default)]
    pub call_ids: bool,
    /// Gemini: a tool's result can hold a picture.
    #[serde(default)]
    pub images_in_results: bool,
}

#[derive(Deserialize)]
struct Catalog {
    anthropic: Vec<Profile>,
    azure: Vec<Profile>,
    google: Vec<Profile>,
    openai: Vec<Profile>,
}

static CATALOG: LazyLock<Catalog> = LazyLock::new(|| serde_json::from_str(include_str!("catalog.json")).expect("the catalogue is valid"));

/// Claude on Azure Foundry has no server-side fallback to another model.
static AZURE_ANTHROPIC: LazyLock<Vec<Profile>> = LazyLock::new(|| CATALOG.anthropic.iter().map(Profile::without_fallbacks).collect());

impl Profile {
    /// The same without the models that would take over a refused answer.
    pub fn without_fallbacks(&self) -> Self {
        let mut p = self.clone();
        p.settings.remove("fallbacks");
        p.betas.retain(|b| !b.starts_with("server-side-fallback"));
        p
    }
}

/// The known models of a provider (`llm::PROVIDERS`); none for one that runs the user's own.
pub fn models(provider: &str) -> &'static [Profile] {
    match provider {
        "anthropic" => &CATALOG.anthropic,
        "azure-anthropic" => &AZURE_ANTHROPIC,
        "openai" => &CATALOG.openai,
        "azure-openai" => &CATALOG.azure,
        "gemini" => &CATALOG.google,
        _ => &[],
    }
}

pub fn find(provider: &str, model: &str) -> Option<&'static Profile> {
    models(provider).iter().find(|m| m.id == model)
}
