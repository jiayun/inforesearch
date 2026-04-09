use serde::{Deserialize, Serialize};

// === Config ===

#[derive(Debug, Deserialize)]
pub struct Config {
    pub ollama: OllamaConfig,
    pub models: ModelsConfig,
    #[serde(default)]
    pub research: ResearchConfig,
}

#[derive(Debug, Deserialize)]
pub struct OllamaConfig {
    #[serde(default = "default_chat_url")]
    pub chat_url: String,
    #[serde(default = "default_search_url")]
    pub search_url: String,
    /// API key for Ollama cloud (web search). Read from env OLLAMA_API_KEY if not set.
    pub api_key: Option<String>,
    /// Context window size for Ollama models. Defaults to 131072.
    #[serde(default = "default_num_ctx")]
    pub num_ctx: u32,
}

fn default_chat_url() -> String {
    "http://localhost:11434/v1".to_string()
}

fn default_search_url() -> String {
    "https://ollama.com/api".to_string()
}

fn default_num_ctx() -> u32 {
    131072
}

#[derive(Debug, Deserialize)]
pub struct ModelsConfig {
    #[serde(default = "default_model")]
    pub researcher: String,
    #[serde(default = "default_model")]
    pub verifier: String,
    #[serde(default = "default_model")]
    pub summarizer: String,
}

fn default_model() -> String {
    "gemma4:31b-cloud".to_string()
}

#[derive(Debug, Deserialize)]
pub struct ResearchConfig {
    #[serde(default = "default_max_tool_calls")]
    pub max_tool_calls: u32,
}

fn default_max_tool_calls() -> u32 {
    10
}

impl Default for ResearchConfig {
    fn default() -> Self {
        Self {
            max_tool_calls: default_max_tool_calls(),
        }
    }
}

impl Config {
    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("Failed to read config {}: {e}", path.display()))?;
        let mut config: Config = toml::from_str(&content)?;

        // Resolve API key from env if not set in config
        if config.ollama.api_key.is_none() {
            config.ollama.api_key = std::env::var("OLLAMA_API_KEY").ok();
        }

        Ok(config)
    }
}

// === Chat types (OpenAI-compatible) ===

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: &str) -> Self {
        Self { role: "system".into(), content: Some(content.into()), tool_calls: None, tool_call_id: None }
    }

    pub fn user(content: &str) -> Self {
        Self { role: "user".into(), content: Some(content.into()), tool_calls: None, tool_call_id: None }
    }

    pub fn assistant_with_tool_calls(content: Option<&str>, tool_calls: Vec<ToolCallMessage>) -> Self {
        Self { role: "assistant".into(), content: content.map(Into::into), tool_calls: Some(tool_calls), tool_call_id: None }
    }

    pub fn tool_result(tool_call_id: &str, content: &str) -> Self {
        Self { role: "tool".into(), content: Some(content.into()), tool_calls: None, tool_call_id: Some(tool_call_id.into()) }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallMessage {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

impl ToolDefinition {
    pub fn new(name: &str, description: &str, parameters: serde_json::Value) -> Self {
        Self {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: name.into(),
                description: description.into(),
                parameters,
            },
        }
    }
}

// === Research types ===

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Claim {
    pub text: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct VerifiedClaim {
    pub claim: Claim,
    pub confidence: f64,
    pub reasoning: String,
}

// === Ollama API response types ===

#[derive(Debug, Deserialize)]
pub struct ApiChatResponse {
    pub choices: Vec<ApiChoice>,
}

#[derive(Debug, Deserialize)]
pub struct ApiChoice {
    pub message: ApiMessage,
}

#[derive(Debug, Deserialize)]
pub struct ApiMessage {
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ToolCallMessage>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct SearchResponse {
    pub results: Vec<SearchResult>,
}

// === GitHub API types ===

#[derive(Debug, Deserialize)]
pub struct GitHubTreeResponse {
    pub tree: Vec<GitHubTreeEntry>,
}

#[derive(Debug, Deserialize)]
pub struct GitHubTreeEntry {
    pub path: String,
    #[serde(rename = "type")]
    pub entry_type: String,
    #[serde(default)]
    pub size: Option<u64>,
}
