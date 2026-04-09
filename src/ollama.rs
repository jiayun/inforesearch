use anyhow::{Context, Result};

use crate::types::*;

pub struct OllamaClient {
    chat_url: String,
    search_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
    max_tool_calls: u32,
    num_ctx: u32,
}

impl OllamaClient {
    pub fn new(config: &Config) -> Self {
        Self {
            chat_url: config.ollama.chat_url.trim_end_matches('/').to_string(),
            search_url: config.ollama.search_url.trim_end_matches('/').to_string(),
            api_key: config.ollama.api_key.clone(),
            client: reqwest::Client::new(),
            max_tool_calls: config.research.max_tool_calls,
            num_ctx: config.ollama.num_ctx,
        }
    }

    fn chat_completions_url(&self) -> String {
        if self.chat_url.ends_with("/chat/completions") {
            self.chat_url.clone()
        } else {
            format!("{}/chat/completions", self.chat_url)
        }
    }

    /// Send a chat request to local Ollama (OpenAI-compatible)
    pub async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<(Option<String>, Vec<ToolCallMessage>)> {
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "temperature": 0.7,
            "stream": false,
            "options": {
                "num_ctx": self.num_ctx,
            },
        });

        if let Some(tools) = tools {
            if !tools.is_empty() {
                body["tools"] = serde_json::to_value(tools)?;
            }
        }

        let resp = self
            .client
            .post(self.chat_completions_url())
            .json(&body)
            .send()
            .await
            .context("Failed to call Ollama chat API")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama chat API error {status}: {text}");
        }

        let api_resp: ApiChatResponse = resp
            .json()
            .await
            .context("Failed to parse Ollama chat response")?;

        let choice = api_resp
            .choices
            .into_iter()
            .next()
            .context("No choices in Ollama response")?;

        Ok((choice.message.content, choice.message.tool_calls.unwrap_or_default()))
    }

    /// Call Ollama cloud web search API
    pub async fn web_search(&self, query: &str) -> Result<Vec<SearchResult>> {
        let api_key = self
            .api_key
            .as_ref()
            .context("OLLAMA_API_KEY required for web search")?;

        let body = serde_json::json!({ "query": query });

        let resp = self
            .client
            .post(format!("{}/web_search", self.search_url))
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .context("Failed to call Ollama web search API")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama web search API error {status}: {text}");
        }

        let search_resp: SearchResponse = resp
            .json()
            .await
            .context("Failed to parse web search response")?;

        Ok(search_resp.results)
    }

    /// Call Ollama cloud web fetch API
    pub async fn web_fetch(&self, url: &str) -> Result<String> {
        let api_key = self
            .api_key
            .as_ref()
            .context("OLLAMA_API_KEY required for web fetch")?;

        let body = serde_json::json!({ "url": url });

        let resp = self
            .client
            .post(format!("{}/web_fetch", self.search_url))
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .context("Failed to call Ollama web fetch API")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama web fetch API error {status}: {text}");
        }

        // web_fetch returns the page content
        let text = resp.text().await?;
        Ok(text)
    }

    /// Get GitHub repo file tree via public API (no auth needed for public repos)
    pub async fn github_tree(&self, owner: &str, repo: &str, branch: &str) -> Result<Vec<GitHubTreeEntry>> {
        let url = format!(
            "https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
        );

        let resp = self
            .client
            .get(&url)
            .header("User-Agent", "inforesearch")
            .send()
            .await
            .context("Failed to call GitHub tree API")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("GitHub API error {status}: {text}");
        }

        let tree_resp: GitHubTreeResponse = resp
            .json()
            .await
            .context("Failed to parse GitHub tree response")?;

        Ok(tree_resp.tree)
    }

    pub fn max_tool_calls(&self) -> u32 {
        self.max_tool_calls
    }
}
