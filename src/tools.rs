use anyhow::Result;
use std::time::Instant;

use crate::ollama::OllamaClient;
use crate::types::*;

/// Tool definitions for web_search, web_fetch, and github_tree
pub fn search_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::new(
            "web_search",
            "Search the web for information. Returns a list of results with title, URL, and content snippet.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }),
        ),
        ToolDefinition::new(
            "web_fetch",
            "Fetch the full content of a web page. Use this to read a specific URL in detail. For GitHub files, use raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to fetch"
                    }
                },
                "required": ["url"]
            }),
        ),
        ToolDefinition::new(
            "github_tree",
            "List all files in a GitHub repository. Returns the file tree with paths and types (blob=file, tree=directory). Use this to understand a repo's structure, then use web_fetch with raw.githubusercontent.com URLs to read specific files.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "string",
                        "description": "GitHub repository owner (e.g. 'torvalds')"
                    },
                    "repo": {
                        "type": "string",
                        "description": "GitHub repository name (e.g. 'linux')"
                    },
                    "branch": {
                        "type": "string",
                        "description": "Branch name (default: 'main')"
                    }
                },
                "required": ["owner", "repo"]
            }),
        ),
    ]
}

/// Execute a tool call and return the result string
async fn execute_tool_call(client: &OllamaClient, tool_call: &ToolCallMessage) -> Result<String> {
    let args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments)
        .unwrap_or_else(|_| serde_json::json!({}));

    match tool_call.function.name.as_str() {
        "web_search" => {
            let query = args["query"].as_str().unwrap_or("");
            println!("    [tool] web_search: {query}");
            let results = client.web_search(query).await?;
            let formatted: Vec<String> = results
                .iter()
                .map(|r| format!("Title: {}\nURL: {}\nSnippet: {}\n", r.title, r.url, r.content))
                .collect();
            Ok(formatted.join("\n---\n"))
        }
        "web_fetch" => {
            let url = args["url"].as_str().unwrap_or("");
            println!("    [tool] web_fetch: {url}");
            let content = client.web_fetch(url).await?;
            // Truncate very long pages (find char boundary)
            let max_len = 8000;
            if content.len() > max_len {
                let truncated = &content[..content.floor_char_boundary(max_len)];
                Ok(format!("{truncated}...\n[truncated, {} total chars]", content.len()))
            } else {
                Ok(content)
            }
        }
        "github_tree" => {
            let owner = args["owner"].as_str().unwrap_or("");
            let repo = args["repo"].as_str().unwrap_or("");
            let branch = args["branch"].as_str().unwrap_or("main");
            println!("    [tool] github_tree: {owner}/{repo} ({branch})");
            let entries = client.github_tree(owner, repo, branch).await?;
            let formatted: Vec<String> = entries
                .iter()
                .filter(|e| e.entry_type == "blob") // only show files
                .map(|e| {
                    if let Some(size) = e.size {
                        format!("{} ({} bytes)", e.path, size)
                    } else {
                        e.path.clone()
                    }
                })
                .collect();
            Ok(format!("Files in {owner}/{repo} ({branch}):\n{}", formatted.join("\n")))
        }
        other => {
            Ok(format!("Unknown tool: {other}"))
        }
    }
}

/// Run an agent with optional tool use loop.
/// Returns the final text response after all tool calls are resolved.
pub async fn run_agent_with_tools(
    client: &OllamaClient,
    model: &str,
    system_prompt: &str,
    user_message: &str,
    enable_tools: bool,
) -> Result<String> {
    let tools = if enable_tools { search_tools() } else { vec![] };
    let tools_ref = if enable_tools { Some(tools.as_slice()) } else { None };

    let mut messages = vec![
        ChatMessage::system(system_prompt),
        ChatMessage::user(user_message),
    ];

    let max_iterations = client.max_tool_calls();

    let pipeline_start = Instant::now();

    for iteration in 0..max_iterations {
        let llm_start = Instant::now();
        println!("  [waiting for LLM...]");
        let (text, tool_calls) = client.chat(model, &messages, tools_ref).await?;
        let llm_elapsed = llm_start.elapsed();

        if tool_calls.is_empty() {
            println!("  [LLM responded in {:.1}s, total {:.1}s]", llm_elapsed.as_secs_f64(), pipeline_start.elapsed().as_secs_f64());
            return Ok(text.unwrap_or_default());
        }

        println!("  [iteration {}/{}] {} tool call(s) (LLM took {:.1}s)", iteration + 1, max_iterations, tool_calls.len(), llm_elapsed.as_secs_f64());

        messages.push(ChatMessage::assistant_with_tool_calls(
            text.as_deref(),
            tool_calls.clone(),
        ));

        for tc in &tool_calls {
            let tool_start = Instant::now();
            let result = execute_tool_call(client, tc).await.unwrap_or_else(|e| {
                format!("Tool error: {e}")
            });
            let tool_elapsed = tool_start.elapsed();
            let result_len = result.len();
            println!("      done ({:.1}s, {result_len} chars)", tool_elapsed.as_secs_f64());
            messages.push(ChatMessage::tool_result(&tc.id, &result));
        }
    }

    println!("  [max tool iterations reached, forcing text response]");
    let llm_start = Instant::now();
    let (text, _) = client.chat(model, &messages, None).await?;
    println!("  [LLM responded in {:.1}s, total {:.1}s]", llm_start.elapsed().as_secs_f64(), pipeline_start.elapsed().as_secs_f64());
    Ok(text.unwrap_or_default())
}
