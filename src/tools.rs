use anyhow::Result;

use crate::ollama::OllamaClient;
use crate::types::*;

/// Tool definitions for web_search and web_fetch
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
            "Fetch the full content of a web page. Use this to read a specific URL in detail.",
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
            // Truncate very long pages
            if content.len() > 8000 {
                Ok(format!("{}...\n[truncated, {} total chars]", &content[..8000], content.len()))
            } else {
                Ok(content)
            }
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

    for iteration in 0..max_iterations {
        let (text, tool_calls) = client.chat(model, &messages, tools_ref).await?;

        if tool_calls.is_empty() {
            // No more tool calls — return the text
            return Ok(text.unwrap_or_default());
        }

        // Process tool calls
        println!("  [iteration {}/{}] {} tool call(s)", iteration + 1, max_iterations, tool_calls.len());

        // Add assistant message with tool calls
        messages.push(ChatMessage::assistant_with_tool_calls(
            text.as_deref(),
            tool_calls.clone(),
        ));

        // Execute each tool call and add results
        for tc in &tool_calls {
            let result = execute_tool_call(client, tc).await.unwrap_or_else(|e| {
                format!("Tool error: {e}")
            });
            messages.push(ChatMessage::tool_result(&tc.id, &result));
        }
    }

    // Hit max iterations — do one final call without tools to force a text response
    println!("  [max tool iterations reached, forcing text response]");
    let (text, _) = client.chat(model, &messages, None).await?;
    Ok(text.unwrap_or_default())
}
