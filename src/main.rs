mod brief;
mod ollama;
mod tools;
mod types;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use brief::Brief;
use ollama::OllamaClient;
use tools::run_agent_with_tools;
use types::Config;

#[derive(Parser)]
#[command(name = "inforesearch", about = "Autonomous information research agent")]
struct Cli {
    /// Path to the research brief (markdown)
    #[arg(short, long, default_value = "brief.md")]
    brief: PathBuf,

    /// Path to config file
    #[arg(short, long, default_value = "config.toml")]
    config: PathBuf,

    /// Output directory for reports
    #[arg(short, long, default_value = "reports")]
    output: PathBuf,

    /// Confidence threshold (0.0-1.0) to accept claims
    #[arg(long, default_value_t = 0.6)]
    threshold: f64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let config = Config::load(&cli.config)?;
    let brief = Brief::load(&cli.brief)?;
    let client = OllamaClient::new(&config);

    println!("=== inforesearch ===");
    println!("Topic: {}", brief.topic);
    if let Some(angle) = &brief.angle {
        println!("Angle: {angle}");
    }
    println!("Model: {}", config.models.researcher);
    println!();

    // === Phase 1: Research ===
    // Split the brief's angle into sub-questions for focused research
    let sub_questions = extract_sub_questions(&brief);
    let mut all_claims: Vec<types::Claim> = Vec::new();

    for (i, question) in sub_questions.iter().enumerate() {
        println!("--- Phase 1: Research [{}/{}] ---", i + 1, sub_questions.len());
        println!("  Question: {question}");

        let researcher_system = build_researcher_prompt(&brief, question);
        let research_result = run_agent_with_tools(
            &client,
            &config.models.researcher,
            &researcher_system,
            &format!("Research this specific question: {question}"),
            true,
        )
        .await?;

        println!("  Output: {} chars", research_result.len());
        let claims = parse_claims(&research_result);
        println!("  Extracted {} claims", claims.len());
        all_claims.extend(claims);
    }

    let claims = all_claims;
    println!("\nTotal claims from all rounds: {}", claims.len());

    if claims.is_empty() {
        println!("No structured claims extracted. Skipping verification and synthesis.");
        return Ok(());
    }

    // === Phase 2: Verification ===
    println!("\n--- Phase 2: Verification ---");
    let mut verified_claims = Vec::new();

    for (i, claim) in claims.iter().enumerate() {
        let verifier_system =
            "You are a verification agent. Assess the credibility of a claim.\n\
             \n\
             Respond with ONLY a JSON object:\n\
             {\"confidence\": 0.0-1.0, \"reasoning\": \"why you believe this\"}\n\
             \n\
             Scoring:\n\
             - 0.8-1.0: Multiple reliable sources confirm\n\
             - 0.6-0.8: Likely true, some evidence\n\
             - 0.4-0.6: Uncertain, limited evidence\n\
             - 0.0-0.4: Likely false or unverifiable";

        let verify_prompt = format!(
            "Verify this claim:\nClaim: {}\nSource: {}",
            claim.text, claim.source,
        );

        let verification = run_agent_with_tools(
            &client,
            &config.models.verifier,
            verifier_system,
            &verify_prompt,
            true,
        )
        .await?;

        let (confidence, reasoning) = parse_verification(&verification);
        let status = if confidence >= cli.threshold { "KEEP" } else { "DISCARD" };
        println!(
            "  [{}/{}] {status} ({confidence:.2}) — {}",
            i + 1,
            claims.len(),
            claim.summary
        );

        if confidence >= cli.threshold {
            verified_claims.push(types::VerifiedClaim {
                claim: claim.clone(),
                confidence,
                reasoning,
            });
        }
    }

    println!(
        "\n{}/{} claims passed (threshold: {})",
        verified_claims.len(),
        claims.len(),
        cli.threshold
    );

    // === Phase 3: Synthesis ===
    println!("\n--- Phase 3: Synthesis ---");
    let claims_text = verified_claims
        .iter()
        .map(|vc| {
            format!(
                "- {} (confidence: {:.2}, source: {})",
                vc.claim.text, vc.confidence, vc.claim.source
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let report = synthesize(&client, &config, &brief, &claims_text).await?;
    save_report(&cli.output, &brief.topic, &report)?;

    // === Log ===
    let avg_confidence = if verified_claims.is_empty() {
        0.0
    } else {
        verified_claims.iter().map(|vc| vc.confidence).sum::<f64>() / verified_claims.len() as f64
    };
    println!("\n=== Done ===");
    println!("Claims: {} verified / {} total", verified_claims.len(), claims.len());
    println!("Avg confidence: {avg_confidence:.2}");

    Ok(())
}

/// Extract sub-questions from the brief for focused, multi-round research.
/// If the angle contains numbered items or bullet points, split them.
/// Otherwise, use the topic as a single question.
fn extract_sub_questions(brief: &Brief) -> Vec<String> {
    if let Some(angle) = &brief.angle {
        let lines: Vec<&str> = angle
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();

        // Check if angle has numbered items (1. 2. 3.) or bullet points
        let sub_qs: Vec<String> = lines
            .iter()
            .filter_map(|line| {
                let stripped = line
                    .trim_start_matches(|c: char| c.is_numeric() || c == '.' || c == '-' || c == '*' || c == ' ');
                if stripped.len() < line.len() && !stripped.is_empty() {
                    Some(format!("{} — {stripped}", brief.topic))
                } else {
                    None
                }
            })
            .collect();

        if sub_qs.len() >= 2 {
            return sub_qs;
        }

        // Single angle — treat as one focused question
        return vec![format!("{} — {angle}", brief.topic)];
    }

    vec![brief.topic.clone()]
}

fn build_researcher_prompt(brief: &Brief, question: &str) -> String {
    format!(
        "You are a thorough research agent. Your goal is to deeply investigate ONE specific question.\n\
         \n\
         ## Research strategy\n\
         1. Start with web_search to find relevant sources and context.\n\
         2. If the topic involves a GitHub repo, use github_tree to explore its file structure.\n\
         3. Read key source files (not just README) using web_fetch with raw.githubusercontent.com URLs.\n\
         4. Look for: architecture, implementation patterns, configuration, and limitations.\n\
         5. Search for external articles, comparisons, and discussions about the topic.\n\
         6. Gather evidence from at least 3 different sources.\n\
         \n\
         ## Current question\n\
         {question}\n\
         \n\
         {constraints}\n\
         \n\
         ## Output format\n\
         After gathering information, respond with ONLY a JSON array of claims.\n\
         Each claim must include specific technical details, not vague summaries.\n\
         \n\
         IMPORTANT: The \"source\" field MUST be the exact full URL you found the information from \
         (e.g. \"https://docs.example.com/guide/memory-architecture\"), NOT just a domain name. \
         If you used web_fetch to read a page, use that exact URL.\n\
         \n\
         ```json\n\
         [\n\
           {{\"text\": \"detailed factual claim with specifics\", \"source\": \"https://full-url/path/to/page\", \"summary\": \"one-line summary\"}}\n\
         ]\n\
         ```",
        constraints = brief.constraints.as_deref().map(|c| format!("Constraints: {c}")).unwrap_or_default(),
    )
}

async fn synthesize(
    client: &OllamaClient,
    config: &Config,
    brief: &Brief,
    findings: &str,
) -> Result<String> {
    let system = format!(
        "You are an analytical report writer. Synthesize verified findings into an insightful report.\n\
         \n\
         ## Format\n\
         - Length: {length}\n\
         - Tone: {tone}\n\
         - Language: {language}\n\
         {angle}\n\
         \n\
         ## Writing guidelines\n\
         1. **Critical analysis required**: Do not just summarize — include a section on limitations, \
         risks, open questions, or trade-offs. Every technology has weaknesses; identify them.\n\
         2. **Deep comparisons**: When multiple solutions, products, or approaches appear in the findings, \
         provide structured comparisons (tables or side-by-side analysis) with clear differentiation, \
         not just individual descriptions.\n\
         3. **Source citations**: Include full URLs as clickable markdown links: [title](https://full-url/path). \
         Use the exact URLs from the findings — do not shorten or paraphrase them.\n\
         4. Be concise and direct. Lead with insights, not background.",
        length = brief.output_format.length.as_deref().unwrap_or("detailed"),
        tone = brief.output_format.tone.as_deref().unwrap_or("casual"),
        language = brief.output_format.language.as_deref().unwrap_or("English"),
        angle = brief.angle.as_deref().map(|a| format!("- Focus: {a}")).unwrap_or_default(),
    );

    let prompt = format!("Write a report on: {}\n\nVerified findings:\n{findings}", brief.topic);

    run_agent_with_tools(client, &config.models.summarizer, &system, &prompt, false).await
}

fn save_report(output_dir: &PathBuf, topic: &str, report: &str) -> Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let timestamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
    let safe_topic: String = topic
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(50)
        .collect();
    let path = output_dir.join(format!("{timestamp}_{safe_topic}.md"));
    std::fs::write(&path, report)?;
    println!("Report: {}", path.display());
    Ok(())
}

fn parse_claims(text: &str) -> Vec<types::Claim> {
    if let Some(json_str) = extract_json_array(text) {
        serde_json::from_str::<Vec<types::Claim>>(&json_str).unwrap_or_default()
    } else {
        Vec::new()
    }
}

fn extract_json_array(text: &str) -> Option<String> {
    let text = text.trim();
    // Strip markdown code fences
    let text = if let Some(rest) = text.split("```json").nth(1) {
        rest.split("```").next().unwrap_or(text)
    } else if let Some(rest) = text.split("```").nth(1) {
        rest.split("```").next().unwrap_or(text)
    } else {
        text
    };

    let start = text.find('[')?;
    let mut depth = 0;
    for (i, ch) in text[start..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..start + i + 1].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_verification(text: &str) -> (f64, String) {
    if let Some(json_str) = extract_json_object(text) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&json_str) {
            let confidence = v["confidence"].as_f64().unwrap_or(0.5);
            let reasoning = v["reasoning"].as_str().unwrap_or("").to_string();
            return (confidence, reasoning);
        }
    }
    (0.5, text.to_string())
}

fn extract_json_object(text: &str) -> Option<String> {
    let text = text.trim();
    let text = if let Some(rest) = text.split("```json").nth(1) {
        rest.split("```").next().unwrap_or(text)
    } else {
        text
    };

    let start = text.find('{')?;
    let mut depth = 0;
    for (i, ch) in text[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..start + i + 1].to_string());
                }
            }
            _ => {}
        }
    }
    None
}
