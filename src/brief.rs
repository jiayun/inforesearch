use anyhow::Result;
use std::path::Path;

#[derive(Debug)]
pub struct Brief {
    pub topic: String,
    pub angle: Option<String>,
    pub output_format: OutputFormat,
    pub constraints: Option<String>,
}

#[derive(Debug, Default)]
pub struct OutputFormat {
    pub length: Option<String>,
    pub tone: Option<String>,
    pub language: Option<String>,
}

impl Brief {
    /// Parse a brief.md file into a Brief struct.
    ///
    /// Expected format:
    /// ```markdown
    /// # Research Brief
    ///
    /// ## Topic
    /// ...
    ///
    /// ## Angle
    /// ...
    ///
    /// ## Output Format
    /// - Length: ...
    /// - Tone: ...
    /// - Language: ...
    ///
    /// ## Constraints
    /// ...
    /// ```
    pub fn load(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("Failed to read brief {}: {e}", path.display()))?;

        let mut topic = String::new();
        let mut angle = None;
        let mut output_format = OutputFormat::default();
        let mut constraints = None;

        let mut current_section = "";
        let mut section_content = String::new();

        for line in content.lines() {
            let trimmed = line.trim();

            if trimmed.starts_with("## ") {
                // Save previous section
                save_section(
                    current_section,
                    &section_content,
                    &mut topic,
                    &mut angle,
                    &mut output_format,
                    &mut constraints,
                );
                current_section = trimmed.trim_start_matches("## ");
                section_content.clear();
            } else if !trimmed.starts_with("# ") {
                if !section_content.is_empty() || !trimmed.is_empty() {
                    section_content.push_str(line);
                    section_content.push('\n');
                }
            }
        }
        // Save last section
        save_section(
            current_section,
            &section_content,
            &mut topic,
            &mut angle,
            &mut output_format,
            &mut constraints,
        );

        if topic.is_empty() {
            anyhow::bail!("Brief must have a ## Topic section");
        }

        Ok(Brief {
            topic,
            angle,
            output_format,
            constraints,
        })
    }
}

fn save_section(
    section: &str,
    content: &str,
    topic: &mut String,
    angle: &mut Option<String>,
    output_format: &mut OutputFormat,
    constraints: &mut Option<String>,
) {
    let content = content.trim();
    if content.is_empty() {
        return;
    }

    match section.to_lowercase().as_str() {
        "topic" => *topic = content.to_string(),
        "angle" => *angle = Some(content.to_string()),
        "output format" => {
            for line in content.lines() {
                let line = line.trim().trim_start_matches("- ");
                if let Some((key, value)) = line.split_once(':') {
                    let key = key.trim().to_lowercase();
                    let value = value.trim().to_string();
                    match key.as_str() {
                        "length" => output_format.length = Some(value),
                        "tone" => output_format.tone = Some(value),
                        "language" => output_format.language = Some(value),
                        _ => {}
                    }
                }
            }
        }
        "constraints" => *constraints = Some(content.to_string()),
        _ => {}
    }
}
