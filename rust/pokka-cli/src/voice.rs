//! Voice preset resolution, standalone voice tensor loading, WAV cloning,
//! and `--list-voices` table rendering.

use pokka_core::config::VoicesRegistry;
use pokka_core::mimi::MimiEncoder;
use pokka_core::safetensors::SafeTensors;
use pokka_core::PokkaModel;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use crate::audio;

#[derive(Debug, Clone)]
pub struct VoiceLatents {
    pub frames: usize,
    pub data: Vec<f32>,
}

/// Resolve a voice ID / language / variety alias against available preset IDs.
///
/// Matches `pokka/inference/voices.py`: case-insensitive preset ID lookup, then
/// variety/language defaults from `voices.json`.
pub fn resolve_voice_id(
    voice: &str,
    variety: Option<&str>,
    registry: Option<&VoicesRegistry>,
    available_ids: &[String],
) -> Result<String, String> {
    let key = voice.trim().to_ascii_lowercase();
    if key.is_empty() {
        return Err("Voice identifier must not be empty".into());
    }

    let mut by_id: HashMap<String, String> = HashMap::new();
    if let Some(reg) = registry {
        for entry in &reg.voices {
            let id = entry.id.trim();
            if !id.is_empty() {
                by_id
                    .entry(id.to_ascii_lowercase())
                    .or_insert_with(|| id.to_string());
            }
        }
    }
    for id in available_ids {
        by_id
            .entry(id.to_ascii_lowercase())
            .or_insert_with(|| id.clone());
    }

    let mut def_var: HashMap<String, String> = HashMap::new();
    let mut def_lang: HashMap<String, String> = HashMap::new();
    if let Some(reg) = registry {
        for (k, v) in &reg.default_by_variety {
            def_var.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
        for (k, v) in &reg.default_by_lang {
            def_lang.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let accent = variety
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());
    let resolved = if by_id.contains_key(&key) {
        Some(key.clone())
    } else if let Some(acc) = accent.as_deref() {
        if (key == "en" || key == "ar" || key == "pt" || key == acc) && def_var.contains_key(acc) {
            def_var.get(acc).cloned()
        } else {
            def_var
                .get(&key)
                .cloned()
                .or_else(|| def_lang.get(&key).cloned())
        }
    } else {
        def_var
            .get(&key)
            .cloned()
            .or_else(|| def_lang.get(&key).cloned())
    };

    let resolved = resolved.ok_or_else(|| {
        format!(
            "Unknown voice preset '{voice}' (variety={variety:?}). Available voices: {}",
            available_ids.join(", ")
        )
    })?;
    let resolved_lower = resolved.to_ascii_lowercase();
    if let Some(canonical) = by_id.get(&resolved_lower) {
        if let Some(available) = available_ids
            .iter()
            .find(|id| id.eq_ignore_ascii_case(canonical))
        {
            return Ok(available.clone());
        }
        return Err(format!(
            "Voice preset '{canonical}' is listed in voices.json but not loaded from bundle (available: {})",
            available_ids.join(", ")
        ));
    }
    Err(format!(
        "Voice preset '{resolved}' not found (available: {})",
        available_ids.join(", ")
    ))
}

/// Validate and normalize a 2D `[T, 32]` or 3D `[1, T, 32]` voice latent tensor.
pub fn normalize_voice_tensor(
    shape: &[usize],
    data: Vec<f32>,
    source: &Path,
) -> Result<VoiceLatents, String> {
    let frames = if shape.len() == 2 && shape[1] == 32 {
        shape[0]
    } else if shape.len() == 3 && shape[0] == 1 && shape[2] == 32 {
        shape[1]
    } else {
        return Err(format!(
            "Expected voice tensor shape (T, 32) or (1, T, 32), got {shape:?} from {}",
            source.display()
        ));
    };
    if frames == 0 {
        return Err(format!("Voice tensor has zero frames in {}", source.display()));
    }
    let expected = frames
        .checked_mul(32)
        .ok_or_else(|| format!("Voice tensor shape overflow in {}", source.display()))?;
    if data.len() != expected {
        return Err(format!(
            "Voice tensor data length {} does not match shape {shape:?} from {}",
            data.len(),
            source.display()
        ));
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(format!(
            "Voice tensor contains non-finite values in {}",
            source.display()
        ));
    }
    Ok(VoiceLatents { frames, data })
}

fn safetensors_names(path: &Path) -> Result<Vec<String>, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Failed to stat {}: {e}", path.display()))?
        .len();
    if file_len < 8 {
        return Err(format!("Safetensors file too short: {}", path.display()));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("Failed to read safetensors header length from {}: {e}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf);
    if 8u64
        .checked_add(header_len)
        .is_none_or(|end| end > file_len)
    {
        return Err(format!(
            "Invalid safetensors header length in {}",
            path.display()
        ));
    }
    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| format!("Safetensors header too large in {}", path.display()))?;
    let mut header = vec![0u8; header_len_usize];
    file.read_exact(&mut header)
        .map_err(|e| format!("Failed to read safetensors header from {}: {e}", path.display()))?;
    let map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header)
        .map_err(|e| format!("Invalid JSON in safetensors header {}: {e}", path.display()))?;
    Ok(map
        .into_keys()
        .filter(|name| name != "__metadata__")
        .collect())
}

/// Load a standalone `.safetensors` voice file (`voice_latents` or single tensor).
pub fn load_voice_safetensors(path: &Path) -> Result<VoiceLatents, String> {
    let st = SafeTensors::open(path)?;
    let name = if st.contains("voice_latents") {
        "voice_latents".to_string()
    } else {
        let names = safetensors_names(path)?;
        if names.len() != 1 {
            return Err(format!(
                "Expected 'voice_latents' tensor in {} (found {:?})",
                path.display(),
                names
            ));
        }
        names
            .into_iter()
            .next()
            .ok_or_else(|| format!("No tensors found in {}", path.display()))?
    };
    let (shape, data) = st
        .load_f32(&name)
        .map_err(|e| format!("Failed to load tensor '{name}' from {}: {e}", path.display()))?;
    normalize_voice_tensor(&shape, data, path)
}

/// Encode a `.wav` reference clip with the bundle's Mimi encoder (zero-shot cloning).
pub fn clone_voice_from_wav(
    path: &Path,
    bundle_dir: &Path,
    backend_name: &str,
    max_ref_seconds: f32,
) -> Result<VoiceLatents, String> {
    if !max_ref_seconds.is_finite() || max_ref_seconds <= 0.0 {
        return Err("max_ref_seconds must be positive and finite".into());
    }
    let (samples, src_sr) = audio::read_wav_mono_f32(path)?;
    let max_in = ((max_ref_seconds as f64 + 0.25) * src_sr as f64).round() as usize;
    let truncated = if samples.len() > max_in {
        &samples[..max_in]
    } else {
        &samples[..]
    };
    let mut wav24 = audio::resample_to_24k(truncated, src_sr);
    let max_out = (max_ref_seconds as f64 * audio::TARGET_SAMPLE_RATE as f64).round() as usize;
    if wav24.len() > max_out {
        wav24.truncate(max_out);
    }
    if wav24.is_empty() {
        return Err(format!(
            "Reference audio is empty after resampling/trimming: {}",
            path.display()
        ));
    }

    let weights_path = bundle_dir.join("model.safetensors");
    let load_cpu = || -> Result<MimiEncoder, String> {
        MimiEncoder::from_file(&weights_path)
            .map_err(|e| format!("Failed to load Mimi encoder from {}: {e}", weights_path.display()))
    };
    let encoder = match backend_name {
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        "cuda" => match load_cpu()?.with_cuda() {
            Ok(encoder) => encoder,
            Err(e) => {
                eprintln!("Mimi CUDA encoder unavailable ({e}); falling back to CPU encoder");
                load_cpu()?
            }
        },
        #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
        "metal" => match load_cpu()?.with_metal() {
            Ok(encoder) => encoder,
            Err(e) => {
                eprintln!("Mimi Metal encoder unavailable ({e}); falling back to CPU encoder");
                load_cpu()?
            }
        },
        _ => load_cpu()?,
    };

    let t0 = std::time::Instant::now();
    let flat = encoder.encode(&wav24)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if flat.is_empty() || flat.len() % 32 != 0 {
        return Err(format!(
            "Mimi encoder returned unexpected latent length {} for {}",
            flat.len(),
            path.display()
        ));
    }
    if !flat.iter().all(|v| v.is_finite()) {
        return Err(format!(
            "Mimi encoder returned non-finite latents for {}",
            path.display()
        ));
    }
    let frames = flat.len() / 32;
    eprintln!(
        "Mimi encode: {frames} frames ({:.2}s audio, src_sr={src_sr}) in {elapsed_ms:.1} ms",
        frames as f64 * 0.08
    );
    Ok(VoiceLatents { frames, data: flat })
}

/// Resolve CLI `--voice` (or omitted voice in text mode) to actual voice latents.
#[allow(clippy::too_many_arguments)]
pub fn resolve_voice_latents(
    voice_arg: Option<&str>,
    fallback_key: &str,
    variety: Option<&str>,
    model: &PokkaModel,
    bundle_dir: &Path,
    backend_name: &str,
    max_ref_seconds: f32,
) -> Result<VoiceLatents, String> {
    if let Some(v) = voice_arg {
        let path = Path::new(v);
        if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            return match ext.as_str() {
                "wav" => clone_voice_from_wav(path, bundle_dir, backend_name, max_ref_seconds),
                "safetensors" => load_voice_safetensors(path),
                _ => Err(format!(
                    "Unsupported voice file '{}': expected .wav or .safetensors",
                    path.display()
                )),
            };
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "wav" || ext == "safetensors" || path.components().count() > 1 {
            return Err(format!("Voice file not found: {}", path.display()));
        }
    }

    let key = voice_arg.unwrap_or(fallback_key);
    let available: Vec<String> = model.preset_voices.keys().cloned().collect();
    let id = resolve_voice_id(key, variety, model.voices_registry.as_ref(), &available)?;
    if let Some((frames, latents)) = model.preset_voices.get(&id) {
        return Ok(VoiceLatents {
            frames: *frames,
            data: latents.clone(),
        });
    }
    for (preset_id, (frames, latents)) in &model.preset_voices {
        if preset_id.eq_ignore_ascii_case(&id) {
            return Ok(VoiceLatents {
                frames: *frames,
                data: latents.clone(),
            });
        }
    }
    Err(format!(
        "Resolved voice '{id}' is not available in bundle (available: {})",
        available.join(", ")
    ))
}

struct VoiceRow {
    id: String,
    lang: String,
    variety: String,
    name: String,
}

fn pad_column(value: &str, width: usize) -> String {
    let len = value.chars().count();
    if len >= width {
        value.to_string()
    } else {
        format!("{}{}", value, " ".repeat(width - len))
    }
}

/// Build the formatted `--list-voices` table reading only `config.json` and `voices/voices.json`.
pub fn list_voices_table(bundle_dir: &Path) -> Result<String, String> {
    let cfg_path = bundle_dir.join("config.json");
    let cfg_str = std::fs::read_to_string(&cfg_path)
        .map_err(|e| format!("Failed to read {}: {e}", cfg_path.display()))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_str)
        .map_err(|e| format!("Invalid JSON in {}: {e}", cfg_path.display()))?;
    let voices_dir_name = cfg
        .get("voices_dir")
        .and_then(|v| v.as_str())
        .unwrap_or("voices");
    let voices_dir = bundle_dir.join(voices_dir_name);
    let reg_path = voices_dir.join("voices.json");

    let mut rows: Vec<VoiceRow> = Vec::new();
    if reg_path.is_file() {
        let reg_str = std::fs::read_to_string(&reg_path)
            .map_err(|e| format!("Failed to read {}: {e}", reg_path.display()))?;
        let reg: serde_json::Value = serde_json::from_str(&reg_str)
            .map_err(|e| format!("Invalid JSON in {}: {e}", reg_path.display()))?;
        if let Some(entries) = reg.get("voices").and_then(|v| v.as_array()) {
            for entry in entries {
                let id = entry.get("id").and_then(|v| v.as_str()).unwrap_or("");
                if id.is_empty() {
                    continue;
                }
                let lang = entry.get("lang").and_then(|v| v.as_str()).unwrap_or("");
                let variety = entry.get("variety").and_then(|v| v.as_str()).unwrap_or("");
                let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("");
                rows.push(VoiceRow {
                    id: id.to_string(),
                    lang: lang.to_string(),
                    variety: variety.to_string(),
                    name: name.to_string(),
                });
            }
        }
    } else {
        let presets_dir = if voices_dir.join("presets").is_dir() {
            voices_dir.join("presets")
        } else {
            voices_dir
        };
        if presets_dir.is_dir() {
            let entries = std::fs::read_dir(&presets_dir)
                .map_err(|e| format!("Failed to read {}: {e}", presets_dir.display()))?;
            let mut stems = Vec::new();
            for entry in entries {
                let entry =
                    entry.map_err(|e| format!("Failed to read {}: {e}", presets_dir.display()))?;
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        stems.push(stem.to_string());
                    }
                }
            }
            stems.sort();
            rows = stems
                .into_iter()
                .map(|id| VoiceRow {
                    id,
                    lang: String::new(),
                    variety: String::new(),
                    name: String::new(),
                })
                .collect();
        }
    }

    let display = |s: &str| -> String {
        if s.is_empty() {
            "-".to_string()
        } else {
            s.to_string()
        }
    };
    let headers = ["ID", "LANG", "VARIETY", "NAME"];
    let mut widths = [
        headers[0].len(),
        headers[1].len(),
        headers[2].len(),
        headers[3].len(),
    ];
    let cells: Vec<[String; 4]> = rows
        .iter()
        .map(|r| {
            [
                display(&r.id),
                display(&r.lang),
                display(&r.variety),
                display(&r.name),
            ]
        })
        .collect();
    for row in &cells {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    let mut out = String::new();
    let mut push_line = |cols: [&str; 4]| {
        let line = format!(
            "{}  {}  {}  {}",
            pad_column(cols[0], widths[0]),
            pad_column(cols[1], widths[1]),
            pad_column(cols[2], widths[2]),
            pad_column(cols[3], widths[3])
        );
        out.push_str(line.trim_end());
        out.push('\n');
    };
    push_line(headers);
    for row in &cells {
        push_line([&row[0], &row[1], &row[2], &row[3]]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pokka_core::config::VoiceEntry;
    use std::path::PathBuf;

    fn registry() -> VoicesRegistry {
        let mut default_by_lang = HashMap::new();
        default_by_lang.insert("en".to_string(), "en-us-f".to_string());
        default_by_lang.insert("fr".to_string(), "fr".to_string());
        let mut default_by_variety = HashMap::new();
        default_by_variety.insert("en-US".to_string(), "en-us-f".to_string());
        default_by_variety.insert("en-GB".to_string(), "en-gb-m".to_string());
        let voices = vec![
            VoiceEntry {
                id: "en-us-f".into(),
                name: Some("English (US) Female".into()),
                lang: Some("en".into()),
                variety: Some("en-US".into()),
                file: None,
            },
            VoiceEntry {
                id: "en-gb-m".into(),
                name: Some("English (UK) Male".into()),
                lang: Some("en".into()),
                variety: Some("en-GB".into()),
                file: None,
            },
            VoiceEntry {
                id: "fr".into(),
                name: Some("French".into()),
                lang: Some("fr".into()),
                variety: Some("".into()),
                file: None,
            },
        ];
        VoicesRegistry {
            default_by_lang,
            default_by_variety,
            voices,
        }
    }

    fn available() -> Vec<String> {
        vec!["en-us-f".into(), "en-gb-m".into(), "fr".into()]
    }

    #[test]
    fn case_insensitive_voice_id() {
        let reg = registry();
        assert_eq!(
            resolve_voice_id("EN-US-F", None, Some(&reg), &available()).unwrap(),
            "en-us-f"
        );
        assert_eq!(
            resolve_voice_id("En-Gb-M", None, Some(&reg), &available()).unwrap(),
            "en-gb-m"
        );
    }

    #[test]
    fn variety_default_resolution() {
        let reg = registry();
        assert_eq!(
            resolve_voice_id("en", Some("en-GB"), Some(&reg), &available()).unwrap(),
            "en-gb-m"
        );
        assert_eq!(
            resolve_voice_id("en", Some("en-us"), Some(&reg), &available()).unwrap(),
            "en-us-f"
        );
        // Variety code as alias.
        assert_eq!(
            resolve_voice_id("en-gb", None, Some(&reg), &available()).unwrap(),
            "en-gb-m"
        );
    }

    #[test]
    fn lang_default_resolution() {
        let reg = registry();
        assert_eq!(
            resolve_voice_id("fr", None, Some(&reg), &available()).unwrap(),
            "fr"
        );
        assert_eq!(
            resolve_voice_id("en", None, Some(&reg), &available()).unwrap(),
            "en-us-f"
        );
        // Non en/ar/pt language ignores unrelated variety.
        assert_eq!(
            resolve_voice_id("fr", Some("en-GB"), Some(&reg), &available()).unwrap(),
            "fr"
        );
    }

    #[test]
    fn unknown_voice_and_missing_preset_error() {
        let reg = registry();
        assert!(resolve_voice_id("de", None, Some(&reg), &available()).is_err());
        assert!(resolve_voice_id("nope", Some("en-GB"), Some(&reg), &available()).is_err());
        assert!(resolve_voice_id("en-us-f", None, Some(&reg), &["fr".into()]).is_err());
        assert!(resolve_voice_id("", None, Some(&reg), &available()).is_err());
    }

    #[test]
    fn voice_tensor_shape_validation() {
        let src = PathBuf::from("voice.safetensors");
        let data = vec![0.1f32; 2 * 32];
        let v = normalize_voice_tensor(&[2, 32], data.clone(), &src).unwrap();
        assert_eq!(v.frames, 2);
        assert_eq!(v.data.len(), 64);
        let v = normalize_voice_tensor(&[1, 2, 32], data.clone(), &src).unwrap();
        assert_eq!(v.frames, 2);
        assert!(normalize_voice_tensor(&[2, 16], data.clone(), &src).is_err());
        assert!(normalize_voice_tensor(&[2, 2, 32], data.clone(), &src).is_err());
        assert!(normalize_voice_tensor(&[2, 32], vec![0.0; 10], &src).is_err());
        assert!(normalize_voice_tensor(&[0, 32], Vec::new(), &src).is_err());
        assert!(normalize_voice_tensor(&[2, 32], vec![f32::NAN; 64], &src).is_err());
    }
}
