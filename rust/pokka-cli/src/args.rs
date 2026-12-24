//! Pure-std argument parser for `pokka-cli`.

use std::path::PathBuf;

pub const KNOWN_LANGUAGES: &[&str] = &[
    "en", "es", "fr", "de", "it", "pt", "ru", "ar", "zh", "ja", "ko", "hi", "cs", "uk", "fa",
    "tr", "id", "pl", "nl", "vi", "yue", "sv", "ur", "th", "bn",
];

pub const USAGE: &str = "\
pokka-cli — pure-Rust local text-to-speech

USAGE:
  pokka-cli <bundle_dir> --text <TEXT> [OPTIONS]
  pokka-cli --bundle <DIR> --file <PATH> [OPTIONS]
  echo \"Hello\" | pokka-cli <bundle_dir> [OPTIONS]
  pokka-cli <bundle_dir> <tokens_comma_sep> [LEGACY OPTIONS]
  pokka-cli <bundle_dir> --list-voices

TEXT INPUT:
  -t, --text <TEXT>          Synthesize this text directly (supports --text=<TEXT>)
  -f, --file <PATH>          Read UTF-8 text from file ('-' means stdin)
  (stdin)                    Piped stdin is used when no text/token input is given

LANGUAGE & VOICE:
  -l, --lang <CODE>          Language code or 'auto' (default: auto)
      --variety <VAR>        Accent/dialect, e.g. en-US, en-GB, en-AU
  -v, --voice <ID_OR_PATH>   Preset ID, language/variety alias, .safetensors voice,
                             or .wav reference clip for zero-shot cloning
      --max-ref-seconds <F>  Max reference seconds for .wav cloning (default: 5.0)
      --ja-dict <DIR>        Explicit OpenJTalk dictionary directory for Japanese

SYNTHESIS:
      --temp <F>             Sampling temperature (default: 0.25)
      --seed <U64>           Base sampling seed (default: 470; per-chunk seed+index)
      --chunk <N>            Mimi decode chunk frames (default: 4)
      --max-tokens <N>       Per-chunk token budget (default: language dependent)
      --pause <F>            Inter-chunk pause in seconds (default: 0.22)
      --paragraph-pause <F>  Paragraph pause in seconds (default: 0.45)
      --fade-ms <F>          Edge fade in milliseconds (default: 5.0)
      --no-trim              Disable streaming silence trimming
      --runs <N>             Synthesis repetitions (default: 1)
      --q8-flow              Quantize flow net to Q8 on load

BACKEND:
      --backend <NAME>       auto | cpu | wgpu | cuda | metal (default: auto for text, cpu for tokens)
      --gpu                  Alias for --backend auto
      --wgpu                 Require WebGPU
      --cuda                 Require native CUDA
      --metal                Require native Metal

OUTPUT & UTILITY:
  -o, --output, --out <PATH> Output WAV path (default in text mode: out.wav)
      --dump-f32 <PATH>      Also write raw little-endian f32 PCM
      --list-voices          Print bundled voice presets (does not load model weights)
  -h, --help                 Show this help
  -V, --version              Show version

LEGACY TOKEN DEBUG MODE:
  pokka-cli <bundle_dir> <tokens_comma_sep> [--voice ID] [--gpu | --wgpu | --cuda | --metal]
      [--backend NAME] [--q8-flow] [--out PATH] [--noise-f32-file PATH] [--dump-f32 PATH]
      [--runs N] [--chunk N] [--temp F] [--seed N]
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    Auto,
    Cpu,
    Wgpu,
    Cuda,
    Metal,
}

impl BackendChoice {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "wgpu" => Ok(Self::Wgpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            other => Err(format!(
                "Invalid backend '{other}' (expected auto, cpu, wgpu, cuda, or metal)"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InputSource {
    Tokens(Vec<u32>),
    Text(String),
    File(PathBuf),
    Stdin,
    ListVoices,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CliArgs {
    pub bundle_dir: PathBuf,
    pub input: InputSource,
    pub lang: String,
    pub variety: Option<String>,
    pub voice: Option<String>,
    pub max_ref_seconds: f32,
    pub ja_dict: Option<PathBuf>,
    pub temp: f32,
    pub seed: u64,
    pub chunk_frames: usize,
    pub max_tokens: Option<usize>,
    pub pause_seconds: f32,
    pub paragraph_pause_seconds: f32,
    pub fade_ms: f32,
    pub trim_silence: bool,
    pub runs: usize,
    pub q8_flow: bool,
    pub backend: BackendChoice,
    pub output: Option<PathBuf>,
    pub noise_f32_file: Option<PathBuf>,
    pub dump_f32: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Parsed {
    Help,
    Version,
    Args(Box<CliArgs>),
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if arg.starts_with('-') && arg != "-" && arg != "--" {
        if let Some(eq) = arg.find('=') {
            return (&arg[..eq], Some(&arg[eq + 1..]));
        }
    }
    (arg, None)
}

fn take_value(
    args: &[String],
    i: &mut usize,
    inline: Option<&str>,
    flag: &str,
) -> Result<String, String> {
    if let Some(v) = inline {
        *i += 1;
        return Ok(v.to_string());
    }
    if *i + 1 >= args.len() {
        return Err(format!("Missing value for {flag}"));
    }
    let v = args[*i + 1].clone();
    *i += 2;
    Ok(v)
}

fn parse_finite_f32(flag: &str, value: &str) -> Result<f32, String> {
    let parsed = value.trim().parse::<f32>().map_err(|_| {
        format!("Invalid value for {flag}: '{value}' (expected a number)")
    })?;
    if !parsed.is_finite() {
        return Err(format!(
            "Invalid value for {flag}: '{value}' (must be finite)"
        ));
    }
    Ok(parsed)
}

fn parse_nonnegative_f32(flag: &str, value: &str) -> Result<f32, String> {
    let parsed = parse_finite_f32(flag, value)?;
    if parsed < 0.0 {
        return Err(format!("{flag} must be >= 0 (got {parsed})"));
    }
    Ok(parsed)
}

fn parse_positive_f32(flag: &str, value: &str) -> Result<f32, String> {
    let parsed = parse_finite_f32(flag, value)?;
    if parsed <= 0.0 {
        return Err(format!("{flag} must be > 0 (got {parsed})"));
    }
    Ok(parsed)
}

fn parse_usize(flag: &str, value: &str) -> Result<usize, String> {
    value.trim().parse::<usize>().map_err(|_| {
        format!("Invalid value for {flag}: '{value}' (expected a non-negative integer)")
    })
}

fn parse_positive_usize(flag: &str, value: &str) -> Result<usize, String> {
    let parsed = parse_usize(flag, value)?;
    if parsed == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(parsed)
}

fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
    value
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("Invalid value for {flag}: '{value}' (expected an unsigned integer)"))
}

fn parse_tokens(value: &str) -> Result<Vec<u32>, String> {
    let mut tokens = Vec::new();
    for part in value.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id = trimmed
            .parse::<u32>()
            .map_err(|_| format!("Invalid token id '{trimmed}' in positional token list"))?;
        tokens.push(id);
    }
    Ok(tokens)
}

/// Parse CLI arguments (excluding `argv[0]`).
///
/// `stdin_piped` controls whether missing text/token input may be read from stdin.
pub fn parse_args(args: &[String], stdin_piped: bool) -> Result<Parsed, String> {
    let mut bundle_dir: Option<PathBuf> = None;
    let mut text: Option<String> = None;
    let mut file: Option<PathBuf> = None;
    let mut lang: Option<String> = None;
    let mut variety: Option<String> = None;
    let mut voice: Option<String> = None;
    let mut max_ref_seconds = 5.0f32;
    let mut ja_dict: Option<PathBuf> = None;
    let mut temp = 0.25f32;
    let mut seed = 470u64;
    let mut chunk_frames = 4usize;
    let mut max_tokens: Option<usize> = None;
    let mut pause_seconds = 0.22f32;
    let mut paragraph_pause_seconds = 0.45f32;
    let mut fade_ms = 5.0f32;
    let mut trim_silence = true;
    let mut runs = 1usize;
    let mut q8_flow = false;
    let mut backend: Option<BackendChoice> = None;
    let mut output: Option<PathBuf> = None;
    let mut noise_f32_file: Option<PathBuf> = None;
    let mut dump_f32: Option<PathBuf> = None;
    let mut list_voices = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            positionals.extend(args[i + 1..].iter().cloned());
            break;
        }
        if arg == "-h" || arg == "--help" {
            return Ok(Parsed::Help);
        }
        if arg == "-V" || arg == "--version" {
            return Ok(Parsed::Version);
        }
        let (flag, inline_val) = split_flag(arg);
        match flag {
            "-b" | "--bundle" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                bundle_dir = Some(PathBuf::from(val));
            }
            "-t" | "--text" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                text = Some(val);
            }
            "-f" | "--file" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                file = Some(PathBuf::from(val));
            }
            "-l" | "--lang" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                lang = Some(val);
            }
            "--variety" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                variety = Some(val);
            }
            "-v" | "--voice" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                voice = Some(val);
            }
            "--max-ref-seconds" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                max_ref_seconds = parse_positive_f32(flag, &val)?;
            }
            "--ja-dict" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                ja_dict = Some(PathBuf::from(val));
            }
            "--temp" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                temp = parse_nonnegative_f32(flag, &val)?;
            }
            "--seed" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                seed = parse_u64(flag, &val)?;
            }
            "--chunk" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                chunk_frames = parse_positive_usize(flag, &val)?;
            }
            "--max-tokens" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                max_tokens = Some(parse_positive_usize(flag, &val)?);
            }
            "--pause" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                pause_seconds = parse_nonnegative_f32(flag, &val)?;
            }
            "--paragraph-pause" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                paragraph_pause_seconds = parse_nonnegative_f32(flag, &val)?;
            }
            "--fade-ms" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                fade_ms = parse_nonnegative_f32(flag, &val)?;
            }
            "--no-trim" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                trim_silence = false;
                i += 1;
            }
            "--runs" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                runs = parse_positive_usize(flag, &val)?;
            }
            "--q8-flow" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                q8_flow = true;
                i += 1;
            }
            "--backend" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                backend = Some(BackendChoice::parse(&val)?);
            }
            "--gpu" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                backend = Some(BackendChoice::Auto);
                i += 1;
            }
            "--wgpu" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                backend = Some(BackendChoice::Wgpu);
                i += 1;
            }
            "--cuda" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                backend = Some(BackendChoice::Cuda);
                i += 1;
            }
            "--metal" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                backend = Some(BackendChoice::Metal);
                i += 1;
            }
            "-o" | "--output" | "--out" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                output = Some(PathBuf::from(val));
            }
            "--noise-f32-file" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                noise_f32_file = Some(PathBuf::from(val));
            }
            "--dump-f32" => {
                let val = take_value(args, &mut i, inline_val, flag)?;
                dump_f32 = Some(PathBuf::from(val));
            }
            "--list-voices" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not take a value"));
                }
                list_voices = true;
                i += 1;
            }
            _ => {
                if arg.starts_with('-') && arg != "-" {
                    return Err(format!("Unknown flag: {flag}"));
                }
                positionals.push(arg.clone());
                i += 1;
            }
        }
    }

    let mut pos_iter = positionals.into_iter();
    if bundle_dir.is_none() {
        if let Some(p) = pos_iter.next() {
            bundle_dir = Some(PathBuf::from(p));
        }
    }
    let token_positional = pos_iter.next();
    if let Some(extra) = pos_iter.next() {
        return Err(format!("Unexpected extra positional argument: {extra}"));
    }

    if text.is_some() && file.is_some() {
        return Err("--text and --file are mutually exclusive".into());
    }
    if token_positional.is_some() && (text.is_some() || file.is_some()) {
        return Err("Positional token list cannot be combined with --text or --file".into());
    }
    if list_voices && (text.is_some() || file.is_some() || token_positional.is_some()) {
        return Err("--list-voices cannot be combined with text or token input".into());
    }

    let input = if list_voices {
        InputSource::ListVoices
    } else if let Some(t) = text {
        InputSource::Text(t)
    } else if let Some(f) = file {
        if f.to_str() == Some("-") {
            InputSource::Stdin
        } else {
            InputSource::File(f)
        }
    } else if let Some(tok_str) = token_positional {
        InputSource::Tokens(parse_tokens(&tok_str)?)
    } else if stdin_piped {
        InputSource::Stdin
    } else {
        return Err(format!(
            "No input text provided. Use --text <TEXT>, --file <PATH>, pipe text on stdin, or pass positional tokens.\n\n{USAGE}"
        ));
    };

    let bundle_dir = bundle_dir.ok_or_else(|| {
        format!("Missing bundle directory. Pass <bundle_dir> or --bundle <DIR>.\n\n{USAGE}")
    })?;
    if bundle_dir.as_os_str().is_empty() {
        return Err("Bundle directory must not be empty".into());
    }

    let lang = lang
        .unwrap_or_else(|| "auto".to_string())
        .trim()
        .to_ascii_lowercase();
    if lang.is_empty() {
        return Err("--lang must not be empty".into());
    }
    if lang != "auto" && !KNOWN_LANGUAGES.contains(&lang.as_str()) {
        return Err(format!(
            "Unknown language code '{lang}'. Supported: auto, {}",
            KNOWN_LANGUAGES.join(", ")
        ));
    }

    let variety = match variety {
        Some(v) => {
            let trimmed = v.trim().to_string();
            if trimmed.is_empty() {
                return Err("--variety must not be empty".into());
            }
            Some(trimmed)
        }
        None => None,
    };

    let voice = match voice {
        Some(v) => {
            if v.trim().is_empty() {
                return Err("--voice must not be empty".into());
            }
            Some(v)
        }
        None => None,
    };

    let backend = backend.unwrap_or(if matches!(&input, InputSource::Tokens(_)) {
        BackendChoice::Cpu
    } else {
        BackendChoice::Auto
    });

    Ok(Parsed::Args(Box::new(CliArgs {
        bundle_dir,
        input,
        lang,
        variety,
        voice,
        max_ref_seconds,
        ja_dict,
        temp,
        seed,
        chunk_frames,
        max_tokens,
        pause_seconds,
        paragraph_pause_seconds,
        fade_ms,
        trim_silence,
        runs,
        q8_flow,
        backend,
        output,
        noise_f32_file,
        dump_f32,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(argv: &[&str]) -> Result<Parsed, String> {
        let args: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse_args(&args, false)
    }

    fn args(argv: &[&str]) -> CliArgs {
        match parse(argv).unwrap() {
            Parsed::Args(a) => *a,
            other => panic!("expected args, got {other:?}"),
        }
    }

    #[test]
    fn text_mode_defaults_and_positional_bundle() {
        let a = args(&["weights/pokka-q8", "--text", "Hello world"]);
        assert_eq!(a.bundle_dir, PathBuf::from("weights/pokka-q8"));
        assert_eq!(a.input, InputSource::Text("Hello world".into()));
        assert_eq!(a.lang, "auto");
        assert_eq!(a.backend, BackendChoice::Auto);
        assert_eq!(a.output, None);
        assert_eq!(a.temp, 0.25);
        assert_eq!(a.seed, 470);
        assert_eq!(a.chunk_frames, 4);
        assert_eq!(a.runs, 1);
        assert!(a.trim_silence);
        assert_eq!(a.pause_seconds, 0.22);
        assert_eq!(a.paragraph_pause_seconds, 0.45);
        assert_eq!(a.fade_ms, 5.0);
        assert_eq!(a.max_ref_seconds, 5.0);
        assert!(!a.q8_flow);
        assert_eq!(a.max_tokens, None);
        assert_eq!(a.variety, None);
        assert_eq!(a.voice, None);
    }

    #[test]
    fn text_mode_bundle_flag_and_equals_syntax() {
        let a = args(&["--bundle=weights/pokka-q8", "--text=Hello there", "-l", "en"]);
        assert_eq!(a.bundle_dir, PathBuf::from("weights/pokka-q8"));
        assert_eq!(a.input, InputSource::Text("Hello there".into()));
        assert_eq!(a.lang, "en");
        assert_eq!(a.backend, BackendChoice::Auto);
    }

    #[test]
    fn file_and_stdin_modes() {
        let a = args(&["weights/pokka-q8", "--file", "input.txt"]);
        assert_eq!(a.input, InputSource::File(PathBuf::from("input.txt")));
        let a = args(&["weights/pokka-q8", "-f", "input.txt"]);
        assert_eq!(a.input, InputSource::File(PathBuf::from("input.txt")));
        let a = args(&["weights/pokka-q8", "-f", "-"]);
        assert_eq!(a.input, InputSource::Stdin);

        let argv: Vec<String> = vec!["weights/pokka-q8".into()];
        match parse_args(&argv, true).unwrap() {
            Parsed::Args(a) => assert_eq!(a.input, InputSource::Stdin),
            other => panic!("unexpected {other:?}"),
        }
        // --list-voices must not be turned into stdin input.
        let argv: Vec<String> = vec!["weights/pokka-q8".into(), "--list-voices".into()];
        match parse_args(&argv, true).unwrap() {
            Parsed::Args(a) => assert_eq!(a.input, InputSource::ListVoices),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn synthesis_flags_parse() {
        let a = args(&[
            "weights/pokka-q8",
            "--text",
            "bonjour",
            "--lang",
            "fr",
            "--variety",
            "fr-FR",
            "--voice",
            "fr",
            "--ja-dict",
            "weights/japanese",
            "--backend",
            "wgpu",
            "--output",
            "out/fr.wav",
            "--dump-f32",
            "out/fr.f32",
            "--temp",
            "0.5",
            "--seed",
            "42",
            "--chunk",
            "8",
            "--max-tokens",
            "120",
            "--pause",
            "0.1",
            "--paragraph-pause",
            "0.3",
            "--fade-ms",
            "2.5",
            "--no-trim",
            "--runs",
            "2",
            "--q8-flow",
            "--max-ref-seconds",
            "3.5",
        ]);
        assert_eq!(a.lang, "fr");
        assert_eq!(a.variety.as_deref(), Some("fr-FR"));
        assert_eq!(a.voice.as_deref(), Some("fr"));
        assert_eq!(a.ja_dict, Some(PathBuf::from("weights/japanese")));
        assert_eq!(a.backend, BackendChoice::Wgpu);
        assert_eq!(a.output, Some(PathBuf::from("out/fr.wav")));
        assert_eq!(a.dump_f32, Some(PathBuf::from("out/fr.f32")));
        assert_eq!(a.temp, 0.5);
        assert_eq!(a.seed, 42);
        assert_eq!(a.chunk_frames, 8);
        assert_eq!(a.max_tokens, Some(120));
        assert_eq!(a.pause_seconds, 0.1);
        assert_eq!(a.paragraph_pause_seconds, 0.3);
        assert_eq!(a.fade_ms, 2.5);
        assert!(!a.trim_silence);
        assert_eq!(a.runs, 2);
        assert!(a.q8_flow);
        assert_eq!(a.max_ref_seconds, 3.5);
    }

    #[test]
    fn output_aliases_and_backend_flags() {
        let a = args(&["weights/pokka-q8", "--text", "hi", "--out", "a.wav", "--gpu"]);
        assert_eq!(a.output, Some(PathBuf::from("a.wav")));
        assert_eq!(a.backend, BackendChoice::Auto);
        let a = args(&["weights/pokka-q8", "--text", "hi", "-o", "b.wav", "--cuda"]);
        assert_eq!(a.output, Some(PathBuf::from("b.wav")));
        assert_eq!(a.backend, BackendChoice::Cuda);
        let a = args(&["weights/pokka-q8", "--text", "hi", "--metal"]);
        assert_eq!(a.backend, BackendChoice::Metal);
        let a = args(&["weights/pokka-q8", "--text", "hi", "--backend", "cpu"]);
        assert_eq!(a.backend, BackendChoice::Cpu);
    }

    #[test]
    fn list_voices_mode() {
        let a = args(&["weights/pokka-q8", "--list-voices"]);
        assert_eq!(a.input, InputSource::ListVoices);
        assert_eq!(a.bundle_dir, PathBuf::from("weights/pokka-q8"));
    }

    #[test]
    fn legacy_token_mode_defaults_to_cpu() {
        let a = args(&[
            "weights/pokka-mini-q8",
            "11968,12089,12033",
            "--voice",
            "en-us-f",
            "--runs",
            "1",
        ]);
        assert_eq!(a.input, InputSource::Tokens(vec![11968, 12089, 12033]));
        assert_eq!(a.voice.as_deref(), Some("en-us-f"));
        assert_eq!(a.backend, BackendChoice::Cpu);
        assert_eq!(a.output, None);
        assert_eq!(a.runs, 1);
        assert_eq!(a.chunk_frames, 4);
        assert_eq!(a.temp, 0.25);
        assert_eq!(a.seed, 470);
    }

    #[test]
    fn legacy_token_flags_and_bundle_flag() {
        let a = args(&[
            "--bundle",
            "weights/pokka-mini-q8",
            "11968, 12089",
            "--gpu",
            "--q8-flow",
            "--out",
            "out.wav",
            "--noise-f32-file",
            "noise.f32",
            "--dump-f32",
            "dump.f32",
            "--temp",
            "0.1",
            "--seed",
            "7",
        ]);
        assert_eq!(a.input, InputSource::Tokens(vec![11968, 12089]));
        assert_eq!(a.backend, BackendChoice::Auto);
        assert!(a.q8_flow);
        assert_eq!(a.output, Some(PathBuf::from("out.wav")));
        assert_eq!(a.noise_f32_file, Some(PathBuf::from("noise.f32")));
        assert_eq!(a.dump_f32, Some(PathBuf::from("dump.f32")));
        assert_eq!(a.temp, 0.1);
        assert_eq!(a.seed, 7);
    }

    #[test]
    fn help_and_version() {
        assert_eq!(parse(&["--help"]).unwrap(), Parsed::Help);
        assert_eq!(parse(&["-h"]).unwrap(), Parsed::Help);
        assert_eq!(parse(&["weights/pokka-q8", "--text", "x", "--help"]).unwrap(), Parsed::Help);
        assert_eq!(parse(&["--version"]).unwrap(), Parsed::Version);
        assert_eq!(parse(&["-V"]).unwrap(), Parsed::Version);
    }

    #[test]
    fn missing_and_invalid_values_error() {
        let cases: &[&[&str]] = &[
            &["weights/pokka-q8", "--text", "hi", "--voice"],
            &["weights/pokka-q8", "--text", "hi", "--temp", "abc"],
            &["weights/pokka-q8", "--text", "hi", "--temp", "-0.1"],
            &["weights/pokka-q8", "--text", "hi", "--temp", "nan"],
            &["weights/pokka-q8", "--text", "hi", "--temp", "inf"],
            &["weights/pokka-q8", "--text", "hi", "--chunk", "0"],
            &["weights/pokka-q8", "--text", "hi", "--chunk", "abc"],
            &["weights/pokka-q8", "--text", "hi", "--runs", "0"],
            &["weights/pokka-q8", "--text", "hi", "--max-tokens", "0"],
            &["weights/pokka-q8", "--text", "hi", "--max-ref-seconds", "0"],
            &["weights/pokka-q8", "--text", "hi", "--max-ref-seconds", "nan"],
            &["weights/pokka-q8", "--text", "hi", "--pause", "-1"],
            &["weights/pokka-q8", "--text", "hi", "--paragraph-pause", "nan"],
            &["weights/pokka-q8", "--text", "hi", "--fade-ms", "-1"],
            &["weights/pokka-q8", "--text", "hi", "--lang", ""],
            &["weights/pokka-q8", "--text", "hi", "--lang", "xx"],
            &["weights/pokka-q8", "--text", "hi", "--variety", " "],
            &["weights/pokka-q8", "--text", "hi", "--voice", " "],
            &["weights/pokka-q8", "--text", "hi", "--backend", "bogus"],
            &["weights/pokka-q8", "--text", "hi", "--backend"],
            &["weights/pokka-q8", "--text", "hi", "--file", "x.txt"],
            &["weights/pokka-q8", "--text", "hi", "11968,12089"],
            &["weights/pokka-q8", "--text", "hi", "--no-trim=1"],
            &["weights/pokka-q8", "--text", "hi", "--unknown-flag"],
            &["weights/pokka-q8", "not,a,number"],
            &["--text", "hi"],
            &["weights/pokka-q8"],
            &["weights/pokka-q8", "--list-voices", "--text", "hi"],
            &["weights/pokka-q8", "--text", "hi", "extra", "positional"],
        ];
        for argv in cases {
            assert!(parse(argv).is_err(), "expected error for {argv:?}");
        }
    }

    #[test]
    fn all_known_languages_accepted() {
        for lang in KNOWN_LANGUAGES {
            let a = args(&["weights/pokka-q8", "--text", "hi", "--lang", lang]);
            assert_eq!(a.lang, *lang);
        }
        let a = args(&["weights/pokka-q8", "--text", "hi", "--lang", "EN"]);
        assert_eq!(a.lang, "en");
    }
}
