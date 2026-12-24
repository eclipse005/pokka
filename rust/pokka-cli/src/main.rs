mod args;
mod audio;
mod voice;

use args::{BackendChoice, CliArgs, InputSource, Parsed};
use pokka_core::frontend::{apply_fade_in, detect_language};
use pokka_core::{GenParams, GenStats, PokkaFrontend, PokkaModel, StreamSilenceTrimmer};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SAMPLE_RATE: f64 = 24000.0;

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let stdin_piped = !std::io::stdin().is_terminal();
    if let Err(err) = run(&raw_args, stdin_piped) {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

fn run(raw_args: &[String], stdin_piped: bool) -> Result<(), String> {
    let cli = match args::parse_args(raw_args, stdin_piped)? {
        Parsed::Help => {
            print!("{}", args::USAGE);
            return Ok(());
        }
        Parsed::Version => {
            println!("pokka-cli {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Parsed::Args(cli) => *cli,
    };

    match &cli.input {
        InputSource::ListVoices => {
            let table = voice::list_voices_table(&cli.bundle_dir)?;
            print!("{table}");
            Ok(())
        }
        InputSource::Tokens(tokens) => run_tokens(&cli, tokens),
        InputSource::Text(_) | InputSource::File(_) | InputSource::Stdin => run_text(&cli),
    }
}

fn clean_text_input(text: String) -> String {
    let mut out = text;
    if let Some(rest) = out.strip_prefix('\u{feff}') {
        out = rest.to_string();
    }
    if let Some(rest) = out.strip_suffix('\u{feff}') {
        out = rest.to_string();
    }
    out
}

fn read_text_source(input: &InputSource) -> Result<String, String> {
    match input {
        InputSource::Text(text) => Ok(clean_text_input(text.clone())),
        InputSource::File(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed to read text file {}: {e}", path.display()))?;
            Ok(clean_text_input(text))
        }
        InputSource::Stdin => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(|e| format!("Failed to read text from stdin: {e}"))?;
            Ok(clean_text_input(text))
        }
        InputSource::Tokens(_) | InputSource::ListVoices => {
            Err("Internal error: text source expected".into())
        }
    }
}

enum Engine {
    Cpu,
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    Metal(Box<pokka_core::MetalEngine>),
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    Cuda(Box<pokka_core::CudaEngine>),
    #[cfg(feature = "wgpu-gpu")]
    Wgpu(Box<pokka_core::WgpuEngine>),
}

impl Engine {
    fn name(&self) -> &'static str {
        match self {
            Engine::Cpu => "cpu",
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Engine::Metal(_) => "metal",
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Engine::Cuda(_) => "cuda",
            #[cfg(feature = "wgpu-gpu")]
            Engine::Wgpu(_) => "wgpu",
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_tokens(
        &mut self,
        model: &PokkaModel,
        tokens: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise: Option<&[f32]>,
        emit: &mut dyn FnMut(&[f32]),
    ) -> Result<GenStats, String> {
        match self {
            Engine::Cpu => Ok(model.stream_tokens(
                tokens,
                voice_latents,
                voice_frames,
                params,
                noise,
                |pcm| emit(pcm),
            )),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Engine::Metal(engine) => engine.stream_tokens(
                tokens,
                voice_latents,
                voice_frames,
                params,
                noise,
                |pcm| emit(pcm),
            ),
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Engine::Cuda(engine) => engine.stream_tokens(
                tokens,
                voice_latents,
                voice_frames,
                params,
                noise,
                |pcm| emit(pcm),
            ),
            #[cfg(feature = "wgpu-gpu")]
            Engine::Wgpu(engine) => engine.stream_tokens_blocking(
                model,
                tokens,
                voice_latents,
                voice_frames,
                params,
                noise,
                |pcm| emit(pcm),
            ),
        }
    }
}

fn init_engine(choice: BackendChoice, model: &PokkaModel) -> Result<Engine, String> {
    match choice {
        BackendChoice::Cpu => Ok(Engine::Cpu),
        BackendChoice::Auto => {
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            {
                let t = Instant::now();
                match pokka_core::MetalEngine::new(model, 1024) {
                    Ok(engine) => {
                        eprintln!(
                            "Initialized native Metal '{}' in {:.1} ms",
                            engine.device_name(),
                            t.elapsed().as_secs_f64() * 1000.0
                        );
                        return Ok(Engine::Metal(Box::new(engine)));
                    }
                    Err(e) => eprintln!("Native Metal unavailable ({e}), falling back"),
                }
            }
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let t = Instant::now();
                match pokka_core::CudaEngine::new(model, 1024) {
                    Ok(engine) => {
                        eprintln!(
                            "Initialized native CUDA '{}' in {:.1} ms",
                            engine.device_name(),
                            t.elapsed().as_secs_f64() * 1000.0
                        );
                        return Ok(Engine::Cuda(Box::new(engine)));
                    }
                    Err(e) => eprintln!("Native CUDA unavailable ({e}), falling back"),
                }
            }
            #[cfg(feature = "wgpu-gpu")]
            {
                let t = Instant::now();
                match pokka_core::WgpuEngine::hardware(model, 1024) {
                    Ok(engine) => {
                        eprintln!(
                            "Initialized wgpu '{}' in {:.1} ms",
                            engine.adapter_name,
                            t.elapsed().as_secs_f64() * 1000.0
                        );
                        return Ok(Engine::Wgpu(Box::new(engine)));
                    }
                    Err(e) => eprintln!("Hardware WebGPU unavailable ({e}), falling back to CPU"),
                }
            }
            Ok(Engine::Cpu)
        }
        BackendChoice::Metal => {
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            {
                let t = Instant::now();
                let engine = pokka_core::MetalEngine::new(model, 1024)
                    .map_err(|e| format!("Metal initialization failed: {e}"))?;
                eprintln!(
                    "Initialized native Metal '{}' in {:.1} ms",
                    engine.device_name(),
                    t.elapsed().as_secs_f64() * 1000.0
                );
                Ok(Engine::Metal(Box::new(engine)))
            }
            #[cfg(not(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64")))]
            {
                let _ = model;
                Err("Metal backend is unavailable in this build/platform".into())
            }
        }
        BackendChoice::Cuda => {
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let t = Instant::now();
                let engine = pokka_core::CudaEngine::new(model, 1024)
                    .map_err(|e| format!("CUDA initialization failed: {e}"))?;
                eprintln!(
                    "Initialized native CUDA '{}' in {:.1} ms",
                    engine.device_name(),
                    t.elapsed().as_secs_f64() * 1000.0
                );
                Ok(Engine::Cuda(Box::new(engine)))
            }
            #[cfg(not(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            {
                let _ = model;
                Err("CUDA backend is unavailable in this build/platform".into())
            }
        }
        BackendChoice::Wgpu => {
            #[cfg(feature = "wgpu-gpu")]
            {
                let t = Instant::now();
                let engine = pokka_core::WgpuEngine::new_blocking(model, 1024)
                    .map_err(|e| format!("wgpu initialization failed: {e}"))?;
                eprintln!(
                    "Initialized wgpu '{}' in {:.1} ms",
                    engine.adapter_name,
                    t.elapsed().as_secs_f64() * 1000.0
                );
                Ok(Engine::Wgpu(Box::new(engine)))
            }
            #[cfg(not(feature = "wgpu-gpu"))]
            {
                let _ = model;
                Err("wgpu backend is unavailable in this build (enable feature 'wgpu-gpu')".into())
            }
        }
    }
}

fn load_model(bundle_dir: &Path, q8_flow: bool) -> Result<PokkaModel, String> {
    let t0 = Instant::now();
    let model = PokkaModel::from_dir(bundle_dir, q8_flow)
        .map_err(|e| format!("Failed to load model from {}: {e}", bundle_dir.display()))?;
    eprintln!(
        "Loaded {} (q8_flow={}) in {:.1} ms",
        bundle_dir.display(),
        q8_flow,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(model)
}

fn write_outputs(output: Option<&Path>, dump_f32: Option<&Path>, wav: &[f32]) -> Result<(), String> {
    if let Some(path) = output {
        audio::write_wav_f32_pcm16(path, wav, audio::TARGET_SAMPLE_RATE)?;
        eprintln!("Wrote {}", path.display());
    }
    if let Some(path) = dump_f32 {
        audio::write_f32_dump(path, wav)?;
    }
    Ok(())
}

fn run_tokens(cli: &CliArgs, tokens: &[u32]) -> Result<(), String> {
    let model = load_model(&cli.bundle_dir, cli.q8_flow)?;
    let mut engine = init_engine(cli.backend, &model)?;
    let voice_id = cli.voice.as_deref().unwrap_or("en-us-f");
    let voice = voice::resolve_voice_latents(
        Some(voice_id),
        "en-us-f",
        cli.variety.as_deref(),
        &model,
        &cli.bundle_dir,
        engine.name(),
        cli.max_ref_seconds,
    )?;

    let noise_vec: Option<Vec<f32>> = match &cli.noise_f32_file {
        Some(path) => {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("Failed to read noise file {}: {e}", path.display()))?;
            if bytes.len() % 4 != 0 {
                return Err(format!(
                    "Noise file {} size is not a multiple of 4 bytes",
                    path.display()
                ));
            }
            Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect(),
            )
        }
        None => None,
    };

    let params = GenParams {
        temp: cli.temp,
        seed: cli.seed,
        chunk_frames: cli.chunk_frames,
        ..GenParams::default()
    };

    let mut last_wav = Vec::new();
    for r in 0..cli.runs {
        let mut wav = Vec::new();
        let st = engine.stream_tokens(
            &model,
            tokens,
            &voice.data,
            voice.frames,
            &params,
            noise_vec.as_deref(),
            &mut |pcm| wav.extend_from_slice(pcm),
        )?;
        let audio_s = wav.len() as f64 / SAMPLE_RATE;
        let xrt = if st.total_ms > 0.0 {
            audio_s / (st.total_ms / 1000.0)
        } else {
            0.0
        };
        println!(
            "run={r} steps={} audio={:.2}s prefill={:.1}ms ttfa={:.1}ms total={:.1}ms speed={:.2}xRT decode={:.2}ms/f vocos={:.2}ms/f",
            st.steps, audio_s, st.prefill_ms, st.ttfa_ms, st.total_ms, xrt, st.decode_ms_per_step, st.vocos_ms_per_step
        );
        last_wav = wav;
    }

    write_outputs(cli.output.as_deref(), cli.dump_f32.as_deref(), &last_wav)
}

#[derive(Default)]
struct AggregateStats {
    steps: usize,
    prefill_ms: f64,
    ttfa_ms: f64,
    decode_weighted: f64,
    vocos_weighted: f64,
}

fn run_text(cli: &CliArgs) -> Result<(), String> {
    let text = read_text_source(&cli.input)?;
    if text.trim().is_empty() {
        return Err(
            "No text to synthesize (input text is empty). Use --text <TEXT>, --file <PATH>, or pipe text on stdin."
                .into(),
        );
    }

    let t_fe = Instant::now();
    let mut frontend = PokkaFrontend::from_bundle_dir(&cli.bundle_dir).map_err(|e| {
        format!(
            "Failed to load frontend from {}: {e}",
            cli.bundle_dir.display()
        )
    })?;
    if let Some(ja_dir) = &cli.ja_dict {
        frontend.set_ja_dict_dir(ja_dir.clone()).map_err(|e| {
            format!(
                "Failed to load Japanese OpenJTalk dictionary from {}: {e}",
                ja_dir.display()
            )
        })?;
    }
    eprintln!(
        "Loaded frontend in {:.1} ms",
        t_fe.elapsed().as_secs_f64() * 1000.0
    );

    let effective_lang = if cli.lang == "auto" {
        detect_language(&text).to_string()
    } else {
        cli.lang.clone()
    };

    if effective_lang == "ja" {
        if let Some(dir) = frontend.ja_dict_dir() {
            eprintln!("Japanese OpenJTalk dictionary: {}", dir.display());
        } else {
            eprintln!(
                "Warning: Japanese OpenJTalk dictionary not found (expected <bundle>/japanese or sibling japanese/); Japanese will use literal fallback"
            );
        }
    }

    let max_tokens = cli
        .max_tokens
        .unwrap_or_else(|| pokka_core::chunking::default_max_tokens(&effective_lang));
    let chunks = frontend.split_text_for_tts(
        &text,
        &effective_lang,
        cli.variety.as_deref(),
        max_tokens,
    );
    let encoded: Vec<(Vec<u32>, bool)> = chunks
        .iter()
        .map(|(chunk_text, paragraph_end)| {
            (
                frontend.encode(&effective_lang, chunk_text, cli.variety.as_deref()),
                *paragraph_end,
            )
        })
        .collect();

    if effective_lang == "ja" {
        if let Some(err) = frontend.ja_dict_load_error() {
            eprintln!("Warning: Japanese OpenJTalk dictionary failed to load: {err}");
        }
    }

    let model = load_model(&cli.bundle_dir, cli.q8_flow)?;
    let mut engine = init_engine(cli.backend, &model)?;
    let voice = voice::resolve_voice_latents(
        cli.voice.as_deref(),
        &effective_lang,
        cli.variety.as_deref(),
        &model,
        &cli.bundle_dir,
        engine.name(),
        cli.max_ref_seconds,
    )?;

    let fade_samples = (cli.fade_ms as f64 * SAMPLE_RATE / 1000.0).round().max(0.0) as usize;
    let pause_samples = (cli.pause_seconds as f64 * SAMPLE_RATE).round().max(0.0) as usize;
    let paragraph_pause_samples = (cli.paragraph_pause_seconds as f64 * SAMPLE_RATE)
        .round()
        .max(0.0) as usize;

    let mut last_wav = Vec::new();
    for r in 0..cli.runs {
        let t_run = Instant::now();
        let mut wav: Vec<f32> = Vec::new();
        let mut agg = AggregateStats::default();

        for (idx, (tokens, paragraph_end)) in encoded.iter().enumerate() {
            let params = GenParams {
                seed: cli.seed.wrapping_add(idx as u64),
                temp: cli.temp,
                chunk_frames: cli.chunk_frames,
                ..GenParams::default()
            };
            let mut trimmer = cli
                .trim_silence
                .then(|| StreamSilenceTrimmer::new(fade_samples));
            let mut chunk_samples = 0usize;
            let st = engine.stream_tokens(
                &model,
                tokens,
                &voice.data,
                voice.frames,
                &params,
                None,
                &mut |pcm| {
                    if let Some(trimmer) = trimmer.as_mut() {
                        if let Some(out) = trimmer.push(pcm) {
                            if !out.is_empty() {
                                chunk_samples += out.len();
                                wav.extend_from_slice(&out);
                            }
                        }
                    } else {
                        let mut buf = pcm.to_vec();
                        if chunk_samples == 0 && fade_samples > 0 {
                            apply_fade_in(&mut buf, fade_samples);
                        }
                        chunk_samples += buf.len();
                        wav.extend_from_slice(&buf);
                    }
                },
            )?;
            if let Some(trimmer) = trimmer.take() {
                if let Some(tail) = trimmer.finish() {
                    if !tail.is_empty() {
                        wav.extend_from_slice(&tail);
                    }
                }
            }

            agg.steps += st.steps;
            agg.prefill_ms += st.prefill_ms;
            if idx == 0 {
                agg.ttfa_ms = st.ttfa_ms;
            }
            agg.decode_weighted += st.decode_ms_per_step * st.steps as f64;
            agg.vocos_weighted += st.vocos_ms_per_step * st.steps as f64;

            if idx + 1 < encoded.len() {
                let gap = if *paragraph_end {
                    paragraph_pause_samples
                } else {
                    pause_samples
                };
                if gap > 0 {
                    wav.resize(wav.len() + gap, 0.0);
                }
            }
        }

        let total_ms = t_run.elapsed().as_secs_f64() * 1000.0;
        let audio_s = wav.len() as f64 / SAMPLE_RATE;
        let xrt = if total_ms > 0.0 {
            audio_s / (total_ms / 1000.0)
        } else {
            0.0
        };
        let steps_f = agg.steps.max(1) as f64;
        let decode = agg.decode_weighted / steps_f;
        let vocos = agg.vocos_weighted / steps_f;
        println!(
            "run={r} chunks={} steps={} audio={:.2}s prefill={:.1}ms ttfa={:.1}ms total={:.1}ms speed={:.2}xRT decode={:.2}ms/f vocos={:.2}ms/f",
            encoded.len(),
            agg.steps,
            audio_s,
            agg.prefill_ms,
            agg.ttfa_ms,
            total_ms,
            xrt,
            decode,
            vocos
        );
        last_wav = wav;
    }

    let output = cli
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from("out.wav"));
    write_outputs(
        Some(output.as_path()),
        cli.dump_f32.as_deref(),
        &last_wav,
    )
}
