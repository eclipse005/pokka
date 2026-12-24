//! Pure-Rust WAV I/O and windowed-sinc resampling.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const TARGET_SAMPLE_RATE: u32 = 24000;

/// Write mono 16-bit PCM WAV.
pub fn write_wav_f32_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    if sample_rate == 0 {
        return Err("WAV sample rate must be > 0".into());
    }
    let num_samples = u32::try_from(samples.len())
        .map_err(|_| format!("Too many samples for WAV: {}", samples.len()))?;
    let data_bytes = num_samples
        .checked_mul(2)
        .ok_or_else(|| format!("WAV data size overflow for {} samples", samples.len()))?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| format!("WAV RIFF size overflow for {} samples", samples.len()))?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| "WAV byte rate overflow".to_string())?;

    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&riff_size.to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes()); // PCM
    header.extend_from_slice(&1u16.to_le_bytes()); // mono
    header.extend_from_slice(&sample_rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&2u16.to_le_bytes()); // block align
    header.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    header.extend_from_slice(b"data");
    header.extend_from_slice(&data_bytes.to_le_bytes());

    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let i = (clamped * 32767.0).round() as i16;
        pcm.extend_from_slice(&i.to_le_bytes());
    }

    let file = File::create(path)
        .map_err(|e| format!("Failed to create WAV {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    writer
        .write_all(&header)
        .map_err(|e| format!("Failed to write WAV {}: {e}", path.display()))?;
    writer
        .write_all(&pcm)
        .map_err(|e| format!("Failed to write WAV {}: {e}", path.display()))?;
    writer
        .flush()
        .map_err(|e| format!("Failed to flush WAV {}: {e}", path.display()))?;
    Ok(())
}

/// Write raw little-endian f32 PCM.
pub fn write_f32_dump(path: &Path, samples: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, &bytes)
        .map_err(|e| format!("Failed to write f32 dump {}: {e}", path.display()))
}

fn u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

struct WavFmt {
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

/// Read a WAV file into mono f32 samples plus its sample rate.
///
/// Supports PCM 8/16/24/32-bit, IEEE float 32/64-bit, and
/// `WAVE_FORMAT_EXTENSIBLE` (PCM or IEEE float GUID).
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let data = std::fs::read(path)
        .map_err(|e| format!("Failed to read WAV {}: {e}", path.display()))?;
    if data.len() < 12 {
        return Err(format!(
            "Invalid WAV {}: file too short ({} bytes)",
            path.display(),
            data.len()
        ));
    }
    if &data[0..4] != b"RIFF" {
        return Err(format!("Invalid WAV {}: missing RIFF header", path.display()));
    }
    if &data[8..12] != b"WAVE" {
        return Err(format!("Invalid WAV {}: missing WAVE signature", path.display()));
    }
    let riff_size = u32_le(&data[4..8]) as usize;
    let riff_end = riff_size
        .checked_add(8)
        .ok_or_else(|| format!("Invalid WAV {}: RIFF size overflow", path.display()))?;
    if riff_end < 12 || riff_end > data.len() {
        return Err(format!(
            "Invalid WAV {}: RIFF size {} does not fit file length {}",
            path.display(),
            riff_size,
            data.len()
        ));
    }

    let mut offset = 12usize;
    let mut fmt: Option<WavFmt> = None;
    let mut data_range: Option<(usize, usize)> = None;
    while offset + 8 <= riff_end {
        let id = &data[offset..offset + 4];
        let size = u32_le(&data[offset + 4..offset + 8]) as usize;
        let chunk_start = offset + 8;
        let chunk_end = chunk_start
            .checked_add(size)
            .ok_or_else(|| format!("Invalid WAV {}: chunk size overflow", path.display()))?;
        if chunk_end > riff_end {
            return Err(format!(
                "Invalid WAV {}: chunk '{}' extends past end of RIFF data",
                path.display(),
                String::from_utf8_lossy(id)
            ));
        }
        if id == b"fmt " {
            if size < 16 {
                return Err(format!(
                    "Invalid WAV {}: fmt chunk too small ({size} bytes)",
                    path.display()
                ));
            }
            let f = &data[chunk_start..chunk_end];
            let mut format_tag = u16_le(&f[0..2]);
            let channels = u16_le(&f[2..4]);
            let sample_rate = u32_le(&f[4..8]);
            let bits = u16_le(&f[14..16]);
            if format_tag == 0xFFFE {
                if size < 40 {
                    return Err(format!(
                        "Invalid WAV {}: extensible fmt chunk too small ({size} bytes)",
                        path.display()
                    ));
                }
                let sub = &f[24..40];
                const PCM_GUID: [u8; 16] = [
                    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00,
                    0x38, 0x9B, 0x71,
                ];
                const FLOAT_GUID: [u8; 16] = [
                    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00,
                    0x38, 0x9B, 0x71,
                ];
                if sub == PCM_GUID {
                    format_tag = 1;
                } else if sub == FLOAT_GUID {
                    format_tag = 3;
                } else {
                    return Err(format!(
                        "Unsupported WAVE_FORMAT_EXTENSIBLE subformat in {}",
                        path.display()
                    ));
                }
            }
            if channels == 0 {
                return Err(format!("Invalid WAV {}: zero channels", path.display()));
            }
            if sample_rate == 0 {
                return Err(format!("Invalid WAV {}: zero sample rate", path.display()));
            }
            fmt = Some(WavFmt {
                format_tag,
                channels,
                sample_rate,
                bits,
            });
        } else if id == b"data" && data_range.is_none() {
            data_range = Some((chunk_start, chunk_end));
        }
        offset = chunk_end;
        if size & 1 == 1 {
            // Odd-sized chunks are followed by a pad byte when more data follows.
            offset = if offset < riff_end { offset + 1 } else { riff_end };
        }
    }

    let fmt = fmt.ok_or_else(|| format!("Invalid WAV {}: missing fmt chunk", path.display()))?;
    let (data_start, data_end) =
        data_range.ok_or_else(|| format!("Invalid WAV {}: missing data chunk", path.display()))?;
    let raw = &data[data_start..data_end];
    let bytes_per_sample = match (fmt.format_tag, fmt.bits) {
        (1, 8) => 1usize,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) => 4,
        (3, 32) => 4,
        (3, 64) => 8,
        (1, b) => {
            return Err(format!(
                "Unsupported PCM bit depth {b} in {}",
                path.display()
            ))
        }
        (3, b) => {
            return Err(format!(
                "Unsupported IEEE float bit depth {b} in {}",
                path.display()
            ))
        }
        (tag, _) => {
            return Err(format!(
                "Unsupported WAV format tag {tag} in {}",
                path.display()
            ))
        }
    };
    let channels = fmt.channels as usize;
    let frame_bytes = channels
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| format!("Invalid WAV {}: frame size overflow", path.display()))?;
    if raw.len() % frame_bytes != 0 {
        return Err(format!(
            "Invalid WAV {}: data size {} is not a multiple of frame size {}",
            path.display(),
            raw.len(),
            frame_bytes
        ));
    }
    let frames = raw.len() / frame_bytes;
    if frames == 0 {
        return Err(format!("Invalid WAV {}: no audio samples", path.display()));
    }

    let mut out = Vec::with_capacity(frames);
    for frame in raw.chunks_exact(frame_bytes) {
        let mut sum = 0.0f64;
        for ch in 0..channels {
            let s = &frame[ch * bytes_per_sample..(ch + 1) * bytes_per_sample];
            let v = match (fmt.format_tag, fmt.bits) {
                (1, 8) => (s[0] as f64 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f64 / 32768.0,
                (1, 24) => {
                    let raw24 = (s[0] as i32) | ((s[1] as i32) << 8) | ((s[2] as i32) << 16);
                    let signed = if raw24 & 0x80_0000 != 0 {
                        raw24 | !0xFF_FFFF
                    } else {
                        raw24
                    };
                    signed as f64 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64 / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
                (3, 64) => f64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]),
                _ => unreachable!(),
            };
            sum += v;
        }
        let mono = (sum / channels as f64) as f32;
        if !mono.is_finite() {
            return Err(format!(
                "Invalid WAV {}: contains non-finite sample",
                path.display()
            ));
        }
        out.push(mono);
    }
    Ok((out, fmt.sample_rate))
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

fn blackman(u: f64) -> f64 {
    0.42 + 0.5 * (std::f64::consts::PI * u).cos() + 0.08 * (2.0 * std::f64::consts::PI * u).cos()
}

/// Resample mono audio to 24 kHz using a Blackman-windowed low-pass sinc kernel.
pub fn resample_to_24k(samples: &[f32], src_sr: u32) -> Vec<f32> {
    const DST: u32 = TARGET_SAMPLE_RATE;
    if samples.is_empty() || src_sr == 0 {
        return Vec::new();
    }
    if src_sr == DST {
        return samples.to_vec();
    }
    let src = src_sr as f64;
    let dst = DST as f64;
    let out_len = ((samples.len() as u128 * DST as u128 + (src_sr as u128) / 2) / src_sr as u128)
        as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let fc = (0.45 * src_sr.min(DST) as f64 / src).min(0.45);
    let half_width = 16.0 * (src / dst).max(1.0);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * src / dst;
        let n_start = (pos - half_width).floor() as isize;
        let n_end = (pos + half_width).ceil() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for n in n_start..=n_end {
            let t = pos - n as f64;
            let u = t / half_width;
            if u.abs() >= 1.0 {
                continue;
            }
            let w = 2.0 * fc * sinc(2.0 * fc * t) * blackman(u);
            wsum += w;
            if n >= 0 {
                let ni = n as usize;
                if ni < samples.len() {
                    acc += w * samples[ni] as f64;
                }
            }
        }
        let y = if wsum.abs() > 1e-12 { acc / wsum } else { 0.0 };
        out.push(y as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(label: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "pokka_cli_audio_test_{}_{}_{}.wav",
            std::process::id(),
            n,
            label
        ))
    }

    fn build_wav(
        format_tag: u16,
        channels: u16,
        sample_rate: u32,
        bits: u16,
        extra_fmt_bytes: &[u8],
        data: &[u8],
        pre_chunks: &[(&[u8; 4], &[u8])],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        for (id, payload) in pre_chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() & 1 == 1 {
                body.push(0);
            }
        }
        let fmt_size = 16 + extra_fmt_bytes.len();
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt_size as u32).to_le_bytes());
        body.extend_from_slice(&format_tag.to_le_bytes());
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&sample_rate.to_le_bytes());
        body.extend_from_slice(&(sample_rate * channels as u32 * (bits as u32 / 8)).to_le_bytes());
        body.extend_from_slice(&(channels * (bits / 8)).to_le_bytes());
        body.extend_from_slice(&bits.to_le_bytes());
        body.extend_from_slice(extra_fmt_bytes);
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        if data.len() & 1 == 1 {
            body.push(0);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    fn write_bytes(path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn pcm16_mono_roundtrip() {
        let path = temp_path("roundtrip");
        let samples: Vec<f32> = vec![-1.0, -0.5, 0.0, 0.25, 0.999, 1.0];
        write_wav_f32_pcm16(&path, &samples, 24000).unwrap();
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 24000);
        assert_eq!(read.len(), samples.len());
        for (a, b) in read.iter().zip(samples.iter()) {
            assert!((a - b).abs() < 1.0 / 16000.0, "{a} vs {b}");
        }
    }

    #[test]
    fn pcm16_stereo_averages_to_mono() {
        let path = temp_path("stereo");
        let mut data = Vec::new();
        // Frame 0: L=1.0 (32767), R=-1.0 (-32768) -> ~0.0
        // Frame 1: L=0.5 (16384), R=0.5 (16384) -> 0.5
        for (l, r) in [(32767i16, -32768i16), (16384, 16384)] {
            data.extend_from_slice(&l.to_le_bytes());
            data.extend_from_slice(&r.to_le_bytes());
        }
        let bytes = build_wav(1, 2, 44100, 16, &[], &data, &[]);
        write_bytes(&path, &bytes);
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 44100);
        assert_eq!(read.len(), 2);
        assert!(read[0].abs() < 1e-4);
        assert!((read[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn pcm8_pcm24_pcm32_and_float32_decode() {
        // 8-bit unsigned: 128 -> 0, 192 -> 0.5, 64 -> -0.5
        let path = temp_path("pcm8");
        write_bytes(&path, &build_wav(1, 1, 8000, 8, &[], &[128, 192, 64], &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 8000);
        assert_eq!(read.len(), 3);
        assert!((read[0]).abs() < 1e-6);
        assert!((read[1] - 0.5).abs() < 1e-6);
        assert!((read[2] + 0.5).abs() < 1e-6);

        // 24-bit signed LE: 0, +0.5 (0x400000), -0.5 (0xC00000)
        let path = temp_path("pcm24");
        let data = [0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0xC0];
        write_bytes(&path, &build_wav(1, 1, 16000, 24, &[], &data, &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 16000);
        assert_eq!(read.len(), 3);
        assert!(read[0].abs() < 1e-6);
        assert!((read[1] - 0.5).abs() < 1e-6);
        assert!((read[2] + 0.5).abs() < 1e-6);

        // 32-bit PCM
        let path = temp_path("pcm32");
        let data: Vec<u8> = [0i32, 1_073_741_824, -1_073_741_824]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_bytes(&path, &build_wav(1, 1, 22050, 32, &[], &data, &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 22050);
        assert!((read[1] - 0.5).abs() < 1e-6);
        assert!((read[2] + 0.5).abs() < 1e-6);

        // IEEE float32
        let path = temp_path("f32");
        let data: Vec<u8> = [0.25f32, -0.5f32]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_bytes(&path, &build_wav(3, 1, 48000, 32, &[], &data, &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 48000);
        assert!((read[0] - 0.25).abs() < 1e-6);
        assert!((read[1] + 0.5).abs() < 1e-6);

        // IEEE float64
        let path = temp_path("f64");
        let data: Vec<u8> = [0.75f64, -0.25f64]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_bytes(&path, &build_wav(3, 1, 48000, 64, &[], &data, &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 48000);
        assert!((read[0] - 0.75).abs() < 1e-6);
        assert!((read[1] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn extensible_pcm_and_float_guid() {
        let mut extra = Vec::new();
        extra.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        extra.extend_from_slice(&16u16.to_le_bytes()); // valid bits
        extra.extend_from_slice(&0u32.to_le_bytes()); // channel mask
        extra.extend_from_slice(&[
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]);
        let path = temp_path("ext_pcm");
        let data = [0x00, 0x40]; // 0.5
        write_bytes(&path, &build_wav(0xFFFE, 1, 24000, 16, &extra, &data, &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 24000);
        assert!((read[0] - 0.5).abs() < 1e-4);

        let mut extra_f = Vec::new();
        extra_f.extend_from_slice(&22u16.to_le_bytes());
        extra_f.extend_from_slice(&32u16.to_le_bytes());
        extra_f.extend_from_slice(&0u32.to_le_bytes());
        extra_f.extend_from_slice(&[
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]);
        let path = temp_path("ext_float");
        let data: Vec<u8> = (-0.25f32).to_le_bytes().to_vec();
        write_bytes(&path, &build_wav(0xFFFE, 1, 48000, 32, &extra_f, &data, &[]));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 48000);
        assert!((read[0] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn skips_odd_sized_metadata_chunks_with_padding() {
        let path = temp_path("odd_chunks");
        let pre: &[(&[u8; 4], &[u8])] = &[
            (b"JUNK", b"abc"),         // odd size 3 + pad byte
            (b"LIST", b"12345"),       // odd size 5 + pad byte
            (b"bext", b"metadata"),    // even size 8
        ];
        let data = [0x00, 0x40];
        write_bytes(&path, &build_wav(1, 1, 24000, 16, &[], &data, pre));
        let (read, sr) = read_wav_mono_f32(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(sr, 24000);
        assert_eq!(read.len(), 1);
        assert!((read[0] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn invalid_and_truncated_wavs_error() {
        let path = temp_path("invalid");

        // Too short
        write_bytes(&path, b"RIFF");
        assert!(read_wav_mono_f32(&path).is_err());

        // Bad magic
        let mut bad = build_wav(1, 1, 24000, 16, &[], &[0, 0], &[]);
        bad[0..4].copy_from_slice(b"NOPE");
        write_bytes(&path, &bad);
        assert!(read_wav_mono_f32(&path).is_err());

        // Chunk extends past RIFF end (truncated data chunk)
        let mut truncated = build_wav(1, 1, 24000, 16, &[], &[0, 0, 0, 0], &[]);
        truncated.truncate(truncated.len() - 2);
        write_bytes(&path, &truncated);
        assert!(read_wav_mono_f32(&path).is_err());

        // Missing data chunk
        let mut no_data = Vec::new();
        let body_fmt = {
            let mut b = Vec::new();
            b.extend_from_slice(b"fmt ");
            b.extend_from_slice(&16u32.to_le_bytes());
            b.extend_from_slice(&1u16.to_le_bytes());
            b.extend_from_slice(&1u16.to_le_bytes());
            b.extend_from_slice(&24000u32.to_le_bytes());
            b.extend_from_slice(&48000u32.to_le_bytes());
            b.extend_from_slice(&2u16.to_le_bytes());
            b.extend_from_slice(&16u16.to_le_bytes());
            b
        };
        no_data.extend_from_slice(b"RIFF");
        no_data.extend_from_slice(&((body_fmt.len() + 4) as u32).to_le_bytes());
        no_data.extend_from_slice(b"WAVE");
        no_data.extend_from_slice(&body_fmt);
        write_bytes(&path, &no_data);
        assert!(read_wav_mono_f32(&path).is_err());

        // Zero sample rate
        write_bytes(&path, &build_wav(1, 1, 0, 16, &[], &[0, 0], &[]));
        assert!(read_wav_mono_f32(&path).is_err());

        // Empty data
        write_bytes(&path, &build_wav(1, 1, 24000, 16, &[], &[], &[]));
        assert!(read_wav_mono_f32(&path).is_err());

        // Unsupported format tag
        write_bytes(&path, &build_wav(7, 1, 24000, 16, &[], &[0, 0], &[]));
        assert!(read_wav_mono_f32(&path).is_err());

        // Non-finite float sample
        let nan_bytes = f32::NAN.to_le_bytes();
        write_bytes(&path, &build_wav(3, 1, 48000, 32, &[], &nan_bytes, &[]));
        assert!(read_wav_mono_f32(&path).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resampler_passthrough_at_24k() {
        let samples: Vec<f32> = (0..100).map(|i| (i as f32) * 0.01).collect();
        assert_eq!(resample_to_24k(&samples, 24000), samples);
    }

    fn sine_rms_error(samples: &[f32], freq: f64, sr: f64, skip: usize) -> f64 {
        let end = samples.len().saturating_sub(skip);
        assert!(end > skip + 10, "not enough samples for interior check");
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for (i, &s) in samples.iter().enumerate().take(end).skip(skip) {
            let expected = (2.0 * std::f64::consts::PI * freq * i as f64 / sr).sin();
            let diff = s as f64 - expected;
            sum += diff * diff;
            count += 1;
        }
        (sum / count as f64).sqrt()
    }

    fn make_sine(freq: f64, sr: u32, seconds: f64) -> Vec<f32> {
        let n = (sr as f64 * seconds).round() as usize;
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sr as f64).sin() as f32)
            .collect()
    }

    #[test]
    fn resampler_48k_to_24k_sine_fidelity() {
        let input = make_sine(440.0, 48000, 0.25);
        let out = resample_to_24k(&input, 48000);
        assert_eq!(out.len(), 6000);
        let rms = sine_rms_error(&out, 440.0, 24000.0, 64);
        assert!(rms < 0.01, "48k->24k sine RMS error too high: {rms}");
    }

    #[test]
    fn resampler_44100_to_24k_sine_fidelity() {
        let input = make_sine(440.0, 44100, 0.25);
        let out = resample_to_24k(&input, 44100);
        assert_eq!(out.len(), 6000);
        let rms = sine_rms_error(&out, 440.0, 24000.0, 96);
        assert!(rms < 0.02, "44.1k->24k sine RMS error too high: {rms}");
    }

    #[test]
    fn resampler_16k_to_24k_sine_fidelity() {
        let input = make_sine(440.0, 16000, 0.25);
        let out = resample_to_24k(&input, 16000);
        assert_eq!(out.len(), 6000);
        let rms = sine_rms_error(&out, 440.0, 24000.0, 64);
        assert!(rms < 0.02, "16k->24k sine RMS error too high: {rms}");
    }

    #[test]
    fn resampler_48k_downsampling_suppresses_above_nyquist() {
        let input = make_sine(15000.0, 48000, 0.25);
        let out = resample_to_24k(&input, 48000);
        assert_eq!(out.len(), 6000);
        let start = 128;
        let end = out.len() - 128;
        let rms = (out[start..end].iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
            / (end - start) as f64)
            .sqrt();
        assert!(rms < 0.02, "15 kHz alias not suppressed: rms={rms}");
    }
}
