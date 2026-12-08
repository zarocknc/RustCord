// dfnet-test — banco de pruebas Rust del modelo DPDFNet baseline (streaming, estado explicito)
// Port 1:1 de baseline_streamer.py (validado 100% vs sherpa-onnx)
//
// uso: dfnet-test [in.wav] [out.wav] [model.onnx] [ref.wav]
use std::f64::consts::PI;
use std::time::Instant;

use hound::{SampleFormat, WavReader, WavWriter};
use realfft::RealFftPlanner;

const HOP: usize = 160; // 10ms @16k
const NFFT: usize = 320;
const STATE_SIZE: usize = 38256;

fn vorbis_window(n: usize) -> Vec<f32> {
    let wh = (n / 2) as f64;
    (0..n)
        .map(|i| {
            let s = (0.5 * PI * (i as f64 + 0.5) / wh).sin();
            (0.5 * PI * s * s).sin() as f32
        })
        .collect()
}

fn read_wav_mono(path: &str) -> Result<(Vec<f32>, u32), Box<dyn std::error::Error>> {
    let mut r = WavReader::open(path)?;
    let sr = r.spec().sample_rate;
    let ch = r.spec().channels as usize;
    let samples: Vec<i16> = r.samples::<i16>().collect::<Result<_, _>>()?;
    let mono: Vec<f32> = if ch <= 1 {
        samples.iter().map(|s| *s as f32 / 32768.0).collect()
    } else {
        samples
            .chunks(ch)
            .map(|c| {
                c.iter().map(|s| *s as i32).sum::<i32>() as f32 / ch as f32 / 32768.0
            })
            .collect()
    };
    Ok((mono, sr))
}

fn write_wav_mono(path: &str, data: &[f32], sr: u32) -> Result<(), Box<dyn std::error::Error>> {
    let mut w = WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        },
    )?;
    for s in data {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s == "--decim").unwrap_or(false) {
        return decim_test(
            args.get(2).map(|s| s.as_str()).unwrap_or("lab_original.wav"),
            args.get(3).map(|s| s.as_str()).unwrap_or("decim_16k.wav"),
        );
    }
    let in_wav = args.get(1).cloned().unwrap_or_else(|| "noisy16k.wav".into());
    let out_wav = args.get(2).cloned().unwrap_or_else(|| "rust_enhanced.wav".into());
    let model = args.get(3).cloned().unwrap_or_else(|| {
        r"C:\Users\sebas\.cache\fast-dpdfnet\dpdfnet_baseline.onnx".into()
    });
    let ref_wav = args.get(4).cloned();

    let (x, sr) = read_wav_mono(&in_wav)?;
    println!(
        "entrada: {}s @ {}Hz ({} samples)",
        x.len() / sr as usize,
        sr,
        x.len()
    );

    use ort::session::{builder::GraphOptimizationLevel, Session};
    let environment = ort::init()
        .with_name("dfnet-test")
        .build()?;
    let mut model = Session::builder(&environment)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file(&model)?;

    let mut planner = RealFftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(NFFT);
    let fft_inv = planner.plan_fft_inverse(NFFT);
    let mut fwd_scratch = fft_fwd.make_scratch_vec();
    let mut inv_scratch = fft_inv.make_scratch_vec();
    let win = vorbis_window(NFFT);

    let mut state = vec![0.0f32; STATE_SIZE];
    let mut stft_tail = vec![0.0f32; HOP];
    let mut ola_tail = vec![0.0f32; HOP];

    let orig_len = x.len();
    let rem = orig_len % HOP;
    let padded: Vec<f32> = if rem == 0 {
        x.clone()
    } else {
        let mut p = x.clone();
        p.extend(std::iter::repeat(0.0f32).take(HOP - rem));
        p
    };

    let t0 = Instant::now();
    let mut out: Vec<f32> = Vec::with_capacity(padded.len());
    for chunk in padded.chunks(HOP) {
        let mut buf = stft_tail.clone();
        buf.extend_from_slice(chunk);
        stft_tail = chunk.to_vec();

        // STFT: ventana vorbis + rfft
        let mut frame = buf.clone();
        for (f, w) in frame.iter_mut().zip(win.iter()) {
            *f *= w;
        }
        let mut spec = fft_fwd.make_output_vec();
        fft_fwd.process_with_scratch(&mut frame, &mut spec, &mut fwd_scratch)?;

        // grafo: [1, 1, 161, 2] (re, im intercalados) + state
        let mut spec_io = vec![0.0f32; 161 * 2];
        for (i, c) in spec.iter().enumerate() {
            spec_io[2 * i] = c.re;
            spec_io[2 * i + 1] = c.im;
        }
        let spec_in =
            ort::value::Tensor::from_array(([1usize, 1, 161, 2], spec_io.into_boxed_slice()))?;
        let state_in =
            ort::value::Tensor::from_array(([STATE_SIZE], state.into_boxed_slice()))?;

        let outputs = model.run(ort::inputs![
            "spec" => spec_in,
            "state_in" => state_in,
        ])?;

        let (_shape, spec_e) = outputs[0].try_extract_tensor::<f32>()?;
        let new_state = outputs[1].try_extract_tensor::<f32>()?.1.to_vec();
        state = new_state;

        // ISTFT: intercalado -> complejo -> irfft -> ventana -> OLA
        let mut icplx = fft_inv.make_input_vec();
        for (i, v) in spec_e.chunks(2).enumerate() {
            icplx[i] = realfft::num_complex::Complex32::new(v[0], v[1]);
        }
        icplx[0] = realfft::num_complex::Complex32::new(icplx[0].re, 0.0);
        icplx[160] = realfft::num_complex::Complex32::new(icplx[160].re, 0.0);
        let mut td = fft_inv.make_output_vec();
        fft_inv.process_with_scratch(&mut icplx, &mut td, &mut inv_scratch)?;
        for (t, w) in td.iter_mut().zip(win.iter()) {
            *t *= w;
        }

        for i in 0..HOP {
            out.push(ola_tail[i] + td[i]);
        }
        ola_tail.copy_from_slice(&td[HOP..]);
    }
    let dt = t0.elapsed().as_secs_f32();
    out.truncate(orig_len);
    println!(
        "procesado: {:.2}s de CPU -> {:.1}x real-time",
        dt,
        orig_len as f32 / sr as f32 / dt
    );

    write_wav_mono(&out_wav, &out, sr)?;

    if let Some(rpath) = ref_wav {
        let (rref, _) = read_wav_mono(&rpath)?;
        let n = out.len().min(rref.len());
        let mut best = (0i64, -1.0f32);
        for lag in (-960i64..=960).step_by(80) {
            let (a, b) = if lag >= 0 {
                (&out[lag as usize..n], &rref[..n - lag as usize])
            } else {
                let l = (-lag) as usize;
                (&out[..n - l], &rref[l..n])
            };
            let ma = a.iter().sum::<f32>() / a.len() as f32;
            let mb = b.iter().sum::<f32>() / b.len() as f32;
            let num: f32 = a
                .iter()
                .zip(b.iter())
                .map(|(p, q)| (p - ma) * (q - mb))
                .sum();
            let da: f32 = a.iter().map(|p| (p - ma).powi(2)).sum();
            let dbb: f32 = b.iter().map(|q| (q - mb).powi(2)).sum();
            let c = num / (da.sqrt() * dbb.sqrt() + 1e-12);
            if c > best.1 {
                best = (lag, c);
            }
        }
        println!(
            "vs referencia: lag={} samples, correlacion={:.2}%",
            best.0,
            best.1 * 100.0
        );
    }

    println!("guardado: {}", out_wav);
    Ok(())
}

// test de decimacion: dfnet-test --decim in48k.wav out16k.wav
fn decim_test(in_path: &str, out_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    use hound::{SampleFormat, WavReader, WavWriter};
    let mut r = WavReader::open(in_path)?;
    let sr = r.spec().sample_rate;
    let x: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    let mut planner = RealFftPlanner::<f32>::new();
    let _ = &mut planner;
    drop(planner);

    // Decim3 (port identico al de dfnet.rs)
    let cut = 0.3f64;
    let m = 31.5f64;
    let beta = 5.65f64;
    let z32 = 32.0f64;
    let bessel = |xx: f64| {
        let (mut s, mut t, mut k) = (1.0f64, 1.0f64, 1.0f64);
        while t > 1e-12 * s {
            t *= (xx / (2.0 * k)).powi(2);
            s += t;
            k += 1.0;
        }
        s
    };
    let mut h = [0.0f32; 64];
    for (i, tap) in h.iter_mut().enumerate() {
        let z = (i as f64 - m).abs();
        let u = std::f64::consts::PI * cut * z;
        let sinc = if u == 0.0 { 1.0 } else { u.sin() / u };
        let w = bessel(beta * (1.0 - (z / z32).powi(2)).sqrt()) / bessel(beta);
        *tap = (cut * sinc * w) as f32;
    }
    let sum: f32 = h.iter().sum();
    h.iter_mut().for_each(|t| *t /= sum);

    let mut hist = [0.0f32; 64];
    let mut write = 0usize;
    let mut count = 0usize;
    let mut out = Vec::with_capacity(x.len() / 3 + 1);
    for s in &x {
        hist[write] = *s;
        write = (write + 1) % 64;
        if count == 0 {
            let mut acc = 0.0f32;
            for j in 0..64 {
                let idx = (write + j) % 64;
                acc += h[63 - j] * hist[idx];
            }
            out.push(acc);
        }
        count = (count + 1) % 3;
    }

    let mut w = WavWriter::create(
        out_path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        },
    )?;
    for s in &out {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    println!("decim: {}s @16kHz -> {}", out.len() as f32 / 16000.0, out_path);
    Ok(())
}
