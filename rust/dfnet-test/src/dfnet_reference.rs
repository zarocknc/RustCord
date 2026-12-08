//! RustCord: "Voice Isolation" con DPDFNet (DeepFilterNet2 @ 16 kHz, ONNX embebido en el
//! binario). Reemplaza la etapa RNNoise para ruido impulsivo (mouse/teclado) y
//! no estacionario, que RNNoise suprime mal.
//!
//! Cadena por frame de 20 ms: 48 kHz -> FIR 3:1 -> 2 frames de 160 (10 ms @ 16 kHz)
//! -> DPDFNet (STFT vorbis 320 + grafo ONNX con estado explícito) -> FIR 1:3 -> 48 kHz.
//!
//! El kernel FIR (Kaiser, 64 taps) usa las mismas constantes que el resampler de
//! `mic.rs`; el grupo de delay resultante (~21 ms) es constante y se suma a la
//! latencia de la llamada.
//!
//! Nota para la v2 (si se agrega un knob de supresión ajustable): el FIR añade ~10 ms
//! de grupo de delay en 16 kHz; mezclar el crudo para el límite de atenuación debe
//! usar el crudo retardado equivalente, no el frame actual (comb filter).

use std::sync::{Arc, OnceLock};

use ort::session::{builder::GraphOptimizationLevel, Session};
use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

use crate::Frame;

const HOP: usize = 160; // 10 ms @ 16 kHz
const NFFT: usize = 320;
const STATE_LEN: usize = 38256;
/// El modelo va embebido en el binario: sin archivos externos ni dependencia del disco.
const MODEL_ONNX: &[u8] = include_bytes!("../models/dpdfnet_baseline.onnx");
/// Pre-ganancia del mic antes del modelo: 0 dB — el TE-9072 ya entrega señal caliente
/// (picos ~0.98 medidos); el ajuste fino de nivel se hace con el volumen del app/OS.
const PRE_GAIN_DB: f32 = 0.0;

/// FIR lowpass de 64 taps (Kaiser beta 5.65, cutoff normalizado) — mismo estilo que el
/// kernel del resampler de `mic.rs`.
fn lowpass64(cutoff_norm: f64) -> [f32; 64] {
    const ZEROS: usize = 32;
    const BETA: f64 = 5.65;
    let mut h = [0.0f32; 64];
    let m = 31.5; // centro
    let bessel = |x: f64| {
        let (mut sum, mut term, mut k) = (1.0f64, 1.0f64, 1.0f64);
        while term > 1e-12 * sum {
            term *= (x / (2.0 * k)).powi(2);
            sum += term;
            k += 1.0;
        }
        sum
    };
    for (i, tap) in h.iter_mut().enumerate() {
        let z = (i as f64 - m).abs();
        let u = std::f64::consts::PI * cutoff_norm * z;
        let sinc = if u == 0.0 { 1.0 } else { u.sin() / u };
        let window = bessel(BETA * (1.0 - (z / ZEROS as f64).powi(2)).sqrt()) / bessel(BETA);
        *tap = (cutoff_norm * sinc * window) as f32;
    }
    let sum: f32 = h.iter().sum();
    h.iter_mut().for_each(|t| *t /= sum);
    h
}

/// Decimador 3:1 (48 kHz -> 16 kHz) con anti-alias FIR de 64 taps.
struct Decim3 {
    h: [f32; 64],
    hist: [f32; 64],
    write: usize,
    count: u8,
}
impl Decim3 {
    fn new() -> Self {
        Self {
            h: lowpass64(0.3),
            hist: [0.0; 64],
            write: 0,
            count: 0,
        }
    }
    fn reset(&mut self) {
        self.hist = [0.0; 64];
        self.write = 0;
        self.count = 0;
    }
    /// Un sample @48 kHz; acumula y emite 1 @16 kHz cada 3 entradas.
    fn push(&mut self, x: f32, out: &mut Vec<f32>) {
        self.hist[self.write] = x;
        self.write = (self.write + 1) % 64;
        if self.count == 0 {
            let mut acc = 0.0f32;
            for j in 0..64 {
                let idx = (self.write + j) % 64;
                acc += self.h[63 - j] * self.hist[idx];
            }
            out.push(acc);
        }
        self.count = (self.count + 1) % 3;
    }
}

/// Interpolador 1:3 (16 kHz -> 48 kHz) por polifases del mismo FIR.
struct Interp3 {
    h: [f32; 64],
    hist: [f32; 22], // ceil(64/3) taps de 16 kHz
    write: usize,
}
impl Interp3 {
    fn new() -> Self {
        Self {
            h: lowpass64(0.3),
            hist: [0.0; 22],
            write: 0,
        }
    }
    fn reset(&mut self) {
        self.hist = [0.0; 22];
        self.write = 0;
    }
    /// Un sample @16 kHz; emite 3 @48 kHz (ganancia 3).
    fn push(&mut self, s16: f32, out: &mut Vec<f32>) {
        self.hist[self.write] = s16;
        self.write = (self.write + 1) % 22;
        for phase in 0..3usize {
            let mut acc = 0.0f32;
            for (i, hi) in self.h.iter().enumerate() {
                if i % 3 == phase {
                    // la más reciente primero
                    let xidx = (self.write + 22 - 1 - (i / 3)) % 22;
                    acc += hi * self.hist[xidx];
                }
            }
            out.push(3.0 * acc);
        }
    }
}

static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

/// "Voice Isolation" por DPDFNet: estado por llamada; se recrea al activar/cambiar.
pub(crate) struct DfNet {
    session: Session,
    state: Vec<f32>,
    stft_tail: Vec<f32>,
    ola_tail: Vec<f32>,
    win: Vec<f32>,
    fwd: Arc<dyn realfft::RealToComplex<f32>>,
    inv: Arc<dyn realfft::ComplexToReal<f32>>,
    fwd_scratch: Vec<Complex32>,
    inv_scratch: Vec<Complex32>,
    down: Decim3,
    up: Interp3,
    out_buf: Vec<f32>, // excedente 48k entre frames
    diag: usize,       // contador para log de diagnóstico
}
impl DfNet {
    pub(crate) fn new() -> Self {
        eprintln!("[dfnet] DfNet::new — inicializando sesión ONNX (modelo embebido)");
        let env = ENV.get_or_init(|| {
            ort::init()
                .with_name("rustcord-dfnet")
                .build()
                .expect("ONNX Runtime environment (ort download-binaries)")
        });
        let mut session = Session::builder(env)
            .expect("ort session builder")
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .expect("ort optimization level")
            .with_intra_threads(4)
            .expect("ort intra threads")
            .commit_from_memory(MODEL_ONNX)
            .expect("modelo DPDFNet embebido");
        eprintln!("[dfnet] sesión ONNX lista");
        let mut planner = RealFftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(NFFT);
        let inv = planner.plan_fft_inverse(NFFT);
        let fwd_scratch = fwd.make_scratch_vec();
        let inv_scratch = inv.make_scratch_vec();
        Self {
            session,
            state: vec![0.0f32; STATE_LEN],
            stft_tail: vec![0.0f32; HOP],
            ola_tail: vec![0.0f32; HOP],
            win: {
                let wh = (NFFT / 2) as f64;
                let pi = std::f64::consts::PI;
                (0..NFFT)
                    .map(|i| {
                        let s = (0.5 * pi * (i as f64 + 0.5) / wh).sin();
                        (0.5 * pi * s * s).sin() as f32
                    })
                    .collect()
            },
            fwd,
            inv,
            fwd_scratch,
            inv_scratch,
            down: Decim3::new(),
            up: Interp3::new(),
            out_buf: Vec::with_capacity(960),
            diag: 0,
        }
    }
    /// Reinicio del estado recurrente (nueva llamada / nuevo dispositivo).
    pub(crate) fn reset(&mut self) {
        self.state = vec![0.0f32; STATE_LEN];
        self.stft_tail = vec![0.0f32; HOP];
        self.ola_tail = vec![0.0f32; HOP];
        self.down.reset();
        self.up.reset();
        self.out_buf.clear();
    }
    /// Procesa un frame de 20 ms @48 kHz in place (supresión máxima).
    pub(crate) fn process_frame(&mut self, frame: &mut Frame) {
        let in_rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32)
            .sqrt();
        // 48 -> 16 kHz (anti-alias FIR 3:1)
        let mut wet16 = Vec::with_capacity(320);
        for &s in frame.iter() {
            self.down.push(s, &mut wet16);
        }
        let pre_lin = 10f32.powf(PRE_GAIN_DB / 20.0);
        // DPDFNet: 2 bloques de 160 muestras (10 ms cada uno)
        let mut clean16 = Vec::with_capacity(320);
        for chunk in wet16.chunks(HOP) {
            let mut chunk = chunk.to_vec();
            for s in chunk.iter_mut() {
                *s *= pre_lin;
            }
            let mut buf = self.stft_tail.clone();
            buf.extend_from_slice(&chunk);
            self.stft_tail = chunk.clone();

            let mut frame_r = buf.clone();
            for (f, w) in frame_r.iter_mut().zip(self.win.iter()) {
                *f *= w;
            }
            let mut spec = self.fwd.make_output_vec();
            self.fwd
                .process_with_scratch(&mut frame_r, &mut spec, &mut self.fwd_scratch)
                .expect("forward fft");

            let mut spec_io = vec![0.0f32; 161 * 2];
            for (i, c) in spec.iter().enumerate() {
                spec_io[2 * i] = c.re;
                spec_io[2 * i + 1] = c.im;
            }
            let spec_in =
                ort::value::Tensor::from_array(([1usize, 1, 161, 2], spec_io.into_boxed_slice()))
                    .expect("tensor spec");
            let state_in = ort::value::Tensor::from_array((
                [STATE_LEN],
                self.state.clone().into_boxed_slice(),
            ))
            .expect("tensor state");
            let outputs = self
                .session
                .run(ort::inputs!["spec" => spec_in, "state_in" => state_in])
                .expect("inferencia DPDFNet");
            let (_shape, spec_e) = outputs[0].try_extract_tensor::<f32>().expect("spec_e");
            let (_shape, state_out) = outputs[1].try_extract_tensor::<f32>().expect("state_out");
            self.state = state_out.to_vec();
            let mut icplx = self.inv.make_input_vec();
            for (i, v) in spec_e.chunks(2).enumerate() {
                icplx[i] = Complex32::new(v[0], v[1]);
            }
            icplx[0] = Complex32::new(icplx[0].re, 0.0);
            icplx[160] = Complex32::new(icplx[160].re, 0.0);
            let mut td = self.inv.make_output_vec();
            self.inv
                .process_with_scratch(&mut icplx, &mut td, &mut self.inv_scratch)
                .expect("inverse fft");
            // realfft NO normaliza la IFFT (sin 1/N): dividir por NFFT (320) para
            // que la salida quede a la misma amplitud que la entrada.
            for t in td.iter_mut() {
                *t /= NFFT as f32;
            }
            for (t, w) in td.iter_mut().zip(self.win.iter()) {
                *t *= w;
            }
            // OLA correcto (como en dfnet-test): td[0..HOP] se suma a la cola,
            // td[HOP..2*HOP] se vuelve la nueva cola. Supresion fija (maxima):
            // el knob de mezcla cruda vive en la GUI Python (noise_lab).
            let mut out_block = Vec::with_capacity(HOP);
            for (i, t) in td.iter().enumerate() {
                if i < HOP {
                    out_block.push(self.ola_tail[i] + t);
                }
            }
            clean16.extend_from_slice(&out_block);
            self.ola_tail.copy_from_slice(&td[HOP..2 * HOP]);
        }
        // 16 -> 48 kHz (interpolación FIR 1:3)
        let mut out48 = Vec::with_capacity(960);
        for &s in clean16.iter() {
            self.up.push(s, &mut out48);
        }
        self.out_buf.extend_from_slice(&out48);
        if self.out_buf.len() >= 960 {
            // DPDFNet dispara ganancia espuria en algunos frames (out_rms hasta ~117
            // medido): limitar por pico para que el volumen del mic y el Opus reciban
            // muestras dentro de contrato. Sin esto, el slider de volumen no se escucha.
            let peak = self.out_buf[..960]
                .iter()
                .fold(0.0f32, |m, s| m.max(s.abs()));
            if peak > 1.0 {
                let g = 1.0 / peak;
                for s in self.out_buf[..960].iter_mut() {
                    *s *= g;
                }
            }
            frame.copy_from_slice(&self.out_buf[..960]);
            self.out_buf.drain(..960);
        }
        self.diag += 1;
        if self.diag % 50 == 0 {
            let out_rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32)
                .sqrt();
            eprintln!(
                "[dfnet] frame {} in_rms={:.4} out_rms={:.4}",
                self.diag, in_rms, out_rms
            );
        }
    }
}

