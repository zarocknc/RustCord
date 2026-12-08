# AGENTS.md — Guía para agentes de IA y desarrolladores

Proyecto: micrófono con supresión de ruido por IA (DPDFNet/DeepFilterNet2) para Discord,
en dos rutas de producción: un script Python + CABLE virtual para el Discord oficial, y un
fork de RustCord con el módulo integrado nativamente (sin cables virtuales).

## Arquitectura validada

```
TE-9072 (webcam+mic, DirectSound @44.1kHz — réplica WASAPI de PortAudio ROTA para este
         dispositivo: audio robótico/corrupto, no usar)
  → soxr / FIR 3:1 (44.1k→16k)
  → DPDFNet baseline ONNX (16 kHz, frames de 10 ms = 160 samples, STFT vorbis 320,
    estado explícito [38256] f32, entrada spec [1,1,161,2] re/im intercalados)
  → FIR interpolación 1:3 (16k→48k)
  → CABLE Input (48 kHz) → Discord lee "CABLE Output"
     —o— RustCord con el módulo dfnet.rs integrado (sin cable)
```

## Parámetros del modelo (validados contra sherpa-onnx, 100% correlación)

- Modelo: `dpdfnet_baseline.onnx` (8.7 MB) de https://huggingface.co/Ceva-IP/DPDFNet
  (`onnx/baseline.onnx`). **Pinnear la revisión de HF**: los commits de jul-2026 cambiaron
  nombres de tensores y rompen exportadores (`KeyError: onnx::Conv_1436`).
- Sample rate del modelo: 16 kHz. Frame: 160 samples (10 ms). STFT: n_fft=320, hop=160,
  ventana vorbis (`sin(0.5π·sin²(0.5π·(i+0.5)/N))²`).
- Entrada ONNX: `spec [1,1,161,2]` (re/im intercalados) + `state_in [38256]` f32.
- Salida ONNX: `spec_e [1,1,161,2]` + `state_out [38256]` f32.
- El estado inicial es **cero** (los EMA convergen solos en ~50 frames; sembrar -60 dB
  no cambia el resultado medible).

## Lecciones críticas (trial-and-error de esta noche)

### Captura de audio (Windows)
1. **PortAudio-WASAPI + TE-9072 = audio robótico/corrupto** (pitch desplazado por
   desajuste de sample rate sin AUTOCONVERTPCM). **DirectSound = limpio**. Chrome/browser
   también limpio (su propio WASAPI). No es el mic: es la implementación del backend.
2. **Las réplicas del driver importan**: el mismo mic aparece como 4 réplicas (MME,
   DirectSound, WASAPI, WDM-KS) con comportamientos distintos. WASAPI además falla al
   arrancar el stream (`WdmSyncIoctl` error) en PortAudio.
3. `sounddevice`/PortAudio `stream.read()` devuelve **(N, canales)** — 2D. Aplanar a mono
   en TODA la cadena o el concatenado explota (`dim mismatch`).
4. El **dispositivo de entrada por defecto de Windows puede ser el CABLE Output** (lo
   cambian las apps): los tests que usan el default capturan el cable, no tu mic.
   Seleccionar el mic por nombre explícito.

### DSP / STFT
5. **`realfft` NO normaliza la IFFT**: dividir la salida por N (320). Sin esto, +50 dB
   de ganancia espuria (out_rms hasta 117) que **anula el slider de volumen al 1%**
   (×0.01 de ±117 sigue siendo full-scale tras el clamp del playback). El limitador de
   pico es contención, no fix: la normalización es el fix.
6. **OLA correcto**: `out = ola_tail[i] + td[i]` para i<HOP; `ola_tail = td[HOP..2*HOP]`.
   Si iteras td completo (320) indexando ola (160): panic `index out of bounds`.
7. El **lag causal exacto** del pipeline: 800 samples @48k (50 ms) — verificar con
   búsqueda de lag por correlación, no asumas 0.
8. `np.fft.irfft` SÍ normaliza; `realfft` NO. Al portar entre lenguajes, verificar la
   convención de escala de cada FFT.
9. La correlación de forma de onda es invariante a escala/phase — para comparar
   denoisers usa espectrogramas, envolventes y clipping%, no `corrcoef` de muestras.

### RustCord
10. **Cliente no oficial → riesgo de ToS**: usar cuenta secundaria de Discord.
11. `cpal` en Windows = **solo WASAPI** (no DirectSound/MME). Si WASAPI captura corrupto,
    RustCord hereda el problema — por eso el módulo DPDFNet ahí dentro necesita el
    contenido que le llega, y la captura WASAPI corrupta lo rompe igual.
12. `ort 2.0.0-rc.15`: `Environment` vía `ort::init()...build()` (una sola por proceso,
    `OnceLock`), `Session::builder(&env)?`, usar `with_intra_threads(1)` (en Ryzen 5500
    fue 34% más rápido y 3.3× menos jitter: `1.11 ms` avg / `2.46 ms` max vs `8.08 ms`
    con 4 hilos), campos `inputs/outputs` privados, nombres de I/O `"spec"`/`"state_in"`.
13. `realfft` `ComplexToReal::make_input_vec()` tiene longitud `N/2 + 1 = 161` complejos
    (DC en `0`, Nyquist en `160`, ambos con parte imaginaria `0.0`); su salida `td` tiene
    longitud `N = 320` y NO divide por `N` (dividir manualmente por `320.0`).
14. RustCord compila Opus con **CMake** (instalar cmake; scoop sirve). MSVC 2022 ✓.
15. Interacción **AGC + DPDFNet + InputGate + loopback AEC3** (`crates/voice/src/audio.rs`):
    - El orden de etapas es `AEC3 -> AGC -> DfNet -> volumen -> InputGate`.
    - `audio.rs` originalmente sumaba `raised` (del AGC, hasta `+30 dB`) al umbral del gate
      para que RNNoise no abriera el gate con ruido de sala. Con DPDFNet el ruido cae a
      `-80..-100 dBFS`, así que sumar `+30 dB` subía el umbral real a `-40 dBFS` incluso
      con el slider en `-70 dB`, cortando las sílabas finales suaves. Fix: omitir `+raised`
      en el gate cuando `voice_isolation()` está activo.
    - En el mic test local (`loopback == true`), no alimentar `active.played` a `AEC3`
      (`if capturing && !loopback`): tu propia voz reproducida con delay hacía que AEC3
      suprimiera la cola de tus frases.
    - El lag causal exacto de DPDFNet baseline es **800 muestras @ 16 kHz (5 hops = 50 ms)**:
      la mezcla wet/dry del slider "AI Suppression Strength" usa una cola de retardo de 5
      hops (`VecDeque<[f32; 160]>`) para evitar eco/comb filter.

### Python / deps
16. `fast-dpdfnet optimize` necesita `torch` (para el export batched) y `onnx` — pero la
    inferencia streaming solo necesita `numpy + onnxruntime`. Puedes saltarte el export
    usando el ONNX upstream directo vía `sherpa-onnx` (misma calidad).
17. `sherpa-onnx.OfflineSpeechDenoiserConfig` anida: `model=OfflineSpeechDenoiserModelConfig(
    dpdfnet=OfflineSpeechDenoiserDpdfNetModelConfig(model=..., attenuation_limit_db=...))`.
    `attenuation_limit_db=0` = sin límite = supresión máxima.
18. Python heredoc dentro de Bash tool: un solo heredoc por comando; dos seguidos se
    manglan. Usar archivos .py escritos con Write tool para patches multi-bloque.
19. `wave.open` + `np.frombuffer(int16)`: los WAV del mic a 48 kHz hay que resamplear a
    16 kHz ANTES del modelo (ffmpeg o soxr). Alimentar 48k al modelo de 16k = pitch
    desplazado 3× = "no speech" = silencio de salida. (Este bug enmascaró 3 diagnósticos.)

## Knobs de tuning (validados por el usuario)

| Knob | Efecto |
|---|---|
| `attenuation_limit_db` (sherpa) | 0 = supresión máxima (recomendado del usuario: "se escucha perfecto"); ~10 = moderada |
| `output_gain_db` (config.ini) | +14 dB compensa la atenuación de voz del modelo (-14 dB medido) |
| `input_gain_db` (config.ini) | 8 dB era de más para el TE-9072 (peaks ~0.98); 0 = nivel natural |
| `RELEASE_FRAMES` (activity.rs) | 25 frames = 500 ms de hangover del gate (antes 200 ms cortaba la cola) |

## Métricas del veredicto final (por oído del usuario)

- Supresión máxima (atten=0): "se escucha perfecto" — voz clara, clicks/teclado/ventilador
  eliminados, SNR mejoró de ~22 a ~65 dB (+43 dB de reducción de ruido medido).
- RustCord + DPDFNet integrado: "por fin funciona... si silencia el teclado y mouse" ✓.

## Estructura del repo

- `tools/engine/baseline_streamer.py` — motor Python validado (referencia).
- `tools/bench/noise_lab.py` — GUI de prueba con sliders en vivo (A/B, en vivo, knobs).
- `tools/bench/discord_mic.py` + `tools/bench/config.ini` — producción para Discord oficial (CABLE).
- `rust/dfnet-test/` — port Rust validado (100% vs Python, 6.7× real-time; `src/dfnet_reference.rs` = copia del módulo integrado).
- Los archivos modificados de RustCord viven en este fork (`crates/voice/src/dfnet.rs`, `settings.rs`, `activity.rs`, `lib.rs`, `Cargo.toml`, `apps/rustcord/`) — la rama `dpdfnet` contiene todo el trabajo.
- `AGENTS.md` — este archivo.
- `STATUS.md` — estado, validaciones y pendientes.
