# STATUS — RustCord + DPDFNet

**Fecha**: 2026-12-07/08 · **Plataforma**: Windows 11 25H2 · **Mic**: TE-9072 (webcam + mic USB)
**Cuenta GitHub**: zarocknc · **Fork de**: VRonGitHub/RustCord (cliente no oficial — usar cuenta secundaria de Discord)

## ✅ Funcionando (validado por oído del usuario + métricas)

| Componente | Validación |
|---|---|
| Motor DPDFNet Python (`tools/engine/baseline_streamer.py`) | 100% correlación vs sherpa-onnx @ lag 800 (50 ms) |
| Motor DPDFNet Rust (`rust/dfnet-test` (en la rama dpdfnet de este fork)) | 100.00% vs Python @ lag +800, 6.7× real-time |
| Supresión en vivo (aten=0) | ✅ usuario: "solo escucho mi voz bien" |
| SNR | +43 dB medido (piso -59→-117 dB, voz preservada) |
| RustCord app + Aislamiento de voz (DPDFNet) | ✅ usuario: "por fin funciona... si silencia el teclado y mouse" |
| Gate 500 ms (cola del habla completa) | ✅ parche aplicado, 155/155 tests |
| Limitador de pico (fix del volumen al 1%) | ✅ aplicado + normalización realfft (÷320) |

## ⚙️ Configuración final de producción

| Knob | Valor |
|---|---|
| `attenuation_limit_db` | 0 (supresión máxima — elección del usuario) |
| `PRE_GAIN_DB` (dfnet.rs) | 0.0 (el mic ya es caliente: picos ~0.98) |
| `output_gain_db` (config.ini) | +14 dB (restaura la voz atenuada -14 dB por el modelo) |
| Gate release | 500 ms (`activity.rs`) |

## 🔧 Fixes aplicados sobre RustCord upstream (rama dpdfnet)

1. `crates/voice/src/dfnet.rs` (NUEVO) — DPDFNet: ort session + Decim3/Interp3 FIR + STFT/OLA + limitador de pico
2. `crates/voice/src/settings.rs` — campo `dfnet_dry_mix` en AudioSettings + static + getter + store
3. `crates/voice/src/activity.rs` — release del gate 200→500 ms + test actualizado
4. `crates/voice/src/lib.rs` — `mod dfnet`
5. `crates/voice/Cargo.toml` — ort + realfft (nnnoiseless fuera)
6. `apps/rustcord/src/ui/settings.rs` — slider "AI Suppression Strength" en la página de Voz
7. `apps/rustcord/src/voice_call.rs` — `VoicePrefs.dfnet_suppression` + setter + mapping

## 🧪 Hallazgos técnicos clave (ver AGENTS.md para el detalle)

- **PortAudio-WASAPI + TE-9072 = robótico** (desajuste 44.1/48 sin AUTOCONVERTPCM). DirectSound limpio. Chrome limpio.
- **`realfft` no normaliza la IFFT** (÷320 faltante = +50 dB) — la causa del volumen al 1% y del medidor muerto.
- **VB-Cable no transporta tras cambiar formatos con streams activos** (ni tras reboot). Reinstalación del driver = reset. (Descartado como ruta: el módulo integrado lo reemplaza.)
- El lag causal del pipeline = **800 samples @48k (50 ms)** — verificar con búsqueda de lag, no asumir.

## 📌 Pendientes (v1.1+)

- [ ] Autostart del script Python al login (o tray icon)
- [ ] Repo git propio de `ns-test\` con README de usuario
- [ ] Slider de "AI Suppression Strength" con i18n (los labels nuevos salen en inglés)
- [ ] DFN3 @ 48 kHz nativo (elimina el resampler y el recorte de agudos 8-20 kHz)
- [ ] Probar el DPDFNet en bare metal Linux (sin las quiras de vmwgfx/WASAPI de esta VM)
- [ ] `-70 dB` de sensibilidad + PTT como alternativa al gate de 500 ms si el ruido de fondo entre frases molesta
- [ ] Considerar `attenuation_limit_db = 6-10` en la GUI Python si la voz suena "procesada de más" a volumen alto

## 🐛 Estado de VB-Cable (descartado)

No transporta ni un tono puro (correlación 0%) tras cambiar formatos con streams activos.
Reinstalado + reboot: sin cambio. **No invertir más tiempo** — el módulo integrado lo reemplaza.
El audio robótico original era PortAudio-WASAPI del TE-9072, no el cable.

## ⚠️ ToS

RustCord es cliente no oficial de Discord. El README del proyecto advierte riesgo de flag
de cuenta. El usuario está usando la app compilada con su cuenta — considerar migrar a
cuenta secundaria para llamadas si se vuelve uso diario.
