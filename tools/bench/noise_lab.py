"""
NOISE LAB — banco de pruebas para supresion DPDFNet en tiempo real
===================================================================
Modo A/B : graba 10s -> procesa -> reproduce Original vs Procesado
Modo LIVE: mic -> supresion -> salida directamente (sin VB-Cable ni Discord)

Ajustes en vivo con sliders (atten / pre-gain / out-gain) — sin reiniciar.
"""
import queue
import threading
import time
import wave

import numpy as np
import sounddevice as sd
import soxr
import tkinter as tk
from tkinter import ttk

from baseline_streamer import BaselineStreamer

MODEL = r"C:\Users\sebas\.cache\fast-dpdfnet\dpdfnet_baseline.onnx"
SR_MODEL = 16000
FRAME = 160  # 10ms @16k


def hostapi_name(dev_idx: int) -> str:
    ha = sd.query_devices(dev_idx)["hostapi"]
    return sd.query_hostapis()[ha]["name"]


def device_list(kind: str):
    out = []
    for i, d in enumerate(sd.query_devices()):
        if kind == "input" and d["max_input_channels"] == 0:
            continue
        if kind == "output" and d["max_output_channels"] == 0:
            continue
        api = hostapi_name(i)
        native = int(d["default_samplerate"])
        out.append((i, f"[{api}] {d['name']} @{native}Hz", native))
    return out


class Lab:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("NOISE LAB — DPDFNet test bench")
        root.geometry("760x560")

        self.atten = tk.DoubleVar(value=10.0)
        self.pre_gain = tk.DoubleVar(value=8.0)
        self.out_gain = tk.DoubleVar(value=0.0)

        self.raw_native = None     # grabacion cruda a tasa nativa
        self.raw16 = None          # crudo resampleado a 16k
        self.wet16 = None          # procesado 16k
        self.recording = False

        self.live_on = False
        self.live_thread = None
        self.live_capture = []
        self.live_writes = 0
        self.live_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
        self.streamer = BaselineStreamer(MODEL, threads=4)
        self.rms_live = 0.0

        # ---------- UI ----------
        pad = {"padx": 8, "pady": 4}
        ttk.Label(root, text="ENTRADA (mic)").grid(row=0, column=0, sticky="w", **pad)
        self.in_combo = ttk.Combobox(root, width=70, state="readonly")
        self.in_combo.grid(row=1, column=0, columnspan=3, sticky="we", **pad)
        inputs = device_list("input")
        self.in_combo["values"] = [t[1] for t in inputs]
        self.in_data = {t[1]: t for t in inputs}
        # pre-seleccionar TE-9072 WASAPI si existe
        for t in inputs:
            if "TE-9072" in t[1] and "WASAPI" in t[1]:
                self.in_combo.set(t[1])
                break
        else:
            for t in inputs:
                if "TE-9072" in t[1]:
                    self.in_combo.set(t[1])
                    break

        ttk.Label(root, text="SALIDA (parlantes/audifonos)").grid(row=2, column=0, sticky="w", **pad)
        self.out_combo = ttk.Combobox(root, width=70, state="readonly")
        self.out_combo.grid(row=3, column=0, columnspan=3, sticky="we", **pad)
        outputs = device_list("output")
        self.out_combo["values"] = [t[1] for t in outputs]
        self.out_data = {t[1]: t for t in outputs}
        for t in outputs:
            if "WASAPI" in t[1] and ("Speaker" in t[1] or "Headphone" in t[1]):
                self.out_combo.set(t[1])
                break

        # sliders
        ttk.Label(root, text="Attenuation limit (dB): 0=max supresion, 20=min").grid(
            row=4, column=0, sticky="w", **pad)
        self.atten_scale = ttk.Scale(root, from_=0, to=20, variable=self.atten,
                                     orient="horizontal")
        self.atten_scale.grid(row=5, column=0, sticky="we", **pad)
        self.atten_lbl = ttk.Label(root, text="10.0 dB")
        self.atten_lbl.grid(row=5, column=1, sticky="w", **pad)

        ttk.Label(root, text="Pre-gain mic (dB): 0-15").grid(row=6, column=0, sticky="w", **pad)
        self.pre_scale = ttk.Scale(root, from_=0, to=15, variable=self.pre_gain,
                                   orient="horizontal")
        self.pre_scale.grid(row=7, column=0, sticky="we", **pad)
        self.pre_lbl = ttk.Label(root, text="+8.0 dB")
        self.pre_lbl.grid(row=7, column=1, sticky="w", **pad)

        ttk.Label(root, text="Out gain voz (dB): -10..+10").grid(row=8, column=0, sticky="w", **pad)
        self.out_scale = ttk.Scale(root, from_=-10, to=10, variable=self.out_gain,
                                   orient="horizontal")
        self.out_scale.grid(row=9, column=0, sticky="we", **pad)
        self.out_lbl = ttk.Label(root, text="+0.0 dB")
        self.out_lbl.grid(row=9, column=1, sticky="w", **pad)

        # botones modo A/B
        frm = ttk.Frame(root)
        frm.grid(row=10, column=0, columnspan=3, sticky="we", **pad)
        self.btn_rec = ttk.Button(frm, text="● Grabar 10s", command=self.do_record)
        self.btn_rec.pack(side="left", padx=4)
        self.btn_orig = ttk.Button(frm, text="▶ Original", command=lambda: self.play(self.raw_native, None), state="disabled")
        self.btn_orig.pack(side="left", padx=4)
        self.btn_wet = ttk.Button(frm, text="▶ Procesado", command=lambda: self.play(self.wet_native, None), state="disabled")
        self.btn_wet.pack(side="left", padx=4)
        self.btn_save = ttk.Button(frm, text="Guardar WAVs", command=self.save_wavs, state="disabled")
        self.btn_save.pack(side="left", padx=4)

        # live
        frm2 = ttk.Frame(root)
        frm2.grid(row=11, column=0, columnspan=3, sticky="we", **pad)
        self.btn_live = ttk.Button(frm2, text="▶ EN VIVO: ON", command=self.toggle_live)
        self.btn_live.pack(side="left", padx=4)
        self.btn_save_live = ttk.Button(frm2, text="💾 Guardar LIVE", command=self.save_live, state="disabled")
        self.btn_save_live.pack(side="left", padx=4)
        self.live_lbl = ttk.Label(frm2, text="OFF")
        self.live_lbl.pack(side="left", padx=8)
        self.writes_lbl = ttk.Label(frm2, text="writes: 0")
        self.writes_lbl.pack(side="left", padx=8)

        self.status = tk.StringVar(value="listo")
        ttk.Label(root, textvariable=self.status, foreground="#0066cc").grid(
            row=12, column=0, columnspan=3, sticky="we", **pad)

        self.meter = ttk.Progressbar(root, maximum=1.0, length=400)
        self.meter.grid(row=13, column=0, columnspan=3, sticky="we", **pad)

        self.atten.trace_add("write", lambda *_: self.atten_lbl.config(
            text=f"{self.atten.get():.1f} dB"))
        self.pre_gain.trace_add("write", lambda *_: self.pre_lbl.config(
            text=f"+{self.pre_gain.get():.1f} dB"))
        self.out_gain.trace_add("write", lambda *_: self.out_lbl.config(
            text=f"{self.out_gain.get():+.1f} dB"))

        root.after(120, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- helpers ----------
    def sel_input(self):
        key = self.in_combo.get()
        return self.in_data.get(key, (None, None, 48000))

    def sel_output(self):
        key = self.out_combo.get()
        return self.out_data.get(key, (None, None, 48000))

    def set_status(self, txt):
        self.status.set(txt)

    def poll(self):
        self.meter["value"] = min(abs(self.rms_live) * 4, 1.0)
        self.writes_lbl.config(text=f"writes: {self.live_writes}")
        self.root.after(120, self.poll)

    def save_live(self):
        import wave as _w
        if not self.live_capture:
            self.set_status("no hay captura live todavia")
            return
        data = np.concatenate(self.live_capture)
        with _w.open("live_wet_dump.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR_MODEL)
            w.writeframes((np.clip(data, -1, 1) * 32767).astype(np.int16).tobytes())
        self.set_status(f"guardado live_wet_dump.wav ({len(data)/SR_MODEL:.1f}s @16kHz)")

    def on_close(self):
        self.live_on = False
        try:
            self.root.after(300, self.root.destroy)
        except Exception:
            self.root.destroy()

    # ---------- modo A/B ----------
    def do_record(self):
        if self.recording:
            return
        idx, _, native_sr = self.sel_input()
        if idx is None:
            self.set_status("elige entrada")
            return
        self.recording = True
        self.btn_rec.state(["disabled"])
        self.set_status(f"grabando 10s desde [{hostapi_name(idx)}]... HABLA + CLICS")

        def worker():
            try:
                frames = []
                start = time.perf_counter()

                def _cb(indata, _f, _t, _s):
                    frames.append(indata.reshape(-1).copy())

                with sd.InputStream(device=idx, samplerate=native_sr, channels=1,
                                    dtype="float32", callback=_cb):
                    while time.perf_counter() - start < 10.0:
                        if frames:
                            self.rms_live = float(np.sqrt(
                                np.mean(frames[-1] ** 2) + 1e-12))
                        time.sleep(0.1)
                want = int(native_sr * 10)
                self.raw_native = np.concatenate(frames)
                if len(self.raw_native) > want:
                    self.raw_native = self.raw_native[:want]
                # 16k para el modelo
                rs = soxr.ResampleStream(native_sr, SR_MODEL, 1, dtype="float32")
                x16 = rs.resample_chunk(self.raw_native, last=True).astype(np.float32)
                self.raw16 = x16
                self.root.after(0, lambda: self.set_status("procesando con DPDFNet..."))
                s = BaselineStreamer(MODEL, threads=4)
                rem = len(x16) % 160
                pad = (160 - rem) % 160
                xs = np.pad(x16, (0, pad))
                wet = np.zeros_like(xs)
                for pos in range(0, len(xs), 160):
                    wet[pos:pos + 160] = s.process_block(xs[pos:pos + 160])
                self.wet16 = wet[: len(x16)]
                rs2 = soxr.ResampleStream(SR_MODEL, native_sr, 1, dtype="float32")
                self.wet_native = rs2.resample_chunk(self.wet16, last=True).astype(np.float32)
            except Exception:
                import traceback
                with open("lab_error.log", "a", encoding="utf-8") as f:
                    f.write(traceback.format_exc() + chr(10))
                self.recording = False
                self.root.after(0, lambda: (self.set_status("ERROR — ver lab_error.log"),
                                            self.btn_rec.state(["!disabled"])))
                return
            self.recording = False
            self.root.after(0, lambda: (
                self.btn_rec.state(["!disabled"]),
                self.btn_orig.state(["!disabled"]),
                self.btn_wet.state(["!disabled"]),
                self.btn_save.state(["!disabled"]),
                self.set_status(f"A/B listo: {len(self.raw_native)/native_sr:.1f}s — "
                                f"escucha Original vs Procesado"),
            ))

        threading.Thread(target=worker, daemon=True).start()

    def play(self, data, sr_override):
        if data is None or len(data) == 0:
            return
        idx, _, native_sr = self.sel_output()
        try:
            sd.stop()
            sd.play(data, samplerate=(sr_override or native_sr), device=idx)
        except Exception as e:
            # fallback: dispositivo de salida por defecto
            sd.play(data, samplerate=(sr_override or native_sr))
        self.set_status("reproduciendo...")

    def save_wavs(self):
        import wave
        native_sr = self.sel_input()[2]
        for name, data, sr in [
            ("lab_original.wav", self.raw_native, native_sr),
            ("lab_procesado.wav", self.wet_native, native_sr),
        ]:
            if data is None:
                continue
            with wave.open(name, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes((np.clip(data, -1, 1) * 32767).astype(np.int16).tobytes())
        self.set_status("guardados: lab_original.wav / lab_procesado.wav")

    # ---------- modo LIVE ----------
    def toggle_live(self):
        if self.live_on:
            self.live_on = False
            self.btn_live.config(text="▶ EN VIVO: ON")
            self.btn_save_live.state(["!disabled"])
            self.live_lbl.config(text="OFF")
            self.set_status("live apagado")
            return
        in_idx, _, in_sr = self.sel_input()
        out_idx = int(sd.default.device[1])
        out_sr = int(sd.query_devices(out_idx)["default_samplerate"])
        out_name = sd.query_devices(out_idx)["name"]
        if in_idx is None:
            self.set_status("elige entrada")
            return
        self.live_on = True
        self.btn_live.config(text="■ EN VIVO: OFF")
        self.live_lbl.config(text="ON")
        self.set_status(f"LIVE: [{hostapi_name(in_idx)}] -> DSP -> DEFAULT: {out_name} @ {out_sr}Hz")

        def worker():
            rs_in = soxr.ResampleStream(in_sr, SR_MODEL, 1, dtype="float32")
            rs_out = soxr.ResampleStream(SR_MODEL, out_sr, 1, dtype="float32")
            q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)

            def cb(indata, _f, _t, _s):
                try:
                    q.put_nowait(indata[:, 0].copy())
                except queue.Full:
                    pass

            try:
                with sd.InputStream(device=in_idx, samplerate=in_sr, channels=1,
                                    blocksize=int(in_sr * 0.01), dtype="float32",
                                    callback=cb), \
                     sd.OutputStream(samplerate=out_sr, channels=1,
                                     blocksize=int(out_sr * 0.01), dtype="float32") as out_stream:
                    pcm = np.zeros(0, dtype=np.float32)
                    while self.live_on:
                        try:
                            b = q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        x16 = rs_in.resample_chunk(b, last=False).astype(np.float32)
                        pcm = np.concatenate([pcm, x16])
                        while len(pcm) >= FRAME:
                            frame = pcm[:FRAME]
                            pcm = pcm[FRAME:]
                            self.rms_live = float(np.sqrt(np.mean(frame ** 2) + 1e-12))
                            pre = frame * (10.0 ** (self.pre_gain.get() / 20.0))
                            clean = self.streamer.process_block(pre.astype(np.float32))
                            # attenuation knob ALINEADO (sin eco: mismo frame)
                            # 0 = supresion maxima (solo clean), 20 = sin supresion (solo crudo)
                            w_raw = self.atten.get() / 20.0
                            wet = (1.0 - w_raw) * clean + w_raw * frame
                            wet *= 10.0 ** (self.out_gain.get() / 20.0)
                            y = rs_out.resample_chunk(wet, last=False).astype(np.float32)
                            if len(y):
                                self.live_capture.append(wet.copy())
                                self.live_writes += 1
                                try:
                                    out_stream.write(y.reshape(-1, 1))
                                except Exception as e:
                                    if self.rms_live != -1:
                                        self.rms_live = -1
                                        errmsg = str(e)
                                        with open("lab_write_error.log", "a", encoding="utf-8") as f:
                                            f.write(errmsg + chr(10))
                                        self.root.after(0, lambda m=errmsg: self.set_status(f"WRITE ERROR: {m}"))
            except Exception as e:
                self.root.after(0, lambda: self.set_status(f"LIVE error: {e}"))

        self.live_thread = threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    root = tk.Tk()
    Lab(root)
    root.mainloop()
