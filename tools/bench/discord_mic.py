"""
Discord Noise Suppression Mic — DPDFNet real-time (Windows + VB-Cable)
======================================================================
TE-9072 (48kHz WASAPI) -> soxr 48k->16k -> pre-gain -> DPDFNet streaming
-> attenuation limit (knob ajustable) -> soxr 16k->48k -> "CABLE Input"
-> Discord: "CABLE Output"

AJUSTES EN VIVO: edita config.ini y se aplica solo cada ~10s (sin reiniciar).
  [dsp] attenuation_limit_db = 0   -> supresion maxima (puede sonar robotico)
  [dsp] attenuation_limit_db = 10  -> moderada (recomendado para voz conversacional)
  [dsp] attenuation_limit_db = 6   -> ligera
  [dsp] input_gain_db = 8          -> pre-ganancia del mic antes del modelo
"""
import configparser
import queue
import time
import wave
from collections import deque

import numpy as np
import sounddevice as sd
import soxr

from baseline_streamer import BaselineStreamer

CONFIG_FILE = "config.ini"
MODEL = r"C:\Users\sebas\.cache\fast-dpdfnet\dpdfnet_baseline.onnx"
SR_MODEL = 16000
BLOCK_MS = 10
FRAME_LEN = SR_MODEL * BLOCK_MS // 1000  # 160


def load_config() -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    cfg.read(CONFIG_FILE, encoding="utf-8")
    if not cfg.has_section("devices"):
        raise SystemExit(f"Falta seccion [devices] en {CONFIG_FILE}")
    return cfg


def find_device(pattern: str, kind: str) -> tuple[int, int]:
    pattern = pattern.lower()
    hostapis = sd.query_hostapis()
    best, best_score = None, -1
    for idx, dev in enumerate(sd.query_devices()):
        if kind == "input" and dev["max_input_channels"] == 0:
            continue
        if kind == "output" and dev["max_output_channels"] == 0:
            continue
        if pattern not in dev["name"].lower():
            continue
        api_name = hostapis[dev["hostapi"]]["name"].lower()
        # TE-9072: la replic WASAPI esta rota a nivel driver (WdmSyncIoctl falla)
        # -> DirectSound es la captura limpia comprobada
        if "directsound" in api_name:
            score = 3
        elif "mme" in api_name:
            score = 2
        else:
            score = 1
        if score > best_score:
            best, best_score = idx, score
    if best is None:
        names = "\n".join(
            f"  [{i}] {d['name']}" for i, d in enumerate(sd.query_devices())
            if (d["max_input_channels"] > 0 if kind == "input" else d["max_output_channels"] > 0)
        )
        raise SystemExit(f"No encontre {kind} con '{pattern}'. Disponibles:\n{names}")
    return best, int(sd.query_devices(best)["default_samplerate"])


def main() -> None:
    cfg = load_config()
    in_pattern = cfg["devices"].get("input_device", "TE-9072")
    out_pattern = cfg["devices"].get("output_device", "CABLE Input")

    in_idx, in_sr = find_device(in_pattern, "input")
    out_idx, out_sr = find_device(out_pattern, "output")
    # CABLE configurado a 48kHz en mmsys.cpl: forzar match exacto
    out_sr = cfg["devices"].getint("output_force_rate", 48000)
    in_name = sd.query_devices(in_idx)["name"]
    out_name = sd.query_devices(out_idx)["name"]
    in_block = int(in_sr * BLOCK_MS / 1000)

    print(f"[mic ] {in_name} @{in_sr}Hz")
    print(f"[out ] {out_name} @{out_sr}Hz")

    streamer = BaselineStreamer(MODEL, threads=4)

    rs_in = soxr.ResampleStream(in_sr, SR_MODEL, 1, dtype="float32")
    rs_out = soxr.ResampleStream(SR_MODEL, out_sr, 1, dtype="float32")

    def read_params() -> dict:
        dsp = load_config()["dsp"]
        atten_db = dsp.getfloat("attenuation_limit_db", 0.0)
        return {
            "in_gain": 10.0 ** (dsp.getfloat("input_gain_db", 8.0) / 20.0),
            "atten_db": atten_db,
            "out_gain": 10.0 ** (dsp.getfloat("output_gain_db", 0.0) / 20.0),
            "monitor": 10.0 ** (dsp.getfloat("monitor_gain_db", -100.0) / 20.0),
        }

    p = read_params()
    print(f"[knob] atten={p['atten_db']:.0f}dB pre_gain={20 * np.log10(p['in_gain']):+.1f}dB "
          f"(hot-reload desde config.ini)")

    dump_raw = wave.open("debug_raw_16k.wav", "wb")
    dump_raw.setnchannels(1)
    dump_raw.setsampwidth(2)
    dump_raw.setframerate(SR_MODEL)
    dump_wet = wave.open("debug_wet_16k.wav", "wb")
    dump_wet.setnchannels(1)
    dump_wet.setsampwidth(2)
    dump_wet.setframerate(SR_MODEL)

    def dump(raw_frame: np.ndarray, wet_frame: np.ndarray) -> None:
        dump_raw.writeframes((np.clip(raw_frame, -1, 1) * 32767).astype(np.int16).tobytes())
        dump_wet.writeframes((np.clip(wet_frame, -1, 1) * 32767).astype(np.int16).tobytes())

    q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
    stats = {"in": 0, "drop": 0, "resync": 0, "sumsq": 0.0, "n": 0}

    def audio_callback(indata, _frames, _time, status):
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        try:
            q.put_nowait(mono)
            stats["in"] += 1
        except queue.Full:
            stats["drop"] += 1

    with sd.InputStream(device=in_idx, samplerate=in_sr, channels=1,
                        blocksize=in_block, dtype="float32",
                        callback=audio_callback) as in_stream, \
         sd.OutputStream(device=out_idx, samplerate=out_sr, channels=1,
                         blocksize=int(out_sr * BLOCK_MS / 1000),
                         dtype="float32") as out_stream:

        print("\n[ON] Supresion activa. Ctrl+C para salir.")
        print("[tip] edita attenuation_limit_db en config.ini -> se aplica solo (hot-reload)\n")

        pcm_buf = np.zeros(0, dtype=np.float32)
        raw_buf = np.zeros(0, dtype=np.float32)
        rms_acc = [0.0, 0]
        dry_hist: deque[np.ndarray] = deque(maxlen=4)
        t_report = time.perf_counter()
        try:
            while True:
                try:
                    block48 = q.get(timeout=1.0)
                except queue.Empty:
                    continue
                x16 = rs_in.resample_chunk(block48, last=False).astype(np.float32)
                pcm_buf = np.concatenate([pcm_buf, x16])
                raw_buf = np.concatenate([raw_buf, x16])

                n_frames = len(pcm_buf) // FRAME_LEN
                for _ in range(n_frames):
                    # resync anti-drift entre relojes mic/CABLE
                    if q.qsize() > 120:
                        pcm_buf = pcm_buf[FRAME_LEN:]
                        raw_buf = raw_buf[FRAME_LEN:]
                        stats["resync"] += 1
                        continue
                    frame16 = pcm_buf[:FRAME_LEN]
                    raw16 = raw_buf[:FRAME_LEN]
                    pcm_buf = pcm_buf[FRAME_LEN:]
                    raw_buf = raw_buf[FRAME_LEN:]

                    rms_acc[0] += float(np.mean(frame16 ** 2))
                    rms_acc[1] += 1

                    # hot-reload de knobs cada ~10 frames (~100ms)
                    if stats["in"] % 10 == 0:
                        p = read_params()

                    proc_in = frame16 * p["in_gain"]
                    clean16 = streamer.process_block(proc_in)
                    dry_hist.append(raw16.copy())
                    dry4 = dry_hist[0]

                    # attenuation limit ALINEADO (sin eco): 0=supresion maxima, 20=sin supresion
                    w_raw = p["atten_db"] / 20.0
                    wet16 = (1.0 - w_raw) * clean16 + w_raw * raw16
                    wet16 *= p["out_gain"]
                    wet16 = wet16 * (1 - p["monitor"]) + raw16 * p["monitor"]
                    dump(raw16, wet16)

                    y48 = rs_out.resample_chunk(wet16, last=False).astype(np.float32)
                    if len(y48):
                        try:
                            out_stream.write(y48.reshape(-1, 1))
                        except Exception as e:
                            print(f"[warn] write: {e}")

                if time.perf_counter() - t_report > 10:
                    in_db = 10 * np.log10(rms_acc[0] / max(rms_acc[1], 1) + 1e-12)
                    print(f"[stats] in={stats['in']} drop={stats['drop']} "
                          f"queue={q.qsize()} resync={stats['resync']} "
                          f"input_rms={in_db:.1f}dB atten={p['atten_db']:.0f}dB "
                          f"pre_gain={20 * np.log10(p['in_gain']):+.1f}dB")
                    stats["in"] = stats["drop"] = 0
                    stats["resync"] = 0
                    rms_acc = [0.0, 0]
                    t_report = time.perf_counter()
        except KeyboardInterrupt:
            dump_raw.close()
            dump_wet.close()
            print("\n[OFF] Saliendo...")


if __name__ == "__main__":
    main()
