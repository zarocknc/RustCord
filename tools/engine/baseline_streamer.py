"""Streamet minimalista para el grafo baseline de DPDFNet (streaming nativo, estado explicito).

Pipeline por frame de 10ms @16kHz (160 samples):
  1. buf = stft_tail(160) + pcm(160)  -> frame de 320
  2. frame * ventana vorbis -> rfft -> spec [161,2]
  3. sess.run(spec, state_in) -> spec_e, state_out   (features ERB/RNN van DENTRO del grafo)
  4. irfft(spec_e) * ventana -> overlap-add con ola_tail -> 160 samples de salida
"""
import numpy as np
import onnxruntime as ort
from fast_dpdfnet.dsp import make_vorbis_window

HOP = 160          # 10ms @16kHz
NFFT = 320


class BaselineStreamer:
    def __init__(self, model_path: str, threads: int = 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.spec_in = self.sess.get_inputs()[0].name
        self.state_in = self.sess.get_inputs()[1].name
        self.win = make_vorbis_window(NFFT).astype(np.float32)
        self.state = np.zeros(38256, dtype=np.float32)
        self.stft_tail = np.zeros(HOP, dtype=np.float32)
        self.ola_tail = np.zeros(HOP, dtype=np.float32)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        """block: 160 samples float32 @16kHz -> 160 samples limpios @16kHz"""
        block = np.asarray(block, dtype=np.float32)
        buf = np.concatenate([self.stft_tail, block])
        self.stft_tail = block.copy()

        frame = buf * self.win
        spec = np.fft.rfft(frame)
        spec_io = np.stack([spec.real.astype(np.float32), spec.imag.astype(np.float32)], axis=-1)[None, None]

        spec_e, self.state = self.sess.run(
            None, {self.spec_in: spec_io, self.state_in: self.state}
        )
        c = spec_e[0, 0, :, 0] + 1j * spec_e[0, 0, :, 1]
        td = (np.fft.irfft(c, n=NFFT) * self.win).astype(np.float32)

        out = self.ola_tail + td[:HOP]
        self.ola_tail = td[HOP:].copy()
        return out.astype(np.float32)

    def process_array(self, x: np.ndarray) -> np.ndarray:
        """Procesa un array completo (pad a multiplo de 160). Devuelve len(x) samples."""
        x = np.asarray(x, dtype=np.float32)
        rem = len(x) % HOP
        if rem:
            x = np.pad(x, (0, HOP - rem))
        out = np.zeros(len(x), dtype=np.float32)
        for pos in range(0, len(x), HOP):
            out[pos : pos + HOP] = self.process_block(x[pos : pos + HOP])
        return out[: len(x) if rem == 0 else len(x)]
