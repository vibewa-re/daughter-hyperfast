"""Zero-dependency Python bindings for the Daughter AVX2+FMA3+F16C CPU Engine."""
import ctypes
import os
from typing import List, Tuple

_ROOT = os.path.dirname(os.path.abspath(__file__))
_BUILD_DIR = os.path.join(_ROOT, "build")

CPU_PRECISION_FP32 = 0
CPU_PRECISION_FP16 = 1
CPU_PRECISION_AUTO = 2


def _load_lib():
    is_win = os.name == "nt"
    lib_name = "daughter_cpu.dll" if is_win else "libdaughter_cpu.so"

    candidates = []
    env_path = os.environ.get("DAUGHTER_CPU_LIB_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.append(os.path.join(_BUILD_DIR, lib_name))
    candidates.append(os.path.join(_ROOT, lib_name))

    lib_path = next((p for p in candidates if os.path.exists(p)), None)
    if lib_path is None:
        raise FileNotFoundError(
            f"Compiled CPU engine library ({lib_name}) not found in {candidates}. "
            f"Run build_cpu.ps1 (Windows) or build_cpu.sh (Linux), or set DAUGHTER_CPU_LIB_PATH."
        )

    if is_win and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.dirname(os.path.abspath(lib_path)))
    lib = ctypes.CDLL(lib_path)

    lib.daughter_cpu_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.daughter_cpu_create.restype = ctypes.c_void_p

    lib.daughter_cpu_destroy.argtypes = [ctypes.c_void_p]
    lib.daughter_cpu_destroy.restype = None

    lib.daughter_cpu_num_threads.argtypes = [ctypes.c_void_p]
    lib.daughter_cpu_num_threads.restype = ctypes.c_int

    lib.daughter_cpu_vocab_size.argtypes = [ctypes.c_void_p]
    lib.daughter_cpu_vocab_size.restype = ctypes.c_int

    lib.daughter_cpu_period.argtypes = [ctypes.c_void_p]
    lib.daughter_cpu_period.restype = ctypes.c_int

    lib.daughter_cpu_vocab_token.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.daughter_cpu_vocab_token.restype = ctypes.c_char_p

    lib.daughter_cpu_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int
    ]
    lib.daughter_cpu_encode.restype = ctypes.c_int

    lib.daughter_cpu_decode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p, ctypes.c_int
    ]
    lib.daughter_cpu_decode.restype = ctypes.c_int

    lib.daughter_cpu_generate_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.daughter_cpu_generate_batch.restype = ctypes.c_int

    lib.daughter_cpu_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.daughter_cpu_forward.restype = ctypes.c_int

    return lib


class DaughterCPU:
    def __init__(self, model_dir: str = os.path.join(_ROOT, "daughter-eim1"), num_threads: int = 0):
        self._lib = _load_lib()
        self._handle = self._lib.daughter_cpu_create(
            os.path.abspath(model_dir).encode("utf-8"), int(num_threads)
        )
        if not self._handle:
            raise RuntimeError(f"Failed to load Daughter CPU engine from {model_dir}")
        self.num_threads = self._lib.daughter_cpu_num_threads(self._handle)
        self.vocab_size = self._lib.daughter_cpu_vocab_size(self._handle)
        self.period = self._lib.daughter_cpu_period(self._handle)
        self.vocab = [
            self._lib.daughter_cpu_vocab_token(self._handle, i).decode("utf-8")
            for i in range(self.vocab_size)
        ]
        self.id = {ch: i for i, ch in enumerate(self.vocab)}
        self.last_ms = 0.0

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.daughter_cpu_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def encode(self, text: str) -> List[int]:
        return [self.id.get(ch, 1) for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)

    def _prec_code(self, precision: str) -> int:
        if precision == "fp32":
            return CPU_PRECISION_FP32
        if precision == "fp16":
            return CPU_PRECISION_FP16
        if precision == "auto":
            return CPU_PRECISION_AUTO
        raise ValueError(f"Unknown precision: {precision}")

    def generate(
        self,
        text: str = "~",
        n: int = 80,
        temperature: float = 0.85,
        seed: int = 0,
        precision: str = "auto",
        num_threads: int = 0,
    ) -> str:
        ids = self.encode(text)
        p_arr = (ctypes.c_int * len(ids))(*ids)
        out_arr = (ctypes.c_int * n)()
        ms = ctypes.c_double(0.0)
        rc = self._lib.daughter_cpu_generate_batch(
            self._handle,
            p_arr,
            len(ids),
            1,
            n,
            float(temperature),
            int(seed),
            self._prec_code(precision),
            int(num_threads),
            out_arr,
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"daughter_cpu_generate_batch failed with code {rc}")
        self.last_ms = ms.value
        return text + self.decode(out_arr)

    def generate_batch(
        self,
        text: str = "~",
        batch_size: int = 72,
        n: int = 80,
        temperature: float = 0.85,
        seed: int = 0,
        precision: str = "auto",
        num_threads: int = 0,
        decode_text: bool = True,
    ):
        ids = self.encode(text)
        p_arr = (ctypes.c_int * len(ids))(*ids)
        total = batch_size * n
        out_arr = (ctypes.c_int * total)()
        ms = ctypes.c_double(0.0)
        rc = self._lib.daughter_cpu_generate_batch(
            self._handle,
            p_arr,
            len(ids),
            batch_size,
            n,
            float(temperature),
            int(seed),
            self._prec_code(precision),
            int(num_threads),
            out_arr,
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"daughter_cpu_generate_batch failed with code {rc}")
        self.last_ms = ms.value
        if not decode_text:
            return out_arr
        return [text + self.decode(out_arr[b * n : (b + 1) * n]) for b in range(batch_size)]

    def forward_ids(
        self,
        ids_batch: List[List[int]],
        precision: str = "fp32",
        num_threads: int = 0,
    ) -> Tuple[ctypes.Array, float]:
        B = len(ids_batch)
        T = len(ids_batch[0])
        flat = [tok for row in ids_batch for tok in row]
        in_arr = (ctypes.c_int * (B * T))(*flat)
        out_arr = (ctypes.c_float * (B * T * self.vocab_size))()
        ms = ctypes.c_double(0.0)
        rc = self._lib.daughter_cpu_forward(
            self._handle,
            in_arr,
            B,
            T,
            self._prec_code(precision),
            int(num_threads),
            out_arr,
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"daughter_cpu_forward failed with code {rc}")
        self.last_ms = ms.value
        return out_arr, ms.value
