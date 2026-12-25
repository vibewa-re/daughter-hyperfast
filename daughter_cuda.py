"""Zero-dependency Python bindings for the Daughter CUDA Megakernel Engine."""
import ctypes
import os
from typing import List, Optional, Tuple

_ROOT = os.path.dirname(os.path.abspath(__file__))
_BUILD_DIR = os.path.join(_ROOT, "build")

PRECISION_FP32 = 0
PRECISION_FP16 = 1
PRECISION_FP16_TC = 2
PRECISION_FP16_COOP = 3
PRECISION_AUTO = 4
PRECISION_PTX_B1 = 5
PRECISION_PTX_TC = 6


def _load_lib():
    is_win = os.name == "nt"
    lib_name = "daughter_engine.dll" if is_win else "libdaughter_engine.so"

    candidates = []
    env_path = os.environ.get("DAUGHTER_LIB_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.append(os.path.join(_BUILD_DIR, lib_name))
    candidates.append(os.path.join(_ROOT, lib_name))

    lib_path = next((p for p in candidates if os.path.exists(p)), None)
    if lib_path is None:
        raise FileNotFoundError(
            f"Compiled engine library ({lib_name}) not found in {candidates}. "
            f"Run build.ps1 (Windows) or build.sh (Linux), or set DAUGHTER_LIB_PATH."
        )

    if is_win and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.dirname(os.path.abspath(lib_path)))
    lib = ctypes.CDLL(lib_path)

    lib.daughter_create.argtypes = [ctypes.c_char_p]
    lib.daughter_create.restype = ctypes.c_void_p

    lib.daughter_destroy.argtypes = [ctypes.c_void_p]
    lib.daughter_destroy.restype = None

    lib.daughter_vocab_size.argtypes = [ctypes.c_void_p]
    lib.daughter_vocab_size.restype = ctypes.c_int

    lib.daughter_period.argtypes = [ctypes.c_void_p]
    lib.daughter_period.restype = ctypes.c_int

    lib.daughter_vocab_token.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.daughter_vocab_token.restype = ctypes.c_char_p

    lib.daughter_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int
    ]
    lib.daughter_encode.restype = ctypes.c_int

    lib.daughter_decode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p, ctypes.c_int
    ]
    lib.daughter_decode.restype = ctypes.c_int

    lib.daughter_generate_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.daughter_generate_batch.restype = ctypes.c_int

    lib.daughter_generate_varprompts.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.daughter_generate_varprompts.restype = ctypes.c_int

    lib.daughter_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.daughter_forward.restype = ctypes.c_int

    return lib


class DaughterCUDA:
    def __init__(self, model_dir: str = os.path.join(_ROOT, "daughter-eim1")):
        self._lib = _load_lib()
        self._handle = self._lib.daughter_create(os.path.abspath(model_dir).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to load Daughter CUDA engine from {model_dir}")
        self.vocab_size = self._lib.daughter_vocab_size(self._handle)
        self.period = self._lib.daughter_period(self._handle)
        self.vocab = [
            self._lib.daughter_vocab_token(self._handle, i).decode("utf-8")
            for i in range(self.vocab_size)
        ]
        self.id = {ch: i for i, ch in enumerate(self.vocab)}

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.daughter_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def encode(self, text: str) -> List[int]:
        return [self.id.get(ch, 1) for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)

    def _prec_code(self, precision: str) -> int:
        if precision == "fp32":
            return PRECISION_FP32
        if precision == "fp16":
            return PRECISION_FP16
        if precision in ("fp16_tc", "tc"):
            return PRECISION_FP16_TC
        if precision in ("fp16_coop", "coop"):
            return PRECISION_FP16_COOP
        if precision == "auto":
            return PRECISION_AUTO
        if precision in ("ptx", "ptx_b1"):
            return PRECISION_PTX_B1
        if precision == "ptx_tc":
            return PRECISION_PTX_TC
        raise ValueError(f"Unknown precision: {precision}")

    def generate(
        self,
        text: str = "~",
        n: int = 80,
        temperature: float = 0.85,
        seed: int = 0,
        precision: str = "fp16",
    ) -> str:
        ids = self.encode(text)
        p_arr = (ctypes.c_int * len(ids))(*ids)
        out_arr = (ctypes.c_int * n)()
        kms = ctypes.c_float(0.0)
        rc = self._lib.daughter_generate_batch(
            self._handle,
            p_arr,
            len(ids),
            1,
            n,
            float(temperature),
            int(seed),
            self._prec_code(precision),
            out_arr,
            ctypes.byref(kms),
        )
        if rc != 0:
            raise RuntimeError(f"daughter_generate_batch failed with code {rc}")
        self.last_kernel_ms = kms.value
        return text + self.decode(out_arr)

    def generate_batch(
        self,
        text: str = "~",
        batch_size: int = 64,
        n: int = 80,
        temperature: float = 0.85,
        seed: int = 0,
        precision: str = "fp16",
        decode_text: bool = True,
    ):
        ids = self.encode(text)
        p_arr = (ctypes.c_int * len(ids))(*ids)
        total = batch_size * n
        out_arr = (ctypes.c_int * total)()
        kms = ctypes.c_float(0.0)
        rc = self._lib.daughter_generate_batch(
            self._handle,
            p_arr,
            len(ids),
            batch_size,
            n,
            float(temperature),
            int(seed),
            self._prec_code(precision),
            out_arr,
            ctypes.byref(kms),
        )
        if rc != 0:
            raise RuntimeError(f"daughter_generate_batch failed with code {rc}")
        self.last_kernel_ms = kms.value
        if not decode_text:
            return out_arr
        return [text + self.decode(out_arr[b * n : (b + 1) * n]) for b in range(batch_size)]

    def forward_ids(
        self,
        ids_batch: List[List[int]],
        precision: str = "fp32",
    ) -> Tuple[ctypes.Array, float]:
        B = len(ids_batch)
        T = len(ids_batch[0])
        flat = [tok for row in ids_batch for tok in row]
        in_arr = (ctypes.c_int * (B * T))(*flat)
        out_arr = (ctypes.c_float * (B * T * self.vocab_size))()
        kms = ctypes.c_float(0.0)
        rc = self._lib.daughter_forward(
            self._handle,
            in_arr,
            B,
            T,
            self._prec_code(precision),
            out_arr,
            ctypes.byref(kms),
        )
        if rc != 0:
            raise RuntimeError(f"daughter_forward failed with code {rc}")
        self.last_kernel_ms = kms.value
        return out_arr, kms.value
