"""ctypes binding of libcbemu_dfk.so (ABI in src/cbemu_abi.h).

Used by the backend unit test, the P1 GEMM fixture and the optional GPU4PySCF
cross-check, so all three exercise the same compiled backend as the core hook.
Device pointers are plain integers (e.g. CuPy `array.data.ptr`).
"""
import ctypes
import json
import os
from pathlib import Path

# CBEMU_LIB selects another build (e.g. native/cbH/libcbemu_dfk.so); default = build/backend (cbG)
DEFAULT_LIB = Path(os.environ.get('CBEMU_LIB') or Path(__file__).resolve().parents[1] / 'build/backend/libcbemu_dfk.so')
ABI_VERSION = 3   # v2: G2 TRI (+ min width), TILESKIP unpack; v3: screened G1 (SCR)
ORIENT = {'NN': 0, 'NT': 1, 'TT': 2, 'SCR': 3}
G2MODE = {'gemm': 0, 'syrk': 1, 'tri': 2}
UNPACK = {'scatter': 0, 'tile': 1, 'tileskip': 2}
STRATEGY = {'default': 0, 'performant': 1, 'eager': 2}
CONTROL = {'dynamic': 0, 'fixed': 1}


class Config(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in (
        'math', 'strategy', 'control', 'bits_g1', 'bits_g2', 'offset', 'special',
        'g1_orient', 'g2_mode', 'unpack', 'verify', 'g2_blocks', 'g2_min_width', 'g1_tile', 'g1_kq',
        'reserved')]


_vp, _i32, _i64, _f64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_double


class Api(ctypes.Structure):
    _fields_ = [
        ('abi_version', ctypes.c_int32),
        ('create', ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(Config), _vp, ctypes.POINTER(_vp))),
        ('set_workspace', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _vp, ctypes.c_size_t)),
        ('attach', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _vp, _vp, _i64, _i64, _i32)),
        ('unpack', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _i64, _i32, _i32, _vp)),
        ('g1', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _vp, _i32, _i32, _vp, _i32, _f64, _vp)),
        ('g2', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _vp, _i32, _i32, _f64, _vp)),
        ('finish_k', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _vp)),
        ('j', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _vp, _vp, _vp)),
        ('receipt', ctypes.CFUNCTYPE(ctypes.c_int, _vp, ctypes.c_char_p, ctypes.c_size_t)),
        ('destroy', ctypes.CFUNCTYPE(None, _vp)),
        ('dense_elements', ctypes.CFUNCTYPE(ctypes.c_int, _vp, _i32, ctypes.POINTER(_i64))),
    ]


def make_config(math='native', strategy='default', control='fixed', bits_g1=0, bits_g2=0, offset=0,
                special=-1, orient='NT', g2='gemm', unpack='scatter', verify=0, g2_blocks=None, g2_min_width=0,
                g1_tile=None, g1_kq=None):
    if g2_blocks is None:
        g2_blocks = 2 if g2 == 'tri' else 0
    if orient == 'SCR':
        g1_tile = 1 if g1_tile is None else g1_tile
        g1_kq = 64 if g1_kq is None else g1_kq
    else:
        g1_tile, g1_kq = g1_tile or 0, g1_kq or 0
    return Config(math=1 if math == 'emulated' else 0, strategy=STRATEGY[strategy], control=CONTROL[control],
                  bits_g1=bits_g1, bits_g2=bits_g2, offset=offset, special=special, g1_orient=ORIENT[orient],
                  g2_mode=G2MODE[g2], unpack=UNPACK[unpack], verify=verify, g2_blocks=g2_blocks,
                  g2_min_width=g2_min_width, g1_tile=g1_tile, g1_kq=g1_kq, reserved=0)


class CbemuError(RuntimeError):
    pass


def _check(code, what):
    if code:
        kind = 'cuda' if 1000 <= code < 2000 else 'cublas' if 2000 <= code < 3000 else 'backend'
        raise CbemuError(f'{what} failed: code {code} ({kind} {code % 1000})')


class Backend:
    """One backend instance bound to one CUDA stream (pointer value)."""

    _lib = None
    _api = None

    @classmethod
    def load(cls, path=DEFAULT_LIB):
        if cls._api is None:
            cls._lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
            get = cls._lib.cbemu_get_api
            get.restype = ctypes.POINTER(Api)
            get.argtypes = [ctypes.c_int32]
            ptr = get(ABI_VERSION)
            if not ptr:
                raise CbemuError('ABI version mismatch')
            cls._api = ptr.contents
        return cls._api

    def __init__(self, cfg, stream_ptr, path=DEFAULT_LIB):
        self.api = self.load(path)
        self.cfg = cfg
        handle = ctypes.c_void_p()
        _check(self.api.create(ctypes.byref(cfg), ctypes.c_void_p(stream_ptr), ctypes.byref(handle)), 'create')
        self.h = handle

    def set_workspace(self, ptr, nbytes):
        _check(self.api.set_workspace(self.h, ctypes.c_void_p(ptr), nbytes), 'set_workspace')

    def attach(self, tri_ptr, pairs_ptr, nslots, naux, nao):
        _check(self.api.attach(self.h, ctypes.c_void_p(tri_ptr), ctypes.c_void_p(pairs_ptr), nslots, naux, nao),
               'attach')

    def unpack(self, l0, l_valid, nL, dense_ptr):
        _check(self.api.unpack(self.h, l0, l_valid, nL, ctypes.c_void_p(dense_ptr)), 'unpack')

    def g1(self, c_ptr, ldc, nocc, dense_ptr, nL, alpha, t_ptr):
        _check(self.api.g1(self.h, ctypes.c_void_p(c_ptr), ldc, nocc, ctypes.c_void_p(dense_ptr), nL, alpha,
                           ctypes.c_void_p(t_ptr)), 'g1')

    def g2(self, t_ptr, nL, nocc, beta, k_ptr):
        _check(self.api.g2(self.h, ctypes.c_void_p(t_ptr), nL, nocc, beta, ctypes.c_void_p(k_ptr)), 'g2')

    def finish_k(self, k_ptr):
        _check(self.api.finish_k(self.h, ctypes.c_void_p(k_ptr)), 'finish_k')

    def j(self, dm_ptr, scratch_ptr, j_ptr):
        _check(self.api.j(self.h, ctypes.c_void_p(dm_ptr), ctypes.c_void_p(scratch_ptr), ctypes.c_void_p(j_ptr)), 'j')

    def dense_elements(self, nL):
        out = ctypes.c_int64()
        _check(self.api.dense_elements(self.h, nL, ctypes.byref(out)), 'dense_elements')
        return out.value

    def receipt(self):
        buf = ctypes.create_string_buffer(1 << 16)
        _check(self.api.receipt(self.h, buf, len(buf)), 'receipt')
        return json.loads(buf.value.decode())

    def close(self):
        # Call explicitly (or use `with`): a destructor at interpreter teardown
        # would run after CuPy released the stream/context the handles use.
        if self.h:
            self.api.destroy(self.h)
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
