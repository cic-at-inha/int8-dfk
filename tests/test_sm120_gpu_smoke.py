"""GPU smoke tests for compiled SM120 INT8-DFK libraries.

Skipped automatically on machines without CuPy, PySCF, CUDA, or a built
``libint8dfk_core.so``. Run on an SM120 GPU node with:

    pytest -m gpu tests/test_sm120_gpu_smoke.py
"""
from __future__ import annotations

import pytest


@pytest.mark.gpu
def test_h2o_def2tzvp_scf_matches_pyscf_df_rhf():
    cp = pytest.importorskip("cupy")
    pyscf = pytest.importorskip("pyscf")
    from pyscf import df as pyscf_df
    from pyscf import gto, scf as pyscf_scf

    from int8_scf import Int8DFK, RunParams
    from int8_scf.native import available

    if not available():
        pytest.skip("libint8dfk_core.so not built yet (run `make -C csrc`)")

    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
        basis="def2-tzvp",
        verbose=0,
    )
    auxbasis = pyscf_df.make_auxbasis(mol, mp2fit=False)

    mf_ref = pyscf_scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf_ref.conv_tol = 1e-10
    e_ref = float(mf_ref.kernel())
    assert mf_ref.converged

    with Int8DFK(mol, auxbasis=auxbasis, params=RunParams(kdig=5, tier="resident"), verbose=False) as dfk:
        res = dfk.scf(conv_tol=1e-9, max_cycle=60)
        cp.cuda.Device().synchronize()

    assert res["converged"]
    assert abs(float(res["e_tot"]) - e_ref) < 1e-7


@pytest.mark.gpu
def test_zc32_gpu_lossless_roundtrip():
    cp = pytest.importorskip("cupy")
    from int8_scf.zc32 import Zc32Codec

    codec = Zc32Codec()
    for n in (0, 1, 31, 32, 33, 1023, 1024, 1025, 262145):
        raw = cp.zeros(n, dtype=cp.int8)
        if n:
            raw[::37] = cp.arange((n + 36) // 37, dtype=cp.int32).astype(cp.int8)
        encoded = codec.encode(raw)
        got = cp.empty_like(raw)
        codec.decode(encoded, out=got)
        cp.cuda.Stream.null.synchronize()
        assert bool(cp.array_equal(raw, got)), n
