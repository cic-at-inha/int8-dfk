"""CPU-only contract tests for the INT8-DFK SM120 release package."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_python_and_cpp_schema_sha256_match():
    from int8_scf import _native_abi

    hpp = (REPO_ROOT / "csrc" / "include" / "int8dfk_config.hpp").read_text()
    m = re.search(r'kSchemaSha256\[\]\s*=\s*"([0-9a-f]{64})"', hpp)
    assert m is not None, "kSchemaSha256 not found in int8dfk_config.hpp"
    assert m.group(1) == _native_abi.SCHEMA_SHA256

    hdr = (REPO_ROOT / "csrc" / "include" / "int8dfk.h").read_text()
    m_abi = re.search(r"INT8DFK_ABI_VERSION\s*=\s*(\d+)|#define\s+INT8DFK_ABI_VERSION\s+(\d+)", hdr)
    assert m_abi is not None, "INT8DFK_ABI_VERSION not found in int8dfk.h"
    cpp_abi = int(m_abi.group(1) or m_abi.group(2))
    assert cpp_abi == _native_abi.ABI_VERSION


def test_run_params_tiers_and_validation():
    from int8_scf import RunParams

    p_res = RunParams(kdig=5, tier="resident", lblk=384)
    assert p_res.tier == "resident"
    assert p_res.kdig == 5

    p_stream = RunParams(kdig=5, tier="stream", lblk=384)
    assert p_stream.tier == "stream"

    p_disk = RunParams(kdig=5, tier="disk", host_budget_gb=4.0, disk_dir="/tmp/int8_test")
    assert p_disk.tier == "disk"
    assert p_disk.host_budget_gb == 4.0
    assert p_disk.disk_dir == "/tmp/int8_test"

    with pytest.raises(ValueError):
        RunParams(lblk=100)  # must be a multiple of 128

    with pytest.raises(ValueError):
        RunParams(tier="invalid_tier")


def test_native_library_candidate_resolution(monkeypatch, tmp_path):
    from int8_scf import native

    monkeypatch.setenv("INT8DFK_NATIVE_DIR", str(tmp_path))
    monkeypatch.delenv("INT8DFK_NATIVE_LIB", raising=False)
    cands = native._library_candidates()
    assert cands[0] == tmp_path / "libint8dfk_core.so"
    assert any(p.parts[-3:] == ("build", "fusion", "libint8dfk_core.so") for p in cands)


def test_bundled_benchmark_xyz_readable():
    from xyz_io import load_xyz_to_pyscf_atom

    xyz_files = sorted((REPO_ROOT / "benchmarks" / "molecules").rglob("*.xyz"))
    assert len(xyz_files) >= 30
    for xyz in xyz_files:
        atoms, charge, spin = load_xyz_to_pyscf_atom(xyz)
        assert len(atoms.splitlines()) > 0
        assert isinstance(charge, int) and isinstance(spin, int)


def test_metric_aot_codegen_runs_without_gpu(tmp_path):
    script = REPO_ROOT / "csrc" / "core" / "generate_metric_aot.py"
    out_dir = tmp_path / "metric_aot"
    proc = subprocess.run(
        [sys.executable, str(script), "--out-dir", str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "49 metric kernels" in proc.stdout
    assert (out_dir / "aot_metric_dispatch.cu").is_file()
    assert (out_dir / "aot_metric_sources.mk").is_file()
    assert len(list(out_dir.glob("aot_metric_lp*_lq*.cu"))) == 49


def test_sm100_aot_codegen_runs_without_gpu(tmp_path):
    script = REPO_ROOT / "csrc" / "kernels_sm100" / "generate_aot_instantiations.py"
    out_dir = tmp_path / "sm100_aot"
    proc = subprocess.run(
        [sys.executable, str(script), "--out-dir", str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "512 SM100 AOT G1 units" in proc.stdout
    assert (out_dir / "aot_g1_tridir_dispatch.cu").is_file()
    assert (out_dir / "aot_g1_sources.mk").is_file()
    assert len(list(out_dir.glob("aot_g1_tridir_*.cu"))) == 513


@pytest.mark.parametrize("script_name", ["run_purek.py", "run_scf.py"])
def test_benchmark_cli_help(script_name):
    script = REPO_ROOT / "benchmarks" / script_name
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--xyz" in proc.stdout
    assert "--mode" in proc.stdout
