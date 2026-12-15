from __future__ import annotations

import operator
import os
import time


def _full_traj() -> bool:
    """Diagnostic: return every cycle's energy, not just the tail."""
    from .params import knob_b
    return knob_b("INT8_SCF_FULL_TRAJ")


def _new_mf(mol, auxbasis, conv_tol, *, full_jk):
    from .kernel_cache import activate_native_assets
    activate_native_assets()
    if int(getattr(mol, "spin", 0)):
        try:
            from gpu4pyscf.scf import UHF
        except ImportError as exc:
            raise ImportError(
                "native UHF requires the gpu4pyscf openshell driver; install "
                "int8-dfk[openshell]") from exc
        mf = UHF(mol)
    else:
        # Import the narrow RHF driver directly.  g4x DF setup is never reached
        # when full native get_jk is installed below.
        from g4x.scf import RHF
        mf = RHF(mol)
    mf = mf.density_fit(auxbasis=auxbasis)

    #
    #
    import cupy as cp
    h1e = cp.asarray(mf.get_hcore())
    s1e = cp.asarray(mf.get_ovlp())
    # Taking it from `pyscf.scf.hf.RHF` alongside hcore/ovlp looked like the
    # same "CPU primitive boundary" decision, but it is not: hcore and ovlp are
    # matrices both arms agree on (measured 3.4e-13 and 9.8e-16), while the two
    # `minao` guesses differ by **6.8e-2 max-abs (3.2e-2 relative)** with traces
    # 291.11 against 298.22.  Starting the two arms from different densities
    # makes every cycle-by-cycle comparison meaningless -- the first iterate
    # already differed by 1.4e-2 Hartree -- and it is the reason the arms
    # disagreed on cycle counts.
    dm0 = mf.get_init_guess(mol, mf.init_guess)
    mf.get_hcore = lambda *_args, **_kwargs: h1e
    mf.get_ovlp = lambda *_args, **_kwargs: s1e
    mf.get_init_guess = lambda *_args, **_kwargs: dm0
    mf.verbose = 0
    mf.conv_tol = conv_tol
    mf.max_cycle = 60
    return mf


def prepare_scf_async(mol, auxbasis, conv_tol=1e-8, *, full_jk=True):
    """Compatibility alias for backend-neutral SCF preparation."""
    from .scf_prep import prepare_scf_async as shared_prepare
    return shared_prepare(mol, auxbasis, conv_tol=conv_tol)


def run_scf(mol, auxbasis, engine, conv_tol=1e-8, full_jk=True, prep=None,
            diis_space: int | None = None,
            diis_start_cycle: int | None = None,
            max_cycle: int | None = None,
            level_shift: float | None = None,
            capture_orbitals: bool = False):
    """Run RHF/UHF with native JK while retaining the historical result shape."""
    if engine is None or not hasattr(engine, "get_jk"):
        raise TypeError("native SCF requires a native get_jk engine")

    dm0 = None
    if prep is not None:
        from .scf_prep import consume_scf_prep
        mf, dm0, prep_error = consume_scf_prep(prep)
        if mf is None:
            print(f"    ([warn] native SCF prep failed; falling back to sequential path: "
                  f"{type(prep_error).__name__})", flush=True)
            prep = None
    if prep is None:
        mf = _new_mf(mol, auxbasis, conv_tol, full_jk=full_jk)

    # Convergence-policy A/B only.  This changes neither the JK precision nor
    # either convergence threshold; it merely delays eviction of old DIIS
    # vectors.  Keep ``None`` equivalent to the driver's exact default.
    if diis_space is not None:
        try:
            configured_diis_space = operator.index(diis_space)
        except TypeError as exc:
            raise ValueError("diis_space must be an integer >= 2") from exc
        if isinstance(diis_space, bool):
            raise ValueError("diis_space must be an integer >= 2")
        diis_space = int(configured_diis_space)
        if diis_space < 2:
            raise ValueError("diis_space must be an integer >= 2")
        mf.diis_space = diis_space
        mf_diis = getattr(mf, "diis", None)
        if not isinstance(mf_diis, (bool, type(None))) and hasattr(mf_diis, "space"):
            mf_diis.space = diis_space
    if diis_start_cycle is not None:
        try:
            configured_diis_start = operator.index(diis_start_cycle)
        except TypeError as exc:
            raise ValueError("diis_start_cycle must be a nonnegative integer") from exc
        if isinstance(diis_start_cycle, bool) or configured_diis_start < 0:
            raise ValueError("diis_start_cycle must be a nonnegative integer")
        mf.diis_start_cycle = int(configured_diis_start)
    if max_cycle is not None:
        try:
            configured_max_cycle = operator.index(max_cycle)
        except TypeError as exc:
            raise ValueError("max_cycle must be a positive integer") from exc
        if isinstance(max_cycle, bool) or configured_max_cycle < 1:
            raise ValueError("max_cycle must be a positive integer")
        mf.max_cycle = int(configured_max_cycle)
    if level_shift is not None:
        shifted = float(level_shift)
        if not (shifted >= 0.0):
            raise ValueError("level_shift must be a nonnegative float")
        mf.level_shift = shifted

    trajectory: list[float] = []
    cycle_metrics: list[dict[str, object]] = []
    callback_times: list[float] = []
    record_full_trajectory = _full_traj()

    def _host_scalar(value) -> float:
        """Materialise an already-computed scalar for diagnostic output only."""
        item = getattr(value, "item", None)
        return float(item() if callable(item) else value)

    def callback(envs):
        energy = float(envs["e_tot"])
        trajectory.append(energy)
        callback_times.append(time.perf_counter())
        if record_full_trajectory:
            # ``norm_gorb``/``norm_ddm`` are CuPy scalars.  Pulling them to the
            # host synchronises the cycle, so this ledger is deliberately
            # confined to INT8_SCF_FULL_TRAJ and cannot perturb production E2E.
            delta_e = energy - float(envs.get("last_hf_e", energy))
            norm_gorb = _host_scalar(envs["norm_gorb"])
            norm_ddm = _host_scalar(envs["norm_ddm"])
            energy_tol = float(envs.get("conv_tol", mf.conv_tol))
            gradient_tol = _host_scalar(envs.get(
                "conv_tol_grad", getattr(mf, "conv_tol_grad", energy_tol ** 0.5)))
            metric = {
                "cycle": int(envs.get("cycle", len(trajectory) - 1)),
                "e_tot": energy,
                "delta_e": delta_e,
                "norm_gorb": norm_gorb,
                "norm_ddm": norm_ddm,
                "energy_tol": energy_tol,
                "gradient_tol": gradient_tol,
                "energy_pass": int(abs(delta_e) < energy_tol),
                "gradient_pass": int(norm_gorb < gradient_tol),
            }
            mf_diis = envs.get("mf_diis")
            if mf_diis is not None and hasattr(mf_diis, "get_num_vec"):
                metric["diis_vectors"] = int(mf_diis.get_num_vec())
                metric["diis_head"] = int(getattr(mf_diis, "_head", -1))
                metric["diis_slots"] = [
                    int(slot) for slot in getattr(mf_diis, "_bookkeep", ())]
            cycle_metrics.append(metric)

    mf.callback = callback
    if full_jk:
        # Exactly legacy's wiring (`int8_scf/scf_loop.py:1820`): replacing
        # `get_jk` on the DF driver means its own FP64 `cderi` is never built,
        # and `_DFHF.get_veff` forms `vj - 0.5*vk` on the device.  There is no
        # `get_veff` override and no host round trip.  `NativeContext.get_jk`
        # reads the MO tags off the density itself, so the tagged AOT arm is
        # reached without glue.
        from .g4x_compat import eigen_tagged_density as _eigen_tag
        _engine_get_jk = engine.get_jk

        def get_jk_tagged(mol_=None, dm=None, hermi=1, with_j=True,
                          with_k=True, omega=None, **kw):
            return _engine_get_jk(mol_, _eigen_tag(dm), hermi, with_j=with_j,
                                  with_k=with_k, omega=omega, **kw)

        mf.get_jk = get_jk_tagged
    else:
        # Compatibility mode: upstream J plus native K.  It is intentionally
        # explicit because it allows the upstream DF implementation to build its
        # own cderi; production native measurements use full_jk=True.
        original_get_jk = mf.get_jk

        def mixed_get_jk(mol_=None, dm=None, hermi=1, with_j=True, with_k=True,
                         omega=None, **kwargs):
            from .g4x_compat import eigen_tagged_density
            dm = eigen_tagged_density(dm)
            vj = None
            if with_j:
                vj, _ = original_get_jk(mol_, dm, hermi, with_j=True,
                                        with_k=False, omega=omega, **kwargs)
            vk = None
            if with_k:
                _, vk = engine.get_jk(mol_, dm, hermi, with_j=False,
                                      with_k=True, omega=omega, **kwargs)
            return vj, vk

        mf.get_jk = mixed_get_jk

    wall_begin = time.perf_counter()
    mf.kernel(dm0) if dm0 is not None else mf.kernel()
    wall = time.perf_counter() - wall_begin
    cycle_ms = [(callback_times[i] - callback_times[i - 1]) * 1e3
                for i in range(1, len(callback_times))]
    cycle_median = (sorted(cycle_ms)[len(cycle_ms) // 2]
                    if cycle_ms else float("nan"))
    stage_rows = list(getattr(mf, "scf_stage_ms", None) or [])
    stage_mode = os.environ.get("INT8_SCF_CYCLE_PROF", "0")

    def _stage_median(values):
        values = sorted(float(v) for v in values if v is not None)
        return values[len(values) // 2] if values else float("nan")
    steady = [row for row in stage_rows if row.get("cycle", -1) >= 1 and "jk" in row]
    init_rows = [row for row in stage_rows if row.get("cycle") == -1 and "jk" in row]
    k_med_ms = _stage_median(row["jk"] for row in steady)
    nonk_med_ms = _stage_median(
        sum(v for k, v in row.items() if k not in ("cycle", "jk")) for row in steady)
    result = {
        "e_tot": float(mf.e_tot),
        "converged": bool(mf.converged),
        "cycles": len(trajectory),
        "conv_tol_effective": float(getattr(mf, "conv_tol", conv_tol)),
        "diis_space": int(getattr(mf, "diis_space", 8)),
        "diis_start_cycle": int(getattr(mf, "diis_start_cycle", 1)),
        "max_cycle_effective": int(getattr(mf, "max_cycle", 60)),
        "damping_effective": float(getattr(mf, "damp", 0.0) or 0.0),
        "level_shift_effective": float(getattr(mf, "level_shift", 0.0) or 0.0),
        # Neither helper is invoked by this product driver.  Keep the explicit
        # receipt fields so acceptance campaigns can fail closed if that ever
        # changes instead of inferring the policy from a converged energy.
        "smearing_effective": False,
        "soscf_effective": False,
        "wall_s": wall,
        # Full trajectory under a diagnostic knob: comparing only the
        # converged energy lets `conv_tol` decide the verdict, and the real
        # question is which cycle the two arms' iterates separate on.
        "traj": (trajectory if record_full_trajectory else trajectory[-3:]),
        "cycle_metrics": cycle_metrics,
        "cycle_ms_median": cycle_median,
        "cycle_ms": cycle_ms,
        "pre_ms": ((callback_times[0] - wall_begin) * 1e3
                   if callback_times else float("nan")),
        "post_ms": ((time.perf_counter() - callback_times[-1]) * 1e3
                    if callback_times else float("nan")),
        "pre_k1_ms": (init_rows[0]["jk"] if init_rows else float("nan")),
        "pre_j1_ms": float("nan"),
        "k_med_ms": k_med_ms,
        "nonk_med_ms": nonk_med_ms,
        "stage_ms": stage_rows,
        "stage_mode": stage_mode,
        "n_k_calls": int(engine.metrics().get("jk_calls", 0)),
    }
    if capture_orbitals:
        # Offline fixed-input generation needs the converged common density but
        # must not keep GPU4PySCF's complete FP64 CDERI alive.  Materialise only
        # the O(nao^2) orbital arrays after SCF; the production return shape is
        # unchanged unless the caller opts in explicitly.
        import numpy as np

        def _host_f64(value):
            host = value.get() if hasattr(value, "get") else value
            return np.ascontiguousarray(host, dtype=np.float64)

        result["mo_coeff"] = _host_f64(mf.mo_coeff)
        result["mo_occ"] = _host_f64(mf.mo_occ)
    return result


__all__ = ["prepare_scf_async", "run_scf"]
