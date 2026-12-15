from __future__ import annotations

import dataclasses
import math
import os

from .params import CORE, REGISTRY, TIERS, RunParams

PRODUCTION = dict(CORE, G1_LBLK="384", G1_TRI_DIRECT="1")
CODEC_DEFAULT = {"INT8_TRIL_NVCOMP_ALGO": "ZC32",
                 "INT8_TRIL_NVCOMP_OPTS": ""}
__all__ = ["PRODUCTION", "TIERS", "CODEC_DEFAULT", "FRONTIER", "PLAN_MARGIN",
           "apply", "plan", "resolve", "resolve_resources", "RunParams"]


def apply(tier="resident", *, codec=True, overrides=None, force=False):
    p = _params_for(tier, codec=codec, overrides=overrides)
    return p.apply_now(force=force)


def _params_for(tier, *, codec=True, overrides=None) -> RunParams:
    over = dict(overrides or {})
    kw: dict = {"tier": tier}
    _MAP = {"INT8_KDIG": ("kdig", int),
            "G1_LBLK": ("lblk", int), "G1_TRI_DIRECT": ("tri_direct", lambda v: str(v) == "1"),
            "G1_B_DIRECT": ("b_direct", lambda v: str(v) not in ("", "0")),
            "INT8_PB_BLOCKPACK": ("blockpack", lambda v: str(v) == "1"),
            "INT8_TRIL_NVCOMP_ALGO": ("codec", str),
            "INT8_TRIL_NVCOMP_OPTS": ("codec_opts", str),
            "INT8_TRIL_NVCOMP_NBUF": ("nbuf", int),
            "INT8_VRAM_GB": ("vram_gb", float), "INT8_TRIL_VRAM_GB": ("tril_vram_gb", float),
            "INT8_TRIL_TRANSIENT_GB": ("transient_gb", float),
            "INT8_TRIL_HOST_GB": ("host_budget_gb", float),
            "INT8_TRIL_DISK_DIR": ("disk_dir", str),
            "INT8_PB_TRI_GB": ("pb_tri_gb", float), "INT8_PB_LGROUPS": ("pb_lgroups", int),
            "INT8_SCALE_SLACK": ("scale_slack", float),
            "G1_PSCREEN_TAU": ("pscreen_tau", float),
            "INT8_REORDER": ("reorder", str), "G1_WS": ("ws", int),
            "G1_WS_NST": ("ws_nst", int),
            "INT8_SETUP_PROF": ("setup_prof", lambda v: int(v or 0))}
    extra = {}
    for k, v in over.items():
        if k in _MAP:
            f, cast = _MAP[k]
            kw[f] = cast(v)
        elif k in CORE:
            continue
        else:
            extra[k] = str(v)
    if extra:
        kw["extra"] = extra
    if not codec:
        for k, f in (("INT8_TRIL_NVCOMP_ALGO", "codec"),
                     ("INT8_TRIL_NVCOMP_OPTS", "codec_opts")):
            if k not in over and os.environ.get(k, "").strip():
                kw[f] = os.environ[k]
    return RunParams(**kw)


#   Our runtime exposes separate tier and budget knobs to trade VRAM against speed:
#
FRONTIER = [
    ("resident", 768, 1, 0, "fastest, maximum VRAM"),
    ("resident", 384, 1, 0, "resident default"),
    ("devcomp",  384, 1, 0, "compressed resident, zero host RAM"),
    ("devcomp",  256, 1, 0, "compressed resident, lower VRAM"),
    ("stream",   384, 1, 0, "host streaming"),
    ("stream",   256, 1, 0, "host streaming, lower VRAM"),
    ("stream",   128, 1, 0, "host streaming, minimal VRAM"),
    ("stream",   384, 1, 1, "host streaming + direct B gather"),
    ("stream",   256, 1, 1, "host streaming + BDIR, lower VRAM"),
    ("stream",   128, 1, 1, "host streaming + BDIR, minimal VRAM"),
]

PLAN_MARGIN = 1.15


def resolve(budget_gb, *, meta=None, cold=True, verbose=True, base=None) -> RunParams:
    from . import vram_plan

    pick, pred_gb, picked_meta = None, None, None
    for tier, lblk, tridir, bdir, _why in FRONTIER:
        if meta is None:
            pick = (tier, lblk, tridir, bdir)
            break
        m = dict(meta, lblk=lblk, n_lb=-(-meta["naux"] // lblk))
        m["store_b"] = m["kdig"] * m["npair_t"] * m["n_lb"] * lblk
        p = vram_plan.predict_total(m, tier=tier, cold=cold,
                                    tridir=bool(tridir), bdir=bdir)
        g = p["total"] / 1e9 * PLAN_MARGIN
        if g <= budget_gb:
            pick, pred_gb, picked_meta = (tier, lblk, tridir, bdir), g, m
            break
    if pick is None:
        pick = FRONTIER[-1][:4]
        if verbose:
            print(f"    [warn] budget {budget_gb:.1f} GB may be below minimum footprint -- "
                  f"proceeding with {pick} (check measured peak)", flush=True)
    tier, lblk, tridir, bdir = pick
    transient_gb = None
    # Measured cold Pareto points exist at 1/2 GB. Spend only setup headroom,
    # under the same prediction margin that selected the tier.
    if picked_meta is not None and tier == "stream":
        for arena_gb in (2.0, 1.0):
            q = vram_plan.predict_total(picked_meta, tier=tier, cold=cold,
                                        tridir=bool(tridir), bdir=bdir,
                                        transient_gb=arena_gb)
            q_gb = q["total"] / 1e9 * PLAN_MARGIN
            if q_gb <= budget_gb:
                transient_gb, pred_gb = arena_gb, q_gb
                break
    p = dataclasses.replace(base or RunParams(), tier=tier, lblk=int(lblk),
                            tri_direct=bool(tridir), b_direct=bool(bdir),
                            vram_gb=float(budget_gb), transient_gb=transient_gb)
    if verbose:
        print(f"    (INT8_VRAM_GB={budget_gb:.1f} → {p.summary()}"
              + (f" | est. peak {pred_gb:.2f} GB (margin {PLAN_MARGIN:.2f})" if pred_gb else "")
              + ")", flush=True)
    return p


def resolve_resources(device_budget_gb, *, host_budget_gb=None, disk_dir=None,
                      meta=None, cold=True, verbose=True, base=None,
                      allow_disk=True) -> RunParams:
    """Resolve device *and* host storage resources without changing ``resolve``.

    The existing VRAM frontier remains authoritative.  When it selects a host
    stream plan, this resolver compares a conservative encoded-store estimate
    with the supplied finite pinned-host budget.  It uses a 1.7 compression
    floor (below the observed 1.77--2.32 ZC32 range), retains the uncompressed
    scale plane, then applies ``PLAN_MARGIN``.  A shortfall selects the
    existing disk stream contract, represented by ``RunParams(tier="disk")``.
    """
    if host_budget_gb is not None and (
            not math.isfinite(host_budget_gb) or host_budget_gb < 0):
        raise ValueError("host_budget_gb must be finite, non-negative, or None")
    if disk_dir is not None and not str(disk_dir).strip():
        raise ValueError("disk_dir must not be empty")
    p = resolve(device_budget_gb, meta=meta, cold=cold, verbose=False, base=base)
    if p.tier != "stream" or host_budget_gb is None:
        if verbose:
            print(f"    (resources → {p.summary()})", flush=True)
        return p

    # ``store_b`` is the raw digit payload after the candidate L-block
    # geometry is installed.  Use a deliberately pessimistic 1.7 ZC32 floor,
    # not the 2.25 planning mean: the documented observed range is 1.77--2.32.
    # The scale plane remains fp64 and must therefore be counted in full.
    # Applying the normal planner margin after both terms avoids claiming a
    # host fit that has no headroom while not needlessly bypassing stream.
    estimated_store_gb = None
    if meta is not None:
        try:
            m = dict(meta, lblk=p.lblk,
                     n_lb=-(-int(meta["naux"]) // p.lblk))
            m["store_b"] = int(m["kdig"]) * int(m["npair_t"]) * int(m["n_lb"]) * p.lblk
            compressed_digits_b = float(m["store_b"]) / 1.7
            scale_b = float(m["naux"]) * float(m["nao"]) * 8.0
            estimated_store_gb = (compressed_digits_b + scale_b) / 1.0e9 * PLAN_MARGIN
        except (KeyError, TypeError, ValueError):
            # Keep the stream choice if the caller supplied predictor metadata
            # that cannot state a store size; this is explicit in the receipt.
            if verbose:
                print("    [warn] host/disk resolver has no complete store metadata; "
                      "retaining stream tier", flush=True)
            return p
    if estimated_store_gb is None:
        if verbose:
            print(f"    (resources → {p.summary()} · host estimate unavailable)",
                  flush=True)
        return p
    if estimated_store_gb <= host_budget_gb:
        if verbose:
            print(f"    (resources → {p.summary()} · host estimate "
                  f"{estimated_store_gb:.2f} GB)", flush=True)
        return p
    if not allow_disk:
        if verbose:
            print(f"    [warn] host estimate {estimated_store_gb:.2f} GB exceeds "
                  f"budget {host_budget_gb:.2f} GB; disk is disabled", flush=True)
        return p
    disk = dataclasses.replace(p, tier="disk", host_budget_gb=float(host_budget_gb),
                               disk_dir=disk_dir or "/tmp")
    if verbose:
        print(f"    (resources → {disk.summary()} · host estimate "
              f"{estimated_store_gb:.2f} GB > {host_budget_gb:.2f} GB; disk)",
              flush=True)
    return disk


def plan(budget_gb, *, meta=None, codec=True, force=False, verbose=True, cold=True):
    p = resolve(budget_gb, meta=meta, cold=cold, verbose=verbose)
    env = p.apply_now(force=force)
    return (p.tier, p.lblk, int(p.tri_direct), int(p.b_direct)), env
