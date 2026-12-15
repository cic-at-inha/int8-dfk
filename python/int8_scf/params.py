from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
from typing import Any, Mapping

from knobs import (REGISTRY, SCHEMA, coverage, knob, knob_b, knob_f,   # noqa: F401
                   knob_i, ledger, report, reset_ledger, selftest, trace,
                   validate_config, validate_value)
from knobs import _DEFAULT_EXEMPT, _norm_default, _scan, _scan_ast, _UNSET  # noqa: F401

TIERS: dict[str, dict[str, str]] = {
    "resident": {"INT8_TRIL_NVCOMP": "0", "G1_LBLK_HOST": "0", "INT8_PB_BLOCKPACK": "0"},
    "devcomp":  {"INT8_TRIL_NVCOMP": "1", "INT8_TRIL_DEVCOMP": "1", "INT8_PB_BLOCKPACK": "1"},
    "stream":   {"INT8_TRIL_NVCOMP": "1", "G1_LBLK_HOST": "1", "INT8_PB_BLOCKPACK": "1"},
    # Disk is the existing compressed host-stream contract plus a finite
    # INT8_TRIL_HOST_GB budget; it deliberately introduces no native ABI.
    "disk":     {"INT8_TRIL_NVCOMP": "1", "G1_LBLK_HOST": "1", "INT8_PB_BLOCKPACK": "1"},
}

CORE: dict[str, str] = {
    "G1_JIT": "1", "G1_MUELL": "1", "INT8_SYMSCALE": "1", "INT8_TRIL": "1",
    "INT8_ARTIFACT": "0",
}

_FIELD_ENV: dict[str, str] = {
    "kdig": "INT8_KDIG", "lblk": "G1_LBLK", "tri_direct": "G1_TRI_DIRECT", "b_direct": "G1_B_DIRECT",
    "blockpack": "INT8_PB_BLOCKPACK", "codec": "INT8_TRIL_NVCOMP_ALGO",
    "codec_opts": "INT8_TRIL_NVCOMP_OPTS", "nbuf": "INT8_TRIL_NVCOMP_NBUF",
    "vram_gb": "INT8_VRAM_GB", "tril_vram_gb": "INT8_TRIL_VRAM_GB",
    "transient_gb": "INT8_TRIL_TRANSIENT_GB",
    "host_budget_gb": "INT8_TRIL_HOST_GB", "disk_dir": "INT8_TRIL_DISK_DIR",
    "pairgroup": "INT8_PB_PAIRGROUP", "pb_tri_gb": "INT8_PB_TRI_GB",
    "pb_lgroups": "INT8_PB_LGROUPS", "pin_ratio": "INT8_TRIL_PIN_RATIO",
    "pin_chunk_mb": "INT8_TRIL_PIN_CHUNK_MB", "prewarm": "INT8_PREWARM",
    "ws": "G1_WS", "ws_nst": "G1_WS_NST", "njp64": "G1_NJP64",
    "scale_slack": "INT8_SCALE_SLACK", "pscreen_tau": "G1_PSCREEN_TAU",
    "setup_prof": "INT8_SETUP_PROF", "reorder": "INT8_REORDER",
}

_NEUTRAL = {name for name, spec in SCHEMA.items() if not spec.affects_digest}


def _b(v: Any) -> str:
    return "1" if bool(v) else "0"


@dataclasses.dataclass(frozen=True)
class RunParams:

    kdig: int = 5

    tier: str = "resident"              # resident | devcomp | stream | disk
    lblk: int = 384
    tri_direct: bool = True
    b_direct: bool = False

    codec: str = "ZC32"
    codec_opts: str = ""                          # Bitcomp fallback: algorithm_type=1
    nbuf: int = 3
    blockpack: bool | None = None

    vram_gb: float | None = None
    tril_vram_gb: float | None = None
    transient_gb: float | None = None
    # Disk is a stream tier with an explicit finite pinned suffix budget.  A
    # None value means "not a disk request" for stream and zero for disk.
    host_budget_gb: float | None = None
    disk_dir: str | None = None

    pairgroup: bool = True
    pb_tri_gb: float | None = None
    pb_lgroups: int | None = None
    pin_ratio: float = 0.45
    pin_chunk_mb: int = 256

    prewarm: bool = True
    ws: int = 3
    ws_nst: int = 2
    njp64: bool = True

    scale_slack: float = 1.0
    pscreen_tau: float = 0.0

    setup_prof: int = 0
    reorder: str | None = None

    extra: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        # Compatibility bridge for the pre-RunParams disk spelling.  Existing
        # harnesses expressed disk as ``tier=stream`` plus the two stream
        # contract variables in ``extra``; absorb those fields before the
        # generic extra-field clash check so they keep producing the identical
        # native environment.
        extra = dict(self.extra)
        legacy_host = extra.pop("INT8_TRIL_HOST_GB", None)
        legacy_dir = extra.pop("INT8_TRIL_DISK_DIR", None)
        host_budget = self.host_budget_gb
        disk_dir = self.disk_dir
        if legacy_host is not None:
            try:
                parsed_host = float(legacy_host)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"host_budget_gb must be numeric: {legacy_host!r}") from exc
            if host_budget is not None and float(host_budget) != parsed_host:
                raise ValueError("conflicting host_budget_gb and INT8_TRIL_HOST_GB")
            host_budget = parsed_host
        if legacy_dir is not None:
            if disk_dir is not None and str(disk_dir) != str(legacy_dir):
                raise ValueError("conflicting disk_dir and INT8_TRIL_DISK_DIR")
            disk_dir = str(legacy_dir)
        if self.tier == "stream" and host_budget is not None:
            object.__setattr__(self, "tier", "disk")
        if self.tier not in ("stream", "disk") and host_budget is not None:
            raise ValueError("host_budget_gb is valid only for stream/disk tiers")
        if self.tier != "disk" and legacy_dir is not None:
            raise ValueError("INT8_TRIL_DISK_DIR requires a disk host budget")
        if self.tier != "disk" and disk_dir is not None:
            raise ValueError("disk_dir is valid only for the disk tier")
        if disk_dir is not None and not str(disk_dir).strip():
            raise ValueError("disk_dir must not be empty")
        if self.tier == "disk":
            host_budget = 0.0 if host_budget is None else host_budget
            disk_dir = "/tmp" if disk_dir is None else disk_dir
        object.__setattr__(self, "host_budget_gb", host_budget)
        object.__setattr__(self, "disk_dir", disk_dir)
        object.__setattr__(self, "extra", extra)
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {sorted(TIERS)}: {self.tier!r}")
        if self.lblk <= 0 or self.lblk % 128:
            raise ValueError(f"lblk must be a multiple of 128: {self.lblk}")
        if not 1 <= self.kdig <= 7:
            raise ValueError(f"kdig must be in [1, 7]: {self.kdig}")
        if self.ws not in (0, 1, 3, 4):
            raise ValueError(f"ws must be one of 0|1|3|4: {self.ws}")
        if self.scale_slack <= 0:
            raise ValueError(f"scale_slack > 0: {self.scale_slack}")
        if self.transient_gb is not None and self.transient_gb < 0:
            raise ValueError(f"transient_gb >= 0: {self.transient_gb}")
        if self.host_budget_gb is not None and (
                not math.isfinite(self.host_budget_gb) or self.host_budget_gb < 0):
            raise ValueError(f"host_budget_gb must be finite and >= 0: {self.host_budget_gb}")
        if self.disk_dir is not None and not str(self.disk_dir).strip():
            raise ValueError("disk_dir must not be empty")
        bad = sorted(set(self.extra) - set(REGISTRY))
        if bad:
            raise ValueError(
                f"Unregistered knob {bad} -- unknown key not listed in REGISTRY.")
        clash = sorted(set(self.extra) & set(_FIELD_ENV.values()))
        if clash:
            raise ValueError(f"{clash} is owned by a first-class field; do not pass it via extra")
        for name, value in self.extra.items():
            validate_value(name, value)

    def to_env(self) -> dict[str, str]:
        env: dict[str, str] = dict(CORE)
        env.update(TIERS[self.tier])
        if self.blockpack is not None:
            env["INT8_PB_BLOCKPACK"] = _b(self.blockpack)
        if env.get("INT8_TRIL_NVCOMP") == "1":
            env["INT8_TRIL_NVCOMP_ALGO"] = self.codec
            env["INT8_TRIL_NVCOMP_OPTS"] = self.codec_opts
            env["INT8_TRIL_NVCOMP_NBUF"] = str(self.nbuf)
        env.update({
            "INT8_KDIG": str(self.kdig),
            "G1_LBLK": str(self.lblk),
            "G1_TRI_DIRECT": _b(self.tri_direct),
            "G1_B_DIRECT": _b(self.b_direct),
            "INT8_PB_PAIRGROUP": _b(self.pairgroup),
            "INT8_TRIL_PIN_RATIO": repr(float(self.pin_ratio)),
            "INT8_TRIL_PIN_CHUNK_MB": str(self.pin_chunk_mb),
            "INT8_PREWARM": _b(self.prewarm),
            "G1_WS": str(self.ws),
            "G1_WS_NST": str(self.ws_nst),
            "G1_NJP64": _b(self.njp64),
            "INT8_SCALE_SLACK": repr(float(self.scale_slack)),
            "G1_PSCREEN_TAU": repr(float(self.pscreen_tau)),
            "INT8_SETUP_PROF": str(int(self.setup_prof)),
        })
        if self.tier == "disk":
            # Empty means unlimited and therefore disables disk placement.
            env["INT8_TRIL_HOST_GB"] = repr(float(self.host_budget_gb or 0.0))
            env["INT8_TRIL_DISK_DIR"] = self.disk_dir or "/tmp"
        for f, e in (("vram_gb", "INT8_VRAM_GB"), ("tril_vram_gb", "INT8_TRIL_VRAM_GB"),
                     ("transient_gb", "INT8_TRIL_TRANSIENT_GB"),
                     ("pb_tri_gb", "INT8_PB_TRI_GB"), ("pb_lgroups", "INT8_PB_LGROUPS"),
                     ("reorder", "INT8_REORDER")):
            v = getattr(self, f)
            if v is not None:
                env[e] = str(v)
        env.update({k: str(v) for k, v in self.extra.items()})
        return env

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **over) -> "RunParams":
        e = os.environ if env is None else env

        def g(k, d):
            v = e.get(k, "")
            return v if str(v).strip() != "" else d

        tier = "resident"
        if g("INT8_TRIL_NVCOMP", "0") == "1":
            if g("G1_LBLK_HOST", "0") == "1":
                tier = "disk" if str(e.get("INT8_TRIL_HOST_GB", "")).strip() else "stream"
            else:
                tier = "devcomp"
        kw: dict[str, Any] = dict(
            tier=tier,
            kdig=int(g("INT8_KDIG", 5)),
            lblk=int(g("G1_LBLK", 384)),
            tri_direct=g("G1_TRI_DIRECT", "1") == "1",
            b_direct=g("G1_B_DIRECT", "0") == "1",
            codec=g("INT8_TRIL_NVCOMP_ALGO", "ZC32"),
            codec_opts=g("INT8_TRIL_NVCOMP_OPTS", ""),
            nbuf=int(g("INT8_TRIL_NVCOMP_NBUF", 3)),
            blockpack=(None if (str(e.get("INT8_PB_BLOCKPACK", "")).strip() == "" or
                                (tier == "disk" and e.get("INT8_PB_BLOCKPACK") ==
                                 TIERS["disk"]["INT8_PB_BLOCKPACK"]))
                       else e["INT8_PB_BLOCKPACK"] == "1"),
            pairgroup=g("INT8_PB_PAIRGROUP", "1") == "1",
            pin_ratio=float(g("INT8_TRIL_PIN_RATIO", 0.45)),
            pin_chunk_mb=int(g("INT8_TRIL_PIN_CHUNK_MB", 256)),
            prewarm=g("INT8_PREWARM", "1") == "1",
            ws=int(g("G1_WS", 3)), ws_nst=int(g("G1_WS_NST", 2)),
            njp64=g("G1_NJP64", "1") == "1",
            scale_slack=float(g("INT8_SCALE_SLACK", 1.0)),
            pscreen_tau=float(g("G1_PSCREEN_TAU", 0.0)),
            setup_prof=int(g("INT8_SETUP_PROF", "0") or 0),
        )
        if tier == "disk":
            kw["host_budget_gb"] = float(g("INT8_TRIL_HOST_GB", 0.0))
            kw["disk_dir"] = g("INT8_TRIL_DISK_DIR", "/tmp")
        for f, k, cast in (("vram_gb", "INT8_VRAM_GB", float),
                           ("tril_vram_gb", "INT8_TRIL_VRAM_GB", float),
                           ("transient_gb", "INT8_TRIL_TRANSIENT_GB", float),
                           ("pb_tri_gb", "INT8_PB_TRI_GB", float),
                           ("pb_lgroups", "INT8_PB_LGROUPS", int),
                           ("reorder", "INT8_REORDER", str)):
            v = str(e.get(k, "")).strip()
            if v:
                kw[f] = cast(v)
        owned = set(_FIELD_ENV.values()) | set(CORE) | {
            "INT8_TRIL_NVCOMP", "INT8_TRIL_DEVCOMP", "G1_LBLK_HOST",
            "INT8_TRIL_HOST_GB", "INT8_TRIL_DISK_DIR"}
        kw["extra"] = {k: str(e[k]) for k in REGISTRY
                       if k in e and k not in owned and REGISTRY[k][0] != "env"
                       and str(e[k]).strip() != ""}
        kw.update(over)
        return cls(**kw)

    @contextlib.contextmanager
    def apply(self, *, force: bool = True, verbose: bool = False):
        env = self.to_env()
        saved = {k: os.environ.get(k) for k in env}
        try:
            for k, v in env.items():
                if k in _NEUTRAL and os.environ.get(k) not in (None, ""):
                    continue
                if force or os.environ.get(k) in (None, ""):
                    os.environ[k] = v
            if verbose:
                print(f"    (RunParams {self.summary()})", flush=True)
            yield self
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    def apply_now(self, *, force: bool = True) -> dict[str, str]:
        env = self.to_env()
        for k, v in env.items():
            if k in _NEUTRAL and os.environ.get(k) not in (None, ""):
                continue
            if force or os.environ.get(k) in (None, ""):
                os.environ[k] = v
        return env

    def digest(self) -> str:
        env = {k: v for k, v in self.to_env().items() if k not in _NEUTRAL}
        env["kdig"] = str(self.kdig)
        return hashlib.sha256(
            json.dumps(env, sort_keys=True).encode()).hexdigest()[:16]

    def explicit(self) -> dict[str, str]:
        d, env = RunParams(), self.to_env()
        out: dict[str, str] = {}
        if self.tier != d.tier:
            out.update({k: env[k] for k in TIERS[self.tier] if k in env})
        for f, e in _FIELD_ENV.items():
            if getattr(self, f) != getattr(d, f) and e in env:
                out[e] = env[e]
        out.update({k: str(v) for k, v in self.extra.items()})
        return out

    def summary(self) -> str:
        s = (f"tier={self.tier} lblk={self.lblk} kdig={self.kdig} "
             f"TRIDIR={_b(self.tri_direct)} BDIR={_b(self.b_direct)}")
        if self.tier != "resident":
            s += f" codec={self.codec} nbuf={self.nbuf}"
        if self.vram_gb is not None:
            s += f" budget={self.vram_gb}GB"
        if self.tier == "disk":
            s += (f" host_budget={self.host_budget_gb}GB"
                  f" disk_dir={self.disk_dir or '/tmp'}")
        if self.extra:
            s += f" extra={dict(self.extra)}"
        return s

    def describe(self) -> str:
        d = RunParams()
        out = [f"RunParams  {self.summary()}   digest={self.digest()}"]
        for f in dataclasses.fields(self):
            v, dv = getattr(self, f.name), getattr(d, f.name)
            out.append(f"  {'⭐' if v != dv else '  '} {f.name:16s} {v!r}")
        return "\n".join(out)


if __name__ == "__main__":                      # python -m int8_scf.params
    import sys
    print(RunParams().describe())
    print()
    sys.exit(0 if selftest() else 1)


def openshell_policy(params: "RunParams", spin: int) -> "RunParams":
    if not int(spin):
        return params
    if "INT8_NATIVE_LBLOCK_BATCH_CONSUMERS" in params.extra:
        return params
    if params.tier not in ("stream", "disk"):
        return params
    extra = dict(params.extra)
    extra["INT8_NATIVE_LBLOCK_BATCH_CONSUMERS"] = "1"
    return dataclasses.replace(params, b_direct=True, extra=extra)


class PhaseState:

    def __init__(self, lv):
        self.__dict__.update({k: v for k, v in lv.items() if not k.startswith("__")})

    def __getattr__(self, k):
        return None
