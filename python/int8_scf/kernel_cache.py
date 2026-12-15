from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PKG_CACHE = _HERE.parent / "native" / "build" / "aot_v2_helper_cache"
_DONE = False

_WHEEL_LIBS = _HERE / "_libs"                 # sm_100 libgint/libgvhf_rys
_WHEEL_CUBIN = _HERE / "_kernel_cache"


def _user_cache_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".cupy" / "kernel_cache"


def _cubin_manifest(path: Path) -> dict[str, str]:
    return {
        item.name: hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(path.glob("*.cubin")) if item.is_file()
    }


def _seed_package_cache(pkg: Path, dst: Path) -> int:
    """Seed every shipped cubin, keyed by package-content fingerprint."""
    expected = _cubin_manifest(pkg)
    if not expected:
        raise OSError(f"packaged helper cache is empty: {pkg}")
    digest = hashlib.sha256()
    for name, checksum in expected.items():
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(checksum.encode())
        digest.update(b"\n")
    fingerprint = digest.hexdigest()
    marker = dst / ".seeded_from_pkg"
    current = _cubin_manifest(dst)
    complete = all(current.get(name) == checksum
                   for name, checksum in expected.items())
    marker_matches = (marker.read_text().strip() == fingerprint
                      if marker.is_file() else False)
    if complete and marker_matches:
        return 0
    copied = 0
    for name in sorted(expected):
        source = pkg / name
        target = dst / name
        if current.get(name) == expected[name]:
            continue
        temporary = dst / f".{name}.seed-{os.getpid()}"
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
        copied += 1
    marker_tmp = dst / f".{marker.name}.tmp-{os.getpid()}"
    marker_tmp.write_text(fingerprint + "\n")
    os.replace(marker_tmp, marker)
    return copied


def activate_native_assets(verbose: bool = False) -> None:
    """Expose packaged g4x/native AOT DSOs without enabling a JIT path."""
    if _WHEEL_LIBS.is_dir() and not os.environ.get("INT8_G4X_LIBDIR"):
        os.environ["INT8_G4X_LIBDIR"] = str(_WHEEL_LIBS)
        if verbose:
            print(f"    (bundled native g4x libraries: {_WHEEL_LIBS})", flush=True)


def _activate_wheel_assets(verbose: bool = False) -> None:
    activate_native_assets(verbose)


def activate(verbose: bool = False) -> Path | None:
    global _DONE
    if _DONE:
        return None
    _DONE = True
    if os.environ.get("INT8_SHIPPED_KERNELS", "1") == "0":
        return None
    _activate_wheel_assets(verbose)
    if os.environ.get("CUPY_CACHE_DIR"):
        return None
    pkg = _WHEEL_CUBIN if _WHEEL_CUBIN.is_dir() else PKG_CACHE
    if pkg is _WHEEL_CUBIN:
        dst = _user_cache_dir()
        try:
            dst.mkdir(parents=True, exist_ok=True)
            _seed_package_cache(pkg, dst)
        except OSError:
            return None
        os.environ["CUPY_CACHE_DIR"] = str(dst)
        return dst
    if not PKG_CACHE.exists():
        try:
            PKG_CACHE.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
    if os.access(PKG_CACHE, os.W_OK):
        os.environ["CUPY_CACHE_DIR"] = str(PKG_CACHE)
        if verbose:
            print(f"    (bundled kernel cache: {PKG_CACHE})", flush=True)
        return PKG_CACHE
    dst = _user_cache_dir()
    try:
        dst.mkdir(parents=True, exist_ok=True)
        n = _seed_package_cache(PKG_CACHE, dst)
        if verbose and n:
            print(f"    (copied {n} bundled kernel cubins to {dst})", flush=True)
    except OSError:
        return None
    return dst
