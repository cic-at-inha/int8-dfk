from __future__ import annotations

import sys

from knobs import knob_b, knob_f

CG = "/sys/fs/cgroup"
_installed = False


def _read(path):
    with open(path) as f:
        return f.read().strip()


def hard_limit_bytes():
    try:
        v = _read(f"{CG}/memory.max")
    except OSError:
        return None
    if v == "max":
        return None
    try:
        return int(v)
    except ValueError:
        return None


def used_nonfile_bytes():
    cur = int(_read(f"{CG}/memory.current"))
    fil = 0
    with open(f"{CG}/memory.stat") as f:
        for line in f:
            k, _, v = line.partition(" ")
            if k in ("active_file", "inactive_file"):
                fil += int(v)
    return cur - fil


def reserve_bytes():
    return int(knob_f("INT8_HOSTMEM_RESERVE_GB") * 1e9)


def headroom_bytes():
    hard = hard_limit_bytes()
    if hard is None:
        return None
    return hard - used_nonfile_bytes() - reserve_bytes()


def check(nbytes, what="allocation"):
    room = headroom_bytes()
    if room is None or nbytes <= room:
        return
    hard = hard_limit_bytes()
    raise MemoryError(
        f"[hostmem] {what} {nbytes/1e9:.1f} GB rejected -- container headroom "
        f"{room/1e9:.1f} GB (cgroup limit {hard/1e9:.1f} GB, current usage "
        f"{used_nonfile_bytes()/1e9:.1f} GB, reserve {reserve_bytes()/1e9:.0f} GB).\n"
        f"  Proceeding could trigger a cgroup OOM kill.\n"
        f"  Set INT8_HOSTMEM_GUARD=0 to disable this guard, or adjust "
        f"INT8_HOSTMEM_RESERVE_GB."
    )


def install_pinned_guard(min_check_gb=1.0):
    global _installed
    if _installed or not knob_b("INT8_HOSTMEM_GUARD"):
        return
    if hard_limit_bytes() is None:
        _installed = True
        return
    try:
        import cupy
    except ImportError:
        return
    orig = cupy.cuda.alloc_pinned_memory
    floor = int(min_check_gb * 1e9)

    def guarded(nbytes):
        if nbytes >= floor:
            check(nbytes, what="pinned host allocation")
        return orig(nbytes)

    guarded._hostmem_orig = orig
    cupy.cuda.alloc_pinned_memory = guarded
    _installed = True


def report(prefix="[hostmem]", file=sys.stderr):
    hard = hard_limit_bytes()
    if hard is None:
        print(f"{prefix} no cgroup limit -- guard is no-op", file=file, flush=True)
        return
    print(f"{prefix} limit {hard/1e9:.1f} GB | used "
          f"{used_nonfile_bytes()/1e9:.1f} GB | headroom (excl. reserve) "
          f"{headroom_bytes()/1e9:.1f} GB", file=file, flush=True)
