from __future__ import annotations

from .params import knob_b

USE_G4X = knob_b("INT8_G4X")

if USE_G4X:
    from g4x.df.df import DF, GROUP_SIZE, LINEAR_DEP_THR            # noqa: F401
    from g4x.df import int3c2e, int3c2e_bdiv                        # noqa: F401
    from g4x.lib.cupy_helper import (                               # noqa: F401
        tag_array, asarray, cholesky, cart2sph, take_last2d)
    from g4x.scf import RHF                                         # noqa: F401
else:
    from gpu4pyscf.df.df import DF, GROUP_SIZE, LINEAR_DEP_THR      # noqa: F401
    from gpu4pyscf.df import int3c2e, int3c2e_bdiv                  # noqa: F401
    from gpu4pyscf.lib.cupy_helper import (                         # noqa: F401
        tag_array, asarray, cholesky, cart2sph, take_last2d)
    from gpu4pyscf.scf import RHF                                   # noqa: F401


def prewarm_import():
    if USE_G4X:
        import g4x.df                                               # noqa: F401
        import g4x.scf                                              # noqa: F401
    else:
        import gpu4pyscf.df                                         # noqa: F401
        import gpu4pyscf.scf                                        # noqa: F401


def eigen_tagged_density(dm, *, tol: float = 1e-12):
    import cupy as cp

    if getattr(dm, "mo_coeff", None) is not None:
        return dm
    array = cp.asarray(dm)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        return dm
    values, vectors = cp.linalg.eigh(array)
    if bool((values < -tol).any()):
        return dm
    live = values > tol
    if not bool(live.any()):
        return dm
    return tag_array(array, mo_coeff=vectors[:, live], mo_occ=values[live])
