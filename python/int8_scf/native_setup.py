"""Explicit transition-only host plans for the native vertical slice.

The host plan currently owns basis segmentation and sorting.  C++ owns exact
PySCF-compatible shell-pair screening, contraction-product metadata, libgint
int3c, the AOT McMurchie-Davidson metric, factorization, and storage.  The plan
is never selected automatically by :class:`Int8DFK`, so it cannot become a
quiet fallback or be mistaken for complete production-native setup.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator


@dataclass(frozen=True)
class RawDFTensors:
    """Host raw three-center integrals and auxiliary Coulomb metric."""

    int3c: object
    metric: object


@dataclass(frozen=True)
class RawDFStream:
    """Bounded host integral provider consumed synchronously by one C ABI call."""

    metric: object
    naux: int
    nao: int
    max_chunk_aux: int
    chunk_factory: Callable[[int], Iterator[object]]

    def chunks(self, max_chunk_aux: int | None = None) -> Iterator[object]:
        return self.chunk_factory(
            self.max_chunk_aux if max_chunk_aux is None else int(max_chunk_aux))


@dataclass(frozen=True)
class GintDFPlan:
    """Host-only preprocessing descriptor for direct native libgint setup."""

    screening_cutoff: float
    nao: int
    naux: int
    nao_cart: int
    naux_cart: int
    ao_pair_types: int
    aux_types: int
    total_atm: object
    total_bas: object
    total_env: object
    ao_loc: object
    group_shell_offsets: object
    ao_order: object
    ao_transform: object
    aux_transform: object


def pyscf_dense_df_tensor(mol, auxmol):
    """Return host B[P,mu,nu]; the C++ context owns H2D and persistent storage."""
    import numpy as np
    from pyscf import df

    nao = int(mol.nao)
    packed = df.incore.cholesky_eri(mol, auxmol=auxmol, aosym="s1")
    return np.ascontiguousarray(packed.reshape(-1, nao, nao), dtype=np.float64)


def pyscf_raw_df_tensors(mol, auxmol):
    """Return raw host integrals; C++ owns Cholesky, TRSM, and persistent B."""
    import numpy as np
    from pyscf import df

    # PySCF aux_e2 emits [mu,nu,P].  The stable C ABI consumes [P,mu,nu].
    int3c_mn_p = df.incore.aux_e2(mol, auxmol, intor="int3c2e", aosym="s1")
    # Keep this as a zero-copy positive-stride [P,mu,nu] view.  The native raw
    # builder consumes the descriptor strides and transposes 64 MiB-or-smaller
    # chunks on the GPU, avoiding a second full host allocation.
    int3c = np.asarray(int3c_mn_p, dtype=np.float64).transpose(2, 0, 1)
    metric = np.ascontiguousarray(auxmol.intor("int2c2e", hermi=1), dtype=np.float64)
    return RawDFTensors(int3c=int3c, metric=metric)


def pyscf_raw_df_stream(mol, auxmol, *, chunk_bytes: int = 64 * 1024 * 1024):
    """Return a low-RSS shell-aligned CPU/PySCF int3c provider.

    Only one auxiliary-shell chunk is live at a time.  C++ copies and releases
    each chunk before invoking the provider again, while metric factorization,
    persistent storage, and all subsequent JK policy stay native-owned.
    """
    import numpy as np
    from pyscf import df

    nao = int(mol.nao)
    naux = int(auxmol.nao)
    aux_loc = np.asarray(auxmol.ao_loc_nr(), dtype=np.int64)
    bytes_per_aux = nao * nao * np.dtype(np.float64).itemsize
    largest_shell = int(np.diff(aux_loc).max(initial=1))
    max_chunk_aux = max(largest_shell, int(chunk_bytes) // max(1, bytes_per_aux))
    max_chunk_aux = min(naux, max(1, max_chunk_aux))
    metric = np.ascontiguousarray(
        auxmol.intor("int2c2e", hermi=1), dtype=np.float64)

    def chunk_factory(limit: int):
        if limit < largest_shell:
            raise ValueError("raw stream chunk limit cannot hold one auxiliary shell")
        shell0 = 0
        while shell0 < auxmol.nbas:
            shell1 = shell0 + 1
            while (shell1 < auxmol.nbas and
                   int(aux_loc[shell1 + 1] - aux_loc[shell0]) <= limit):
                shell1 += 1
            int3c_mn_p = df.incore.aux_e2(
                mol, auxmol, intor="int3c2e", aosym="s1",
                shls_slice=(0, mol.nbas, 0, mol.nbas, shell0, shell1))
            # PySCF returns Fortran-contiguous [mu,nu,P].  The logical view is
            # accepted directly by the native symmetric-plane copy contract.
            yield np.asarray(int3c_mn_p, dtype=np.float64).transpose(2, 0, 1)
            shell0 = shell1

    return RawDFStream(metric=metric, naux=naux, nao=nao,
                       max_chunk_aux=max_chunk_aux,
                       chunk_factory=chunk_factory)


def _segment_contractions(mol, allow_replica: int = 8):
    """NumPy equivalent of the GPU package's basis segmentation contract."""
    import numpy as np
    from pyscf import gto
    from pyscf.gto import (ANG_OF, ATOM_OF, NPRIM_OF, NCTR_OF,
                           PTR_COEFF, PTR_EXP)

    bas_templates = {}
    lmax = int(mol._bas[:, ANG_OF].max())
    if mol.cart:
        cart_to_ao = [np.eye((l + 1) * (l + 2) // 2) for l in range(lmax + 1)]
    else:
        cart_to_ao = [gto.mole.cart2sph(l, normalized="sp")
                      for l in range(lmax + 1)]
    segmented_bas = []
    segmented_coeff = []
    env = mol._env.copy()
    for atom, (shell0, shell1) in enumerate(mol.aoslice_by_atom()[:, :2]):
        key = tuple(mol._bas[shell0:shell1, PTR_COEFF])
        if key in bas_templates:
            atom_bas, coeff = bas_templates[key]
            atom_bas = atom_bas.copy()
            atom_bas[:, ATOM_OF] = atom
        else:
            atom_bas_parts = []
            coeff = []
            for shell in mol._bas[shell0:shell1]:
                angular = int(shell[ANG_OF])
                ncart = (angular + 1) * (angular + 2) // 2
                nctr = int(shell[NCTR_OF])
                if nctr == 1:
                    atom_bas_parts.append(shell)
                    coeff.append(cart_to_ao[angular])
                    continue
                nprim = int(shell[NPRIM_OF])
                ptr_coeff = int(shell[PTR_COEFF])
                if angular <= allow_replica:
                    coeff.extend([cart_to_ao[angular]] * nctr)
                    shells = np.repeat(shell[np.newaxis], nctr, axis=0)
                    shells[:, NCTR_OF] = 1
                    shells[:, PTR_COEFF] = np.arange(
                        ptr_coeff, ptr_coeff + nprim * nctr, nprim)
                    atom_bas_parts.append(shells)
                else:
                    ptr_exp = int(shell[PTR_EXP])
                    exponents = env[ptr_exp:ptr_exp + nprim]
                    norm = gto.gto_norm(angular, exponents)
                    contraction = env[
                        ptr_coeff:ptr_coeff + nprim * nctr].reshape(nctr, nprim)
                    contraction = np.einsum(
                        "ip,p,fe->pfie", contraction, 1 / norm,
                        cart_to_ao[angular])
                    coeff.append(contraction.reshape(ncart * nprim, -1))
                    env[ptr_coeff:ptr_coeff + nprim] = norm
                    shells = np.repeat(shell[np.newaxis], nprim, axis=0)
                    shells[:, NPRIM_OF] = 1
                    shells[:, NCTR_OF] = 1
                    shells[:, PTR_EXP] = np.arange(ptr_exp, ptr_exp + nprim)
                    shells[:, PTR_COEFF] = np.arange(ptr_coeff, ptr_coeff + nprim)
                    atom_bas_parts.append(shells)
            atom_bas = np.vstack(atom_bas_parts)
            bas_templates[key] = (atom_bas, coeff)
        segmented_bas.append(atom_bas)
        segmented_coeff.extend(coeff)

    segmented = mol.copy()
    segmented.cart = True
    segmented._bas = np.asarray(np.vstack(segmented_bas), dtype=np.int32)
    segmented._env = env
    return segmented, _BlockDiagTransform(segmented_coeff)


class _BlockDiagTransform:

    def __init__(self, blocks):
        import numpy as np
        self.blocks = [np.ascontiguousarray(b, dtype=np.float64) for b in blocks]
        rows = np.array([b.shape[0] for b in self.blocks], dtype=np.int64)
        cols = np.array([b.shape[1] for b in self.blocks], dtype=np.int64)
        self.row_offsets = np.concatenate([[0], np.cumsum(rows)])
        self.col_offsets = np.concatenate([[0], np.cumsum(cols)])
        self.shape = (int(self.row_offsets[-1]), int(self.col_offsets[-1]))
        self.ndim = 2
        self.dtype = np.dtype(np.float64)

    def __len__(self):
        return self.shape[0]

    def materialize(self, row_order=None):
        import numpy as np
        nrows, ncols = self.shape
        if row_order is None:
            row_order = np.arange(nrows)
        row_order = np.asarray(row_order, dtype=np.int64).ravel()
        position = np.full(nrows, -1, dtype=np.int64)
        position[row_order] = np.arange(row_order.size, dtype=np.int64)
        out = np.zeros((row_order.size, ncols), dtype=np.float64)
        for b, block in enumerate(self.blocks):
            r0, r1 = int(self.row_offsets[b]), int(self.row_offsets[b + 1])
            c0, c1 = int(self.col_offsets[b]), int(self.col_offsets[b + 1])
            new_rows = position[r0:r1]
            keep = new_rows >= 0
            if keep.all():
                out[new_rows, c0:c1] = block
            elif keep.any():
                out[new_rows[keep], c0:c1] = block[keep]
        return out

    def __getitem__(self, row_order):
        return self.materialize(row_order)

    def __array__(self, dtype=None, copy=None):
        dense = self.materialize(None)
        return dense if dtype is None else dense.astype(dtype, copy=False)


def _sort_segmented(mol, transform):
    import numpy as np
    from pyscf import gto

    l_primitive = mol._bas[:, [gto.ANG_OF, gto.NPRIM_OF]]
    unique, _, inverse, counts = np.unique(
        l_primitive, return_index=True, return_inverse=True,
        return_counts=True, axis=0)
    shell_order = np.argsort(inverse.ravel(), kind="stable").astype(np.int32)
    ao_loc = mol.ao_loc_nr(cart=True)
    row_order = np.hstack([
        np.arange(ao_loc[shell], ao_loc[shell + 1]) for shell in shell_order])
    sorted_mol = mol.copy(deep=True)
    sorted_mol._bas = sorted_mol._bas[shell_order]
    return (sorted_mol, np.ascontiguousarray(transform[row_order]),
            unique, counts, shell_order)


def _split_groups(unique, counts, group_size: int):
    import numpy as np

    split_unique = []
    split_counts = []
    for pattern, count in zip(unique, counts):
        angular = int(pattern[0])
        ncart = (angular + 1) * (angular + 2) // 2
        max_shells = max(group_size // ncart, 2)
        if angular > 8 or count <= max_shells:
            split_unique.append(pattern)
            split_counts.append(count)
            continue
        quotient, remainder = divmod(int(count), max_shells)
        split_unique.extend([pattern] * quotient)
        split_counts.extend([max_shells] * quotient)
        if remainder:
            split_unique.append(pattern)
            split_counts.append(remainder)
    return np.vstack(split_unique), np.asarray(split_counts, dtype=np.int64)


def _fake_molecule():
    import numpy as np
    from pyscf import gto

    fake = gto.mole.Mole()
    fake._atm = np.zeros((1, gto.ATM_SLOTS), dtype=np.int32)
    fake._atm[0, [0, 1, 2, 3]] = np.array([2, 20, 1, 23])
    ptr = gto.mole.PTR_ENV_START
    fake._bas = np.zeros((1, gto.BAS_SLOTS), dtype=np.int32)
    fake._bas[0, gto.NPRIM_OF] = 1
    fake._bas[0, gto.NCTR_OF] = 1
    fake._bas[0, gto.PTR_EXP] = ptr + 4
    fake._bas[0, gto.PTR_COEFF] = ptr + 5
    fake._env = np.zeros(ptr + 6)
    fake._env[fake._bas[0, gto.PTR_COEFF]] = 1.0 / 0.282094791773878143
    fake._env[fake._bas[0, gto.PTR_EXP]] = 0.0
    fake._built = True
    return fake


def pyscf_gint_df_plan(mol, auxmol, *, cutoff: float = 1e-14,
                       group_size: int = 256, aux_group_size: int = 256):
    """Prepare sorted basis descriptors; C++ screens and evaluates integrals."""
    import numpy as np
    from pyscf import gto

    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("libgint screening cutoff must be a positive finite value")
    if group_size <= 0 or aux_group_size <= 0:
        raise ValueError("libgint group sizes must be positive")

    segmented, ao_transform = _segment_contractions(mol)
    segmented_aux, aux_transform = _segment_contractions(auxmol)
    sorted_mol, ao_transform, ao_unique, ao_counts, ao_shell_order = _sort_segmented(
        segmented, ao_transform)
    sorted_aux, aux_transform, aux_unique, aux_counts, _aux_shell_order = _sort_segmented(
        segmented_aux, aux_transform)
    if int(sorted_mol._bas[:, gto.ANG_OF].max()) > 4:
        raise ValueError("vendored libgint supports AO angular momentum through g")
    if int(sorted_aux._bas[:, gto.ANG_OF].max()) > 6:
        raise ValueError("vendored libgint supports auxiliary angular momentum through i")
    ao_unique, ao_counts = _split_groups(ao_unique, ao_counts, group_size)
    aux_unique, aux_counts = _split_groups(
        aux_unique, aux_counts, aux_group_size)
    ao_shell_offsets = np.append(0, np.cumsum(ao_counts)).astype(np.int32)
    ao_group_count = len(ao_counts)
    ao_pair_types = ao_group_count * (ao_group_count + 1) // 2

    fake = _fake_molecule()
    total_mol = sorted_mol + fake + sorted_aux
    total_mol.cart = True
    aux_bas0 = sorted_mol.nbas + 1
    total_mol._bas[aux_bas0:, gto.ATOM_OF] -= segmented.natm + 1

    fake_shell = int(ao_shell_offsets[-1])
    aux_shell_offsets = np.append(0, np.cumsum(aux_counts)).astype(np.int32)
    group_shell_offsets = np.concatenate((
        ao_shell_offsets,
        fake_shell + 1 + aux_shell_offsets,
    )).astype(np.int32)
    segmented_ao_loc = segmented.ao_loc_nr(cart=mol.cart)
    ao_order = np.hstack([
        np.arange(segmented_ao_loc[shell], segmented_ao_loc[shell + 1])
        for shell in ao_shell_order]).astype(np.int32)
    # The row-sorted transform still targets original AO columns. Reordering
    # columns makes every contraction group block diagonal; C++ transforms a
    # block and scatters through ao_order immediately.
    ao_transform = np.ascontiguousarray(ao_transform[:, ao_order])
    return GintDFPlan(
        screening_cutoff=float(cutoff),
        nao=int(mol.nao), naux=int(auxmol.nao),
        nao_cart=int(sorted_mol.nao), naux_cart=int(sorted_aux.nao),
        ao_pair_types=ao_pair_types, aux_types=len(aux_counts),
        total_atm=np.ascontiguousarray(total_mol._atm, dtype=np.int32),
        total_bas=np.ascontiguousarray(total_mol._bas, dtype=np.int32),
        total_env=np.ascontiguousarray(total_mol._env, dtype=np.float64),
        ao_loc=np.ascontiguousarray(total_mol.ao_loc_nr(cart=True), dtype=np.int32),
        group_shell_offsets=np.ascontiguousarray(
            group_shell_offsets, dtype=np.int32),
        ao_order=np.ascontiguousarray(ao_order, dtype=np.int32),
        ao_transform=np.ascontiguousarray(ao_transform, dtype=np.float64),
        aux_transform=np.ascontiguousarray(aux_transform, dtype=np.float64))


__all__ = ["GintDFPlan", "RawDFStream", "RawDFTensors",
           "pyscf_dense_df_tensor", "pyscf_gint_df_plan",
           "pyscf_raw_df_stream", "pyscf_raw_df_tensors"]
