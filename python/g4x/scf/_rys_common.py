# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
#

import ctypes
import numpy as np
import cupy as cp
from pyscf import lib
from g4x.lib.cupy_helper import load_library
from g4x.__config__ import shm_size
from g4x.gto.mole import extract_pgto_params, _scale_sp_ctr_coeff  # noqa: F401 — re-export

libvhf_rys = load_library('libgvhf_rys')
libvhf_rys.RYS_build_jk.restype = ctypes.c_int
libvhf_rys.RYS_build_k.restype = ctypes.c_int
libvhf_rys.cuda_version.restype = ctypes.c_int
CUDA_VERSION = libvhf_rys.cuda_version()

libvhf_rys.RYS_init_constant()

PTR_BAS_COORD = 7
LMAX = 4
TILE = 1
QUEUE_DEPTH = 262144
SHM_SIZE = shm_size - 1024
GOUT_WIDTH = 42
THREADS = 256
GROUP_SIZE = 256
def _nearest_power2(n, return_leq=True):
    '''nearest 2**x that is leq or geq than n.

    Kwargs:
        return_leq specifies that the return is less or equal than n.
        Otherwise, the return is greater or equal than n.
    '''
    if isinstance(n, np.ndarray):
        n = n.astype(int, copy=False)
        if return_leq:
            return 2 ** np.log2(n).astype(int)
        else:
            return 2 ** np.ceil(np.log2(n)).astype(int)

    n = int(n)
    assert n > 0
    if return_leq:
        return 1 << (n.bit_length() - 1)
    else:
        return 1 << ((n-1).bit_length())

def _create_q_cond(mol, uniq_l_ctr, l_ctr_offsets, envs, precision=1e-14):
    '''A fast routine to estimate the Schwarz inequality condition
    log(sqrt(absmax( (ij|ij) ))).
    Note the high angular momentum bases are excluded.
    '''
    from g4x.gto import int1e
    gout_width = 60
    omega = mol.omega
    ls = np.arange(LMAX+1)
    li = ls[:,None]
    lj = ls
    lij = li + lj
    nfi = (li + 1) * (li + 2) // 2
    nfj = (lj + 1) * (lj + 2) // 2
    nroots = lij + 1
    if omega < 0:
        nroots *= 2
    unit = (li+1)*(lj+1)*2 + (li+1)*(lj+1)*(lij+1) + 6 + nroots*4
    nsp_max = _nearest_power2(SHM_SIZE // (unit*4))
    gout_size = nfi * nfj
    gout_stride = (gout_size+gout_width-1) // gout_width
    gout_stride = _nearest_power2(gout_stride, return_leq=False)
    nsp_per_block = THREADS // gout_stride
    # min(nsp_per_block, nsp_max)
    nsp_per_block = np.where(nsp_per_block < nsp_max, nsp_per_block, nsp_max)
    gout_stride = THREADS // nsp_per_block
    shm_size = nsp_per_block * (unit * 4)
    max_shm_size = shm_size.max()

    ovlp_mask = int1e._shell_overlap_mask(mol, precision=precision**2)
    nbas = np.uint32(mol.nbas)
    assert nbas < 65535
    uniq_l = uniq_l_ctr[:,0]
    bas_ij_idx = [] # The effective shell pair = ish*nbas+jsh
    shl_pair_offsets = [] # the bas_ij_idx offset for each blockIdx.x
    sp0 = sp1 = 0
    for i, li in enumerate(uniq_l):
        for j, lj in enumerate(uniq_l[:i+1]):
            if li > LMAX or lj > LMAX:
                continue
            ish0, ish1 = l_ctr_offsets[i], l_ctr_offsets[i+1]
            jsh0, jsh1 = l_ctr_offsets[j], l_ctr_offsets[j+1]
            ish = cp.arange(ish0, ish1, dtype=np.uint32)
            jsh = cp.arange(jsh0, jsh1, dtype=np.uint32)
            mask = ovlp_mask[ish0:ish1,jsh0:jsh1]
            idx = (ish[:,None] * nbas + jsh)[mask]
            nshl_pair = len(idx)
            bas_ij_idx.append(idx)
            sp0, sp1 = sp1, sp1 + nshl_pair
            nsp_per_block = THREADS // gout_stride[li, lj] * 8
            shl_pair_offsets.append(np.arange(sp0, sp1, nsp_per_block, dtype=np.int32))
    ovlp_mask = None
    shl_pair_offsets.append(np.int32(sp1))
    shl_pair_offsets = cp.array(np.hstack(shl_pair_offsets), dtype=np.int32)
    bas_ij_idx = cp.array(cp.hstack(bas_ij_idx), dtype=np.uint32)

    nbatches_shl_pair = len(shl_pair_offsets) - 1
    q_out = cp.full((nbas, nbas), -700, dtype=np.float32)
    s_out = None
    s_out_ptr = lib.c_null_ptr()
    lr_factor = sr_factor = 1
    if omega < 0:
        # FIXME: To avoid changing the CUDA kernel function signature,
        # temporarily attach the extra information to the s_estimator array and
        # pass it along with s_estimator.
        # This is a workaround and should be addressed in the future.
        s_out = cp.full((nbas+2, nbas), -700, dtype=np.float32)
        diffuse_exps, diffuse_ctr_coef = extract_pgto_params(mol, 'diffuse')
        s_out[nbas] = cp.asarray(diffuse_exps, dtype=np.float32)
        s_out[nbas+1] = cp.asarray(diffuse_ctr_coef, dtype=np.float32)
        s_out_ptr = ctypes.cast(s_out.data.ptr, ctypes.c_void_p)
        lr_factor = 0
    if omega > 0:
        sr_factor = 0
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    libvhf_rys.int2e_qcond_estimator(
        ctypes.cast(q_out.data.ptr, ctypes.c_void_p),
        s_out_ptr,
        ctypes.byref(envs),
        ctypes.c_int(max_shm_size),
        ctypes.c_int(nbatches_shl_pair),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
        ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
        ctypes.c_double(omega),
        ctypes.c_double(lr_factor),
        ctypes.c_double(sr_factor))
    return q_out, s_out
