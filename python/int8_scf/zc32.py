"""Lossless zero-chunk codec for quantized tri bytes.

The tri digit stream is unusually sparse (often >60% zero; the two most
significant digit planes are 98.4% and 86.9% zero).  General-purpose nvCOMP
Bitcomp still has to parse every value.  ZC32 divides the byte stream into
1-KiB groups, records a 32-bit mask for the live 32-byte chunks, and stores
only those chunks.  A second uint32 per group is the payload prefix, allowing
every group to decode independently without a global scan at runtime.

Format (all offsets are deterministic from the uncompressed byte count):

    uint64 raw_nbytes, uint64 encoded_nbytes
    uint32 masks[ceil(raw_nbytes / 1024)]
    uint32 payload_chunk_offsets[ngroups + 1]
    padding to 32 bytes
    uint8  live_payload[][32]

This is the production default for compressed tiers.  It is lossless and has
no molecule cache/artifact semantics.  Setup still uses the existing
blockpack and one-pass renormalization contract; only the codec implementation
changes.  Bitcomp and hardware codecs remain explicit fallbacks.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import cupy as cp

_GROUP_BYTES = 1024
_CHUNK_BYTES = 32
_HEADER_BYTES = 16

_CUDA = r'''
extern "C" __global__
void zc32_analyze(const unsigned char* __restrict__ in,
                  unsigned long long n,
                  unsigned int* __restrict__ masks,
                  unsigned int* __restrict__ counts,
                  int ngroups) {
  int g = (int)blockIdx.x;
  int warp = (int)threadIdx.x >> 5;
  int lane = (int)threadIdx.x & 31;
  if (g >= ngroups) return;
  __shared__ unsigned warp_masks[8];
  unsigned local = 0;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    int j = warp + 8 * q;
    unsigned long long i = (unsigned long long)g * 1024ull
                         + (unsigned long long)j * 32ull + lane;
    unsigned vote = __ballot_sync(0xffffffffu, i < n && in[i] != 0);
    if (lane == 0 && vote) local |= 1u << j;
  }
  if (lane == 0) warp_masks[warp] = local;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned m = warp_masks[0] | warp_masks[1] | warp_masks[2] | warp_masks[3]
               | warp_masks[4] | warp_masks[5] | warp_masks[6] | warp_masks[7];
    masks[g] = m;
    counts[g] = __popc(m);
  }
}

extern "C" __global__
void zc32_pack(const unsigned char* __restrict__ in,
               unsigned long long n,
               const unsigned int* __restrict__ masks,
               const unsigned int* __restrict__ offsets,
               unsigned char* __restrict__ payload,
               unsigned long long* __restrict__ header,
               unsigned long long encoded_nbytes,
               int ngroups) {
  int g = (int)blockIdx.x;
  int warp = (int)threadIdx.x >> 5;
  int lane = (int)threadIdx.x & 31;
  if (g >= ngroups) return;
  if (g == 0 && threadIdx.x == 0) {
    header[0] = n;
    header[1] = encoded_nbytes;
  }
  unsigned m = masks[g];
  unsigned base = offsets[g];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    int j = warp + 8 * q;
    if ((m >> j) & 1u) {
      unsigned lower = j ? (m & ((1u << j) - 1u)) : 0u;
      unsigned rank = __popc(lower);
      unsigned long long i = (unsigned long long)g * 1024ull
                           + (unsigned long long)j * 32ull + lane;
      payload[((unsigned long long)base + rank) * 32ull + lane]
          = i < n ? in[i] : 0;
    }
  }
}

extern "C" __global__
void zc32_scan_blocks(const unsigned int* __restrict__ in,
                      unsigned int* __restrict__ out,
                      unsigned int* __restrict__ block_sums,
                      int n) {
  __shared__ unsigned x[256];
  int t = (int)threadIdx.x;
  int i = (int)blockIdx.x * 256 + t;
  x[t] = i < n ? in[i] : 0u;
  __syncthreads();
  #pragma unroll
  for (int d = 1; d < 256; d <<= 1) {
    unsigned add = t >= d ? x[t - d] : 0u;
    __syncthreads();
    x[t] += add;
    __syncthreads();
  }
  if (i < n) out[i + 1] = x[t];
  if (blockIdx.x == 0 && t == 0) out[0] = 0u;
  if (t == 255) block_sums[blockIdx.x] = x[255];
}

extern "C" __global__
void zc32_scan_add(unsigned int* __restrict__ out,
                   const unsigned int* __restrict__ block_prefix,
                   int n) {
  int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
  if (i < n) out[i + 1] += block_prefix[blockIdx.x];
}

extern "C" __global__
void zc32_decode(const unsigned int* __restrict__ masks,
                 const unsigned int* __restrict__ offsets,
                 const unsigned char* __restrict__ payload,
                 unsigned char* __restrict__ out,
                 unsigned long long n,
                 int ngroups) {
  int warp = (int)threadIdx.x >> 5;
  int lane = (int)threadIdx.x & 31;
  int g = (int)blockIdx.x * 8 + warp;
  if (g >= ngroups) return;
  unsigned m = masks[g];
  unsigned base = offsets[g];
  unsigned long long out_base = (unsigned long long)g * 1024ull;
  #pragma unroll
  for (int j = 0; j < 32; ++j) {
    unsigned long long oi = out_base + (unsigned long long)j * 32ull + lane;
    if (oi >= n) continue;
    unsigned char v = 0;
    if ((m >> j) & 1u) {
      unsigned lower = j ? (m & ((1u << j) - 1u)) : 0u;
      unsigned rank = __popc(lower);
      v = payload[((unsigned long long)base + rank) * 32ull + lane];
    }
    out[oi] = v;
  }
}
'''

#   Compiled via NVRTC on demand when invoked from Python.
_CUDA_V4 = r'''
extern "C" __global__
void zc32_decode_v4(const unsigned int* __restrict__ masks,
                    const unsigned int* __restrict__ offsets,
                    const unsigned char* __restrict__ payload,
                    unsigned char* __restrict__ out,
                    unsigned long long n,
                    int ngroups,
                    int skip_zero) {
  int warp = (int)threadIdx.x >> 5;
  int lane = (int)threadIdx.x & 31;
  int g = (int)blockIdx.x * 8 + warp;
  if (g >= ngroups) return;
  unsigned m = masks[g];
  unsigned base = offsets[g];
  unsigned long long out_base = (unsigned long long)g * 1024ull;
  int sub = lane >> 3;
  int pos = (lane & 7) << 2;
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    int j = (q << 2) + sub;
    bool live = ((m >> j) & 1u) != 0u;
    if (!live && skip_zero) continue;
    unsigned long long oi = out_base + (unsigned long long)j * 32ull + pos;
    unsigned rank = live ? __popc(j ? (m & ((1u << j) - 1u)) : 0u) : 0u;
    const unsigned char* src =
        payload + ((unsigned long long)base + rank) * 32ull + pos;
    if (oi + 4ull <= n) {
      uchar4 v = make_uchar4(0, 0, 0, 0);
      if (live) v = *(const uchar4*)src;
      *(uchar4*)(out + oi) = v;
    } else if (oi < n) {
      for (int b = 0; b < 4 && oi + (unsigned long long)b < n; ++b)
        out[oi + b] = live ? src[b] : (unsigned char)0;
    }
  }
}
'''

_MODULE = None
_FNS = None
_MODULE_V4 = None


def _kernel_v4():
    global _MODULE_V4
    if _MODULE_V4 is None:
        _MODULE_V4 = cp.RawModule(code=_CUDA_V4, options=("-std=c++17",))
    return _MODULE_V4.get_function("zc32_decode_v4")


def _kernels():
    global _MODULE, _FNS
    if _FNS is None:
        # Production native SM120 builds execute ZC32 kernels AOT in
        # libint8dfk_sm120_kernel.so; this Python helper compiles via NVRTC.
        _MODULE = cp.RawModule(code=_CUDA, options=("-std=c++17",))
        _FNS = (_MODULE.get_function("zc32_analyze"),
                _MODULE.get_function("zc32_pack"),
                _MODULE.get_function("zc32_decode"),
                _MODULE.get_function("zc32_scan_blocks"),
                _MODULE.get_function("zc32_scan_add"))
    return _FNS


def _layout(nbytes: int):
    nbytes = int(nbytes)
    ng = (nbytes + _GROUP_BYTES - 1) // _GROUP_BYTES
    masks_off = _HEADER_BYTES
    offsets_off = masks_off + 4 * ng
    payload_off = (offsets_off + 4 * (ng + 1) + 31) // 32 * 32
    return ng, masks_off, offsets_off, payload_off


class Zc32Codec:
    """Small codec object with reusable encode scan workspace."""

    def __init__(self, **_ignored):
        self._capacity = 0
        self._masks = self._counts = self._offsets = None
        self._scan_sums = []
        self._scan_prefix = []

    def _ensure(self, ng: int):
        if ng <= self._capacity:
            return
        self._capacity = max(int(ng), max(1024, self._capacity * 2))
        self._masks = cp.empty(self._capacity, dtype=cp.uint32)
        self._counts = cp.empty(self._capacity, dtype=cp.uint32)
        self._offsets = cp.empty(self._capacity + 1, dtype=cp.uint32)
        self._scan_sums = []
        self._scan_prefix = []
        n = self._capacity
        while n > 1:
            nb = (n + 255) // 256
            self._scan_sums.append(cp.empty(nb, dtype=cp.uint32))
            self._scan_prefix.append(cp.empty(nb + 1, dtype=cp.uint32))
            n = nb

    def _scan(self, values, out, n: int, level: int = 0):
        """Inclusive values into shifted offsets (out[0]=0), entirely AOT."""
        _analyze, _pack, _decode, scan_blocks, scan_add = _kernels()
        nb = (int(n) + 255) // 256
        sums = self._scan_sums[level][:nb]
        scan_blocks((nb,), (256,),
                    (values, out, sums, np.int32(n)))
        if nb > 1:
            prefix = self._scan_prefix[level][:nb + 1]
            self._scan(sums, prefix, nb, level + 1)
            scan_add((nb,), (256,), (out, prefix, np.int32(n)))

    def encode(self, raw, *, out_alloc=None):
        raw = cp.asarray(raw).ravel().view(cp.uint8)
        if not raw.flags.c_contiguous:
            raw = cp.ascontiguousarray(raw)
        n = int(raw.size)
        if n > 0xFFFFFFFF:
            raise ValueError(f"ZC32 unit too large for uint32 offsets: {n} bytes")
        ng, masks_off, offsets_off, payload_off = _layout(n)
        if ng == 0:
            encoded = cp.zeros(payload_off, dtype=cp.uint8)
            header = encoded[:_HEADER_BYTES].view(cp.uint64)
            header[0] = np.uint64(0)
            header[1] = np.uint64(payload_off)
            return encoded
        self._ensure(ng)
        masks = self._masks[:ng]
        counts = self._counts[:ng]
        offsets = self._offsets[:ng + 1]
        analyze, pack, _decode, _scan_blocks, _scan_add = _kernels()
        analyze((ng,), (256,), (raw, np.uint64(n), masks, counts,
                                  np.int32(ng)))
        self._scan(counts, offsets, ng)
        # Like nvCOMP's buffer_size, exact output size is data dependent and
        # therefore closes the encode before host placement can proceed.
        live_chunks = int(offsets[ng].get())
        total = payload_off + live_chunks * _CHUNK_BYTES
        if out_alloc is not None:
            encoded = out_alloc(int(total)).ravel().view(cp.uint8)[:total]
        else:
            encoded = cp.empty(total, dtype=cp.uint8)
        stream = cp.cuda.get_current_stream().ptr
        # Padding is observable encoded data.  Keep it deterministic instead
        # of leaking whichever bytes the device allocator returned.
        metadata_end = offsets_off + 4 * (ng + 1)
        if payload_off > metadata_end:
            cp.cuda.runtime.memsetAsync(
                int(encoded.data.ptr) + metadata_end, 0,
                payload_off - metadata_end, stream)
        cp.cuda.runtime.memcpyAsync(
            int(encoded.data.ptr) + masks_off, int(masks.data.ptr), 4 * ng,
            cp.cuda.runtime.memcpyDeviceToDevice, stream)
        cp.cuda.runtime.memcpyAsync(
            int(encoded.data.ptr) + offsets_off, int(offsets.data.ptr), 4 * (ng + 1),
            cp.cuda.runtime.memcpyDeviceToDevice, stream)
        payload = encoded[payload_off:]
        header = encoded[:_HEADER_BYTES].view(cp.uint64)
        pack((ng,), (256,), (raw, np.uint64(n), masks, offsets, payload, header,
                              np.uint64(total), np.int32(ng)))
        return encoded

    def decode(self, encoded, *, out, mid_nbytes=None, decompression_config=None):
        del decompression_config, mid_nbytes
        encoded = cp.asarray(encoded).ravel().view(cp.uint8)
        out_u8 = cp.asarray(out).ravel().view(cp.uint8)
        n = int(out_u8.size)
        ng, masks_off, offsets_off, payload_off = _layout(n)
        if ng:
            masks = encoded[masks_off:offsets_off].view(cp.uint32)
            offsets = encoded[offsets_off:offsets_off + 4 * (ng + 1)].view(cp.uint32)
            payload = encoded[payload_off:]
            mode = os.environ.get("INT8_ZC32_KERNEL", "v1").lower()
            if mode in ("v4", "v4z"):
                skip = 1 if mode == "v4z" else 0
                if skip:
                    cp.cuda.runtime.memsetAsync(
                        int(out_u8.data.ptr), 0, n,
                        cp.cuda.get_current_stream().ptr)
                _kernel_v4()(((ng + 7) // 8,), (256,),
                             (masks, offsets, payload, out_u8, np.uint64(n),
                              np.int32(ng), np.int32(skip)))
            else:
                _analyze, _pack, decode, _scan_blocks, _scan_add = _kernels()
                decode(((ng + 7) // 8,), (256,),
                       (masks, offsets, payload, out_u8, np.uint64(n),
                        np.int32(ng)))
        return out

    @staticmethod
    def compression_config(nbytes: int):
        return int(nbytes)

    @staticmethod
    def decompression_config(config):
        return config


class Zc32AnsCodec:

    _HDR = 8

    def __init__(self, cuda_stream=None, **_ignored):
        import nvidia.nvcomp as nvcomp
        kw = dict(algorithm="ANS")
        if cuda_stream is not None:
            kw["cuda_stream"] = int(cuda_stream)
        self._ans = nvcomp.Codec(**kw)
        self._zc = Zc32Codec()
        self._nvcomp = nvcomp

    def encode(self, raw):
        nvcomp = self._nvcomp
        mid = self._zc.encode(raw)
        owner = self._ans.encode(nvcomp.as_array(mid))
        cs = int(owner.buffer_size)
        ans_b = cp.from_dlpack(owner).view(cp.uint8).ravel()[:cs]
        out = cp.empty(self._HDR + cs, dtype=cp.uint8)
        out[:self._HDR].view(cp.uint64)[0] = np.uint64(int(mid.size))
        out[self._HDR:] = ans_b
        return out

    def decode(self, encoded, *, out, mid_nbytes=None, decompression_config=None):
        del decompression_config
        nvcomp = self._nvcomp
        encoded = cp.asarray(encoded).ravel().view(cp.uint8)
        if mid_nbytes is None:
            mid_nbytes = int(encoded[:self._HDR].view(cp.uint64).get()[0])
        mid = cp.empty(int(mid_nbytes), dtype=cp.uint8)
        cfg = self._ans.decompression_config(
            self._ans.compression_config(int(mid_nbytes)))
        self._ans.decode(nvcomp.as_array(encoded[self._HDR:]), out=mid,
                         decompression_config=cfg)
        return self._zc.decode(mid, out=out)

    @staticmethod
    def mid_nbytes_from_host(hp) -> int:
        if isinstance(hp, (list, tuple)):
            buf = b""
            for c in hp:
                b = np.asarray(c).reshape(-1).view(np.uint8)
                buf += b[:8 - len(buf)].tobytes()
                if len(buf) >= 8:
                    break
            return int(np.frombuffer(buf, dtype="<u8")[0])
        b = np.asarray(hp).reshape(-1).view(np.uint8)[:8].tobytes()
        return int(np.frombuffer(b, dtype="<u8")[0])

    @staticmethod
    def compression_config(nbytes: int):
        return int(nbytes)

    @staticmethod
    def decompression_config(config):
        return config
