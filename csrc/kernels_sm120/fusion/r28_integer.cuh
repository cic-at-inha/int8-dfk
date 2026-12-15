// R28: exact integer reciprocal, compact RNE and a proved rounding interval.
#pragma once
#include "r27_integer_scale.cuh"

#ifdef __CUDACC__
#define R28_HD __host__ __device__ __forceinline__
#define R28_COLD __host__ __device__ __noinline__
#else
#define R28_HD inline
#define R28_COLD inline
#endif

namespace r28 {
using U = unsigned long long;
using Normal = r27::Normal;
struct Scale { U raw, m11; int e; unsigned flags; };
// flags: bit 0 positive normal; bit 1 finite; bit 2 zero.
R28_HD Scale scale(U raw) {
  const unsigned field = static_cast<unsigned>((raw >> 52) & 2047);
  const U magnitude = raw & ~r27::sign_bit;
  return {raw, ((raw & r27::fraction) | (1ULL << 52)) << 11,
          static_cast<int>(field) - 1023,
          ((!(raw & r27::sign_bit) && field && field != 2047) ? 1U : 0U) |
          (field != 2047 ? 2U : 0U) | (!magnitude ? 4U : 0U)};
}

R28_COLD long long cold_requant(long long value, U row, U col) {
  return r27::requant(value, row, col);
}
R28_COLD U cold_divide(U a, U b) { return r27::divide(a, b); }

R28_HD Normal integer_normal(U u) { // nonzero magnitude; directly produce 53 bits
  const int n = r27::length(u);
  U m;
  int e = n - 1;
  if (n <= 53) m = u << (53 - n);
  else {
    const int s = n - 53;
    m = u >> s;
    const U rem = u & ((1ULL << s) - 1), half = 1ULL << (s - 1);
    m += rem > half || (rem == half && (m & 1));
    if (m == (1ULL << 53)) { m >>= 1; ++e; }
  }
  return {m, e};
}
R28_HD U round_normal(Normal value) {
  const int s = 52 - value.e;
  if (s > 63) return 0;
  if (s <= 0) return value.m << (-s);
  const U q = value.m >> s, rem = value.m & ((1ULL << s) - 1);
  const U half = 1ULL << (s - 1);
  return q + (rem > half || (rem == half && (q & 1)));
}
R28_HD long long exact(long long value, const Scale& row, const Scale& col) {
  const unsigned both = row.flags & col.flags;
  if ((both & 2) && (!value || ((row.flags | col.flags) & 4))) return 0;
  if (!(both & 1)) return cold_requant(value, row.raw, col.raw);
  const U u = value < 0 ? 0ULL - static_cast<U>(value) : static_cast<U>(value);
  const Normal v = integer_normal(u);
  const int first = v.e + row.e, total = first + col.e;
  if (first < -1022 || first > 1021 || total < -1022 || total > 59)
    return cold_requant(value, row.raw, col.raw);
  const Normal result = r27::multiply_normal(
      r27::multiply_normal(v, {row.m11 >> 11, row.e}),
      {col.m11 >> 11, col.e});
  const U q = round_normal(result);
  return static_cast<long long>(value < 0 ? 0ULL - q : q);
}

// Exact ordered binary64 rounding through a fixed-point interval.
// For normal intermediates, three roundings each have relative error <=2^-53,
// hence |y_ref-y| < |y|*2^-51.  With u<2^62 and M=high(mr11*mc11),
// y lies in [ph,ph+2)/2^(E-64), ph=high(u*M).
// B=(ph>>50)+4 safely bounds the extra rounding error in ph units.
// Only use the result when that entire interval avoids an integer half-way.
R28_HD long long guarded(long long value, const Scale& row, const Scale& col) {
  const unsigned both = row.flags & col.flags;
  if ((both & 2) && (!value || ((row.flags | col.flags) & 4))) return 0;
  if (!(both & 1)) return cold_requant(value, row.raw, col.raw);
  const U u = value < 0 ? 0ULL - static_cast<U>(value) : static_cast<U>(value);
  const int E = 62 - (row.e + col.e);
  const int first = r27::length(u) - 1 + row.e;
  if (u < (1ULL << 62) && E >= 66 && E <= 127 && first >= -1021 && first <= 1020) {
    const U M = r27::high(row.m11, col.m11), ph = r27::high(u, M);
    const int g = E - 65;
    const U half = 1ULL << g, W = ph & ((2ULL << g) - 1);
    const U B = (ph >> 50) + 4;
    if (B + 2 < half && (W + B + 2 < half || W > half + B)) {
      const U q = ((ph >> g) + 1) >> 1;
      return static_cast<long long>(value < 0 ? 0ULL - q : q);
    }
  }
  return exact(value, row, col);
}
R28_HD long long fast(long long value, const Scale& row, const Scale& col) {
  const unsigned both = row.flags & col.flags;
  if ((both & 2) && (!value || ((row.flags | col.flags) & 4))) return 0;
  const int E = 62 - (row.e + col.e);
  const U u = value < 0 ? 0ULL - static_cast<U>(value) : static_cast<U>(value);
  if ((both & 1) && u < (1ULL << 62) && E >= 66 && E <= 127) {
    const U M = r27::high(row.m11, col.m11), ph = r27::high(u, M);
    const U q = ((ph >> (E - 65)) + 1) >> 1;
    return static_cast<long long>(value < 0 ? 0ULL - q : q);
  }
  return exact(value, row, col);
}

// uint32 division with a host-prepared floor(2^32/d), d>1. Exact correction.
R28_HD unsigned index_quotient(unsigned n, unsigned d, unsigned reciprocal) {
#ifdef __CUDA_ARCH__
  unsigned q = __umulhi(n, reciprocal);
#else
  unsigned q = static_cast<unsigned>((static_cast<U>(n) * reciprocal) >> 32);
#endif
  q += n - q * d >= d;
  return d == 1 ? n : q;
}

// For d=m<<11, 2^52<m<2^53, return floor(2^127/d).
// Eight-bit reciprocal seed, three integer Newton steps, exact residual repair.
// The repair is checked; an integer restoring fallback covers any seed bound.
#ifdef __CUDACC__
static __device__ __constant__ const U device_seeds[256] = {
    0xff00ff00ff00ff00ULL, 0xfe03f80fe03f80feULL, 0xfd08e5500fd08e55ULL, 0xfc0fc0fc0fc0fc0fULL,
    0xfb18856506ddaba5ULL, 0xfa232cf252138abfULL, 0xf92fb2211855a865ULL, 0xf83e0f83e0f83e0fULL,
    0xf74e3fc22c700f74ULL, 0xf6603d980f6603d9ULL, 0xf57403d5d00f5740ULL, 0xf4898d5f85bb3950ULL,
    0xf3a0d52cba872336ULL, 0xf2b9d6480f2b9d64ULL, 0xf1d48bcee0d399faULL, 0xf0f0f0f0f0f0f0f0ULL,
    0xf00f00f00f00f00fULL, 0xef2eb71fc4345238ULL, 0xee500ee500ee500eULL, 0xed7303b5cc0ed730ULL,
    0xec979118f3fc4da1ULL, 0xebbdb2a5c1619c8bULL, 0xeae56403ab95900eULL, 0xea0ea0ea0ea0ea0eULL,
    0xe939651fe2d8d35cULL, 0xe865ac7b7603a196ULL, 0xe79372e225fe30d9ULL, 0xe6c2b4481cd85689ULL,
    0xe5f36cb00e5f36cbULL, 0xe525982af70c880eULL, 0xe45932d7dc52100eULL, 0xe38e38e38e38e38eULL,
    0xe2c4a6886a4c2e0fULL, 0xe1fc780e1fc780e1ULL, 0xe135a9c97500e135ULL, 0xe070381c0e070381ULL,
    0xdfac1f74346c575fULL, 0xdee95c4ca037ba57ULL, 0xde27eb2c41f3d9d1ULL, 0xdd67c8a60dd67c8aULL,
    0xdca8f158c7f91ab8ULL, 0xdbeb61eed19c5957ULL, 0xdb2f171df7702918ULL, 0xda740da740da740dULL,
    0xd9ba4256c0366e90ULL, 0xd901b2036406c80dULL, 0xd84a598ec9151f42ULL, 0xd79435e50d79435eULL,
    0xd6df43fca482f00dULL, 0xd62b80d62b80d62bULL, 0xd578e97c3f5fe550ULL, 0xd4c77b03531dec0dULL,
    0xd4173289870ac52dULL, 0xd3680d3680d3680dULL, 0xd2ba083b445250abULL, 0xd20d20d20d20d20dULL,
    0xd161543e28e50274ULL, 0xd0b69fcbd2580d0bULL, 0xd00d00d00d00d00dULL, 0xcf6474a8819ec8e9ULL,
    0xcebcf8bb5b4169caULL, 0xce168a7725080ce1ULL, 0xcd712752a886d241ULL, 0xccccccccccccccccULL,
    0xcc29786c7607f99eULL, 0xcb8727c065c393e0ULL, 0xcae5d85f1bbd6c95ULL, 0xca4587e6b74f0329ULL,
    0xc9a633fcd967300cULL, 0xc907da4e871146acULL, 0xc86a78900c86a789ULL, 0xc7ce0c7ce0c7ce0cULL,
    0xc73293d789b9f838ULL, 0xc6980c6980c6980cULL, 0xc5fe740317f9d00cULL, 0xc565c87b5f9d4d1bULL,
    0xc4ce07b00c4ce07bULL, 0xc4372f855d824ca5ULL, 0xc3a13de60495c773ULL, 0xc30c30c30c30c30cULL,
    0xc2780613c0309e01ULL, 0xc1e4bbd595f6e947ULL, 0xc152500c152500c1ULL, 0xc0c0c0c0c0c0c0c0ULL,
    0xc0300c0300c0300cULL, 0xbfa02fe80bfa02feULL, 0xbf112a8ad278e8dcULL, 0xbe82fa0be82fa0beULL,
    0xbdf59c91700bdf59ULL, 0xbd69104707661aa2ULL, 0xbcdd535db1cc5b7bULL, 0xbc52640bc52640bcULL,
    0xbbc8408cd63069a0ULL, 0xbb3ee721a54d880bULL, 0xbab656100bab6561ULL, 0xba2e8ba2e8ba2e8bULL,
    0xb9a7862a0ff46587ULL, 0xb92143fa36f5e02eULL, 0xb89bc36ce3e0453aULL, 0xb81702e05c0b8170ULL,
    0xb79300b79300b793ULL, 0xb70fbb5a19be3658ULL, 0xb68d31340e4307d8ULL, 0xb60b60b60b60b60bULL,
    0xb58a485518d1e7e3ULL, 0xb509e68a9b94821fULL, 0xb48a39d44685fe96ULL, 0xb40b40b40b40b40bULL,
    0xb38cf9b00b38cf9bULL, 0xb30f63528917c80bULL, 0xb2927c29da5519cfULL, 0xb21642c8590b2164ULL,
    0xb19ab5c45606f00bULL, 0xb11fd3b80b11fd3bULL, 0xb0a59b418d749d53ULL, 0xb02c0b02c0b02c0bULL,
    0xafb321a1496fdf0eULL, 0xaf3addc680af3addULL, 0xaec33e1f671529a4ULL, 0xae4c415c9882b931ULL,
    0xadd5e6323fd48a86ULL, 0xad602b580ad602b5ULL, 0xaceb0f891e6551bbULL, 0xac7691840ac76918ULL,
    0xac02b00ac02b00acULL, 0xab8f69e28359cd11ULL, 0xab1cbdd3e2970f5fULL, 0xaaaaaaaaaaaaaaaaULL,
    0xaa392f35dc17f00aULL, 0xa9c84a47a07f5637ULL, 0xa957fab5402a55feULL, 0xa8e83f5717c0a8e8ULL,
    0xa87917088e262b6fULL, 0xa80a80a80a80a80aULL, 0xa79c7b16ea64d422ULL, 0xa72f05397829cbc1ULL,
    0xa6c21df6e1625c7fULL, 0xa655c4392d7b73a7ULL, 0xa5e9f6ed347f0721ULL, 0xa57eb50295fad40aULL,
    0xa513fd6bb00a513fULL, 0xa4a9cf1d96833751ULL, 0xa44029100a440291ULL, 0xa3d70a3d70a3d70aULL,
    0xa36e71a2cb033128ULL, 0xa3065e3fae7cd0e0ULL, 0xa29ecf163bb6500aULL, 0xa237c32b16cfd772ULL,
    0xa1d139855f7268edULL, 0xa16b312ea8fc377cULL, 0xa105a932f2ca891eULL, 0xa0a0a0a0a0a0a0a0ULL,
    0xa03c1688732b3032ULL, 0x9fd809fd809fd809ULL, 0x9f747a152d7836d0ULL, 0x9f1165e7254813e2ULL,
    0x9eaecc8d53ae2ddeULL, 0x9e4cad23dd5f3a20ULL, 0x9deb06c9194aa416ULL, 0x9d89d89d89d89d89ULL,
    0x9d2921c3d6411307ULL, 0x9cc8e160c3fb19b8ULL, 0x9c69169b30446df9ULL, 0x9c09c09c09c09c09ULL,
    0x9baade8e4a2f6e0fULL, 0x9b4c6f9ef03a3ca9ULL, 0x9aee72fcf957c10fULL, 0x9a90e7d95bc609a9ULL,
    0x9a33cd67009a33cdULL, 0x99d722dabde58f06ULL, 0x997ae76b50efd009ULL, 0x991f1a515885fb37ULL,
    0x98c3bac74f5db009ULL, 0x9868c809868c8098ULL, 0x980e4156201301c8ULL, 0x97b425ed097b425eULL,
    0x975a750ff68a58afULL, 0x97012e025c04b809ULL, 0x96a850096a850096ULL, 0x964fda6c0964fda6ULL,
    0x95f7cc72d1b887e8ULL, 0x95a02568095a0256ULL, 0x9548e4979e0829fcULL, 0x94f2094f2094f209ULL,
    0x949b92ddc02526e4ULL, 0x9445809445809445ULL, 0x93efd1c50e726b7cULL, 0x939a85c40939a85cULL,
    0x93459be6b0093459ULL, 0x92f113840497889cULL, 0x929cebf48bbd90e5ULL, 0x9249249249249249ULL,
    0x91f5bcb8bb02d9ccULL, 0x91a2b3c4d5e6f809ULL, 0x9150091500915009ULL, 0x90fdbc090fdbc090ULL,
    0x90abcc0242af3009ULL, 0x905a38633e06c43aULL, 0x9009009009009009ULL, 0x8fb823ee08fb823eULL,
    0x8f67a1e3fdc26178ULL, 0x8f1779d9fdc3a218ULL, 0x8ec7ab397255e41dULL, 0x8e78356d1408e783ULL,
    0x8e2917e0e702c6cdULL, 0x8dda520237694808ULL, 0x8d8be33f95d71590ULL, 0x8d3dcb08d3dcb08dULL,
    0x8cf008cf008cf008ULL, 0x8ca29c046514e023ULL, 0x8c55841c815ed5caULL, 0x8c08c08c08c08c08ULL,
    0x8bbc50c8deb420c0ULL, 0x8b70344a139bc75aULL, 0x8b246a87e19008b2ULL, 0x8ad8f2fba9386822ULL,
    0x8a8dcd1feeae465cULL, 0x8a42f8705669db46ULL, 0x89f87469a23920e0ULL, 0x89ae4089ae4089aeULL,
    0x89645c4f6e055debULL, 0x891ac73ae9819b50ULL, 0x88d180cd3a4133d7ULL, 0x8888888888888888ULL,
    0x883fddf00883fddfULL, 0x87f78087f78087f7ULL, 0x87af6fd5992d0d40ULL, 0x8767ab5f34e47ef1ULL,
    0x872032ac13008720ULL, 0x86d905447a34acc6ULL, 0x869222b1acf1ce96ULL, 0x864b8a7de6d1d608ULL,
    0x86053c345a0b8473ULL, 0x85bf37612cee3c9aULL, 0x85797b917765ab89ULL, 0x8534085340853408ULL,
    0x84eedd357c1b0084ULL, 0x84a9f9c8084a9f9cULL, 0x84655d9bab2f1008ULL, 0x8421084210842108ULL,
    0x83dcf94dc7570ce0ULL, 0x839930523fbe3367ULL, 0x8355ace3c897db0fULL, 0x83126e978d4fdf3bULL,
    0x82cf750393ac3319ULL, 0x828cbfbeb9a020a3ULL, 0x824a4e60b3262bc4ULL, 0x8208208208208208ULL,
    0x81c635bc123fdf8eULL, 0x81848da8faf0d277ULL, 0x814327e3b94f462fULL, 0x8102040810204081ULL,
    0x80c121b28bd1ba97ULL, 0x8080808080808080ULL, 0x8040201008040201ULL, 0x8000000000000000ULL
};
#endif
static constexpr U host_seeds[256] = {
    0xff00ff00ff00ff00ULL, 0xfe03f80fe03f80feULL, 0xfd08e5500fd08e55ULL, 0xfc0fc0fc0fc0fc0fULL,
    0xfb18856506ddaba5ULL, 0xfa232cf252138abfULL, 0xf92fb2211855a865ULL, 0xf83e0f83e0f83e0fULL,
    0xf74e3fc22c700f74ULL, 0xf6603d980f6603d9ULL, 0xf57403d5d00f5740ULL, 0xf4898d5f85bb3950ULL,
    0xf3a0d52cba872336ULL, 0xf2b9d6480f2b9d64ULL, 0xf1d48bcee0d399faULL, 0xf0f0f0f0f0f0f0f0ULL,
    0xf00f00f00f00f00fULL, 0xef2eb71fc4345238ULL, 0xee500ee500ee500eULL, 0xed7303b5cc0ed730ULL,
    0xec979118f3fc4da1ULL, 0xebbdb2a5c1619c8bULL, 0xeae56403ab95900eULL, 0xea0ea0ea0ea0ea0eULL,
    0xe939651fe2d8d35cULL, 0xe865ac7b7603a196ULL, 0xe79372e225fe30d9ULL, 0xe6c2b4481cd85689ULL,
    0xe5f36cb00e5f36cbULL, 0xe525982af70c880eULL, 0xe45932d7dc52100eULL, 0xe38e38e38e38e38eULL,
    0xe2c4a6886a4c2e0fULL, 0xe1fc780e1fc780e1ULL, 0xe135a9c97500e135ULL, 0xe070381c0e070381ULL,
    0xdfac1f74346c575fULL, 0xdee95c4ca037ba57ULL, 0xde27eb2c41f3d9d1ULL, 0xdd67c8a60dd67c8aULL,
    0xdca8f158c7f91ab8ULL, 0xdbeb61eed19c5957ULL, 0xdb2f171df7702918ULL, 0xda740da740da740dULL,
    0xd9ba4256c0366e90ULL, 0xd901b2036406c80dULL, 0xd84a598ec9151f42ULL, 0xd79435e50d79435eULL,
    0xd6df43fca482f00dULL, 0xd62b80d62b80d62bULL, 0xd578e97c3f5fe550ULL, 0xd4c77b03531dec0dULL,
    0xd4173289870ac52dULL, 0xd3680d3680d3680dULL, 0xd2ba083b445250abULL, 0xd20d20d20d20d20dULL,
    0xd161543e28e50274ULL, 0xd0b69fcbd2580d0bULL, 0xd00d00d00d00d00dULL, 0xcf6474a8819ec8e9ULL,
    0xcebcf8bb5b4169caULL, 0xce168a7725080ce1ULL, 0xcd712752a886d241ULL, 0xccccccccccccccccULL,
    0xcc29786c7607f99eULL, 0xcb8727c065c393e0ULL, 0xcae5d85f1bbd6c95ULL, 0xca4587e6b74f0329ULL,
    0xc9a633fcd967300cULL, 0xc907da4e871146acULL, 0xc86a78900c86a789ULL, 0xc7ce0c7ce0c7ce0cULL,
    0xc73293d789b9f838ULL, 0xc6980c6980c6980cULL, 0xc5fe740317f9d00cULL, 0xc565c87b5f9d4d1bULL,
    0xc4ce07b00c4ce07bULL, 0xc4372f855d824ca5ULL, 0xc3a13de60495c773ULL, 0xc30c30c30c30c30cULL,
    0xc2780613c0309e01ULL, 0xc1e4bbd595f6e947ULL, 0xc152500c152500c1ULL, 0xc0c0c0c0c0c0c0c0ULL,
    0xc0300c0300c0300cULL, 0xbfa02fe80bfa02feULL, 0xbf112a8ad278e8dcULL, 0xbe82fa0be82fa0beULL,
    0xbdf59c91700bdf59ULL, 0xbd69104707661aa2ULL, 0xbcdd535db1cc5b7bULL, 0xbc52640bc52640bcULL,
    0xbbc8408cd63069a0ULL, 0xbb3ee721a54d880bULL, 0xbab656100bab6561ULL, 0xba2e8ba2e8ba2e8bULL,
    0xb9a7862a0ff46587ULL, 0xb92143fa36f5e02eULL, 0xb89bc36ce3e0453aULL, 0xb81702e05c0b8170ULL,
    0xb79300b79300b793ULL, 0xb70fbb5a19be3658ULL, 0xb68d31340e4307d8ULL, 0xb60b60b60b60b60bULL,
    0xb58a485518d1e7e3ULL, 0xb509e68a9b94821fULL, 0xb48a39d44685fe96ULL, 0xb40b40b40b40b40bULL,
    0xb38cf9b00b38cf9bULL, 0xb30f63528917c80bULL, 0xb2927c29da5519cfULL, 0xb21642c8590b2164ULL,
    0xb19ab5c45606f00bULL, 0xb11fd3b80b11fd3bULL, 0xb0a59b418d749d53ULL, 0xb02c0b02c0b02c0bULL,
    0xafb321a1496fdf0eULL, 0xaf3addc680af3addULL, 0xaec33e1f671529a4ULL, 0xae4c415c9882b931ULL,
    0xadd5e6323fd48a86ULL, 0xad602b580ad602b5ULL, 0xaceb0f891e6551bbULL, 0xac7691840ac76918ULL,
    0xac02b00ac02b00acULL, 0xab8f69e28359cd11ULL, 0xab1cbdd3e2970f5fULL, 0xaaaaaaaaaaaaaaaaULL,
    0xaa392f35dc17f00aULL, 0xa9c84a47a07f5637ULL, 0xa957fab5402a55feULL, 0xa8e83f5717c0a8e8ULL,
    0xa87917088e262b6fULL, 0xa80a80a80a80a80aULL, 0xa79c7b16ea64d422ULL, 0xa72f05397829cbc1ULL,
    0xa6c21df6e1625c7fULL, 0xa655c4392d7b73a7ULL, 0xa5e9f6ed347f0721ULL, 0xa57eb50295fad40aULL,
    0xa513fd6bb00a513fULL, 0xa4a9cf1d96833751ULL, 0xa44029100a440291ULL, 0xa3d70a3d70a3d70aULL,
    0xa36e71a2cb033128ULL, 0xa3065e3fae7cd0e0ULL, 0xa29ecf163bb6500aULL, 0xa237c32b16cfd772ULL,
    0xa1d139855f7268edULL, 0xa16b312ea8fc377cULL, 0xa105a932f2ca891eULL, 0xa0a0a0a0a0a0a0a0ULL,
    0xa03c1688732b3032ULL, 0x9fd809fd809fd809ULL, 0x9f747a152d7836d0ULL, 0x9f1165e7254813e2ULL,
    0x9eaecc8d53ae2ddeULL, 0x9e4cad23dd5f3a20ULL, 0x9deb06c9194aa416ULL, 0x9d89d89d89d89d89ULL,
    0x9d2921c3d6411307ULL, 0x9cc8e160c3fb19b8ULL, 0x9c69169b30446df9ULL, 0x9c09c09c09c09c09ULL,
    0x9baade8e4a2f6e0fULL, 0x9b4c6f9ef03a3ca9ULL, 0x9aee72fcf957c10fULL, 0x9a90e7d95bc609a9ULL,
    0x9a33cd67009a33cdULL, 0x99d722dabde58f06ULL, 0x997ae76b50efd009ULL, 0x991f1a515885fb37ULL,
    0x98c3bac74f5db009ULL, 0x9868c809868c8098ULL, 0x980e4156201301c8ULL, 0x97b425ed097b425eULL,
    0x975a750ff68a58afULL, 0x97012e025c04b809ULL, 0x96a850096a850096ULL, 0x964fda6c0964fda6ULL,
    0x95f7cc72d1b887e8ULL, 0x95a02568095a0256ULL, 0x9548e4979e0829fcULL, 0x94f2094f2094f209ULL,
    0x949b92ddc02526e4ULL, 0x9445809445809445ULL, 0x93efd1c50e726b7cULL, 0x939a85c40939a85cULL,
    0x93459be6b0093459ULL, 0x92f113840497889cULL, 0x929cebf48bbd90e5ULL, 0x9249249249249249ULL,
    0x91f5bcb8bb02d9ccULL, 0x91a2b3c4d5e6f809ULL, 0x9150091500915009ULL, 0x90fdbc090fdbc090ULL,
    0x90abcc0242af3009ULL, 0x905a38633e06c43aULL, 0x9009009009009009ULL, 0x8fb823ee08fb823eULL,
    0x8f67a1e3fdc26178ULL, 0x8f1779d9fdc3a218ULL, 0x8ec7ab397255e41dULL, 0x8e78356d1408e783ULL,
    0x8e2917e0e702c6cdULL, 0x8dda520237694808ULL, 0x8d8be33f95d71590ULL, 0x8d3dcb08d3dcb08dULL,
    0x8cf008cf008cf008ULL, 0x8ca29c046514e023ULL, 0x8c55841c815ed5caULL, 0x8c08c08c08c08c08ULL,
    0x8bbc50c8deb420c0ULL, 0x8b70344a139bc75aULL, 0x8b246a87e19008b2ULL, 0x8ad8f2fba9386822ULL,
    0x8a8dcd1feeae465cULL, 0x8a42f8705669db46ULL, 0x89f87469a23920e0ULL, 0x89ae4089ae4089aeULL,
    0x89645c4f6e055debULL, 0x891ac73ae9819b50ULL, 0x88d180cd3a4133d7ULL, 0x8888888888888888ULL,
    0x883fddf00883fddfULL, 0x87f78087f78087f7ULL, 0x87af6fd5992d0d40ULL, 0x8767ab5f34e47ef1ULL,
    0x872032ac13008720ULL, 0x86d905447a34acc6ULL, 0x869222b1acf1ce96ULL, 0x864b8a7de6d1d608ULL,
    0x86053c345a0b8473ULL, 0x85bf37612cee3c9aULL, 0x85797b917765ab89ULL, 0x8534085340853408ULL,
    0x84eedd357c1b0084ULL, 0x84a9f9c8084a9f9cULL, 0x84655d9bab2f1008ULL, 0x8421084210842108ULL,
    0x83dcf94dc7570ce0ULL, 0x839930523fbe3367ULL, 0x8355ace3c897db0fULL, 0x83126e978d4fdf3bULL,
    0x82cf750393ac3319ULL, 0x828cbfbeb9a020a3ULL, 0x824a4e60b3262bc4ULL, 0x8208208208208208ULL,
    0x81c635bc123fdf8eULL, 0x81848da8faf0d277ULL, 0x814327e3b94f462fULL, 0x8102040810204081ULL,
    0x80c121b28bd1ba97ULL, 0x8080808080808080ULL, 0x8040201008040201ULL, 0x8000000000000000ULL
};
R28_HD U seed(unsigned index) {
#ifdef __CUDA_ARCH__
  return device_seeds[index];
#else
  return host_seeds[index];
#endif
}
R28_COLD U reciprocal_slow(U m) {
  U q = 1, rem = (1ULL << 53) - m;
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (int bit = 0; bit < 63; ++bit) {
    rem <<= 1;
    q <<= 1;
    if (rem >= m) { rem -= m; ++q; }
  }
  return q;
}
R28_HD U reciprocal(U m) {
  const U d = m << 11;
  U v = seed(static_cast<unsigned>(d >> 55) - 256);
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int iteration = 0; iteration < 3; ++iteration) {
    const U p = r27::high(d, v);
    if (p < (1ULL << 63)) v += r27::high(v, 0ULL - (p << 1));
  }
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int correction = 0; correction < 4; ++correction) {
    const U lo = d * v, hi = r27::high(d, v);
    if (hi > (1ULL << 63) || (hi == (1ULL << 63) && lo)) {
      --v;
    } else {
      const U rem_hi = (1ULL << 63) - hi - (lo != 0);
      const U rem_lo = 0ULL - lo;
      if (!rem_hi && rem_lo < d) return v;
      ++v;
    }
  }
  return reciprocal_slow(m);
}
R28_HD U divide(U a, U b) {
  const U sign = (a ^ b) & r27::sign_bit;
  const U aa = a & ~r27::sign_bit, bb = b & ~r27::sign_bit;
  if (aa < (1ULL << 52) || aa >= r27::infinity ||
      bb < (1ULL << 52) || bb >= r27::infinity)
    return cold_divide(a, b);
  const Normal x = r27::unpack(aa), y = r27::unpack(bb);
  U n = x.m;
  int e = x.e - y.e;
  if (n < y.m) { n <<= 1; --e; }
  if (y.m == (1ULL << 52)) return r27::pack(n, e, 0, 1, sign);
  const U R = reciprocal(y.m);
  U q = r27::high(n, R);
  U rem = (n << 52) - q * y.m;
  if (rem >= y.m) { ++q; rem -= y.m; }
  return r27::pack(q, e, rem, y.m, sign);
}
R28_HD U row_scale(U a, U b, U weight, bool deferred) {
  // The normal power-of-two weight (2^-32 in this G1) changes only exponent.
  if (deferred) {
    const unsigned ae = static_cast<unsigned>((a >> 52) & 2047);
    const unsigned we = static_cast<unsigned>((weight >> 52) & 2047);
    const int exponent = static_cast<int>(ae) + static_cast<int>(we) - 1023;
    if (ae && ae != 2047 && we && we != 2047 && !(weight & r27::fraction) &&
        exponent > 0 && exponent < 2047) {
      a = ((a ^ weight) & r27::sign_bit) | (static_cast<U>(exponent) << 52) | (a & r27::fraction);
    } else a = r27::multiply(weight, a);
  }
  return divide(a, b);
}
} // namespace r28
#undef R28_HD
#undef R28_COLD
