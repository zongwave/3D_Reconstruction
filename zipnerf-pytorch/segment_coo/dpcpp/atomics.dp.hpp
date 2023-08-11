#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cmath>
#pragma once

#define ATOMIC(NAME)                                                           \
template <typename scalar, size_t size> struct Atomic##NAME##IntegerImpl;      \
                                                                               \
template <typename scalar> struct Atomic##NAME##IntegerImpl<scalar, 1> {       \
inline void operator()(scalar *address, scalar val) {                          \
uint32_t *address_as_ui = (uint32_t *)(address - ((size_t)address & 3));       \
uint32_t old = *address_as_ui;                                                 \
uint32_t shift = ((size_t)address & 3) * 8;                                    \
uint32_t sum;                                                                  \
uint32_t assumed;                                                              \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
sum = OP(val, scalar((old >> shift) & 0xff));                                  \
old = (old & ~(0x000000ff << shift)) | (sum << shift);                         \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ui, assumed, old);  \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <typename scalar> struct Atomic##NAME##IntegerImpl<scalar, 2> {       \
inline void operator()(scalar *address, scalar val) {                          \
uint32_t *address_as_ui =                                                      \
    (uint32_t *)((char *)address - ((size_t)address & 2));                     \
uint32_t old = *address_as_ui;                                                 \
uint32_t sum;                                                                  \
uint32_t newval;                                                               \
uint32_t assumed;                                                              \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
sum = OP(val, (size_t)address & 2 ? scalar(old >> 16) : scalar(old & 0xffff)); \
newval = (size_t)address & 2 ? (old & 0xffff) | (sum << 16)                    \
                             : (old & 0xffff0000) | sum;                       \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ui, assumed,        \
                                                newval);                       \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <typename scalar> struct Atomic##NAME##IntegerImpl<scalar, 4> {       \
inline void operator()(scalar *address, scalar val) {                          \
uint32_t *address_as_ui = (uint32_t *)address;                                 \
uint32_t old = *address_as_ui;                                                 \
uint32_t assumed;                                                              \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ui, assumed,        \
                                                OP(val, (scalar)old));         \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <typename scalar> struct Atomic##NAME##IntegerImpl<scalar, 8> {       \
inline void operator()(scalar *address, scalar val) {                          \
unsigned long long *address_as_ull = (unsigned long long *)address;            \
unsigned long long old = *address_as_ull;                                      \
unsigned long long assumed;                                                    \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ull, assumed,       \
    OP(val, (scalar)old));                                                     \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <typename scalar, size_t size> struct Atomic##NAME##DecimalImpl;      \
                                                                               \
template <> struct Atomic##NAME##DecimalImpl<at::Half, 2> {                    \
inline void operator()(at::Half *address, at::Half val) {                      \
unsigned int *address_as_ui =                                                  \
    (unsigned int *)((char *)address - ((size_t)address & 2));                 \
unsigned int old = *address_as_ui;                                             \
unsigned int assumed;                                                          \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
at::Half hsum;                                                                 \
hsum.x = (size_t)address & 2 ? (old >> 16) : (old & 0xffff);                   \
hsum = OP(hsum, val);                                                          \
old = (size_t)address & 2 ? (old & 0xffff) | (hsum.x << 16)                    \
                          : (old & 0xffff0000) | hsum.x;                       \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ui, assumed,        \
    old);                                                                      \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <> struct Atomic##NAME##DecimalImpl<at::BFloat16, 2> {                \
inline void operator()(at::BFloat16 *address, at::BFloat16 val) {              \
unsigned int *address_as_ui =                                                  \
    (unsigned int *)((char *)address - ((size_t)address & 2));                 \
unsigned int old = *address_as_ui;                                             \
unsigned int assumed;                                                          \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
at::BFloat16 hsum;                                                             \
hsum.x = (size_t)address & 2 ? (old >> 16) : (old & 0xffff);                   \
hsum = OP(hsum, val);                                                          \
old = (size_t)address & 2 ? (old & 0xffff) | (hsum.x << 16)                    \
                          : (old & 0xffff0000) | hsum.x;                       \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ui, assumed,        \
    old);                                                                      \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <typename scalar> struct Atomic##NAME##DecimalImpl<scalar, 4> {       \
inline void operator()(scalar *address, scalar val) {                          \
int *address_as_i = (int *)address;                                            \
int old = *address_as_i;                                                       \
int assumed;                                                                   \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_i, assumed,         \
    __float_as_int(OP(val, sycl::bit_cast<float>(assumed))));                  \
} while (assumed != old);                                                      \
}                                                                              \
};                                                                             \
                                                                               \
template <typename scalar> struct Atomic##NAME##DecimalImpl<scalar, 8> {       \
inline void operator()(scalar *address, scalar val) {                          \
unsigned long long int *address_as_ull = (unsigned long long int *)address;    \
unsigned long long int old = *address_as_ull;                                  \
unsigned long long int assumed;                                                \
                                                                               \
do {                                                                           \
assumed = old;                                                                 \
old = dpct::atomic_compare_exchange_strong<                                    \
    sycl::access::address_space::generic_space>(address_as_ull, assumed,       \
    __double_as_longlong(                                                      \
                    OP(val, sycl::bit_cast<double, long long>(assumed))));     \
} while (assumed != old);                                                      \
}                                                                              \
};

#define OP(X, Y) Y + X
ATOMIC(Add)
#undef OP
static inline void atomAdd(uint8_t *address, uint8_t val) {
  AtomicAddIntegerImpl<uint8_t, sizeof(uint8_t)>()(address, val);
}
static inline void atomAdd(int8_t *address, int8_t val) {
  AtomicAddIntegerImpl<int8_t, sizeof(int8_t)>()(address, val);
}
static inline void atomAdd(int16_t *address, int16_t val) {
  AtomicAddIntegerImpl<int16_t, sizeof(int16_t)>()(address, val);
}
static inline void atomAdd(int32_t *address, int32_t val) {
  dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(address,
                                                                     val);
}
static inline void atomAdd(int64_t *address, int64_t val) {
  AtomicAddIntegerImpl<int64_t, sizeof(int64_t)>()(address, val);
}
#if defined(USE_ROCM) ||                                                       \
    (defined(DPCT_COMPATIBILITY_TEMP) &&                                       \
     (DPCT_COMPATIBILITY_TEMP < 700 || CUDA_VERSION < 10000))
static inline void atomAdd(at::Half *address, at::Half val) {
  AtomicAddDecimalImpl<at::Half, sizeof(at::Half)>()(address, val);
}
#else
static inline void atomAdd(at::Half *address, at::Half val) {
  atomicAdd(reinterpret_cast<__half *>(address), val);
}
#endif
static inline void atomAdd(float *address, float val) {
  dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(address,
                                                                     val);
}
#if defined(DPCT_COMPATIBILITY_TEMP) &&                                        \
    (DPCT_COMPATIBILITY_TEMP < 600 || CUDA_VERSION < 8000)
static inline void atomAdd(double *address, double val) {
  AtomicAddDecimalImpl<double, sizeof(double)>()(address, val);
}
#else
static inline void atomAdd(double *address, double val) {
  dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(address,
                                                                     val);
}
#endif
static inline void atomAdd(at::BFloat16 *address, at::BFloat16 val) {
  AtomicAddDecimalImpl<at::BFloat16, sizeof(at::BFloat16)>()(address, val);
}

#define OP(X, Y) Y *X
ATOMIC(Mul)
#undef OP
static inline void atomMul(uint8_t *address, uint8_t val) {
  AtomicMulIntegerImpl<uint8_t, sizeof(uint8_t)>()(address, val);
}
static inline void atomMul(int8_t *address, int8_t val) {
  AtomicMulIntegerImpl<int8_t, sizeof(int8_t)>()(address, val);
}
static inline void atomMul(int16_t *address, int16_t val) {
  AtomicMulIntegerImpl<int16_t, sizeof(int16_t)>()(address, val);
}
static inline void atomMul(int32_t *address, int32_t val) {
  AtomicMulIntegerImpl<int32_t, sizeof(int32_t)>()(address, val);
}
static inline void atomMul(int64_t *address, int64_t val) {
  AtomicMulIntegerImpl<int64_t, sizeof(int64_t)>()(address, val);
}
static inline void atomMul(float *address, float val) {
  AtomicMulDecimalImpl<float, sizeof(float)>()(address, val);
}
static inline void atomMul(at::Half *address, at::Half val) {
  AtomicMulDecimalImpl<at::Half, sizeof(at::Half)>()(address, val);
}
static inline void atomMul(double *address, double val) {
  AtomicMulDecimalImpl<double, sizeof(double)>()(address, val);
}
static inline void atomMul(at::BFloat16 *address, at::BFloat16 val) {
  AtomicMulDecimalImpl<at::BFloat16, sizeof(at::BFloat16)>()(address, val);
}

#define OP(X, Y) Y / X
ATOMIC(Div)
#undef OP
static inline void atomDiv(uint8_t *address, uint8_t val) {
  AtomicDivIntegerImpl<uint8_t, sizeof(uint8_t)>()(address, val);
}
static inline void atomDiv(int8_t *address, int8_t val) {
  AtomicDivIntegerImpl<int8_t, sizeof(int8_t)>()(address, val);
}
static inline void atomDiv(int16_t *address, int16_t val) {
  AtomicDivIntegerImpl<int16_t, sizeof(int16_t)>()(address, val);
}
static inline void atomDiv(int32_t *address, int32_t val) {
  AtomicDivIntegerImpl<int32_t, sizeof(int32_t)>()(address, val);
}
static inline void atomDiv(int64_t *address, int64_t val) {
  AtomicDivIntegerImpl<int64_t, sizeof(int64_t)>()(address, val);
}
static inline void atomDiv(at::Half *address, at::Half val) {
  AtomicDivDecimalImpl<at::Half, sizeof(at::Half)>()(address, val);
}
static inline void atomDiv(float *address, float val) {
  AtomicDivDecimalImpl<float, sizeof(float)>()(address, val);
}
static inline void atomDiv(double *address, double val) {
  AtomicDivDecimalImpl<double, sizeof(double)>()(address, val);
}
static inline void atomDiv(at::BFloat16 *address, at::BFloat16 val) {
  AtomicDivDecimalImpl<at::BFloat16, sizeof(at::BFloat16)>()(address, val);
}

#define OP(X, Y) dpct::max(Y, X)
ATOMIC(Max)
#undef OP
static inline void atomMax(uint8_t *address, uint8_t val) {
  AtomicMaxIntegerImpl<uint8_t, sizeof(uint8_t)>()(address, val);
}
static inline void atomMax(int8_t *address, int8_t val) {
  AtomicMaxIntegerImpl<int8_t, sizeof(int8_t)>()(address, val);
}
static inline void atomMax(int16_t *address, int16_t val) {
  AtomicMaxIntegerImpl<int16_t, sizeof(int16_t)>()(address, val);
}
static inline void atomMax(int32_t *address, int32_t val) {
  dpct::atomic_fetch_max<sycl::access::address_space::generic_space>(address,
                                                                     val);
}
static inline void atomMax(int64_t *address, int64_t val) {
  AtomicMaxIntegerImpl<int64_t, sizeof(int64_t)>()(address, val);
}
static inline void atomMax(at::Half *address, at::Half val) {
  AtomicMaxDecimalImpl<at::Half, sizeof(at::Half)>()(address, val);
}
static inline void atomMax(float *address, float val) {
  AtomicMaxDecimalImpl<float, sizeof(float)>()(address, val);
}
static inline void atomMax(double *address, double val) {
  AtomicMaxDecimalImpl<double, sizeof(double)>()(address, val);
}
static inline void atomMax(at::BFloat16 *address, at::BFloat16 val) {
  AtomicMaxDecimalImpl<at::BFloat16, sizeof(at::BFloat16)>()(address, val);
}

#define OP(X, Y) dpct::min(Y, X)
ATOMIC(Min)
#undef OP
static inline void atomMin(uint8_t *address, uint8_t val) {
  AtomicMinIntegerImpl<uint8_t, sizeof(uint8_t)>()(address, val);
}
static inline void atomMin(int8_t *address, int8_t val) {
  AtomicMinIntegerImpl<int8_t, sizeof(int8_t)>()(address, val);
}
static inline void atomMin(int16_t *address, int16_t val) {
  AtomicMinIntegerImpl<int16_t, sizeof(int16_t)>()(address, val);
}
static inline void atomMin(int32_t *address, int32_t val) {
  dpct::atomic_fetch_min<sycl::access::address_space::generic_space>(address,
                                                                     val);
}
static inline void atomMin(int64_t *address, int64_t val) {
  AtomicMinIntegerImpl<int64_t, sizeof(int64_t)>()(address, val);
}
static inline void atomMin(at::Half *address, at::Half val) {
  AtomicMinDecimalImpl<at::Half, sizeof(at::Half)>()(address, val);
}
static inline void atomMin(float *address, float val) {
  AtomicMinDecimalImpl<float, sizeof(float)>()(address, val);
}
static inline void atomMin(double *address, double val) {
  AtomicMinDecimalImpl<double, sizeof(double)>()(address, val);
}
static inline void atomMin(at::BFloat16 *address, at::BFloat16 val) {
  AtomicMinDecimalImpl<at::BFloat16, sizeof(at::BFloat16)>()(address, val);
}
