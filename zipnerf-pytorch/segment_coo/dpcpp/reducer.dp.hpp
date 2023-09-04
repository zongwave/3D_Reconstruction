#pragma once

#include <sycl/sycl.hpp>
//#include <dpct/dpct.hpp>
#include <limits>
#include <map>
#include "atomic_opt.hpp"

enum ReductionType {SUM, MEAN};

const std::map<std::string, ReductionType> reduce2REDUCE = {
    {"sum", SUM}, {"mean", MEAN},
    };

#define AT_DISPATCH_REDUCTION_TYPES(reduce, ...)                               \
  [&] {                                                                        \
    switch (reduce2REDUCE.at(reduce)) {                                        \
    case SUM: {                                                                \
      static constexpr ReductionType REDUCE = SUM;                             \
      return __VA_ARGS__();                                                    \
    }                                                                          \
    case MEAN: {                                                               \
      static constexpr ReductionType REDUCE = MEAN;                            \
      return __VA_ARGS__();                                                    \
    }}                                                                         \
    }()

template <ReductionType REDUCE> struct Reducer {
  static inline float init() {
    return (float)0;
  }

  static inline void update(float *val,
                                                float new_val) {
    if (REDUCE == SUM || REDUCE == MEAN)
      *val = *val + new_val;
  }

  static inline void update(float *val, float new_val,
                                                int64_t *arg, int64_t new_arg) {
    if (REDUCE == SUM || REDUCE == MEAN)
      *val = *val + new_val;
    }

  static inline void write(float *address, float val,
                                               int64_t *arg_address,
                                               int64_t arg, int count) {
    if (REDUCE == SUM)
      *address = val;
    else if (REDUCE == MEAN)
      *address = val / (float)(count > 0 ? count : 1);
  }

  static inline void atomic_write(float *address, float val) {
    if (REDUCE == SUM || REDUCE == MEAN){
      atomic_add_float(address, val);
    }
  }
};