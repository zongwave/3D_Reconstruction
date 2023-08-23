#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

// inline double atomic_fetch_add(double *addr, double operand) {
//   auto atm = sycl::atomic_ref(addr[0]);
//   return atm.fetch_add(operand);
// }

static inline void atomic_add_float(float* addr, float operand) {
  typedef union {
    unsigned intV;
    float floatV;
  } uf32_t;

  uf32_t new_value, old_value;
  std::atomic<unsigned>* addr_intV = (std::atomic<unsigned>*)(addr);

  old_value.floatV = *addr;
  new_value.floatV = old_value.floatV + operand;

  unsigned* old_intV = (unsigned*)(&old_value.intV);
  while (!std::atomic_compare_exchange_strong(
      addr_intV, old_intV, new_value.intV)) {
    old_value.floatV = *addr;
    new_value.floatV = old_value.floatV + operand;
  }
}

static inline void atomic_add_float(double* addr, double operand) {
  typedef union {
    unsigned long long intV;
    double floatV;
  } uf64_t;

  uf64_t new_value, old_value;
  std::atomic<unsigned long long>* addr_intV =
      (std::atomic<unsigned long long>*)(addr);

  old_value.floatV = *addr;
  new_value.floatV = old_value.floatV + operand;

  unsigned long long* old_intV = (unsigned long long*)(&old_value.intV);
  while (!std::atomic_compare_exchange_strong(
      addr_intV, old_intV, new_value.intV)) {
    old_value.floatV = *addr;
    new_value.floatV = old_value.floatV + operand;
  }
}

static inline void atomic_add_float(at::BFloat16* addr, at::BFloat16 operand) {
} 

static inline void atomic_add_float(at::Half* addr, at::Half operand) {
} 

static inline void atomic_add_float(signed char* addr, signed char operand) {
} 

static inline void atomic_add_float(unsigned char* addr, unsigned char operand) {
}

static inline void atomic_add_float(int* addr, int operand) {
}

static inline void atomic_add_float(long* addr, long operand) {
}

static inline void atomic_add_float(short* addr, short operand) {
}


// static inline void atomic_add_float(at::BFloat16* addr, at::BFloat16 operand) {
//   typedef union {
//     at::BFloat16 intV;
//     at::BFloat16 floatV;
//   } at::BFloat16;

//   at::BFloat16 new_value, old_value;
//   std::atomic<unsigned long long>* addr_intV =
//       (std::atomic<unsigned long long>*)(addr);

//   old_value.floatV = *addr;
//   new_value.floatV = old_value.floatV + operand;

//   unsigned long long* old_intV = (unsigned long long*)(&old_value.intV);
//   while (!std::atomic_compare_exchange_strong(
//       addr_intV, old_intV, new_value.intV)) {
//     _mm_pause();
//     old_value.floatV = *addr;
//     new_value.floatV = old_value.floatV + operand;
//   }
// }

// inline void atomic_add_decimal_impl(at::BFloat16 *addr, at::BFloat16 operand){
//       unsigned int *address_as_ui =                                            
//           (unsigned int *)((char *)addr - ((size_t)addr & 2));           
//       unsigned int old = *address_as_ui;                                       
//       unsigned int assumed;                                                    
                                                                               
//       do {                                                                     
//         assumed = old;                                                         
//         at::BFloat16 hsum;                                                     
//         hsum.x = (size_t)addr & 2 ? (old >> 16) : (old & 0xffff);           
//         hsum = OP(hsum, operand);                                                  
//         old = (size_t)addr & 2 ? (old & 0xffff) | (hsum.x << 16)            
//                                   : (old & 0xffff0000) | hsum.x;               
//         old = std::atomic_compare_exchange_strong(address_as_ui, old, assumed);                          
//       } while (assumed != old);                                                
//   };                                                                           

