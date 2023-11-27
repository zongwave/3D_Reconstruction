#ifndef _PDF_H
#define _PDF_H

#include <stdint.h>
#include <torch/torch.h>

at::Tensor sample_intervals(at::Tensor t, const at::Tensor cdfs, const int64_t num_samples, const bool single_jitter=false, const bool is_training=false);

#endif