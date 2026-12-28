// Minimal host for the unmodified ggml-quants.c functions used in this
// experiment.
#include "ggml-quants.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
void ggml_abort(const char *file, int line, const char *fmt, ...) {
  fprintf(stderr, "%s:%d ", file, line);
  va_list args;
  va_start(args, fmt);
  vfprintf(stderr, fmt, args);
  va_end(args);
  abort();
}
size_t ggml_type_size(enum ggml_type t) {
  switch (t) {
  case GGML_TYPE_Q3_K:
    return sizeof(block_q3_K);
  case GGML_TYPE_IQ3_S:
    return sizeof(block_iq3_s);
  case GGML_TYPE_Q4_K:
    return sizeof(block_q4_K);
  case GGML_TYPE_Q4_0:
    return sizeof(block_q4_0);
  case GGML_TYPE_Q8_0:
    return sizeof(block_q8_0);
  default:
    abort();
  }
}
size_t ggml_row_size(enum ggml_type t, int64_t n) {
  int b = (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0) ? 32 : 256;
  if (n % b)
    abort();
  return n / b * ggml_type_size(t);
}
const char *ggml_type_name(enum ggml_type t) { return "benchmark"; }
