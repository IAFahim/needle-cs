#ifndef NEEDLE_CS_H
#define NEEDLE_CS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int32_t needle_load(const uint8_t *data, uint64_t length);
int32_t needle_init(const char *system, const char *tools, const char *extra);
int32_t needle_complete(const char *query, const float *audio, int32_t samples, int32_t budget, char *output, int32_t capacity);
void needle_reset(void);
int32_t needle_cs_greedy(const int32_t *prompt, int32_t count, int32_t *output, int32_t steps);
void needle_cs_unload(void);
#ifdef __cplusplus
}
#endif
#endif
