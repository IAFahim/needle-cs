#ifndef NEEDLE_CS_H
#define NEEDLE_CS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int32_t needle_load(const uint8_t *data, uint64_t length);
int32_t needle_init(const char *system, const char *tools, const char *extra);
int32_t needle_complete(const char *query, const float *audio, int32_t samples, int32_t budget, char *output, int32_t capacity);
/* v1 records are fixed-width byte ranges in the caller-owned arena. */
typedef struct needle_cs_call_v1 {
    uint32_t name_offset, name_bytes, arguments_offset, arguments_bytes;
} needle_cs_call_v1;
int32_t needle_cs_complete_calls_v1(const char *query, int32_t budget, char *output, int32_t capacity,
    needle_cs_call_v1 *calls, int32_t call_capacity, uint8_t *arena, int32_t arena_capacity,
    uint32_t *calls_written, uint32_t *arena_written);
void needle_reset(void);
int32_t needle_cs_greedy(const int32_t *prompt, int32_t count, int32_t *output, int32_t steps);
void needle_cs_unload(void);
#ifdef __cplusplus
}
#endif
#endif
