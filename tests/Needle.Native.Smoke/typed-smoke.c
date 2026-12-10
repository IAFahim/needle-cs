#include "../../src/Needle.Native/needle_cs.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(needle_cs_call_v1) == 16, "v1 call size");
_Static_assert(offsetof(needle_cs_call_v1, name_offset) == 0, "v1 name offset");
_Static_assert(offsetof(needle_cs_call_v1, name_bytes) == 4, "v1 name size");
_Static_assert(offsetof(needle_cs_call_v1, arguments_offset) == 8, "v1 arguments offset");
_Static_assert(offsetof(needle_cs_call_v1, arguments_bytes) == 12, "v1 arguments size");

enum { JSON_CAP = 65536, CALL_CAP = 16, ARENA_CAP = 8192 };
static char json[JSON_CAP + 1];
static needle_cs_call_v1 calls[CALL_CAP + 1];
static uint8_t arena[ARENA_CAP + 1];
static uint32_t n_calls, n_bytes;

static unsigned char *read_all(const char *path, long *length) {
    FILE *f = fopen(path, "rb");
    unsigned char *bytes = NULL;
    if (!f) return NULL;
    if (!fseek(f, 0, SEEK_END) && (*length = ftell(f)) > 0 && !fseek(f, 0, SEEK_SET)) {
        bytes = malloc((size_t)*length + 1);
        if (bytes && fread(bytes, 1, (size_t)*length, f) == (size_t)*length)
            bytes[*length] = 0;
        else { free(bytes); bytes = NULL; }
    }
    fclose(f);
    return bytes;
}

static void poison(void) {
    memset(json, 'J', sizeof(json));
    memset(calls, 0xA3, sizeof(calls));
    memset(arena, 0xC7, sizeof(arena));
    n_calls = n_bytes = UINT32_MAX;
}

static int failed_without_copy(int result) {
    const unsigned char *records = (const unsigned char *)calls;
    if (result >= 0 || n_calls || n_bytes || json[0] || json[1] != 'J') return 0;
    for (size_t i = 0; i < sizeof(calls); ++i) if (records[i] != 0xA3) return 0;
    for (size_t i = 0; i < sizeof(arena); ++i) if (arena[i] != 0xC7) return 0;
    return 1;
}

static int invalid_guards(void) {
    for (int i = 0; i < 5; i++) {
        uint32_t count;
        poison();
        count = n_calls;
        int result = needle_cs_complete_calls_v1(i == 0 ? NULL : "hello", 512, json, JSON_CAP,
            i == 1 ? NULL : calls, i == 3 ? -1 : CALL_CAP, i == 2 ? NULL : arena, ARENA_CAP,
            i == 4 ? NULL : &n_calls, &n_bytes);
        if (i == 4) {
            if (n_calls != count) return 0;
            n_calls = 0;
        }
        if (!failed_without_copy(result)) return 0;
    }
    return 1;
}

static int complete(const char *query, int budget, int output, int records, int bytes) {
    uint32_t written = 0;
    int rc;
    poison();
    rc = needle_cs_complete_calls_v1(query, budget, json, output,
         records ? calls : NULL, records, bytes ? arena : NULL, bytes, &n_calls, &n_bytes);
    if (rc < 1 || strlen(json) != (size_t)rc || json[JSON_CAP] != 'J' ||
        n_calls > (uint32_t)CALL_CAP || n_bytes > (uint32_t)ARENA_CAP || arena[ARENA_CAP] != 0xC7) return 0;
    puts(json);
    printf("%u %u\n", (unsigned)n_calls, (unsigned)n_bytes);
    for (uint32_t i = 0; i < n_calls; ++i) {
        const needle_cs_call_v1 r = calls[i];
        if (r.name_offset != written || r.name_bytes > n_bytes - written) return 0;
        written += r.name_bytes;
        if (r.arguments_offset != written || r.arguments_bytes > n_bytes - written) return 0;
        written += r.arguments_bytes;
        printf("%u %u %u %u\n", (unsigned)r.name_offset, (unsigned)r.name_bytes,
               (unsigned)r.arguments_offset, (unsigned)r.arguments_bytes);
    }
    if (written != n_bytes || arena[n_bytes] != 0xC7 ||
        ((const unsigned char *)&calls[n_calls])[0] != 0xA3) return 0;
    for (uint32_t i = 0; i < n_bytes; ++i) printf("%02x", (unsigned)arena[i]);
    puts("");
    return 1;
}

int main(int argc, char **argv) {
    long size = 0;
    unsigned char *blob, *tools;
    const char *first = "what's it like in Lagos right now?";
    const char *second = "set a timer for 12 minutes and play some Miles Davis";
    if (argc != 3) return 2;
    poison();
    if (!failed_without_copy(needle_cs_complete_calls_v1(first, 512, json, JSON_CAP,
            calls, CALL_CAP, arena, ARENA_CAP, &n_calls, &n_bytes))) return 3;
    blob = read_all(argv[1], &size);
    if (!blob || needle_load(blob, (uint64_t)size) < 0) return 4;
    free(blob);
    tools = read_all(argv[2], &size);
    if (!tools || needle_init("", (const char *)tools, NULL) < 1) return 5;
    free(tools);
    if (!invalid_guards()) return 14;
    poison();
    if (!failed_without_copy(needle_cs_complete_calls_v1(first, 512, json, JSON_CAP,
            NULL, 0, arena, ARENA_CAP, &n_calls, &n_bytes))) return 6;
    poison();
    if (!failed_without_copy(needle_cs_complete_calls_v1(first, 512, json, JSON_CAP,
            calls, CALL_CAP, arena, 1, &n_calls, &n_bytes))) return 7;
    poison();
    if (!failed_without_copy(needle_cs_complete_calls_v1(first, 512, json, 1,
            calls, CALL_CAP, arena, ARENA_CAP, &n_calls, &n_bytes))) return 8;
    if (!complete(first, 512, JSON_CAP, CALL_CAP, ARENA_CAP) || n_calls == 0) return 9;
    int first_arena = (int)n_bytes, first_calls = (int)n_calls;
    needle_reset();
    if (!complete(second, 256, JSON_CAP, CALL_CAP, ARENA_CAP)) return 10;
    needle_reset();
    if (!complete(first, 512, JSON_CAP, first_calls, first_arena) || (int)n_calls != first_calls) return 11;
    if (needle_init("", "[]", NULL) < 1) return 12;
    if (!complete("Say hello briefly.", 256, JSON_CAP, 0, 0) || n_calls || n_bytes) return 13;
    needle_cs_unload();
    return 0;
}
