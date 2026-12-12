#include "../../src/Needle.Native/needle_cs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv) {
    long size = 0;
    int32_t ids[8], prompt[] = {1, 42, 266, 17}, invalid[] = {-1};
    char out[65536], tiny[2] = {'x', 'z'};
    const char *queries[] = {"what's it like in Lagos right now?", "set a timer for 12 minutes and play some Miles Davis"};
    unsigned char *blob, *tools;
    if (argc != 3) return 2;
    needle_reset();
    if (needle_cs_greedy(prompt, 4, ids, 8) >= 0) return 3;
    blob = read_all(argv[1], &size);
    if (!blob || needle_load(blob, (uint64_t)size) < 0) return 4;
    free(blob);
    tools = read_all(argv[2], &size);
    if (!tools || needle_init("", (const char *)tools, NULL) < 1) return 5;
    free(tools);
    if (needle_cs_greedy(invalid, 1, ids, 8) >= 0 || needle_cs_greedy(prompt, 4, ids, 8) != 8) return 6;
    for (int i = 0; i < 8; i++) printf("%s%d", i ? "," : "", (int)ids[i]);
    puts("");
    if (needle_complete(queries[0], NULL, 0, 512, tiny, 1) >= 0 || tiny[0] != 0 || tiny[1] != 'z') return 7;
    if (needle_complete(queries[0], NULL, 0, 0, out, (int32_t)sizeof(out)) >= 0 || out[0]) return 8;
    for (int i = 0; i < 3; i++) {
        int32_t count;
        needle_reset();
        count = needle_complete(queries[i % 2], NULL, 0, i == 1 ? 256 : 512, out, (int32_t)sizeof(out));
        if (count < 1 || strlen(out) != (size_t)count) return 9;
        puts(out);
        if (i == 1 && (needle_complete(queries[0], NULL, 0, 512, out, (int32_t)sizeof(out)) >= 0 || out[0])) return 11;
    }
    char guarded[10];
    memset(guarded, 'z', sizeof(guarded));
    if (needle_complete(queries[1], NULL, 0, 512, guarded + 1, 8) != -1 || guarded[1] != 0) return 12;
    for (size_t i = 0; i < sizeof(guarded); i++)
        if (i != 1 && guarded[i] != 'z') return 13;
    memset(out, 'z', sizeof(out));
    int32_t replay = needle_complete(queries[0], NULL, 0, 512, out, (int32_t)sizeof(out));
    if (replay < 1 || replay >= (int32_t)sizeof(out) || out[replay] != 0 || memchr(out, 0, (size_t)replay)) return 14;
    puts(out);
    needle_cs_unload();
    needle_cs_unload();
    return needle_complete(queries[0], NULL, 0, 512, out, (int32_t)sizeof(out)) >= 0 ? 10 : 0;
}
