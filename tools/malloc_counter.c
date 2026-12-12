#define _GNU_SOURCE
#include <stddef.h>
#include <errno.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <sched.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>

extern void *__libc_malloc(size_t size);
extern void *__libc_calloc(size_t count, size_t size);
extern void *__libc_realloc(void *block, size_t size);
extern void *__libc_memalign(size_t alignment, size_t size);

enum { CaptureCapacity = 256, StackFrames = 8 };

struct allocation
{
    int thread_id;
    int frames;
    void *malloc_caller;
    void *stack[StackFrames];
};

static _Atomic long long calls;
static _Atomic long long scope_calls;
static _Atomic unsigned int scope_generation;
static _Atomic int capturing;
static _Thread_local int unwinding;
static struct allocation allocations[CaptureCapacity];

static void count_call(void *malloc_caller)
{
    atomic_fetch_add_explicit(&calls, 1, memory_order_relaxed);
    unsigned int generation = atomic_load(&scope_generation);
    if (!(generation & 1)) return;
    atomic_fetch_add(&capturing, 1);
    if (atomic_load(&scope_generation) == generation)
    {
        long long slot = atomic_fetch_add_explicit(&scope_calls, 1, memory_order_relaxed);
        if (slot < CaptureCapacity)
        {
            struct allocation *entry = &allocations[slot];
            entry->thread_id = gettid();
            entry->malloc_caller = malloc_caller;
            entry->frames = 0;
            if (malloc_caller != NULL && !unwinding)
            {
                unwinding = 1;
                entry->frames = backtrace(entry->stack, StackFrames);
                unwinding = 0;
            }
        }
    }
    atomic_fetch_sub(&capturing, 1);
}

long long needle_malloc_count(void)
{
    return atomic_load_explicit(&calls, memory_order_relaxed);
}

void needle_malloc_scope_begin(void)
{
    void *warm[StackFrames];
    backtrace(warm, StackFrames);
    atomic_store_explicit(&scope_calls, 0, memory_order_relaxed);
    atomic_fetch_add(&scope_generation, 1);
}

static int measured_thread(int thread_id, const int *thread_ids, int thread_count)
{
    for (int i = 0; i < thread_count; i++)
        if (thread_id == thread_ids[i]) return 1;
    return 0;
}

static int is_symbol(void *address, const char *symbol)
{
    Dl_info info;
    return dladdr(address, &info) && info.dli_sname != NULL && strcmp(info.dli_sname, symbol) == 0;
}

static int from_coreclr_nothrow_new(const struct allocation *entry)
{
    for (int i = 0; i + 1 < entry->frames; i++)
    {
        if (entry->stack[i] != entry->malloc_caller) continue;
        if (is_symbol(entry->stack[i], "_Znwm") && ++i + 1 >= entry->frames) return 0;
        if (!is_symbol(entry->stack[i], "_ZnwmRKSt9nothrow_t")) return 0;
        Dl_info origin;
        if (!dladdr(entry->stack[i + 1], &origin)) return 0;
        const char *filename = strrchr(origin.dli_fname, '/');
        return strcmp(filename == NULL ? origin.dli_fname : filename + 1, "libcoreclr.so") == 0;
    }
    return 0;
}

long long needle_malloc_scope_end(const int *thread_ids, int thread_count, long long *runtime, long long *outside)
{
    atomic_fetch_add(&scope_generation, 1);
    while (atomic_load(&capturing) != 0) sched_yield();
    long long total = atomic_load_explicit(&scope_calls, memory_order_relaxed);
    *runtime = 0;
    *outside = 0;
    for (long long i = 0; i < total && i < CaptureCapacity; i++)
    {
        const struct allocation *entry = &allocations[i];
        if (!measured_thread(entry->thread_id, thread_ids, thread_count)) ++*outside;
        else if (from_coreclr_nothrow_new(entry)) ++*runtime;
    }
    return total;
}

void *malloc(size_t size)
{
    count_call(__builtin_extract_return_addr(__builtin_return_address(0)));
    return __libc_malloc(size);
}

void *calloc(size_t count, size_t size)
{
    count_call(NULL);
    return __libc_calloc(count, size);
}

void *realloc(void *block, size_t size)
{
    count_call(NULL);
    return __libc_realloc(block, size);
}

void *memalign(size_t alignment, size_t size)
{
    count_call(NULL);
    return __libc_memalign(alignment, size);
}

void *aligned_alloc(size_t alignment, size_t size)
{
    count_call(NULL);
    return __libc_memalign(alignment, size);
}

int posix_memalign(void **result, size_t alignment, size_t size)
{
    count_call(NULL);
    void *block = __libc_memalign(alignment, size);
    if (block == NULL) return ENOMEM;
    *result = block;
    return 0;
}
