/* libcuda fails if writing /proc/self/task/<tid>/comm is refused (read-only /proc in the sandbox): send such writes to /dev/null. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <string.h>
#include <sys/types.h>
static int is_comm(const char *p) {
    return p && strncmp(p, "/proc/", 6) == 0 && strstr(p, "/task/") && strlen(p) > 5 && strcmp(p + strlen(p) - 5, "/comm") == 0;
}
#define WRITE_FLAGS(f) ((f) & (O_WRONLY | O_RDWR))
int openat(int dirfd, const char *path, int flags, ...) {
    static int (*real)(int, const char *, int, ...) = 0; if (!real) real = dlsym(RTLD_NEXT, "openat");
    mode_t m = 0; if (flags & O_CREAT) { va_list ap; va_start(ap, flags); m = va_arg(ap, int); va_end(ap); }
    if (is_comm(path) && WRITE_FLAGS(flags)) return real(AT_FDCWD, "/dev/null", O_WRONLY | (flags & O_CLOEXEC));
    return real(dirfd, path, flags, m);
}
int openat64(int dirfd, const char *path, int flags, ...) {
    mode_t m = 0; if (flags & O_CREAT) { va_list ap; va_start(ap, flags); m = va_arg(ap, int); va_end(ap); }
    return openat(dirfd, path, flags, m);
}
int open(const char *path, int flags, ...) {
    mode_t m = 0; if (flags & O_CREAT) { va_list ap; va_start(ap, flags); m = va_arg(ap, int); va_end(ap); }
    return openat(AT_FDCWD, path, flags, m);
}
int open64(const char *path, int flags, ...) {
    mode_t m = 0; if (flags & O_CREAT) { va_list ap; va_start(ap, flags); m = va_arg(ap, int); va_end(ap); }
    return openat(AT_FDCWD, path, flags, m);
}
#include <stdio.h>
#include <pthread.h>
/* libcuda uses fopen(path, "w") (internal glibc open, not reachable through open/openat) and possibly pthread_setname_np */
FILE *fopen(const char *path, const char *mode) {
    static FILE *(*real)(const char *, const char *) = 0; if (!real) real = dlsym(RTLD_NEXT, "fopen");
    if (is_comm(path) && mode && (strchr(mode, 'w') || strchr(mode, 'a') || strchr(mode, '+'))) return real("/dev/null", "w");
    return real(path, mode);
}
FILE *fopen64(const char *path, const char *mode) {
    static FILE *(*real)(const char *, const char *) = 0; if (!real) real = dlsym(RTLD_NEXT, "fopen64");
    if (is_comm(path) && mode && (strchr(mode, 'w') || strchr(mode, 'a') || strchr(mode, '+'))) return real("/dev/null", "w");
    return real(path, mode);
}
int pthread_setname_np(pthread_t t, const char *name) { (void)t; (void)name; return 0; }
