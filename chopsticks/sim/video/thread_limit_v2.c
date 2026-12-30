// Keep one slot for the main thread and at most one for library workers.
#define _GNU_SOURCE
#include <pthread.h>
#include <dirent.h>
#include <errno.h>
#include <dlfcn.h>
#include <unistd.h>
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
int pthread_create(pthread_t *tid, const pthread_attr_t *attr,
                   void *(*entry)(void *), void *arg) {
    pthread_mutex_lock(&lock);
    int n = 0, result = EAGAIN;
    DIR *d = opendir("/proc/self/task");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d))) if (ent->d_name[0] != '.') n++;
        closedir(d);
        if (n == 1) {
            __typeof__(&pthread_create) create = dlsym(RTLD_NEXT, "pthread_create");
            result = create(tid, attr, entry, arg);
        }
    }
    pthread_mutex_unlock(&lock);
    return result;
}
