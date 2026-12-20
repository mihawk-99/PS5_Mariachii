#pragma once

// MSVC stand-in for <pthread.h> (MinGW ships winpthreads), on the include path only for MSVC builds.
// Only what NupArchive uses: static init, init/lock/unlock, and no-op mutex attributes.

#if defined(_WIN32) && !defined(__MINGW32__)

#include <mutex>

typedef std::mutex pthread_mutex_t;
typedef int pthread_mutexattr_t;

#define PTHREAD_MUTEX_INITIALIZER {}

inline int pthread_mutexattr_init(pthread_mutexattr_t* a) {
    *a = 0;
    return 0;
}
inline int pthread_mutexattr_destroy(pthread_mutexattr_t*) { return 0; }
// std::mutex is ready once constructed; NupArchive only re-inits while unlocked.
inline int pthread_mutex_init(pthread_mutex_t*, const pthread_mutexattr_t*) { return 0; }
inline int pthread_mutex_lock(pthread_mutex_t* m) {
    m->lock();
    return 0;
}
inline int pthread_mutex_unlock(pthread_mutex_t* m) {
    m->unlock();
    return 0;
}

#endif
