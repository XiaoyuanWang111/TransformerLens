/* hog <held MB> <burst MB> <seconds> <seed>: hold memory, and every few seconds take a burst, work in it and free it.
   Two of these ask for as much as the two test workers do in their heaviest minutes. */
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static unsigned long long x;
static unsigned long long rnd(void) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
static char *take(size_t n) { return mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); }
static void fill(char *p, size_t n) { for (size_t i = 0; i < n; i += 8) *(unsigned long long *)(p + i) = rnd(); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
  size_t held = strtoull(argv[1], 0, 10) << 20, most = strtoull(argv[2], 0, 10) << 20;
  double end = now() + atof(argv[3]);
  x = strtoull(argv[4], 0, 10) * 2654435761ULL + 1;
  char *base = take(held);
  fill(base, held);
  for (int round = 1; now() < end; round++) {
    size_t n = (most / 2 + rnd() % (most / 2)) & ~4095UL;
    double start = now();
    char *burst = take(n);
    if (burst == MAP_FAILED) { perror("mmap"); return 1; }
    fill(burst, n);
    double filled = now();
    for (int pass = 0; pass < 6; pass++)
      for (size_t i = 0; i < n; i += 4096) burst[i]++;
    munmap(burst, n);
    printf("hog %s round %d: %zu MB, filled in %.1f s, worked %.1f s\n", argv[4], round, n >> 20, filled - start, now() - filled);
    fflush(stdout);
    for (size_t i = 0; i < held / 4096 / 3; i++) base[(rnd() % (held / 4096)) * 4096]++;
    sleep(2 + rnd() % 6);
  }
  return 0;
}
