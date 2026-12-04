/* STREAM-style triad a[i] = b[i] + s*c[i] with OpenMP: sustainable memory bandwidth of the node the sampler
 * ran on, for the dense-family roofline (README section 7, Q4). Same kernel and byte count as McCalpin's
 * STREAM Triad (3 arrays x 8 bytes per element, no write-allocate counted), best of NTIMES.
 *
 *   gcc -O3 -fopenmp -march=native scripts/stream_triad.c -o stream_triad
 *   OMP_NUM_THREADS=48 OMP_PROC_BIND=spread ./stream_triad [elements]     -> one JSON line
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define NTIMES 10

int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 100000000L; /* 3 x 800 MB: far beyond any cache */
    double *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double)), *c = malloc(n * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "out of memory\n"); return 1; }
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.5; }   /* first touch by the worker threads */
    const double s = 3.0;
    double best = 1e30;
    for (int k = 0; k < NTIMES; k++) {
        double t = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; i++) a[i] = b[i] + s * c[i];
        t = omp_get_wtime() - t;
        if (k > 0 && t < best) best = t;                      /* the first pass is a warm-up */
    }
    double check = 0.0;
    for (long i = 0; i < n; i += n / 16) check += a[i];
    printf("{\"threads\": %d, \"elements\": %ld, \"triad_GBs\": %.2f, \"best_s\": %.5f, \"check\": %.1f}\n",
           omp_get_max_threads(), n, 3.0 * 8.0 * n / best / 1e9, best, check);
    free(a); free(b); free(c);
    return 0;
}
