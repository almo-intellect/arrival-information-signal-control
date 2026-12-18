/* Schedule-driven intersection control (SchIC) for two phases, after Xie, Smith, Lu and Barlow (2012), Transportation Research Part C 24,
 * 168-189, and Xie, Smith and Barlow (2012), ICAPS 22, 323-331 (forward recursion with one row per state, "greedy mode").
 * Times in seconds relative to now; clusters of each phase in order of arrival; a cluster is served whole.
 * s0, s1: shortest time in which each cluster can leave (vehicles of its fuller approach / that approach's discharge rate). With dynamics = 1 a
 * delayed cluster leaves that fast, so it ends when its last vehicle has arrived and its queue is served, and its vehicles share the delay
 * accordingly (queueing dynamics, in the spirit of Hu, Hawkes and Smith 2021, IJCAI, 4076-4082). dynamics = 0: the 2012 rule, every cluster keeps
 * the duration it had on arrival. */
#include <math.h>
#include <string.h>
#include <stdlib.h>

typedef struct { double pd, t, d; int from; } Row;   /* duration of the running phase, finish time, delay, phase of the state before (-1: none) */

/* c0, a0, e0 [n0]: vehicles, first arrival, last arrival of the clusters of phase 0; likewise phase 1.
 * Returns the phase of the first job (-1: nothing to schedule). first[0..1]: its arrival and planned start. changes: start of each planned yellow. */
int schic(int n0, const double *c0, const double *a0, const double *e0, const double *s0, int n1, const double *c1, const double *a1, const double *e1, const double *s1,
          int phase, double elapsed, double gmin, double yellow, double startup, double switchback, int dynamics, double *first, double *changes, int max_changes, double *delay)
{
    int N = (n0 + 1) * (n1 + 1) * 2, K = n0 + n1;
    for (int i = 0; i < max_changes; i++) changes[i] = -1.0;
    if (K == 0) return -1;
    Row *r = malloc(N * sizeof(Row));
    double *chg = malloc(N * sizeof(double));       /* start of the yellow if this job changed the phase, else -1 */
    double *ast_ = malloc(N * sizeof(double));
#define AT(x, y, s) (((x) * (n1 + 1) + (y)) * 2 + (s))
    for (int i = 0; i < N; i++) r[i].d = 1e300;
    r[AT(0, 0, phase)] = (Row){elapsed, 0.0, 0.0, -1};
    for (int x = 0; x <= n0; x++) for (int y = 0; y <= n1; y++) {
        if (x + y == 0) continue;
        for (int s = 0; s < 2; s++) {
            if ((s == 0 && x == 0) || (s == 1 && y == 0)) continue;
            int px = x - (s == 0), py = y - (s == 1);
            double n = s ? c1[py] : c0[px], arr = s ? a1[py] : a0[px], dep = s ? e1[py] : e0[px];
            Row best = {0, 0, 1e300, -1}; double bc = -1.0, ba = 0.0;
            for (int o = 0; o < 2; o++) {
                Row p = r[AT(px, py, o)];
                if (p.d >= 1e300) continue;
                double t = p.t, pd, c = -1.0;
                if (s != o && p.pd < gmin) t += gmin - p.pd;                 /* finish the minimum green of the phase that is left */
                if (s != o) c = t;
                double pst = t + (s != o ? yellow : 0.0), ast = arr > pst ? arr : pst;
                if (s != o && pst > arr) ast += startup;                     /* start-up loss only for a standing first cluster */
                double fin = ast + dep - arr;
                if (dynamics) { fin = ast + (s ? s1[py] : s0[px]); if (fin < dep) fin = dep; }
                if (s != o || arr - pst > switchback) pd = fin - pst; else pd = p.pd + fin - pst;
                double d = p.d + (dynamics ? 0.5 * n * (ast - arr + fin - dep) : n * (ast - arr));
                if (d < best.d - 1e-9 || (d < best.d + 1e-9 && fin < best.t)) { best = (Row){pd, fin, d, o}; bc = c; ba = ast; }
            }
            int k = AT(x, y, s); r[k] = best; chg[k] = bc; ast_[k] = ba;
        }
    }
    int s = r[AT(n0, n1, 1)].d < r[AT(n0, n1, 0)].d - 1e-9 ? 1 : 0;
    if (fabs(r[AT(n0, n1, 0)].d - r[AT(n0, n1, 1)].d) <= 1e-9) s = r[AT(n0, n1, phase)].t <= r[AT(n0, n1, 1 - phase)].t ? phase : 1 - phase;
    *delay = r[AT(n0, n1, s)].d;
    int x = n0, y = n1, m = 0, job = s; double *all = malloc((K + 1) * sizeof(double));
    while (x + y > 0) {                                                      /* trace the schedule back to its first job */
        int k = AT(x, y, s), o = r[k].from;
        if (chg[k] >= 0) all[m++] = chg[k];
        job = s; first[0] = s ? a1[y - 1] : a0[x - 1]; first[1] = ast_[k];
        if (s == 0) x--; else y--;
        s = o;
    }
    for (int i = 0; i < m && i < max_changes; i++) changes[i] = all[m - 1 - i];
    free(r); free(chg); free(ast_); free(all);
    return job;
#undef AT
}
