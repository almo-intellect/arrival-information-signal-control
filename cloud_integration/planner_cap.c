/* Capacity-aware look-ahead planning for a two-group signal (Stage 1, policy P2), compiled with gcc -O3 -shared -fPIC.
 *
 * A copy of planner.c (campaign B; SHA-256 e3f3cc87...) with two additions to the search over several changes of light.
 * Everything of planner.c is kept: part, finish, finish_flow, plan and plan_multi are verbatim copies, and plan_multi_cap with
 * every new term switched off performs the same operations in the same order as plan_multi.
 *
 *   1. Switching cost (sw_cur, sw_oth). Every change of light in a plan costs sw[g] vehicle-seconds, g being the group that has the
 *      green until that change (the approaches being served when the change is made). The caller sets sw[g] = weight x lost time x
 *      sum of the discharge rates of group g: the capacity lost at the change, in vehicles, times the weight (seconds per vehicle of
 *      capacity lost). The change that the end cost implies (the other group still has vehicles queued at the horizon) is charged
 *      too, so that a plan cannot avoid the cost by putting its change just beyond the horizon.
 *   2. Capped end cost (window > 0). As in finish_flow, traffic keeps arriving after the horizon at its recent average rate, but only
 *      for `window` seconds. finish_flow lets the arrivals run until the queue has cleared, and its cost Q^2 / 2(s - r) grows without
 *      bound as the arrival rate r approaches the discharge rate s (unstable near capacity in campaign-B development). With the
 *      window the cost is finite for every rate, also above capacity. window = 0 gives the end cost of finish (tail = 1);
 *      window -> infinity with r < s gives finish_flow without its floor on s - r, but only when every queue left at the horizon is
 *      positive: finish_capped also lets an approach with no queue and r > 0 extend the clearing time (`until`), finish_flow does not
 *      (review minor 18, 2026-12-18; comment only, the arithmetic is unchanged).
 *   (The third P2 term, storage-capped shared plans, changes the forecast, not the search: planners_cap.SharedCapped.)
 *
 * Units: vehicles and seconds. */
#include <math.h>
#include <string.h>

#define MAXA 8
#define MAXH 120

static double part(double from, double to, int s) { /* share of second s inside [from, to) */
    double a = from > s ? from : s, b = to < s + 1 ? to : s + 1;
    return b > a ? b - a : 0.0;
}

static double finish(int n_cur, int n, const double *q, const double *sat, int last, double ready, double hold, double lost, int tail, double terminal)
{   /* cost of what is left at the horizon; last: group that has or gets the green (0 = current, 1 = other), ready: seconds until it
       discharges, hold: seconds it must stay green at least, lost: yellow + start-up - clear before the other one discharges */
    double cost = 0.0;
    if (!tail) { for (int i = 0; i < n; i++) cost += q[i]; return terminal * cost; }
    int a0 = last ? n_cur : 0, a1 = last ? n : n_cur;
    double until = hold, left = 0.0;
    for (int i = a0; i < a1; i++) {
        cost += q[i] * ready + q[i] * q[i] / (2.0 * sat[i]);
        double t = ready + q[i] / sat[i];
        if (q[i] > 0 && t > until) until = t;
    }
    for (int i = 0; i < n; i++) if (i < a0 || i >= a1) left += q[i];
    if (left > 0) for (int i = 0; i < n; i++) if (i < a0 || i >= a1) cost += q[i] * (until + lost) + q[i] * q[i] / (2.0 * sat[i]);
    return cost;
}

static double finish_flow(int n_cur, int n, const double *q, const double *sat, const double *rate, int last, double ready, double hold, double lost)
{   /* as finish with tail = 1, but vehicles keep arriving at `rate` while the left-over queues are served: one group, then the other */
    double cost = 0.0, until = hold;
    int a0 = last ? n_cur : 0, a1 = last ? n : n_cur;
    for (int i = a0; i < a1; i++) {
        double net = sat[i] - rate[i], Q = q[i] + rate[i] * ready;
        if (net < 0.1 * sat[i]) net = 0.1 * sat[i];
        cost += q[i] * ready + 0.5 * rate[i] * ready * ready + Q * Q / (2.0 * net);
        if (q[i] > 0 && ready + Q / net > until) until = ready + Q / net;
    }
    double w = until + lost;
    for (int i = 0; i < n; i++) if (i < a0 || i >= a1) {
        double net = sat[i] - rate[i], Q = q[i] + rate[i] * w;
        if (net < 0.1 * sat[i]) net = 0.1 * sat[i];
        cost += q[i] * w + 0.5 * rate[i] * w * w + Q * Q / (2.0 * net);
    }
    return cost;
}

/* ---------------------------------------------------------------- new: capped end cost */
static double area(double q, double r, double W, double s, double a, double *clear)
{   /* one approach after the horizon: q vehicles queued, arrivals at rate r during [0, W), served at rate s from time a on until the
       queue is empty. Returns the integral of the queue (vehicle-seconds); *clear = time the queue empties (0 if it never holds a vehicle) */
    double A, Q;
    *clear = 0.0;
    if (s <= 0.0) s = 1e-9;
    if (W <= a) {                                   /* the arrivals end before the service starts */
        Q = q + r * W;                              /* queue from W to a, then served */
        A = q * W + 0.5 * r * W * W + Q * (a - W) + Q * Q / (2.0 * s);
        if (Q > 0) *clear = a + Q / s;
        return A;
    }
    Q = q + r * a;                                  /* queue when the service starts (arrivals still running) */
    A = q * a + 0.5 * r * a * a;
    if (r >= s) {                                   /* grows (or stays) until W, then drains */
        double QW = Q + (r - s) * (W - a);
        A += 0.5 * (Q + QW) * (W - a) + QW * QW / (2.0 * s);
        if (QW > 0) *clear = W + QW / s;
        return A;
    }
    double empty = Q / (s - r);                     /* r < s: the queue shrinks at s - r while the arrivals run */
    if (a + empty <= W) {
        A += Q * Q / (2.0 * (s - r));
        if (Q > 0) *clear = a + empty;
        return A;
    }
    double QW = Q - (s - r) * (W - a);              /* the arrivals stop before the queue is empty */
    A += 0.5 * (Q + QW) * (W - a) + QW * QW / (2.0 * s);
    if (QW > 0) *clear = W + QW / s;
    return A;
}

static double finish_capped(int n_cur, int n, const double *q, const double *sat, const double *rate, double W, int last, double ready, double hold, double lost)
{   /* as finish_flow (one group is served until all its approaches are empty, then the other), with arrivals for at most W s after the horizon */
    double cost = 0.0, until = hold, t;
    int a0 = last ? n_cur : 0, a1 = last ? n : n_cur;
    for (int i = a0; i < a1; i++) {
        cost += area(q[i], rate[i], W, sat[i], ready, &t);
        if (t > until) until = t;
    }
    double w = until + lost;
    for (int i = 0; i < n; i++) if (i < a0 || i >= a1) cost += area(q[i], rate[i], W, sat[i], w, &t);
    return cost;
}

/* exported for the tests only */
double end_cost_capped(int n_cur, int n, const double *q, const double *sat, const double *rate, double W, int last, double ready, double hold, double lost)
{
    return finish_capped(n_cur, n, q, sat, rate, W, last, ready, hold, lost);
}

double end_cost_plain(int n_cur, int n, const double *q, const double *sat, int last, double ready, double hold, double lost)
{
    return finish(n_cur, n, q, sat, last, ready, hold, lost, 1, 0.0);
}

double end_cost_flow(int n_cur, int n, const double *q, const double *sat, const double *rate, int last, double ready, double hold, double lost)
{
    return finish_flow(n_cur, n, q, sat, rate, last, ready, hold, lost);
}

/* returns the best k1 (H: keep); arr is [n][H]; best[0] = its cost  (verbatim copy of planner.c) */
int plan(int H, int n_cur, int n, const double *q0, const double *arr, const double *sat, int earliest, int latest, int allow_keep,
         double startup_left, int y_out, int y_back, double startup, double clear, int gmin, int gmax, int tail, double terminal, double *best)
{
    double bestc = 1e300; int bestk = H;
    double q[MAXA], p[MAXA], r[MAXA];
    memcpy(p, q0, n * sizeof(double));
    double pc = 0.0;                       /* prefix: current green kept during seconds 0..k1-1 */
    int lastk = latest < H - 1 ? latest : H - 1;
    for (int k1 = 0; k1 <= H; k1++) {
        if (k1 >= earliest && (k1 <= lastk || (k1 == H && allow_keep))) {
            if (k1 == H) {
                double c = pc + finish(n_cur, n, p, sat, 0, startup_left > H ? startup_left - H : 0.0, 0.0, y_out + startup - clear, tail, terminal);
                if (c - 1e-6 * k1 < bestc) { bestc = c - 1e-6 * k1; bestk = k1; }
            } else {
                double s1 = k1 + y_out + startup;      /* the other group starts to discharge */
                memcpy(q, p, n * sizeof(double));
                double c = pc;
                int gstart = k1 + y_out;
                for (int s = k1; s <= H; s++) {        /* s = candidate k2 (or H: no change back) */
                    int stay = (s == H) && (H - gstart <= gmax);
                    int back = (s < H) && (s >= gstart + gmin) && (s <= gstart + gmax);
                    if (stay) {
                        double ready = s1 > H ? s1 - H : 0.0, hold = gstart + gmin > H ? gstart + gmin - H : 0.0;
                        double cc = c + finish(n_cur, n, q, sat, 1, ready, hold, y_back + startup - clear, tail, terminal);
                        if (cc - 1e-6 * k1 < bestc) { bestc = cc - 1e-6 * k1; bestk = k1; }
                    }
                    if (back) {
                        memcpy(r, q, n * sizeof(double));
                        double cc = c, s2 = s + y_back + startup;
                        for (int t = s; t < H; t++) {
                            double fo = part(s, s + clear, t), fc = part(s2, 1e9, t);
                            for (int i = 0; i < n; i++) {
                                r[i] += arr[i * H + t];
                                double d = sat[i] * (i < n_cur ? fc : fo);
                                r[i] -= r[i] < d ? r[i] : d;
                                cc += r[i];
                            }
                        }
                        cc += finish(n_cur, n, r, sat, 0, s2 > H ? s2 - H : 0.0, s + y_back + gmin > H ? s + y_back + gmin - H : 0.0, y_out + startup - clear, tail, terminal);
                        if (cc - 1e-6 * k1 < bestc) { bestc = cc - 1e-6 * k1; bestk = k1; }
                    }
                    if (s < H) {
                        double fc = part(k1, k1 + clear, s), fo = part(s1, 1e9, s);
                        if (clear > 0 && startup_left > s) fc = 0.0;
                        for (int i = 0; i < n; i++) {
                            q[i] += arr[i * H + s];
                            double d = sat[i] * (i < n_cur ? fc : fo);
                            q[i] -= q[i] < d ? q[i] : d;
                            c += q[i];
                        }
                    }
                }
            }
        }
        if (k1 < H) {                                  /* extend the prefix by one second of current green */
            double f = part(startup_left, 1e9, k1);
            for (int i = 0; i < n; i++) {
                p[i] += arr[i * H + k1];
                double d = i < n_cur ? sat[i] * f : 0.0;
                p[i] -= p[i] < d ? p[i] : d;
                pc += p[i];
            }
        }
    }
    best[0] = bestc + 1e-6 * bestk;
    return bestk;
}

/* ---------------------------------------------------------------- several changes of light
 * Branch and bound over all switching times with up to `levels` changes inside the horizon. The first change is searched at
 * every second, later ones every `step` seconds. stop[i]: seconds a vehicle of approach i loses by having to stop, beyond its
 * time in the queue (braking and accelerating). What is left at the horizon is served to the end (finish, tail = 1).
 * New fields after `used`: sw[g] = cost of a change made while group g has the green (0 = current group); crate and window for the
 * capped end cost (window > 0). They stay zero when called from plan_multi, which then behaves exactly as in planner.c. */
typedef struct { int H, nc, n, y, gmin, gmax, levels, step; const double *arr, *sat, *stop, *rate; double startup, clear, best; int bestk, path[16], plan[16], used;
                 double sw[2]; const double *crate; double window; } Multi;

static double advance(const Multi *m, double *q, int s, int group, double from, int closing, double closed_at)
{   /* one second: `group` discharges from time `from`; closing >= 0: that group may still use `clear` seconds after closed_at */
    double cost = 0.0;
    for (int i = 0; i < m->n; i++) {
        int g = i >= m->nc;
        double f = g == group ? part(from, 1e9, s) : (g == closing ? part(closed_at, closed_at + m->clear, s) : 0.0);
        double a = m->arr[i * m->H + s], cap = m->sat[i] * f, before = q[i];
        q[i] += a;
        double out = q[i] < cap ? q[i] : cap;
        q[i] -= out;
        cost += q[i];
        if (a > 0 && (before > 0.05 || cap <= 0.0)) cost += m->stop[i] * a;
    }
    return cost;
}

static double end_cost(const Multi *m, const double *q, int group, double ready, double hold, double lost)
{   /* what is left at the horizon: the capped end cost if window > 0, otherwise as in planner.c; plus the implied change of light */
    double c;
    if (m->window > 0) c = finish_capped(m->nc, m->n, q, m->sat, m->crate, m->window, group, ready, hold, lost);
    else c = m->rate ? finish_flow(m->nc, m->n, q, m->sat, m->rate, group, ready, hold, lost) : finish(m->nc, m->n, q, m->sat, group, ready, hold, lost, 1, 0.0);
    if (m->sw[group] > 0) {                        /* the other group still has vehicles queued: the end cost implies one more change */
        double left = 0.0;
        for (int i = 0; i < m->n; i++) if ((i >= m->nc) != group) left += q[i];
        if (left > 0) c += m->sw[group];
    }
    return c;
}

static void search(Multi *m, int level, int t, int group, double from, int gstart, double closed_at, const double *q0, double cost, int k1)
{   /* `group` has the green since gstart (or gets it then) and discharges from `from`; seconds before t are done */
    double q[MAXA];
    memcpy(q, q0, m->n * sizeof(double));
    for (int s = t; s <= m->H; s++) {
        if (cost >= m->best) return;
        if (s == m->H) {
            double ready = from > s ? from - s : 0.0, hold = gstart + m->gmin > s ? gstart + m->gmin - s : 0.0;
            double lost = m->y + m->startup - m->clear;
            double c = cost + end_cost(m, q, group, ready, hold, lost);
            if (c < m->best) { m->best = c; m->bestk = k1; m->used = level; memcpy(m->plan, m->path, level * sizeof(int)); }
            return;
        }
        if (level < m->levels && s >= gstart + m->gmin && (s - gstart - m->gmin) % m->step == 0) {
            m->path[level] = s;
            double cc = cost;
            if (m->sw[group] > 0) cc += m->sw[group];  /* a change made while `group` has the green */
            search(m, level + 1, s, 1 - group, s + m->y + m->startup, s + m->y, s, q, cc, k1);
        }
        if (s >= gstart + m->gmax) return;             /* the green may not last longer */
        cost += advance(m, q, s, group, from, 1 - group, closed_at);
    }
}

/* verbatim copy of planner.c (the new fields of Multi stay zero) */
int plan_multi(int H, int n_cur, int n, const double *q0, const double *arr, const double *sat, const double *stop, const double *rate, int flow, int spent, double startup,
               double clear, int yellow, int gmin, int gmax, int levels, int step, double *best, int *plan)
{
    Multi m = {H, n_cur, n, yellow, gmin, gmax, levels, step, arr, sat, stop, flow ? rate : 0, startup, clear, 1e300, H, {0}, {0}, 0};
    double q[MAXA], cost = 0.0;
    memcpy(q, q0, n * sizeof(double));
    double from = startup - spent;
    int earliest = gmin > spent ? gmin - spent : 0, latest = gmax > spent ? gmax - spent : 0;
    for (int s = 0; s <= H; s++) {
        if (s == H) {
            double c = cost + (flow ? finish_flow(n_cur, n, q, sat, rate, 0, 0.0, 0.0, yellow + startup - clear) : finish(n_cur, n, q, sat, 0, 0.0, 0.0, yellow + startup - clear, 1, 0.0));
            if (c <= m.best) { m.best = c; m.bestk = H; m.used = 0; }
            break;
        }
        m.path[0] = s;
        if (s >= earliest) search(&m, 1, s, 1, s + yellow + startup, s + yellow, s, q, cost, s);
        if (s >= latest || cost >= m.best) break;
        cost += advance(&m, q, s, 0, from, -1, 0.0);
    }
    best[0] = m.best;
    for (int i = 0; i < 16; i++) plan[i] = i < m.used ? m.plan[i] : -1;   /* times of all planned changes */
    return m.bestk;
}

/* plan_multi with the capacity-aware terms: sw_cur / sw_oth = cost of a change made while the current / the other group has the green;
 * window > 0: capped end cost with arrivals at crate (vehicles/s per approach) for `window` s after the horizon. With sw_cur = sw_oth = 0
 * and window = 0 it performs the operations of plan_multi in the same order. */
int plan_multi_cap(int H, int n_cur, int n, const double *q0, const double *arr, const double *sat, const double *stop, const double *rate, int flow, int spent, double startup,
                   double clear, int yellow, int gmin, int gmax, int levels, int step, double sw_cur, double sw_oth, const double *crate, double window, double *best, int *plan)
{
    Multi m = {H, n_cur, n, yellow, gmin, gmax, levels, step, arr, sat, stop, flow ? rate : 0, startup, clear, 1e300, H, {0}, {0}, 0};
    m.sw[0] = sw_cur > 0 ? sw_cur : 0.0; m.sw[1] = sw_oth > 0 ? sw_oth : 0.0;
    m.crate = crate; m.window = window > 0 ? window : 0.0;
    double q[MAXA], cost = 0.0;
    memcpy(q, q0, n * sizeof(double));
    double from = startup - spent;
    int earliest = gmin > spent ? gmin - spent : 0, latest = gmax > spent ? gmax - spent : 0;
    for (int s = 0; s <= H; s++) {
        if (s == H) {
            double c = cost + end_cost(&m, q, 0, 0.0, 0.0, yellow + startup - clear);
            if (c <= m.best) { m.best = c; m.bestk = H; m.used = 0; }
            break;
        }
        m.path[0] = s;
        if (s >= earliest) {
            double cc = cost;
            if (m.sw[0] > 0) cc += m.sw[0];            /* the first change, made while the current group has the green */
            search(&m, 1, s, 1, s + yellow + startup, s + yellow, s, q, cc, s);
        }
        if (s >= latest || cost >= m.best) break;
        cost += advance(&m, q, s, 0, from, -1, 0.0);
    }
    best[0] = m.best;
    for (int i = 0; i < 16; i++) plan[i] = i < m.used ? m.plan[i] : -1;   /* times of all planned changes */
    return m.bestk;
}
