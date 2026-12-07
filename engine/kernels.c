#include "kernels.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const int DX[4] = {1, -1, 0, 0};
static const int DY[4] = {0, 0, 1, -1};

/* 5-way moves for Space-Time A*: 4 cardinal + wait in place */
static const int ST_DX[5] = {1, -1, 0, 0, 0};
static const int ST_DY[5] = {0, 0, 1, -1, 0};

double kernel_wtime_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static void apply_omp_settings(const Input *in) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    if (in->omp_threads > 0) {
        omp_set_num_threads(in->omp_threads);
    }
#if _OPENMP >= 200805
    omp_sched_t sched = omp_sched_static;
    if (in->omp_schedule == OMP_SCHED_DYNAMIC) {
        sched = omp_sched_dynamic;
    } else if (in->omp_schedule == OMP_SCHED_GUIDED) {
        sched = omp_sched_guided;
    }
    omp_set_schedule(sched, 0);
#endif
#else
    (void)in;
#endif
}

static int effective_threads(const Input *in) {
#ifdef _OPENMP
    if (in->omp_threads > 0) {
        return in->omp_threads;
    }
    return omp_get_max_threads();
#else
    (void)in;
    return 1;
#endif
}

static inline int in_bounds(int x, int y, int W, int H) {
    return x >= 0 && x < W && y >= 0 && y < H;
}

static inline int is_walkable(const Input *in, int x, int y) {
    if (!in_bounds(x, y, in->W, in->H)) {
        return 0;
    }
    return in->grid[y * in->W + x] != '#';
}

static inline int manhattan(int x0, int y0, int x1, int y1) {
    int dx = x0 - x1;
    int dy = y0 - y1;
    return (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
}

void free_input(Input *in) {
    if (!in) {
        return;
    }
    free(in->grid);
    free(in->docks);
    free(in->idle);
    if (in->busy) {
        for (int i = 0; i < in->n_busy; ++i) {
            free(in->busy[i].path);
        }
        free(in->busy);
    }
    free(in->tasks);
    memset(in, 0, sizeof(*in));
}

void free_plans(PlanPath *plans, int n_plans) {
    if (!plans) {
        return;
    }
    for (int i = 0; i < n_plans; ++i) {
        free(plans[i].path);
        plans[i].path = NULL;
    }
    free(plans);
}

/* =========================================================================
 * Kernel 1: Parallel BFS Distance Fields (ring-buffer queue per thread)
 * ========================================================================= */
int run_k1_bfs(const Input *in, int *dist_fields) {
    if (!in || !in->grid || in->W <= 0 || in->H <= 0) {
        return -1;
    }
    if (in->n_tasks <= 0) {
        return 0;
    }
    if (!dist_fields) {
        return -1;
    }

    apply_omp_settings(in);

    const int W = in->W;
    const int H = in->H;
    const int N = W * H;
    const int n_tasks = in->n_tasks;
    int alloc_err = 0;

    #pragma omp parallel reduction(|:alloc_err) if (in->omp_threads > 1 && n_tasks > 1)
    {
        int *queue = (int *)malloc((size_t)N * sizeof(int));
        if (!queue) {
            alloc_err = 1;
        } else {
            int t;
            #pragma omp for schedule(runtime)
            for (t = 0; t < n_tasks; ++t) {
                int *df = dist_fields + (size_t)t * (size_t)N;
                for (int i = 0; i < N; ++i) {
                    df[i] = -1;
                }

                int sx = in->tasks[t].x;
                int sy = in->tasks[t].y;
                if (!is_walkable(in, sx, sy)) {
                    continue;
                }

                int start = sy * W + sx;
                int head = 0;
                int tail = 0;
                queue[tail] = start;
                tail = (tail + 1) % N;
                int count = 1;
                df[start] = 0;

                while (count > 0) {
                    int cur = queue[head];
                    head = (head + 1) % N;
                    --count;

                    int cx = cur % W;
                    int cy = cur / W;
                    int next_d = df[cur] + 1;

                    for (int dir = 0; dir < 4; ++dir) {
                        int nx = cx + DX[dir];
                        int ny = cy + DY[dir];
                        if (!is_walkable(in, nx, ny)) {
                            continue;
                        }
                        int nidx = ny * W + nx;
                        if (df[nidx] == -1) {
                            df[nidx] = next_d;
                            queue[tail] = nidx;
                            tail = (tail + 1) % N;
                            ++count;
                        }
                    }
                }
            }
            free(queue);
        }
    }

    return alloc_err ? -1 : 0;
}

/* =========================================================================
 * Kernel 2/3: Parallel Integer Auction for Robot-Task Assignment
 * ========================================================================= */
int run_k3_auction(const Input *in, const int *dist_fields, int *robot_to_task, int *rounds_out) {
    if (!in || !robot_to_task) {
        return -1;
    }
    if (rounds_out) {
        *rounds_out = 0;
    }

    const int R = in->n_idle;
    const int T = in->n_tasks;
    for (int r = 0; r < R; ++r) {
        robot_to_task[r] = -1;
    }
    if (R <= 0 || T <= 0 || !dist_fields) {
        return 0;
    }

    apply_omp_settings(in);

    const int N = in->W * in->H;
    const int64_t scale = (int64_t)R + 1;
    const int64_t neg_inf = -(int64_t)1e15;

    int64_t *val = (int64_t *)malloc((size_t)R * (size_t)T * sizeof(int64_t));
    int64_t *price = (int64_t *)calloc((size_t)T, sizeof(int64_t));
    int *owner = (int *)malloc((size_t)T * sizeof(int));
    int *bid_task = (int *)malloc((size_t)R * sizeof(int));
    int64_t *bid_val = (int64_t *)malloc((size_t)R * sizeof(int64_t));
    int *best_bidder = (int *)malloc((size_t)T * sizeof(int));
    int64_t *best_bid_val = (int64_t *)malloc((size_t)T * sizeof(int64_t));

    if (!val || !price || !owner || !bid_task || !bid_val || !best_bidder || !best_bid_val) {
        free(val);
        free(price);
        free(owner);
        free(bid_task);
        free(bid_val);
        free(best_bidder);
        free(best_bid_val);
        return -1;
    }

    for (int t = 0; t < T; ++t) {
        owner[t] = -1;
    }

    int r;
    #pragma omp parallel for schedule(runtime) if (in->omp_threads > 1 && R > 1)
    for (r = 0; r < R; ++r) {
        int rx = in->idle[r].x;
        int ry = in->idle[r].y;
        int rcell = in_bounds(rx, ry, in->W, in->H) ? (ry * in->W + rx) : -1;
        for (int t = 0; t < T; ++t) {
            int d = (rcell >= 0) ? dist_fields[(size_t)t * (size_t)N + (size_t)rcell] : -1;
            if (d < 0) {
                val[(size_t)r * (size_t)T + (size_t)t] = neg_inf;
            } else {
                val[(size_t)r * (size_t)T + (size_t)t] = (int64_t)(N + 1 - d) * scale;
            }
        }
    }

    /* Epsilon-scaling auction: start coarse and refine to eps = 1 */
    int64_t eps = 1;
    while (eps * 4 <= scale) {
        eps *= 4;
    }

    int total_rounds = 0;
    const int max_rounds_per_phase = (R * T) + 256;

    for (;;) {
        for (int t = 0; t < T; ++t) {
            owner[t] = -1;
        }
        for (int r = 0; r < R; ++r) {
            robot_to_task[r] = -1;
        }

        int phase_rounds = 0;
        while (phase_rounds < max_rounds_per_phase) {
            int any_bid = 0;

            int r;
            #pragma omp parallel for schedule(runtime) reduction(|:any_bid) if (in->omp_threads > 1 && R > 1)
            for (r = 0; r < R; ++r) {
                if (robot_to_task[r] != -1) {
                    bid_task[r] = -1;
                    continue;
                }

                int best_t = -1;
                int64_t v1 = neg_inf;
                int64_t v2 = neg_inf;
                const int64_t *row = val + (size_t)r * (size_t)T;

                for (int t = 0; t < T; ++t) {
                    if (row[t] <= neg_inf / 2) {
                        continue;
                    }
                    int64_t net = row[t] - price[t];
                    if (net > v1) {
                        v2 = v1;
                        v1 = net;
                        best_t = t;
                    } else if (net > v2) {
                        v2 = net;
                    }
                }

                if (best_t == -1) {
                    bid_task[r] = -1;
                } else {
                    int64_t increment = (v2 <= neg_inf / 2) ? eps : ((v1 - v2) + eps);
                    if (increment < eps) {
                        increment = eps;
                    }
                    bid_task[r] = best_t;
                    bid_val[r] = price[best_t] + increment;
                    any_bid = 1;
                }
            }

            ++total_rounds;
            ++phase_rounds;

            if (!any_bid) {
                break;
            }

            for (int t = 0; t < T; ++t) {
                best_bidder[t] = -1;
                best_bid_val[t] = neg_inf;
            }

            for (int r = 0; r < R; ++r) {
                int t = bid_task[r];
                if (t >= 0 && bid_val[r] > best_bid_val[t]) {
                    best_bid_val[t] = bid_val[r];
                    best_bidder[t] = r;
                }
            }

            for (int t = 0; t < T; ++t) {
                int winner = best_bidder[t];
                if (winner >= 0) {
                    int prev = owner[t];
                    if (prev >= 0) {
                        robot_to_task[prev] = -1;
                    }
                    owner[t] = winner;
                    robot_to_task[winner] = t;
                    price[t] = best_bid_val[t];
                }
            }
        }

        if (eps == 1) {
            break;
        }
        eps = (eps >= 4) ? (eps / 4) : 1;
    }

    int assigned_count = 0;
    for (int r = 0; r < R; ++r) {
        if (robot_to_task[r] >= 0) {
            ++assigned_count;
        }
    }

    if (rounds_out) {
        *rounds_out = total_rounds;
    }

    free(val);
    free(price);
    free(owner);
    free(bid_task);
    free(bid_val);
    free(best_bidder);
    free(best_bid_val);

    return assigned_count;
}

/* =========================================================================
 * Min-Heap for Static A* and Space-Time A*
 * ========================================================================= */
typedef struct {
    int f;
    int g;
    int state;
} HeapNode;

typedef struct {
    HeapNode *data;
    size_t size;
    size_t cap;
} MinHeap;

static int heap_push(MinHeap *h, HeapNode node) {
    if (h->size == h->cap) {
        size_t new_cap = h->cap ? h->cap * 2 : 256;
        HeapNode *nd = (HeapNode *)realloc(h->data, new_cap * sizeof(HeapNode));
        if (!nd) {
            return -1;
        }
        h->data = nd;
        h->cap = new_cap;
    }
    size_t idx = h->size++;
    while (idx > 0) {
        size_t p = (idx - 1) / 2;
        if (h->data[p].f <= node.f) {
            break;
        }
        h->data[idx] = h->data[p];
        idx = p;
    }
    h->data[idx] = node;
    return 0;
}

static HeapNode heap_pop(MinHeap *h) {
    HeapNode top = h->data[0];
    HeapNode last = h->data[--h->size];
    if (h->size > 0) {
        size_t idx = 0;
        for (;;) {
            size_t l = idx * 2 + 1;
            size_t r = l + 1;
            if (l >= h->size) {
                break;
            }
            size_t small = (r < h->size && h->data[r].f < h->data[l].f) ? r : l;
            if (last.f <= h->data[small].f) {
                break;
            }
            h->data[idx] = h->data[small];
            idx = small;
        }
        h->data[idx] = last;
    }
    return top;
}

/* =========================================================================
 * Static A* helper (single leg, returns length >= 1 or -1 if unreachable)
 * ========================================================================= */
typedef struct {
    int *g_score;
    int *parent;
    int *seen_gen;
    int *closed_gen;
    int gen;
    MinHeap heap;
} AStarScratch;

static int static_astar_leg(const Input *in, AStarScratch *sc,
                            int sx, int sy, int gx, int gy,
                            Point **out_pts, int *out_len) {
    const int W = in->W;

    if (!is_walkable(in, sx, sy) || !is_walkable(in, gx, gy)) {
        return -1;
    }

    int start = sy * W + sx;
    int goal = gy * W + gx;

    if (start == goal) {
        Point *pts = (Point *)malloc(sizeof(Point));
        if (!pts) {
            return -1;
        }
        pts[0].x = sx;
        pts[0].y = sy;
        *out_pts = pts;
        *out_len = 1;
        return 0;
    }

    ++sc->gen;
    const int gen = sc->gen;
    sc->heap.size = 0;

    sc->seen_gen[start] = gen;
    sc->g_score[start] = 0;
    sc->parent[start] = -1;

    if (heap_push(&sc->heap, (HeapNode){manhattan(sx, sy, gx, gy), 0, start}) != 0) {
        return -1;
    }

    int found = 0;
    while (sc->heap.size > 0) {
        HeapNode cur = heap_pop(&sc->heap);
        int u = cur.state;
        if (sc->closed_gen[u] == gen) {
            continue;
        }
        sc->closed_gen[u] = gen;

        if (u == goal) {
            found = 1;
            break;
        }

        int ux = u % W;
        int uy = u / W;
        int ng = cur.g + 1;

        for (int dir = 0; dir < 4; ++dir) {
            int nx = ux + DX[dir];
            int ny = uy + DY[dir];
            if (!is_walkable(in, nx, ny)) {
                continue;
            }
            int v = ny * W + nx;
            if (sc->closed_gen[v] == gen) {
                continue;
            }
            if (sc->seen_gen[v] != gen || ng < sc->g_score[v]) {
                sc->seen_gen[v] = gen;
                sc->g_score[v] = ng;
                sc->parent[v] = u;
                int h = manhattan(nx, ny, gx, gy);
                if (heap_push(&sc->heap, (HeapNode){ng + h, ng, v}) != 0) {
                    return -1;
                }
            }
        }
    }

    if (!found) {
        return -1;
    }

    int len = 0;
    for (int cur = goal; cur != -1; cur = sc->parent[cur]) {
        ++len;
    }

    Point *pts = (Point *)malloc((size_t)len * sizeof(Point));
    if (!pts) {
        return -1;
    }
    int idx = len - 1;
    for (int cur = goal; cur != -1; cur = sc->parent[cur]) {
        pts[idx].x = cur % W;
        pts[idx].y = cur / W;
        --idx;
    }

    *out_pts = pts;
    *out_len = len;
    return 0;
}

static int select_nearest_dock(const Input *in, const int *dist_fields, int task_idx,
                               int px, int py, AStarScratch *sc) {
    if (in->n_docks <= 0) {
        return -1;
    }
    const int W = in->W;
    const int N = W * in->H;
    int best_dock = -1;
    int best_dist = INT_MAX;

    if (dist_fields && task_idx >= 0 && task_idx < in->n_tasks) {
        const int *df = dist_fields + (size_t)task_idx * (size_t)N;
        for (int d = 0; d < in->n_docks; ++d) {
            int dx = in->docks[d].x;
            int dy = in->docks[d].y;
            if (!in_bounds(dx, dy, W, in->H)) {
                continue;
            }
            int dist = df[dy * W + dx];
            if (dist >= 0 && dist < best_dist) {
                best_dist = dist;
                best_dock = d;
            }
        }
        if (best_dock >= 0) {
            return best_dock;
        }
    }

    /* Fallback if dist_fields is NULL */
    for (int d = 0; d < in->n_docks; ++d) {
        Point *tmp = NULL;
        int len = 0;
        if (static_astar_leg(in, sc, px, py, in->docks[d].x, in->docks[d].y, &tmp, &len) == 0) {
            if (len < best_dist) {
                best_dist = len;
                best_dock = d;
            }
            free(tmp);
        }
    }
    return best_dock;
}

/* =========================================================================
 * Kernel 4: Parallel Static A* (start -> pick -> wait -> dock -> wait -> home)
 * ========================================================================= */
static int plan_single_robot_k4(
    const Input *in,
    const int *dist_fields,
    AStarScratch *sc,
    int r_idx,
    int t_idx,
    int pick_w,
    int drop_w,
    int omp_tid,
    PlanPath *pl
) {
    const IdleRobot *rob = &in->idle[r_idx];
    const Task *tsk = &in->tasks[t_idx];

    memset(pl, 0, sizeof(*pl));
    pl->robot_id = rob->id;
    pl->task_id = tsk->id;
    pl->mpi_rank = 0;
    pl->omp_thread = omp_tid;

    Point *leg1 = NULL, *leg2 = NULL, *leg3 = NULL;
    int len1 = 0, len2 = 0, len3 = 0;

    if (static_astar_leg(in, sc, rob->x, rob->y, tsk->x, tsk->y, &leg1, &len1) != 0) {
        return -1;
    }

    int dock_idx = select_nearest_dock(in, dist_fields, t_idx, tsk->x, tsk->y, sc);
    int dx = (dock_idx >= 0) ? in->docks[dock_idx].x : tsk->x;
    int dy = (dock_idx >= 0) ? in->docks[dock_idx].y : tsk->y;

    if (dock_idx >= 0) {
        if (static_astar_leg(in, sc, tsk->x, tsk->y, dx, dy, &leg2, &len2) != 0) {
            free(leg1);
            return -1;
        }
    } else {
        len2 = 1;
    }

    if (static_astar_leg(in, sc, dx, dy, rob->home_x, rob->home_y, &leg3, &len3) != 0) {
        free(leg1);
        free(leg2);
        return -1;
    }

    int total_len = len1 + pick_w + (len2 - 1) + drop_w + (len3 - 1);
    Point *full = (Point *)malloc((size_t)total_len * sizeof(Point));
    if (!full) {
        free(leg1);
        free(leg2);
        free(leg3);
        return -1;
    }

    int pos = 0;
    for (int j = 0; j < len1; ++j) {
        full[pos++] = leg1[j];
    }
    pl->pickT = pos - 1;
    for (int w = 0; w < pick_w; ++w) {
        full[pos++] = (Point){tsk->x, tsk->y};
    }
    if (leg2) {
        for (int j = 1; j < len2; ++j) {
            full[pos++] = leg2[j];
        }
    }
    pl->dropT = pos - 1;
    for (int w = 0; w < drop_w; ++w) {
        full[pos++] = (Point){dx, dy};
    }
    for (int j = 1; j < len3; ++j) {
        full[pos++] = leg3[j];
    }

    pl->path_len = pos;
    pl->path = full;

    free(leg1);
    free(leg2);
    free(leg3);
    return 0;
}

int run_k4_astar(const Input *in, const int *dist_fields, const int *robot_to_task,
                 PlanPath *plans, int *n_plans) {
    if (!in || !robot_to_task || !plans || !n_plans) {
        return -1;
    }
    *n_plans = 0;

    /* Compact list of assigned robot indices */
    int count = 0;
    for (int r = 0; r < in->n_idle; ++r) {
        if (robot_to_task[r] >= 0 && robot_to_task[r] < in->n_tasks) {
            ++count;
        }
    }
    if (count == 0) {
        return 0;
    }

    int *assigned_robots = (int *)malloc((size_t)count * sizeof(int));
    if (!assigned_robots) {
        return -1;
    }
    int k = 0;
    for (int r = 0; r < in->n_idle; ++r) {
        if (robot_to_task[r] >= 0 && robot_to_task[r] < in->n_tasks) {
            assigned_robots[k++] = r;
        }
    }

    apply_omp_settings(in);

    static int s_k4_rot = 0;
    const int rot_base = s_k4_rot;
    const int N = in->W * in->H;
    const int pick_w = in->pick_ticks > 0 ? in->pick_ticks : 0;
    const int drop_w = in->drop_ticks > 0 ? in->drop_ticks : 0;
    int err = 0;

    #pragma omp parallel reduction(|:err) if (in->omp_threads > 1)
    {
#ifdef _OPENMP
        int tid_sc = omp_get_thread_num();
#else
        int tid_sc = 0;
#endif
        static AStarScratch tls_sc[64];
        static int tls_cap[64];
        AStarScratch local_sc = {0};
        AStarScratch *scp = (tid_sc >= 0 && tid_sc < 64) ? &tls_sc[tid_sc] : &local_sc;
        int cur_cap = (tid_sc >= 0 && tid_sc < 64) ? tls_cap[tid_sc] : 0;

        if (N > cur_cap) {
            free(scp->g_score);
            free(scp->parent);
            free(scp->seen_gen);
            free(scp->closed_gen);
            scp->g_score = (int *)malloc((size_t)N * sizeof(int));
            scp->parent = (int *)malloc((size_t)N * sizeof(int));
            scp->seen_gen = (int *)calloc((size_t)N, sizeof(int));
            scp->closed_gen = (int *)calloc((size_t)N, sizeof(int));
            scp->gen = 0;
            if (tid_sc >= 0 && tid_sc < 64 && scp->g_score && scp->parent && scp->seen_gen && scp->closed_gen) {
                tls_cap[tid_sc] = N;
            }
        }
        /* Handle gen wraparound safely */
        if (scp->gen > 1000000000 && scp->seen_gen && scp->closed_gen) {
            memset(scp->seen_gen, 0, (size_t)N * sizeof(int));
            memset(scp->closed_gen, 0, (size_t)N * sizeof(int));
            scp->gen = 0;
        }

        if (!scp->g_score || !scp->parent || !scp->seen_gen || !scp->closed_gen) {
            err = 1;
        } else {
#ifdef _OPENMP
            int nthreads = omp_get_num_threads();
            int tid = omp_get_thread_num();
            if (count < nthreads && nthreads > 1) {
                int rot = rot_base % nthreads;
                int slot = (tid - rot + nthreads) % nthreads;
                if (slot < count) {
                    int r_idx = assigned_robots[slot];
                    int t_idx = robot_to_task[r_idx];
                    if (plan_single_robot_k4(in, dist_fields, scp, r_idx, t_idx, pick_w, drop_w, tid, &plans[slot]) != 0) {
                        err = 1;
                    }
                }
            } else {
                int i;
                #pragma omp for schedule(runtime)
                for (i = 0; i < count; ++i) {
                    int r_idx = assigned_robots[i];
                    int t_idx = robot_to_task[r_idx];
                    if (plan_single_robot_k4(in, dist_fields, scp, r_idx, t_idx, pick_w, drop_w, omp_get_thread_num(), &plans[i]) != 0) {
                        err = 1;
                    }
                }
            }
#else
            for (int i = 0; i < count; ++i) {
                int r_idx = assigned_robots[i];
                int t_idx = robot_to_task[r_idx];
                if (plan_single_robot_k4(in, dist_fields, scp, r_idx, t_idx, pick_w, drop_w, 0, &plans[i]) != 0) {
                    err = 1;
                }
            }
#endif
        }

        if (scp == &local_sc) {
            free(local_sc.g_score);
            free(local_sc.parent);
            free(local_sc.seen_gen);
            free(local_sc.closed_gen);
            free(local_sc.heap.data);
        }
    }

    s_k4_rot = (s_k4_rot + count) % 1024;

    free(assigned_robots);
    if (err) {
        free_plans(plans, count);
        return -1;
    }

    *n_plans = count;
    return 0;
}

/* =========================================================================
 * Space-Time A* Conflict Resolution
 * ========================================================================= */
static int has_conflict(const Point *path, int len, const int *occ, int W, int H, int T_max) {
    const int N = W * H;
    int check_len = len < T_max ? len : T_max;
    for (int t = 0; t < check_len; ++t) {
        int u = path[t].y * W + path[t].x;
        if (occ[(size_t)t * (size_t)N + (size_t)u] != -1) {
            return 1;
        }
        if (t > 0) {
            int prev_u = path[t - 1].y * W + path[t - 1].x;
            if (prev_u != u) {
                int a_at_u = occ[(size_t)(t - 1) * (size_t)N + (size_t)u];
                if (a_at_u != -1 && occ[(size_t)t * (size_t)N + (size_t)prev_u] == a_at_u) {
                    return 1; /* head-on edge swap */
                }
            }
        }
    }
    return 0;
}

static void commit_path(const Point *path, int len, int agent_tag, int *occ, int W, int H, int T_max) {
    const int N = W * H;
    int lim = len < T_max ? len : T_max;
    for (int t = 0; t < lim; ++t) {
        int u = path[t].y * W + path[t].x;
        occ[(size_t)t * (size_t)N + (size_t)u] = agent_tag;
    }
}

static int cell_free_for_wait(const int *occ, int N, int T_max, int cell, int t_start, int wait_ticks) {
    for (int w = 0; w <= wait_ticks; ++w) {
        int t = t_start + w;
        if (t >= T_max) {
            return 0;
        }
        if (occ[(size_t)t * (size_t)N + (size_t)cell] != -1) {
            return 0;
        }
    }
    return 1;
}

static int spacetime_astar_leg(const Input *in, const int *occ, int T_max,
                               int sx, int sy, int t_start,
                               int gx, int gy, int goal_wait_ticks,
                               Point **out_pts, int *out_len) {
    const int W = in->W;
    const int H = in->H;
    const int N = W * H;
    const size_t S = (size_t)T_max * (size_t)N;

    if (t_start < 0 || t_start >= T_max || !is_walkable(in, sx, sy) || !is_walkable(in, gx, gy)) {
        return -1;
    }

    int *g_score = (int *)malloc(S * sizeof(int));
    int *parent = (int *)malloc(S * sizeof(int));
    uint8_t *seen = (uint8_t *)calloc(S, sizeof(uint8_t));
    uint8_t *closed = (uint8_t *)calloc(S, sizeof(uint8_t));
    MinHeap heap = {NULL, 0, 0};

    if (!g_score || !parent || !seen || !closed) {
        free(g_score);
        free(parent);
        free(seen);
        free(closed);
        return -1;
    }

    int start_cell = sy * W + sx;
    int goal_cell = gy * W + gx;
    int start_state = t_start * N + start_cell;

    seen[start_state] = 1;
    g_score[start_state] = 0;
    parent[start_state] = -1;

    if (heap_push(&heap, (HeapNode){manhattan(sx, sy, gx, gy), 0, start_state}) != 0) {
        free(g_score);
        free(parent);
        free(seen);
        free(closed);
        free(heap.data);
        return -1;
    }

    int goal_state = -1;
    while (heap.size > 0) {
        HeapNode cur = heap_pop(&heap);
        int s = cur.state;
        if (closed[s]) {
            continue;
        }
        closed[s] = 1;

        int t = s / N;
        int u = s % N;
        if (u == goal_cell && cell_free_for_wait(occ, N, T_max, goal_cell, t, goal_wait_ticks)) {
            goal_state = s;
            break;
        }

        int nt = t + 1;
        if (nt >= T_max) {
            continue;
        }

        int ux = u % W;
        int uy = u / W;
        int ng = cur.g + 1;

        for (int dir = 0; dir < 5; ++dir) {
            int nx = ux + ST_DX[dir];
            int ny = uy + ST_DY[dir];
            if (!is_walkable(in, nx, ny)) {
                continue;
            }
            int v = ny * W + nx;
            if (occ[(size_t)nt * (size_t)N + (size_t)v] != -1) {
                continue;
            }
            if (v != u) {
                int a_at_v = occ[(size_t)t * (size_t)N + (size_t)v];
                if (a_at_v != -1 && occ[(size_t)nt * (size_t)N + (size_t)u] == a_at_v) {
                    continue;
                }
            }
            int ns = nt * N + v;
            if (closed[ns]) {
                continue;
            }
            if (!seen[ns] || ng < g_score[ns]) {
                seen[ns] = 1;
                g_score[ns] = ng;
                parent[ns] = s;
                int h = manhattan(nx, ny, gx, gy);
                if (heap_push(&heap, (HeapNode){ng + h, ng, ns}) != 0) {
                    goal_state = -2;
                    break;
                }
            }
        }
        if (goal_state == -2) {
            break;
        }
    }

    int rc = -1;
    if (goal_state >= 0) {
        int len = 0;
        for (int cur = goal_state; cur != -1; cur = parent[cur]) {
            ++len;
        }
        Point *pts = (Point *)malloc((size_t)len * sizeof(Point));
        if (pts) {
            int idx = len - 1;
            for (int cur = goal_state; cur != -1; cur = parent[cur]) {
                int u = cur % N;
                pts[idx].x = u % W;
                pts[idx].y = u / W;
                --idx;
            }
            *out_pts = pts;
            *out_len = len;
            rc = 0;
        }
    }

    free(g_score);
    free(parent);
    free(seen);
    free(closed);
    free(heap.data);
    return rc;
}

static int find_plan_robot_info(const Input *in, int robot_id, IdleRobot *out_rob) {
    for (int r = 0; r < in->n_idle; ++r) {
        if (in->idle[r].id == robot_id) {
            *out_rob = in->idle[r];
            return 0;
        }
    }
    return -1;
}

static int find_plan_task_info(const Input *in, int task_id, Task *out_task) {
    for (int t = 0; t < in->n_tasks; ++t) {
        if (in->tasks[t].id == task_id) {
            *out_task = in->tasks[t];
            return 0;
        }
    }
    return -1;
}

int resolve_conflicts(const Input *in, PlanPath *plans, int n_plans, int *rounds_out) {
    if (!in || (!plans && n_plans > 0)) {
        return -1;
    }
    if (rounds_out) {
        *rounds_out = 0;
    }
    if (n_plans <= 0) {
        return 0;
    }

    const int W = in->W;
    const int H = in->H;
    const int N = W * H;

    int max_len = (W + H) * 4 + in->pick_ticks + in->drop_ticks + 64;
    for (int b = 0; b < in->n_busy; ++b) {
        if (in->busy[b].path_len > max_len) {
            max_len = in->busy[b].path_len;
        }
    }
    for (int i = 0; i < n_plans; ++i) {
        if (plans[i].path_len > max_len) {
            max_len = plans[i].path_len;
        }
    }
    const int T_max = max_len + 64;

    int *occ = (int *)malloc((size_t)T_max * (size_t)N * sizeof(int));
    if (!occ) {
        return -1;
    }
    for (size_t i = 0; i < (size_t)T_max * (size_t)N; ++i) {
        occ[i] = -1;
    }

    /* Reserve BUSY robots */
    int next_tag = 1;
    for (int b = 0; b < in->n_busy; ++b) {
        if (in->busy[b].path && in->busy[b].path_len > 0) {
            commit_path(in->busy[b].path, in->busy[b].path_len, next_tag++, occ, W, H, T_max);
        }
    }

    /* Reserve unassigned idle robots at t = 0 */
    for (int r = 0; r < in->n_idle; ++r) {
        int is_planned = 0;
        for (int i = 0; i < n_plans; ++i) {
            if (plans[i].robot_id == in->idle[r].id) {
                is_planned = 1;
                break;
            }
        }
        if (!is_planned && in_bounds(in->idle[r].x, in->idle[r].y, W, H)) {
            int cell = in->idle[r].y * W + in->idle[r].x;
            occ[cell] = next_tag++;
        }
    }

    const int pick_w = in->pick_ticks > 0 ? in->pick_ticks : 0;
    const int drop_w = in->drop_ticks > 0 ? in->drop_ticks : 0;
    int replans = 0;

    for (int i = 0; i < n_plans; ++i) {
        PlanPath *pl = &plans[i];
        int tag = next_tag++;

        if (!has_conflict(pl->path, pl->path_len, occ, W, H, T_max)) {
            commit_path(pl->path, pl->path_len, tag, occ, W, H, T_max);
            continue;
        }

        /* Replan with Space-Time A* */
        IdleRobot rob;
        Task tsk;
        if (find_plan_robot_info(in, pl->robot_id, &rob) != 0 ||
            find_plan_task_info(in, pl->task_id, &tsk) != 0) {
            commit_path(pl->path, pl->path_len, tag, occ, W, H, T_max);
            continue;
        }

        Point drop_pt = pl->path[pl->dropT];

        Point *leg1 = NULL, *leg2 = NULL, *leg3 = NULL;
        int len1 = 0, len2 = 0, len3 = 0;

        if (spacetime_astar_leg(in, occ, T_max, rob.x, rob.y, 0, tsk.x, tsk.y, pick_w, &leg1, &len1) != 0) {
            commit_path(pl->path, pl->path_len, tag, occ, W, H, T_max);
            continue;
        }

        int t_after_pick = (len1 - 1) + pick_w;
        if (spacetime_astar_leg(in, occ, T_max, tsk.x, tsk.y, t_after_pick,
                                drop_pt.x, drop_pt.y, drop_w, &leg2, &len2) != 0) {
            free(leg1);
            commit_path(pl->path, pl->path_len, tag, occ, W, H, T_max);
            continue;
        }

        int t_after_drop = t_after_pick + (len2 - 1) + drop_w;
        if (spacetime_astar_leg(in, occ, T_max, drop_pt.x, drop_pt.y, t_after_drop,
                                rob.home_x, rob.home_y, 0, &leg3, &len3) != 0) {
            free(leg1);
            free(leg2);
            commit_path(pl->path, pl->path_len, tag, occ, W, H, T_max);
            continue;
        }

        int total_len = len1 + pick_w + (len2 - 1) + drop_w + (len3 - 1);
        Point *full = (Point *)malloc((size_t)total_len * sizeof(Point));
        if (full) {
            int pos = 0;
            for (int j = 0; j < len1; ++j) {
                full[pos++] = leg1[j];
            }
            pl->pickT = pos - 1;
            for (int w = 0; w < pick_w; ++w) {
                full[pos++] = (Point){tsk.x, tsk.y};
            }
            for (int j = 1; j < len2; ++j) {
                full[pos++] = leg2[j];
            }
            pl->dropT = pos - 1;
            for (int w = 0; w < drop_w; ++w) {
                full[pos++] = drop_pt;
            }
            for (int j = 1; j < len3; ++j) {
                full[pos++] = leg3[j];
            }

            free(pl->path);
            pl->path = full;
            pl->path_len = pos;
            ++replans;
        }

        free(leg1);
        free(leg2);
        free(leg3);
        commit_path(pl->path, pl->path_len, tag, occ, W, H, T_max);
    }

    if (rounds_out) {
        *rounds_out = replans;
    }
    free(occ);
    return 0;
}

/* =========================================================================
 * End-to-End Pipeline
 * ========================================================================= */
int run_planning_pipeline(const Input *in, PlanPath **plans_out, int *n_plans_out,
                          KernelTiming *timing_out) {
    if (!in || !plans_out || !n_plans_out) {
        return -1;
    }
    *plans_out = NULL;
    *n_plans_out = 0;

    double t_start = kernel_wtime_sec();
    KernelTiming tm = {0};
    tm.ranks = 1;
    tm.threads = effective_threads(in);

    if (in->n_idle <= 0 || in->n_tasks <= 0) {
        tm.total_ms = (kernel_wtime_sec() - t_start) * 1000.0;
        if (timing_out) {
            *timing_out = tm;
        }
        return 0;
    }

    size_t df_size = (size_t)in->n_tasks * (size_t)in->W * (size_t)in->H;
    int *dist_fields = (int *)malloc(df_size * sizeof(int));
    int *robot_to_task = (int *)malloc((size_t)in->n_idle * sizeof(int));
    PlanPath *plans = (PlanPath *)calloc((size_t)in->n_idle, sizeof(PlanPath));

    if (!dist_fields || !robot_to_task || !plans) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }

    double t0 = kernel_wtime_sec();
    if (run_k1_bfs(in, dist_fields) != 0) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }
    double t1 = kernel_wtime_sec();
    tm.k1_ms = (t1 - t0) * 1000.0;

    int auction_rounds = 0;
    if (run_k3_auction(in, dist_fields, robot_to_task, &auction_rounds) < 0) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }
    double t2 = kernel_wtime_sec();
    tm.k3_ms = (t2 - t1) * 1000.0;

    int n_plans = 0;
    if (run_k4_astar(in, dist_fields, robot_to_task, plans, &n_plans) != 0) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }

    int conflict_rounds = 0;
    if (resolve_conflicts(in, plans, n_plans, &conflict_rounds) != 0) {
        free(dist_fields);
        free(robot_to_task);
        free_plans(plans, n_plans);
        return -1;
    }
    double t3 = kernel_wtime_sec();
    tm.k4_ms = (t3 - t2) * 1000.0;
    tm.rounds = auction_rounds + conflict_rounds;
    tm.total_ms = (t3 - t_start) * 1000.0;

    free(dist_fields);
    free(robot_to_task);

    *plans_out = plans;
    *n_plans_out = n_plans;
    if (timing_out) {
        *timing_out = tm;
    }
    return 0;
}
