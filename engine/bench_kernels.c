#include "kernels.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int abs_i(int v) { return v < 0 ? -v : v; }

static void verify_path_valid(const Input *in, const PlanPath *pl,
                              const IdleRobot *rob, const Task *tsk) {
    assert(pl->path_len >= 1);
    assert(pl->path[0].x == rob->x && pl->path[0].y == rob->y);
    assert(pl->path[pl->path_len - 1].x == rob->home_x &&
           pl->path[pl->path_len - 1].y == rob->home_y);

    assert(pl->pickT >= 0 && pl->pickT < pl->path_len);
    assert(pl->path[pl->pickT].x == tsk->x && pl->path[pl->pickT].y == tsk->y);
    for (int w = 0; w <= in->pick_ticks; ++w) {
        assert(pl->pickT + w < pl->path_len);
        assert(pl->path[pl->pickT + w].x == tsk->x &&
               pl->path[pl->pickT + w].y == tsk->y);
    }

    assert(pl->dropT >= pl->pickT && pl->dropT < pl->path_len);
    int at_dock = 0;
    for (int d = 0; d < in->n_docks; ++d) {
        if (pl->path[pl->dropT].x == in->docks[d].x &&
            pl->path[pl->dropT].y == in->docks[d].y) {
            at_dock = 1;
            break;
        }
    }
    assert(at_dock);
    for (int w = 0; w <= in->drop_ticks; ++w) {
        assert(pl->dropT + w < pl->path_len);
        assert(pl->path[pl->dropT + w].x == pl->path[pl->dropT].x &&
               pl->path[pl->dropT + w].y == pl->path[pl->dropT].y);
    }

    for (int t = 0; t < pl->path_len; ++t) {
        int x = pl->path[t].x;
        int y = pl->path[t].y;
        assert(x >= 0 && x < in->W && y >= 0 && y < in->H);
        assert(in->grid[y * in->W + x] != '#');
        if (t > 0) {
            int step = abs_i(x - pl->path[t - 1].x) + abs_i(y - pl->path[t - 1].y);
            assert(step <= 1);
        }
    }
}

static void assert_no_collisions(const PlanPath *plans, int n_plans) {
    for (int i = 0; i < n_plans; ++i) {
        for (int j = i + 1; j < n_plans; ++j) {
            int min_len = plans[i].path_len < plans[j].path_len
                              ? plans[i].path_len
                              : plans[j].path_len;
            for (int t = 0; t < min_len; ++t) {
                Point a = plans[i].path[t];
                Point b = plans[j].path[t];
                assert(!(a.x == b.x && a.y == b.y));
                if (t > 0) {
                    Point pa = plans[i].path[t - 1];
                    Point pb = plans[j].path[t - 1];
                    assert(!(a.x == pb.x && a.y == pb.y && b.x == pa.x && b.y == pa.y));
                }
            }
        }
    }
}

static void test_k1_bfs_and_k3_auction(void) {
    /* 6x5 grid with a shelf wall and an isolated pocket */
    const char *rows[5] = {
        "......",
        ".##.#.",
        "......",
        ".##...",
        "......"
    };
    Input in = {0};
    in.W = 6;
    in.H = 5;
    in.grid = (char *)malloc(30);
    for (int y = 0; y < 5; ++y) {
        memcpy(in.grid + y * 6, rows[y], 6);
    }

    Point docks[1] = {{0, 4}};
    IdleRobot idle[2] = {
        {10, 0, 0, 0, 0},
        {11, 5, 0, 5, 0}
    };
    Task tasks[2] = {
        {100, 5, 4},
        {101, 0, 2}
    };
    in.n_docks = 1;
    in.docks = docks;
    in.n_idle = 2;
    in.idle = idle;
    in.n_tasks = 2;
    in.tasks = tasks;
    in.pick_ticks = 2;
    in.drop_ticks = 2;
    in.omp_threads = 2;

    int df[2 * 30];
    assert(run_k1_bfs(&in, df) == 0);
    /* Task 101 at (0,2): distance to (0,0) is 2, wall at (1,1) is -1 */
    assert(df[1 * 30 + 0 * 6 + 0] == 2);
    assert(df[1 * 30 + 1 * 6 + 1] == -1);

    int r2t[2];
    int rounds = 0;
    int assigned = run_k3_auction(&in, df, r2t, &rounds);
    assert(assigned == 2);
    /* Robot 10 at (0,0) is closest to Task 101 at (0,2); Robot 11 at (5,0) to Task 100 at (5,4) */
    assert(r2t[0] == 1);
    assert(r2t[1] == 0);

    free(in.grid);
    printf("[PASS] test_k1_bfs_and_k3_auction\n");
}

static void test_spacetime_conflict_resolution(void) {
    /* Narrow 1-cell corridor with a passing bay at (2,0) */
    const char *rows[3] = {
        "##.##",
        ".....",
        "#####"
    };
    Input in = {0};
    in.W = 5;
    in.H = 3;
    in.grid = (char *)malloc(15);
    for (int y = 0; y < 3; ++y) {
        memcpy(in.grid + y * 5, rows[y], 5);
    }

    Point docks[2] = {{0, 1}, {4, 1}};
    IdleRobot idle[2] = {
        {0, 0, 1, 0, 1},
        {1, 4, 1, 4, 1}
    };
    Task tasks[2] = {
        {1, 3, 1}, /* Robot 0 goes left->right */
        {2, 1, 1}  /* Robot 1 goes right->left */
    };
    in.n_docks = 2;
    in.docks = docks;
    in.n_idle = 2;
    in.idle = idle;
    in.n_tasks = 2;
    in.tasks = tasks;
    in.pick_ticks = 1;
    in.drop_ticks = 1;
    in.omp_threads = 2;

    PlanPath *plans = NULL;
    int n_plans = 0;
    KernelTiming tm;
    assert(run_planning_pipeline(&in, &plans, &n_plans, &tm) == 0);
    assert(n_plans == 2);
    for (int i = 0; i < n_plans; ++i) {
        int r_idx = (plans[i].robot_id == 0) ? 0 : 1;
        int t_idx = (plans[i].task_id == 1) ? 0 : 1;
        verify_path_valid(&in, &plans[i], &idle[r_idx], &tasks[t_idx]);
    }
    assert_no_collisions(plans, n_plans);

    free_plans(plans, n_plans);
    free(in.grid);
    printf("[PASS] test_spacetime_conflict_resolution (rounds=%d)\n", tm.rounds);
}

static Input build_benchmark_warehouse(int W, int H, int n_robots, int n_tasks, int threads) {
    Input in = {0};
    in.W = W;
    in.H = H;
    in.grid = (char *)malloc((size_t)W * (size_t)H);
    memset(in.grid, '.', (size_t)W * (size_t)H);

    /* Place shelf blocks in a warehouse aisle pattern */
    for (int y = 3; y < H - 4; y += 3) {
        for (int x = 3; x < W - 3; ++x) {
            if (x % 6 != 0) {
                in.grid[y * W + x] = '#';
            }
        }
    }

    in.n_docks = 4;
    in.docks = (Point *)malloc(4 * sizeof(Point));
    in.docks[0] = (Point){1, H - 1};
    in.docks[1] = (Point){W / 3, H - 1};
    in.docks[2] = (Point){(2 * W) / 3, H - 1};
    in.docks[3] = (Point){W - 2, H - 1};

    in.n_idle = n_robots;
    in.idle = (IdleRobot *)malloc((size_t)n_robots * sizeof(IdleRobot));
    for (int r = 0; r < n_robots; ++r) {
        int hx = 1 + (r * 2) % (W - 2);
        int hy = 0;
        in.idle[r] = (IdleRobot){r, hx, hy, hx, hy};
    }

    in.n_tasks = n_tasks;
    in.tasks = (Task *)malloc((size_t)n_tasks * sizeof(Task));
    int placed = 0;
    for (int y = 2; y < H - 4 && placed < n_tasks; y += 3) {
        for (int x = 3; x < W - 3 && placed < n_tasks; x += 2) {
            if (in.grid[y * W + x] == '.') {
                in.tasks[placed] = (Task){placed, x, y};
                ++placed;
            }
        }
    }
    in.n_tasks = placed;

    in.pick_ticks = 2;
    in.drop_ticks = 2;
    in.omp_threads = threads;
    in.omp_schedule = OMP_SCHED_DYNAMIC;
    return in;
}

static void run_scaling_benchmark(void) {
    const int thread_counts[4] = {1, 2, 4, 8};
    const int iters = 5;
    double base_total = 0.0;

    printf("\n=== OpenMP Kernel Scaling Benchmark (Grid 80x56, 32 robots, 64 tasks, %d iters) ===\n",
           iters);
    printf("%-8s %-10s %-10s %-10s %-10s %-8s\n",
           "Threads", "K1_ms", "K3_ms", "K4_ms", "Total_ms", "Speedup");

    for (int ti = 0; ti < 4; ++ti) {
        int th = thread_counts[ti];
        Input in = build_benchmark_warehouse(80, 56, 32, 64, th);

        double sum_k1 = 0, sum_k3 = 0, sum_k4 = 0, sum_tot = 0;
        for (int it = 0; it < iters; ++it) {
            PlanPath *plans = NULL;
            int n_plans = 0;
            KernelTiming tm;
            assert(run_planning_pipeline(&in, &plans, &n_plans, &tm) == 0);
            assert(n_plans == 32);
            assert_no_collisions(plans, n_plans);
            sum_k1 += tm.k1_ms;
            sum_k3 += tm.k3_ms;
            sum_k4 += tm.k4_ms;
            sum_tot += tm.total_ms;
            free_plans(plans, n_plans);
        }

        double avg_k1 = sum_k1 / iters;
        double avg_k3 = sum_k3 / iters;
        double avg_k4 = sum_k4 / iters;
        double avg_tot = sum_tot / iters;
        if (ti == 0) {
            base_total = avg_tot;
        }
        double speedup = (avg_tot > 0.0) ? (base_total / avg_tot) : 1.0;

        printf("%-8d %-10.3f %-10.3f %-10.3f %-10.3f %-7.2fx\n",
               th, avg_k1, avg_k3, avg_k4, avg_tot, speedup);

        free_input(&in);
    }
}

int main(void) {
    test_k1_bfs_and_k3_auction();
    test_spacetime_conflict_resolution();
    run_scaling_benchmark();
    return 0;
}
