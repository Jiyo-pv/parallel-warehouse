#ifndef PARALLEL_WAREHOUSE_KERNELS_H
#define PARALLEL_WAREHOUSE_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OMP_SCHED_STATIC = 0,
    OMP_SCHED_DYNAMIC = 1,
    OMP_SCHED_GUIDED = 2
} OmpScheduleKind;

typedef struct {
    int x;
    int y;
} Point;

typedef struct {
    int id;
    int x;
    int y;
    int home_x;
    int home_y;
} IdleRobot;

typedef struct {
    int id;
    int path_len;
    Point *path;
} BusyRobot;

typedef struct {
    int id;
    int x; /* shelf access x */
    int y; /* shelf access y */
} Task;

typedef struct {
    int W;
    int H;
    char *grid; /* W * H row-major: '.' walkable, '#' wall/shelf */

    int n_docks;
    Point *docks;

    int n_idle;
    IdleRobot *idle;

    int n_busy;
    BusyRobot *busy;

    int n_tasks;
    Task *tasks;

    int pick_ticks;
    int drop_ticks;
    int omp_threads;
    int omp_schedule; /* OmpScheduleKind */
} Input;

typedef struct {
    int robot_id;
    int task_id;
    int pickT;
    int dropT;
    int path_len;
    Point *path;
    int mpi_rank;
    int omp_thread;
} PlanPath;

typedef struct {
    double k1_ms;
    double k3_ms;
    double k4_ms;
    double total_ms;
    int ranks;
    int threads;
    int rounds;
} KernelTiming;

/* Cross-platform high-resolution wall-clock timer (seconds). */
double kernel_wtime_sec(void);

/* Memory management helpers. */
void free_input(Input *in);
void free_plans(PlanPath *plans, int n_plans);

/*
 * Kernel 1: Parallel BFS distance fields.
 * dist_fields must be pre-allocated with size (size_t)in->n_tasks * in->W * in->H.
 * Entry [t * W * H + y * W + x] is shortest distance from task t's access cell,
 * or -1 if unreachable / blocked.
 * Returns 0 on success, non-zero on error.
 */
int run_k1_bfs(const Input *in, int *dist_fields);

/*
 * Kernel 2/3: Parallel integer auction for robot-to-task assignment.
 * robot_to_task must be pre-allocated with size in->n_idle.
 * Each entry is assigned task index [0, in->n_tasks - 1], or -1 if unassigned.
 * If rounds_out != NULL, stores number of auction rounds executed.
 * Returns number of assigned robots (>= 0), or -1 on error.
 */
int run_k3_auction(const Input *in, const int *dist_fields, int *robot_to_task, int *rounds_out);

/*
 * Kernel 4: Parallel static A* pathfinding (pick -> nearest dock -> home).
 * plans must be pre-allocated with capacity >= in->n_idle.
 * Populates *n_plans with the number of valid plans produced.
 * dist_fields may be NULL (A* will use Manhattan heuristic regardless), or non-NULL
 * to accelerate dock selection.
 * Returns 0 on success, non-zero on error.
 */
int run_k4_astar(const Input *in, const int *dist_fields, const int *robot_to_task,
                 PlanPath *plans, int *n_plans);

/*
 * Space-Time A* conflict resolution.
 * Resolves vertex and edge-swap collisions against in->busy, unassigned idle robots,
 * and higher-priority planned paths in plans[0..n_plans-1].
 * If rounds_out != NULL, stores number of paths replanned due to conflicts.
 * Returns 0 on success, non-zero on error.
 */
int resolve_conflicts(const Input *in, PlanPath *plans, int n_plans, int *rounds_out);

/*
 * End-to-end planning pipeline: K1 (BFS) -> K3 (Auction) -> K4 (Static A*) -> Conflict Resolution.
 * Allocates *plans_out (caller frees with free_plans(*plans_out, *n_plans_out)).
 * Returns 0 on success, non-zero on error.
 */
int run_planning_pipeline(const Input *in, PlanPath **plans_out, int *n_plans_out,
                          KernelTiming *timing_out);

#ifdef __cplusplus
}
#endif

#endif /* PARALLEL_WAREHOUSE_KERNELS_H */
