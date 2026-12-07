/*
 * CMake note for Member 6 (engine/CMakeLists.txt):
 *
 * Targets to define:
 *   1. engine_serial:
 *        Sources: engine.c kernels.c
 *        Compile definitions: (none)
 *        Link libraries: m (on Unix/Linux)
 *   2. engine_omp:
 *        Sources: engine.c kernels.c
 *        Compile definitions: (none; _OPENMP is set by OpenMP::OpenMP_C)
 *        Link libraries: OpenMP::OpenMP_C, m (on Unix/Linux)
 *   3. engine_mpi:
 *        Sources: engine.c kernels.c
 *        Compile definitions: USE_MPI
 *        Link libraries: MPI::MPI_C, OpenMP::OpenMP_C (optional), m (on Unix/Linux)
 */

#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MPI
#include <mpi.h>
#endif

static double now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static int get_num_threads(void) {
#ifdef _OPENMP
    int t = omp_get_max_threads();
    return t > 0 ? t : 1;
#else
    return 1;
#endif
}

static void skip_rest_of_line(FILE *fp) {
    int c;
    while ((c = fgetc(fp)) != EOF && c != '\n') {
    }
}

/*
 * Reads one planning batch from stdin.
 * Returns:
 *   1 if a valid batch ending in GO was read,
 *   0 on QUIT or EOF,
 *  -1 on parse/allocation error.
 */
static int read_batch(FILE *fp, Input *in) {
    char tok[64];
    memset(in, 0, sizeof(*in));
    in->pick_ticks = 2;
    in->drop_ticks = 1;
    in->omp_threads = get_num_threads();
    in->omp_schedule = OMP_SCHED_STATIC;

    while (fscanf(fp, "%63s", tok) == 1) {
        if (strcmp(tok, "QUIT") == 0) {
            free_input(in);
            return 0;
        } else if (strcmp(tok, "GRID") == 0) {
            if (fscanf(fp, "%d %d", &in->W, &in->H) != 2 || in->W <= 0 || in->H <= 0) {
                free_input(in);
                return -1;
            }
            skip_rest_of_line(fp);
            size_t total = (size_t)in->W * (size_t)in->H;
            in->grid = (char *)malloc(total + 1);
            if (!in->grid) {
                free_input(in);
                return -1;
            }
            for (int y = 0; y < in->H; ++y) {
                for (int x = 0; x < in->W; ++x) {
                    int ch = fgetc(fp);
                    while (ch == '\r' || ch == '\n') {
                        ch = fgetc(fp);
                    }
                    if (ch == EOF) {
                        free_input(in);
                        return -1;
                    }
                    in->grid[(size_t)y * (size_t)in->W + (size_t)x] = (char)ch;
                }
                skip_rest_of_line(fp);
            }
            in->grid[total] = '\0';
        } else if (strcmp(tok, "DOCKS") == 0) {
            if (fscanf(fp, "%d", &in->n_docks) != 1 || in->n_docks < 0) {
                free_input(in);
                return -1;
            }
            if (in->n_docks > 0) {
                in->docks = (Point *)malloc((size_t)in->n_docks * sizeof(Point));
                if (!in->docks) {
                    free_input(in);
                    return -1;
                }
                for (int i = 0; i < in->n_docks; ++i) {
                    if (fscanf(fp, "%d %d", &in->docks[i].x, &in->docks[i].y) != 2) {
                        free_input(in);
                        return -1;
                    }
                }
            }
        } else if (strcmp(tok, "IDLE") == 0) {
            if (fscanf(fp, "%d", &in->n_idle) != 1 || in->n_idle < 0) {
                free_input(in);
                return -1;
            }
            if (in->n_idle > 0) {
                in->idle = (IdleRobot *)malloc((size_t)in->n_idle * sizeof(IdleRobot));
                if (!in->idle) {
                    free_input(in);
                    return -1;
                }
                for (int i = 0; i < in->n_idle; ++i) {
                    if (fscanf(fp, "%d %d %d %d %d",
                               &in->idle[i].id, &in->idle[i].x, &in->idle[i].y,
                               &in->idle[i].home_x, &in->idle[i].home_y) != 5) {
                        free_input(in);
                        return -1;
                    }
                }
            }
        } else if (strcmp(tok, "BUSY") == 0) {
            if (fscanf(fp, "%d", &in->n_busy) != 1 || in->n_busy < 0) {
                free_input(in);
                return -1;
            }
            if (in->n_busy > 0) {
                in->busy = (BusyRobot *)calloc((size_t)in->n_busy, sizeof(BusyRobot));
                if (!in->busy) {
                    free_input(in);
                    return -1;
                }
                for (int i = 0; i < in->n_busy; ++i) {
                    if (fscanf(fp, "%d %d", &in->busy[i].id, &in->busy[i].path_len) != 2 ||
                        in->busy[i].path_len < 0) {
                        free_input(in);
                        return -1;
                    }
                    if (in->busy[i].path_len > 0) {
                        in->busy[i].path = (Point *)malloc((size_t)in->busy[i].path_len * sizeof(Point));
                        if (!in->busy[i].path) {
                            free_input(in);
                            return -1;
                        }
                        for (int j = 0; j < in->busy[i].path_len; ++j) {
                            if (fscanf(fp, "%d %d", &in->busy[i].path[j].x, &in->busy[i].path[j].y) != 2) {
                                free_input(in);
                                return -1;
                            }
                        }
                    }
                }
            }
        } else if (strcmp(tok, "TASKS") == 0) {
            if (fscanf(fp, "%d", &in->n_tasks) != 1 || in->n_tasks < 0) {
                free_input(in);
                return -1;
            }
            if (in->n_tasks > 0) {
                in->tasks = (Task *)malloc((size_t)in->n_tasks * sizeof(Task));
                if (!in->tasks) {
                    free_input(in);
                    return -1;
                }
                for (int i = 0; i < in->n_tasks; ++i) {
                    if (fscanf(fp, "%d %d %d", &in->tasks[i].id, &in->tasks[i].x, &in->tasks[i].y) != 3) {
                        free_input(in);
                        return -1;
                    }
                }
            }
        } else if (strcmp(tok, "CFG") == 0) {
            char sched[32];
            if (fscanf(fp, "%d %d %d %31s",
                       &in->pick_ticks, &in->drop_ticks, &in->omp_threads, sched) != 4) {
                free_input(in);
                return -1;
            }
            if (strcmp(sched, "dynamic") == 0) {
                in->omp_schedule = OMP_SCHED_DYNAMIC;
            } else if (strcmp(sched, "guided") == 0) {
                in->omp_schedule = OMP_SCHED_GUIDED;
            } else {
                in->omp_schedule = OMP_SCHED_STATIC;
            }
        } else if (strcmp(tok, "GO") == 0) {
            return 1;
        }
    }

    free_input(in);
    return 0;
}

static void print_output(const KernelTiming *timing, const PlanPath *plans, int n_plans) {
    printf("TIMING %.3f %.3f %.3f %.3f %d %d %d\n",
           timing->k1_ms, timing->k3_ms, timing->k4_ms, timing->total_ms,
           timing->ranks, timing->threads, timing->rounds);
    printf("ASSIGN %d\n", n_plans);
    for (int i = 0; i < n_plans; ++i) {
        const PlanPath *p = &plans[i];
        printf("%d %d %d %d %d", p->robot_id, p->task_id, p->pickT, p->dropT, p->path_len);
        for (int j = 0; j < p->path_len; ++j) {
            printf(" %d %d", p->path[j].x, p->path[j].y);
        }
        printf(" %d %d\n", p->mpi_rank, p->omp_thread);
    }
    printf("END\n");
    fflush(stdout);
}

static int run_local_pipeline(const Input *in, PlanPath **plans_out, int *n_plans_out,
                              KernelTiming *timing_out) {
    *plans_out = NULL;
    *n_plans_out = 0;
    memset(timing_out, 0, sizeof(*timing_out));

    double t_start = now_sec();
    if (in->n_idle <= 0 || in->n_tasks <= 0) {
        timing_out->total_ms = (now_sec() - t_start) * 1000.0;
        return 0;
    }

    size_t grid_cells = (size_t)in->W * (size_t)in->H;
    int *dist_fields = (int *)malloc((size_t)in->n_tasks * grid_cells * sizeof(int));
    int *robot_to_task = (int *)malloc((size_t)in->n_idle * sizeof(int));
    PlanPath *plans = (PlanPath *)calloc((size_t)in->n_idle, sizeof(PlanPath));
    if (!dist_fields || !robot_to_task || !plans) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }

    double t0 = now_sec();
    if (run_k1_bfs(in, dist_fields) != 0) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }
    timing_out->k1_ms = (now_sec() - t0) * 1000.0;

    int auction_rounds = 0;
    t0 = now_sec();
    if (run_k3_auction(in, dist_fields, robot_to_task, &auction_rounds) < 0) {
        free(dist_fields);
        free(robot_to_task);
        free(plans);
        return -1;
    }
    timing_out->k3_ms = (now_sec() - t0) * 1000.0;

    int n_plans = 0;
    t0 = now_sec();
    if (run_k4_astar(in, dist_fields, robot_to_task, plans, &n_plans) != 0) {
        free(dist_fields);
        free(robot_to_task);
        free_plans(plans, n_plans);
        return -1;
    }

    int conflict_rounds = 0;
    if (resolve_conflicts(in, plans, n_plans, &conflict_rounds) != 0) {
        free(dist_fields);
        free(robot_to_task);
        free_plans(plans, n_plans);
        return -1;
    }
    timing_out->k4_ms = (now_sec() - t0) * 1000.0;
    timing_out->rounds = auction_rounds + conflict_rounds;
    timing_out->total_ms = (now_sec() - t_start) * 1000.0;

    free(dist_fields);
    free(robot_to_task);
    *plans_out = plans;
    *n_plans_out = n_plans;
    return 0;
}

int main(int argc, char **argv) {
    int rank = 0;
    int ranks = 1;

#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#else
    (void)argc;
    (void)argv;
#endif

    int threads = get_num_threads();
    if (rank == 0) {
        printf("READY %d %d\n", ranks, threads);
        fflush(stdout);
    }

    for (;;) {
        Input in;
        int status = 0;
        if (rank == 0) {
            status = read_batch(stdin, &in);
        }

#ifdef USE_MPI
        MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        if (status <= 0) {
            break;
        }

        if (rank == 0) {
            double t0 = now_sec();
            PlanPath *plans = NULL;
            int n_plans = 0;
            KernelTiming timing;
            memset(&timing, 0, sizeof(timing));

            if (run_local_pipeline(&in, &plans, &n_plans, &timing) == 0) {
                timing.ranks = ranks;
                if (timing.threads <= 0) {
                    timing.threads = in.omp_threads > 0 ? in.omp_threads : threads;
                }
                if (timing.total_ms <= 0.0) {
                    timing.total_ms = (now_sec() - t0) * 1000.0;
                }
                for (int i = 0; i < n_plans; ++i) {
                    plans[i].mpi_rank = rank;
                }
                print_output(&timing, plans, n_plans);
            } else {
                timing.ranks = ranks;
                timing.threads = threads;
                print_output(&timing, NULL, 0);
            }

            free_plans(plans, n_plans);
            free_input(&in);
        }
    }

#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
