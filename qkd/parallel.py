import multiprocessing
import os

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS")


def default_workers():
    return max(1, (os.cpu_count() or 2) - 2)


def run(function, tasks, workers, label, every):
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for done, result in enumerate(pool.imap(function, tasks, chunksize=1), 1):
            if done % every == 0 or done == len(tasks):
                print(f"{label}: {done} of {len(tasks)}", flush=True)
            yield result
