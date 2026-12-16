from prometheus_client import multiprocess


def child_exit(server, worker):
    """Stop counting a worker's gauges once it has exited."""
    multiprocess.mark_process_dead(worker.pid)
