"""Small process-isolation helpers for memory-intensive statistics jobs."""

import os

try:
    import resource
except ImportError:  # Windows has process isolation but no POSIX rlimits.
    resource = None


MIB = 1024 * 1024


def _read_int(path):
    try:
        with open(path, "r") as stream:
            value = stream.read().strip()
        return None if value == "max" else int(value)
    except (OSError, ValueError):
        return None


def available_memory_bytes():
    """Return the best conservative estimate of memory still available."""
    candidates = []
    cgroup_limit = _read_int("/sys/fs/cgroup/memory.max")
    cgroup_used = _read_int("/sys/fs/cgroup/memory.current")
    if cgroup_limit is not None and cgroup_used is not None:
        candidates.append(max(0, cgroup_limit - cgroup_used))

    # Slurm normally exposes the job limit through a cgroup, but some cluster
    # configurations do not. These values are MiB.
    slurm_limit = os.environ.get("SLURM_MEM_PER_NODE")
    if slurm_limit:
        try:
            candidates.append(int(slurm_limit) * MIB)
        except ValueError:
            pass
    elif os.environ.get("SLURM_MEM_PER_CPU"):
        try:
            cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
            candidates.append(
                int(os.environ["SLURM_MEM_PER_CPU"]) * cpus * MIB
            )
        except ValueError:
            pass

    try:
        with open("/proc/meminfo", "r") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass

    return min(candidates) if candidates else 2 * 1024 ** 3


def worker_allocation_budget_bytes():
    """Leave headroom for the parent, libraries, and scheduler accounting."""
    override_gb = os.environ.get("SLG2_WORKER_MEMORY_GB")
    if override_gb:
        return int(float(override_gb) * 1024 ** 3)
    available = available_memory_bytes()
    reserve = max(512 * MIB, available // 5)
    return max(64 * MIB, available - reserve)


def is_out_of_memory_error(error):
    message = str(error).lower()
    return isinstance(error, MemoryError) or any(
        marker in message
        for marker in (
            "out of memory",
            "bad allocation",
            "bad_alloc",
            "cannot allocate memory",
            "can't allocate memory",
        )
    )


def limit_additional_address_space(allocation_budget):
    """Cap allocations without invalidating mappings already owned by Python."""
    if resource is None:
        return
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        with open("/proc/self/statm", "r") as stream:
            current_vms = int(stream.read().split()[0]) * page_size
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        requested = current_vms + int(allocation_budget)
        if hard != resource.RLIM_INFINITY:
            requested = min(requested, hard)
        resource.setrlimit(resource.RLIMIT_AS, (requested, hard))
    except (OSError, ValueError):
        # Process isolation still protects the driver if this platform does
        # not expose Linux-style address-space controls.
        pass


def child_exit_status(exitcode):
    if exitcode == 0:
        return "error"
    if exitcode is not None and exitcode < 0:
        return f"terminated_by_signal_{-exitcode}"
    return f"worker_exit_{exitcode}"
