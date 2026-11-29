"""Read the process's Linux cgroup limits, including limits set on its parents."""

from pathlib import Path
import re
import sys


def _unescape(path):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), path)


def _directories(controller, proc=Path("/proc/self")):
    if sys.platform != "linux":
        return
    try:
        groups = (proc / "cgroup").read_text(errors="surrogateescape").splitlines()
        mounts = (proc / "mountinfo").read_text(errors="surrogateescape").splitlines()
    except OSError:
        return
    paths = {}
    for entry in groups:
        _, subsystems, member = entry.split(":", 2)
        if not subsystems:
            paths["cgroup2"] = Path(member)
        elif controller in subsystems.split(","):
            paths["cgroup"] = Path(member)
    for entry in mounts:
        location, _, filesystem = entry.partition(" - ")
        fields = filesystem.split()
        if len(fields) < 3 or fields[0] not in paths:
            continue
        kind = fields[0]
        if kind == "cgroup" and controller not in fields[2].split(","):
            continue
        root, mount = (Path(_unescape(p)) for p in location.split()[3:5])
        member = paths[kind]
        # A cgroup namespace can report paths relative to the mounted subtree.
        relative = member.relative_to(root) if member.is_relative_to(root) else member.relative_to("/")
        current = mount if ".." in relative.parts else mount / relative
        while True:
            yield kind, current
            if current == mount:
                break
            current = current.parent


def memory_files():
    pairs = []
    for kind, directory in _directories("memory"):
        if kind == "cgroup2":
            limit, usage = "memory.max", "memory.current"
        else:
            limit, usage = "memory.limit_in_bytes", "memory.usage_in_bytes"
        pairs.append((directory / limit, directory / usage))
    return pairs


def available_memory(host_available, pairs):
    free = host_available
    for limit, usage in pairs:
        try:
            ceiling = int(limit.read_text())
            used = int(usage.read_text())
        except (OSError, ValueError):
            continue  # An unlimited v2 group reports "max".
        if ceiling >= 0:
            free = min(free, max(0, ceiling - used))
    return free


def cpu_limit(logical):
    for kind, directory in _directories("cpu"):
        try:
            if kind == "cgroup2":
                quota, period = map(int, (directory / "cpu.max").read_text().split())
            else:
                quota = int((directory / "cpu.cfs_quota_us").read_text())
                period = int((directory / "cpu.cfs_period_us").read_text())
        except (OSError, ValueError):
            continue
        if quota > 0 and period > 0:
            logical = min(logical, (quota + period - 1) // period)
    return logical
