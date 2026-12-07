"""进程与调度实验。采集逻辑由学生实现，权限及参数边界已提供。"""

import os
import sys
import time

from lab_common import (
    psutil,
    result,
    own_process,
    integer,
    duration,
    StudentTaskPending,
)
from students.algorithms import JOBS, scheduler


def get_process_tree(limit=50) -> dict:
    """【TODO P1】构造当前真实UID可见进程的父子关系，最多100项。

    data={'nodes':[{'pid':int,'ppid':int,'name':str}], 'omitted':int}。
    以PID/PPID边表示树/森林；父节点可能在用户范围外，不能伪造根进程。
    进程在遍历时可能退出或权限拒绝；快照并不原子，记录遗漏和局限。
    不返回完整命令行、环境或其他用户进程。
    """
    integer(limit, 1, 100, "limit")
    nodes = []
    omitted = 0

    # TODO P1：遍历同真实UID进程，收集 {'pid','ppid','name'}，处理退出/权限拒绝与limit截断。
    my_uid = os.getuid()
    for proc in psutil.process_iter():
        try:
            if proc.uids().real != my_uid:
                continue
            nodes.append(
                {
                    "pid": proc.pid,
                    "ppid": proc.ppid(),
                    "name": proc.name(),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            omitted += 1

    nodes = sorted(nodes, key=lambda x: x["pid"])

    if len(nodes) > limit:
        omitted += len(nodes) - limit
        nodes = nodes[:limit]

    return result(
        source="psutil.process_iter",
        data={"nodes": nodes, "omitted": omitted},
        kind="observation",
        units={"nodes": "processes", "omitted": "processes"},
        limitations=[
            "Process list snapshot is not atomic; processes may spawn or exit during iteration.",
            "Only processes owned by the current real UID are included; parent PIDs may lie outside this set.",
            "Command lines and environment variables are intentionally omitted.",
        ],
    )


def monitor_context_switches(pid=None, seconds=1) -> dict:
    """【TODO P2】测量采样窗口内的上下文切换计数差与频率。

    无pid：系统全局；data含elapsed_seconds、delta、rate_per_second。
    有pid：同用户进程；delta和rate_per_second按voluntary/involuntary分项。
    频率用实际monotonic区间，不直接用请求秒数；单位count与count/s。
    校验进程退出、PID复用或计数回退，不能返回负数并解释成性能提升。
    不由计数估计单次切换耗时、缓存代价或调度延迟。
    """
    duration(seconds, 0.1, 5)

    elapsed_seconds = 0.0
    delta = None
    rate_per_second = None

    # TODO P2：采样前后计数与 monotonic 时长，校验退出/PID复用/计数回退，计算 delta 和 rate_per_second。
    if pid is None:
        # global
        t0 = time.monotonic()
        c0 = psutil.cpu_stats().ctx_switches
        time.sleep(seconds)
        c1 = psutil.cpu_stats().ctx_switches
        elapsed_seconds = time.monotonic() - t0
        delta = c1 - c0
        if delta < 0:
            raise ValueError("cpu context switches decreased")
        rate_per_second = delta / elapsed_seconds

    else:
        # this certain process
        proc = own_process(pid)
        t0 = time.monotonic()
        s0 = proc.num_ctx_switches()

        time.sleep(seconds)
        if not proc.is_running():
            raise ValueError("process exited or PID reused")

        s1 = proc.num_ctx_switches()
        elapsed_seconds = time.monotonic() - t0
        di, dv = s1.involuntary - s0.involuntary, s1.voluntary - s0.voluntary
        if di < 0 or dv < 0:
            raise ValueError("process context switches decreased")

        delta = {
            "voluntary": dv,
            "involuntary": di,
        }

        rate_per_second = {
            "voluntary": dv / elapsed_seconds,
            "involuntary": di / elapsed_seconds,
        }

    return result(
        source=(
            "psutil.cpu_stats" if pid is None else "psutil.Process.num_ctx_switches"
        ),
        data={
            "pid": pid,
            "requested_seconds": float(seconds),
            "elapsed_seconds": elapsed_seconds,
            "delta": delta,
            "rate_per_second": rate_per_second,
        },
        kind="observation",
        units={
            "elapsed_seconds": "seconds",
            "delta": "count",
            "rate_per_second": "count/s",
        },
        limitations=[
            "Context switch counts do not measure per-switch cost, cache penalty, or scheduling latency.",
            "Actual sampling duration may differ slightly from requested_seconds.",
        ],
    )


def parse_cpu(line: str) -> list[int]:
    """【TODO P3a】解析/proc/stat总cpu行的前8项整数计数。

    顺序user,nice,system,idle,iowait,irq,softirq,steal；输入不完整应报错。
    guest/guest_nice已包含在其他字段中，不再累加。可用人工短行独立测试。
    """
    parts = line.split()
    if len(parts) < 9 or parts[0] != "cpu":
        raise ValueError("invalid /proc/stat cpu line format")

    result = []
    for p in parts[1:9]:
        if int(p) < 0:
            raise ValueError("cpu tick stat less then 0")
        result.append(int(p))
    return result


def analyze_scheduling(seconds=1) -> dict:
    """【TODO P3】Linux区间CPU时间比例，平台不支持应返回明确错误。

    读两次/proc/stat总cpu行，调用自己的parse_cpu，保留raw_delta_ticks及total_ticks。
    data加elapsed_seconds和user_percent(含nice)、system_percent(含irq/softirq)、
    idle_percent、iowait_percent、steal_percent；有效样本比例和约100。
    计数回退或零总量应报错。iowait解释有局限，比例不能证明调度策略或延迟。
    """
    duration(seconds, 0.1, 5)
    if not sys.platform.startswith("linux"):
        return result(
            source="/proc/stat",
            kind="status",
            error="UNSUPPORTED_PLATFORM",
            limitations=["/proc/stat CPU tick breakdown is only available on Linux."],
        )

    elapsed_seconds = 0.0
    raw_delta_ticks = []
    total_ticks = 0
    user_percent = system_percent = idle_percent = iowait_percent = steal_percent = 0.0

    # TODO P3：两次读取 /proc/stat 总 cpu 行并调用 parse_cpu，校验非负与 total_ticks > 0，计算 5 项百分比。
    with open("/proc/stat", "r") as file:
        t0 = time.monotonic()
        l0 = file.readline()

    time.sleep(seconds)
    with open("/proc/stat", "r") as file:
        # O(1) operation only
        l1 = file.readline()
        elapsed_seconds = time.monotonic() - t0

    raw_delta_ticks = [
        y - x for x, y in zip(parse_cpu(l0.strip()), parse_cpu(l1.strip()))
    ]
    total_ticks = sum(raw_delta_ticks)
    if any(d < 0 for d in raw_delta_ticks) or total_ticks <= 0:
        raise ValueError("cpu ticks decreased or invalid total ticks")

    user_percent = (raw_delta_ticks[0] + raw_delta_ticks[1]) / total_ticks * 100
    system_percent = (
        (raw_delta_ticks[2] + raw_delta_ticks[5] + raw_delta_ticks[6])
        / total_ticks
        * 100
    )
    idle_percent = raw_delta_ticks[3] / total_ticks * 100
    iowait_percent = raw_delta_ticks[4] / total_ticks * 100
    steal_percent = raw_delta_ticks[7] / total_ticks * 100

    return result(
        source="/proc/stat",
        data={
            "requested_seconds": float(seconds),
            "elapsed_seconds": elapsed_seconds,
            "raw_delta_ticks": raw_delta_ticks,
            "total_ticks": total_ticks,
            "user_percent": user_percent,
            "system_percent": system_percent,
            "idle_percent": idle_percent,
            "iowait_percent": iowait_percent,
            "steal_percent": steal_percent,
        },
        kind="observation",
        units={"elapsed_seconds": "seconds", "ticks": "jiffies", "percent": "percent"},
        limitations=[
            "CPU time percentages do not directly measure scheduling policy or runqueue latency.",
            "iowait is an idle sub-state estimate and can be affected by unrelated runnable tasks.",
            "guest/guest_nice ticks are already included in user/nice and are not double-counted.",
        ],
    )


def get_process_schedstat(pid, seconds=0.2) -> dict:
    """【TODO P4】读取同用户/proc/PID/schedstat的两次区间差。

    data含pid、elapsed_seconds、runtime_ns、runqueue_wait_ns、timeslices、
    schedstats_enabled、mean_runqueue_wait_ns。纳秒计数与timeslice次数分别标单位。
    只有统计明确启用且timeslices差>0才算均值；禁用/未知/无有效样本时为None。
    不启用内核参数，不把None解释为零延迟。检查退出、PID复用与计数回退。
    """
    duration(seconds, 0.1, 5)
    proc = own_process(pid)
    if not sys.platform.startswith("linux"):
        return result(
            source="/proc/PID/schedstat",
            kind="status",
            error="UNSUPPORTED_PLATFORM",
            limitations=["/proc/PID/schedstat is only available on Linux."],
        )

    elapsed_seconds = 0.0
    runtime_ns = 0
    runqueue_wait_ns = 0
    timeslices = 0
    schedstats_enabled = "unknown"
    mean_runqueue_wait_ns = None

    # TODO P4：读 /proc/sys/kernel/sched_schedstats，两次读 /proc/{pid}/schedstat 并校验存活/PID复用/非负，
    #         仅在 schedstats_enabled == "1" 且 timeslices > 0 时计算 mean_runqueue_wait_ns。
    with open(f"/proc/{pid}/schedstat") as file:
        # O(1) operation only
        if not proc.is_running():
            raise ValueError("process exited or PID reused")
        t0 = time.monotonic()
        l0 = file.readline()

    time.sleep(seconds)

    with open(f"/proc/{pid}/schedstat") as file:
        if not proc.is_running():
            raise ValueError("process exited or PID reused")
        l1 = file.readline()
        elapsed_seconds = time.monotonic() - t0

    s0 = [int(x) for x in l0.split()]
    s1 = [int(x) for x in l1.split()]

    if len(s0) != 3 or len(s1) != 3:
        raise ValueError(f"/proc/{pid}/schedstat: invalid format")

    delta = [y - x for x, y in zip(s0, s1)]
    if any(x < 0 for x in delta):
        raise ValueError("time less than 0")

    try:
        with open("/proc/sys/kernel/sched_schedstats") as file:
            schedstats_enabled = file.read().strip()
    except OSError:
        pass

    runtime_ns, runqueue_wait_ns, timeslices = delta[0], delta[1], delta[2]
    if schedstats_enabled == "1" and timeslices > 0:
        mean_runqueue_wait_ns = runqueue_wait_ns / timeslices

    limitations = [
        "Kernel schedstats setting is never modified by this tool.",
        "mean_runqueue_wait_ns == None means unavailable or no timeslices observed, not zero latency.",
    ]
    if str(schedstats_enabled) != "1":
        limitations.append(
            f"kernel.sched_schedstats is '{schedstats_enabled}'; wait-time statistics are disabled or unavailable."
        )

    return result(
        source="/proc/PID/schedstat",
        data={
            "pid": pid,
            "requested_seconds": float(seconds),
            "elapsed_seconds": elapsed_seconds,
            "runtime_ns": runtime_ns,
            "runqueue_wait_ns": runqueue_wait_ns,
            "timeslices": timeslices,
            "schedstats_enabled": schedstats_enabled,
            "mean_runqueue_wait_ns": mean_runqueue_wait_ns,
        },
        kind="observation",
        units={
            "elapsed_seconds": "seconds",
            "runtime_ns": "ns",
            "runqueue_wait_ns": "ns",
            "mean_runqueue_wait_ns": "ns",
            "timeslices": "count",
        },
        limitations=limitations,
    )


def simulate_scheduler(algorithm="RR", quantum=2, jobs=None, boost_interval=20) -> dict:
    """【已提供调用框架】学生实现A2后，由此返回教学模拟；不会修改内核调度。"""
    return result(
        "students.algorithms.scheduler",
        scheduler(JOBS if jobs is None else jobs, algorithm, quantum, boost_interval),
        kind="simulation",
        units={"time": "abstract time units"},
    )


if __name__ == "__main__":
    import json

    with open(
        "/home/rin/Local/Github/XJTU-Labs/Operating-System/src/students/result.json",
        "w",
    ) as file:
        file.write(json.dumps(get_process_schedstat(os.getpid()), indent=2))
