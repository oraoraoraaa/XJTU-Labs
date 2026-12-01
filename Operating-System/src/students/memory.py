"""内存实验。get_memory_info是已提供的示例，其余TODO由学生完成。"""

import os
import re
import sys

from lab_common import (
    psutil,
    result,
    own_process,
    integer,
    duration,
    StudentTaskPending,
)
from students.algorithms import REFERENCE, page_replace
from datetime import datetime, timezone
import time


def get_memory_info() -> dict:
    """【已提供示例】真实内存快照，展示采集、单位和局限的统一写法。

    请据此实现其他接口，勿由一次快照推断局部性或抖动。
    该函数在内存任务中仅用作环境基线，不计作学生独立实现。
    """
    vm, swap = psutil.virtual_memory(), psutil.swap_memory()
    data = {
        k: getattr(vm, k) for k in ["total", "available", "used", "free", "percent"]
    }
    data["swap"] = swap._asdict()
    return result(
        "psutil.virtual_memory / swap_memory",
        data,
        units={"memory": "bytes", "percent": "percent"},
        limitations=[
            "available是估计值；一次快照不足以证明抖动。",
            "swap.total=0表示未配置可用交换区，不能据此断言无缺页。",
        ],
    )


def list_top_processes(limit: int = 5) -> dict:
    """【TODO M1】列出同用户进程中RSS最高的limit项。

    输入：limit为1..10，基本参数校验已提供。
    输出：result(...,data={'processes':[{'pid':int,'ppid':int,'name':str,
        'rss':int}], 'excluded':int},units={'rss':'bytes'})，kind=observation。
    行为：只统计当前真实UID；RSS降序；少于limit时返回全部实际项。
    边界：遍历时进程可退出或拒绝访问，跳过并记录excluded；不能伪造PID。
    """
    integer(limit, 1, 10, "limit")

    my_uid = os.getuid()
    rows = []
    excluded = 0

    for proc in psutil.process_iter():
        try:
            if proc.uids().real != my_uid:
                continue
            row = {
                "pid": proc.pid,
                "ppid": proc.ppid(),
                "name": proc.name(),
                "rss": proc.memory_info().rss,
            }
            rows.append(row)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            excluded += 1

    ranked = sorted(rows, key=lambda x: x["rss"], reverse=True)
    ranked = ranked[:limit]

    return result(
        "psutil.process_iter / Process.memory_info",
        data={
            "processes": ranked,
            "excluded": excluded,
        },
        units={"rss": "bytes"},
        limitations=[
            "Processes are measured one after another.",
            "RSS includes shared pages.",
        ],
    )


def parse_smaps(text: str, limit: int = 12) -> list:
    """【TODO M2a】将给定的Linux smaps文本解析为最多limit个映射。

    返回list[dict]，每项含address、permissions、label及实际存在的
    Size_KiB、Rss_KiB、Pss_KiB、Private_Dirty_KiB。值按KiB保留，缺字段不补0。
    处理多映射、匿名段、空输入、不含PSS的记录及最后一段。
    label仅保留文件基名或[heap]一类标签，不泄露完整文件路径。
    这是纯解析函数，可在任意平台用人工短文本独立测试。
    """
    integer(limit, 1, 20, "limit")

    mappings = []
    current: dict[str, str | int] = {}

    for raw_line in text.splitlines():
        # skip empty lines
        line = raw_line.strip()
        if not line:
            continue

        # is header
        if re.match(r"^[0-9a-fA-F]+-[0-9a-fA-F]+\s", line):
            # A new header finishes the previous mappings
            if current:
                mappings.append(current)
                if len(mappings) == limit:
                    return mappings

            fields = line.split(maxsplit=5)
            current = {
                "address": fields[0],
                "permissions": fields[1],
                "label": "",
            }
            if len(fields) == 6:
                current["label"] = os.path.basename(fields[5])

        # is measurement of the current mapping
        elif current and ":" in line:
            name, remainder = line.split(":", 1)
            if name in ("Size", "Rss", "Pss", "Private_Dirty"):
                current[f"{name}_KiB"] = int(remainder.split()[0])

    # end of input
    if current:
        mappings.append(current)

    return mappings


def get_process_memory(pid: int, max_maps: int = 12) -> dict:
    """【TODO M2】读取同用户进程RSS与有界smaps映射。

    own_process权限检查已提供。输出data含pid、name、memory(psutil字节字段)、
    maps(parse_smaps结果)、maps_partial。读取文本最多2,000,000字节，映射最多20。
    Linux读/proc/PID/smaps；其他平台可保留psutil项并声明maps不可用。
    RSS可能重复计入共享页，不能等同私有物理内存；一次映射列表可不完整。
    若进程退出/权限拒绝，让异常交给Server返回错误，勿返回成功的零值。
    """
    integer(max_maps, 1, 20, "max_maps")
    proc = own_process(pid)

    limitations = [
        "RSS includes shared pages and is not exclusively private memory.",
        "Process information and mappings are collected at different instants.",
        "The program was run in a non-linux machine so maps info is unavailable.",
    ]

    smaps_list = []
    byte_cap_reached = False
    mapping_count = 0

    if sys.platform.startswith("linux"):
        path = f"/proc/{pid}/smaps"
        with open(path, "rb") as stream:
            raw = stream.read(2_000_000)

        # cut because byte cap reached
        byte_cap_reached = len(raw) == 2_000_000
        if byte_cap_reached:
            last_line = raw.rfind(b"\n")
            raw = raw[: last_line + 1]

        text = raw.decode(encoding="utf-8", errors="replace")

        for line in text.splitlines():
            if re.match(r"^[0-9a-fA-F]+-[0-9a-fA-F]+\s", line):
                mapping_count += 1

        smaps_list = parse_smaps(text, limit=max_maps)

        limitations.pop()
        limitations.append(
            "maps_partial indicates that the mapping list may be incomplete."
        )

    return result(
        "psutil.Process.memory_info / /proc/PID/smaps",
        data={
            "pid": pid,
            "name": proc.name(),
            "memory": proc.memory_info()._asdict(),
            "maps": smaps_list,
            "maps_partial": byte_cap_reached or mapping_count > max_maps,
        },
        units={
            "memory": "bytes",
            "maps": "KiB",
        },
        limitations=limitations,
    )


def analyze_memory_patterns(pages: list[int] | None = None) -> dict:
    """【TODO M3】分析显式引用序列的复用与相邻页号代理指标。

    None使用REFERENCE。1..128项，每项0..4095的整数，禁止bool。
    输出data：length、distinct_pages、repeated_references、mean_reuse_interval、
    adjacent_page_ratio。复用间隔定义为同页相邻两次出现的索引之差；无复用为None。
    相邻比例定义为相邻访问中abs(页号差)<=1的比例；单项序列定义为0。
    kind=simulation；单位分别为references与fraction。
    结果仅描述输入序列，不能由此认定当前真实程序的时间/空间局部性。
    """

    pages = REFERENCE if pages is None else pages

    # validate length of input
    if not isinstance(pages, (list, tuple)) or not 1 <= len(pages) <= 128:
        raise ValueError("Number of elements in pages greater than 128.")

    distinct_pages = 0
    repeated_references = 0
    interval = []
    adjacent_page_count = 0
    last_number = 0
    last_seen = {}

    for index, page in enumerate(pages):
        page_number = integer(page, 0, 4095, "page_number")

        if last_seen.get(page_number) is None:
            distinct_pages += 1
        else:
            interval.append(index - last_seen[page_number])
            repeated_references += 1

        last_seen[page_number] = index

        if index != 0 and abs(page_number - last_number) <= 1:
            adjacent_page_count += 1

        last_number = page_number

    if len(pages) == 1:
        adjacent_page_ratio = 0.0
    else:
        adjacent_page_ratio = adjacent_page_count / (len(pages) - 1)

    if interval:
        mean_reuse_interval = sum(interval) / len(interval)
    else:
        mean_reuse_interval = None

    data = {
        "length": len(pages),
        "distinct_pages": distinct_pages,
        "repeated_references": repeated_references,
        "mean_reuse_interval": mean_reuse_interval,
        "adjacent_page_ratio": adjacent_page_ratio,
    }

    return result(
        source="pages",
        data=data,
        kind="simulation",
        units={"reuse_interval": "references", "adjacent_page_ratio": "fraction"},
        limitations=["结果仅描述输入序列，不能由此认定当前真实程序的时间/空间局部性。"],
    )


def simulate_page_fault(algorithm="FIFO", frames=3, pages=None, seed=42) -> dict:
    """【已提供调用框架】计算逻辑位于students/algorithms.py的A1。

    完成page_replace后本接口即可调用；未实现异常由Server变成NOT_IMPLEMENTED。
    """
    return result(
        "students.algorithms.page_replace",
        page_replace(REFERENCE if pages is None else pages, frames, algorithm, seed),
        kind="simulation",
        units={"fault_rate": "fraction", "faults": "count"},
    )


def parse_proc_faults(text: str) -> dict:
    """Accept the raw utf-8 string from /proc/PID/stat, and returns
    {'minor_faults':int,'major_faults':int}.
    """

    rparen = text.rfind(")")
    if rparen == -1:
        raise ValueError("cannot find right parenthesis in the passed string")

    rest = text[rparen + 1 :].split()
    if len(rest) <= 9:
        raise ValueError("incomplete /proc/PID/stat fields")
    return {
        "minor_faults": int(rest[7]),
        "major_faults": int(rest[9]),
    }


def read_proc_faults(pid: int) -> dict:
    """【TODO M4a】解析/proc/PID/stat中的minor_faults、major_faults累计计数。

    输出{'minor_faults':int,'major_faults':int}。comm名称可含空格及括号，不能对
    整行直接split后用固定下标。调用者负责同用户检查；本函数不改内核计数。
    可自行另写纯文本解析函数，用包含特殊comm的短样本验证字段位置。
    """

    if sys.platform.startswith("linux"):
        path = f"/proc/{pid}/stat"

        with open(path, encoding="utf-8", errors="replace") as file:
            data = file.read()

        return parse_proc_faults(data)

    else:
        raise NotImplementedError("the platform must be linux")


def ensure_process_alive(proc: psutil.Process) -> None:
    if not proc.is_running():
        raise ValueError(f"process {proc.pid} exited or PID was reused")


def sample_process_memory(pid: int, samples=3, interval=0.2) -> dict:
    """【TODO M4】对同用户存活进程做有界时间序列采样。

    samples=2..10、interval=0.1..0.5秒。保留创建时间以识别PID复用。
    data含pid、samples(list)、delta(dict)。每行有sampled_at、monotonic_seconds、
    rss_bytes、system_swap_in_bytes、system_swap_out_bytes，Linux加minor/major_faults。
    delta为末项减首项；两种时钟用途不同，实际间隔需保留。不可无限采样。
    全局swap差不等于该进程IO；minor/major fault、RSS变化和抖动须区分。
    """
    integer(samples, 2, 10, "samples")
    duration(interval, 0.1, 0.5)
    proc = own_process(pid)
    # TODO：采样、存活和PID复用检查、计数差与局限说明。

    rows = []
    linux = sys.platform.startswith("linux")
    created_at = proc.create_time()

    for i in range(samples):
        ensure_process_alive(proc)
        swap = psutil.swap_memory()
        row = {
            "sampled_at": datetime.now(timezone.utc).isoformat(),
            "monotonic_seconds": time.monotonic(),
            "rss_bytes": proc.memory_info().rss,
            "system_swap_in_bytes": swap.sin,
            "system_swap_out_bytes": swap.sout,
        }

        if linux:
            flt = read_proc_faults(pid)
            ensure_process_alive(proc)

            row["minor_faults"] = flt["minor_faults"]
            row["major_faults"] = flt["major_faults"]

        rows.append(row)

        if i < samples - 1:
            time.sleep(interval)

    keys = [
        "monotonic_seconds",
        "rss_bytes",
        "system_swap_in_bytes",
        "system_swap_out_bytes",
    ]

    units = {
        "monotonic_seconds": "seconds",
        "rss_bytes": "bytes",
        "system_swap_in_bytes": "bytes",
        "system_swap_out_bytes": "bytes",
    }

    if linux:
        units["faults"] = "count"
        keys += ["minor_faults", "major_faults"]

    delta = {k: rows[-1][k] - rows[0][k] for k in keys}

    return result(
        source="psutil.Process.memory_info / swap_memory / /proc/PID/stat",
        data={
            "pid": pid,
            "create_time": created_at,
            "samples": rows,
            "delta": delta,
        },
        kind="observation",
        units=units,
        limitations=[
            "system swap sin/sout delta is global, not this process's private swap I/O",
            "minor faults, major faults, and RSS changes must be distinguished and do not alone prove thrashing",
            "actual elapsed time can differ slightly from interval * (samples - 1)",
        ],
    )


if __name__ == "__main__":
    pass
