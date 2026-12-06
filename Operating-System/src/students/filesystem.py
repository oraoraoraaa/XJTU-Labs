"""文件系统实验。目录限制和协议封装已提供，采集/事件由学生实现。"""

import psutil
import os, stat
import sys
import time
import struct
import ctypes
import select

from pathlib import Path

from lab_common import (
    safe_path,
    result,
    integer,
    duration,
    StudentTaskPending,
    ROOT,
)
from students.algorithms import disk_allocate

# The block size defined by Linux/POSIX stat(2)
STAT_BLOCK_UNIT = 512


def get_filesystem_info(path=".") -> dict:
    """【TODO F1】查询实验目录所在文件系统容量和inode。

    path仅在lab-data内，safe_path已拒绝越界和符号链接。
    data含path(相对允许根目录)、capacity(total/used/free/percent)、
    inodes_total、inodes_free、inodes_used、inodes_available。容量单位bytes。
    区分f_ffree与f_favail；不支持inode时明确报不可用，不能补假值。
    容量属于所在文件系统，并非这个目录的大小；本接口不测碎片率。
    提示：阅读os.statvfs与psutil.disk_usage的字段语义。
    """
    target = safe_path(path)
    # TODO：真实采集、计算已用inode、标注数据来源和单位。

    limitations = [
        "capacity/inodes belong to the containing filesystem, not just the directory",
        "this tool does not measure fragmentation",
        "inodes information is not available",
    ]

    units = {"capacity": "bytes", "percent": "percent"}

    inode_total = inode_free = inode_available = inode_used = None
    if hasattr(os, "statvfs"):
        st = os.statvfs(target)
        if st.f_files > 0:
            inode_total, inode_free, inode_available, inode_used = (
                st.f_files,
                st.f_ffree,
                st.f_favail,
                st.f_files - st.f_ffree,
            )
            limitations.pop()
            limitations.append(
                "inodes_free and inodes_available differ when inodes are reserved for root"
            )
            units["inodes"] = "count"

    return result(
        source="psutil.disk_usage / os.statvfs",
        kind="observation",
        units=units,
        data={
            "path": target.relative_to(ROOT).as_posix(),
            "capacity": psutil.disk_usage(str(target))._asdict(),
            "inodes_total": inode_total,
            "inodes_free": inode_free,
            "inodes_available": inode_available,
            "inodes_used": inode_used,
        },
        limitations=limitations,
    )


def analyze_file_distribution(path=".", max_files=500) -> dict:
    """【TODO F2】在受限目录内统计文件分布，最多500条/3层/2秒。

    data含count_by_extension、logical_bytes_by_extension、allocated_bytes_by_extension、
    size_bucket_counts、modification_age_counts、largest_files(最多5项)、
    entries_scanned、skipped、partial。空目录应正常返回空统计。
    普通文件才进入文件计数；符号链接不跟随；拒绝越界。大小桶为<1KiB、
    1KiB..<1MiB、>=1MiB；时间桶0..1d、1..7d、7d+，说明未来mtime处理策略。
    用lstat区分逻辑大小和实际块分配字节；到达时间/深度/条数上限标partial。
    单项权限拒绝或文件并发删除须记录跳过，不使已采集内容冒充完整。
    """
    integer(max_files, 1, 500, "max_files")
    target = safe_path(path)
    if not target.is_dir():
        raise ValueError("directory required")
    # TODO：有界遍历、分类统计、范围和截断标记；不遍历系统根目录。
    deadline = time.monotonic() + 2.0
    max_depth = 3

    count_by_extension, logical_bytes_by_extension, allocated_bytes_by_extension = (
        {},
        {},
        {},
    )
    size_bucket_counts = {"<1KiB": 0, "1KiB..<1MiB": 0, ">=1MiB": 0}
    modification_age_counts = {"0..1d": 0, "1..7d": 0, "7d+": 0}

    entries_scanned = skipped = 0
    partial = False

    # stores the DIR entries to be scanned
    stack = [(target, 1)]

    # for finding up to 5 the largest files
    # time complexity: max 5*log5 each file
    # probably better than O(nlogn) when files are a lot
    # space complexity: O(1) (5 entries max)
    largest_files: list[tuple[str, int]] = []

    while stack:
        if time.monotonic() > deadline:
            partial = True
            break

        if entries_scanned == max_files and partial:
            break

        cur_dir, depth = stack.pop()

        try:
            # obtain an iterator for entries in cur_dir
            with os.scandir(cur_dir) as entries:
                for entry in entries:
                    if time.monotonic() > deadline:
                        partial = True
                        break

                    # obtain stats for each FILE inside cur_dir
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        # skip this FILE entry
                        skipped += 1
                        partial = True
                        continue

                    if stat.S_ISLNK(st.st_mode):
                        skipped += 1
                        continue

                    if stat.S_ISDIR(st.st_mode):
                        if depth < max_depth:
                            stack.append((Path(entry.path), depth + 1))
                        else:
                            partial = True
                        continue

                    if stat.S_ISREG(st.st_mode):
                        if entries_scanned == max_files:
                            partial = True
                            break

                        ext = Path(entry.name).suffix.lower() or "(no_ext)"
                        logic_sz = st.st_size
                        alloc_sz = st.st_blocks * STAT_BLOCK_UNIT
                        age = time.time() - st.st_mtime
                        sz_bucket = (
                            "<1KiB"
                            if logic_sz < 1024
                            else (
                                "1KiB..<1MiB"
                                if 1024 <= logic_sz < 1024 * 1024
                                else ">=1MiB"
                            )
                        )
                        age_bucket = (
                            "0..1d"
                            if age <= 86400
                            else ("1..7d" if 86400 < age <= 7 * 86400 else "7d+")
                        )

                        count_by_extension[ext] = count_by_extension.get(ext, 0) + 1

                        logical_bytes_by_extension[ext] = (
                            logical_bytes_by_extension.get(ext, 0) + logic_sz
                        )

                        allocated_bytes_by_extension[ext] = (
                            allocated_bytes_by_extension.get(ext, 0) + alloc_sz
                        )

                        size_bucket_counts[sz_bucket] += 1
                        modification_age_counts[age_bucket] += 1

                        entries_scanned += 1

                        # bisect and insert: O(log5) + O(5)
                        # append and sort: O(5log5)
                        if len(largest_files) == 5:
                            if logic_sz <= largest_files[-1][1]:
                                continue
                            largest_files.pop()

                        lo, hi = 0, len(largest_files)
                        while lo < hi:
                            mid = lo + (hi - lo) // 2
                            if logic_sz < largest_files[mid][1]:
                                lo = mid + 1
                            else:
                                hi = mid
                        largest_files.insert(
                            lo,
                            (Path(entry.path).relative_to(ROOT).as_posix(), logic_sz),
                        )

        except OSError:
            # skip this DIR entry
            skipped += 1
            partial = True

    return result(
        source="os.scandir / os.lstat",
        data={
            "count_by_extension": count_by_extension,
            "logical_bytes_by_extension": logical_bytes_by_extension,
            "allocated_bytes_by_extension": allocated_bytes_by_extension,
            "size_bucket_counts": size_bucket_counts,
            "modification_age_counts": modification_age_counts,
            "largest_files": [
                {"path": p, "logical_bytes": sz} for p, sz in largest_files
            ],
            "entries_scanned": entries_scanned,
            "skipped": skipped,
            "partial": partial,
        },
        kind="observation",
        units={
            "logical_bytes": "bytes",
            "allocated_bytes": "bytes",
            "entries_scanned": "count",
            "skipped": "count",
            "partial": "bool",
        },
        limitations=[
            'age < 0 grouped into "0..1d"',
            "symlinks are not followed",
            "allocated_bytes uses st_blocks * 512",
            "scans stop at max_files / depth 3 / 2s",
        ],
    )


IN_ACCESS = 0x00000001
IN_MODIFY = 0x00000002
IN_CLOSE_WRITE = 0x00000008
IN_CLOSE_NOWRITE = 0x00000010
IN_OPEN = 0x00000020
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_Q_OVERFLOW = 0x00004000

EVENT_MASKS = (
    (IN_ACCESS, "ACCESS"),
    (IN_OPEN, "OPEN"),
    (IN_MODIFY, "MODIFY"),
    (IN_CLOSE_WRITE | IN_CLOSE_NOWRITE, "CLOSE"),
    (IN_CREATE, "CREATE"),
    (IN_DELETE, "DELETE"),
    (IN_Q_OVERFLOW, "OVERFLOW"),
)


def parse_inotify_buffer(buf: bytes) -> tuple[list[dict], bool]:
    offset = 0
    overflow = False
    files = []
    while offset + 16 <= len(buf):
        wd, event_mask, cookie, name_len = struct.unpack_from("iIII", buf, offset)
        file_name = (
            buf[offset + 16 : offset + 16 + name_len]
            .split(b"\x00", 1)[0]
            .decode(errors="replace")
        )
        event_flags = [label for bit, label in EVENT_MASKS if event_mask & bit]

        if event_mask & IN_Q_OVERFLOW:
            overflow = True

        files.append(
            {
                "name": file_name,
                "events": event_flags,
            }
        )
        offset += 16 + name_len

    return (files, overflow)


def trace_file_access(path=".", seconds=3) -> dict:
    """【TODO F3】Linux inotify有界观察单层目录事件。

    seconds=0.1..10；最多32事件；必须关闭文件描述符并按时返回。
    data含events([{name,events:[类型]}])、requested_seconds、duration_seconds、
    truncated、overflow。至少区分ACCESS/OPEN/MODIFY/CLOSE/CREATE/DELETE及溢出。
    平台不支持返回ok=false/error=UNSUPPORTED_PLATFORM；这不等于已实现。
    事件可能合并；不递归，不识别每次read的PID与字节数；空事件也不能证明无访问。
    提示：先查inotify系统接口；可以用ctypes或经课程确认的依赖，不必为事件提权。
    """
    duration(seconds, 0.1, 10)
    target = safe_path(path)

    if not sys.platform.startswith("linux"):
        return result(
            source="Linux inotify",
            kind="status",
            error="UNSUPPORTED_PLATFORM",
            limitations=["inotify is only supported on Linux."],
        )

    events = []
    duration_seconds = 0.0
    truncated = False
    overflow = False

    # TODO：初始化 inotify（inotify_init1 / inotify_add_watch）、select 限时读取、
    #       struct.unpack("iIII", ...) 解析事件、finally 关闭 fd。
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]
    libc.inotify_init1.restype = ctypes.c_int
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    libc.inotify_add_watch.restype = ctypes.c_int

    mask = (
        IN_ACCESS
        | IN_MODIFY
        | IN_CLOSE_WRITE
        | IN_CLOSE_NOWRITE
        | IN_OPEN
        | IN_CREATE
        | IN_DELETE
    )

    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    try:
        wd = libc.inotify_add_watch(fd, os.fsencode(target), mask)
        if wd < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        start = time.monotonic()
        deadline = start + seconds

        while len(events) < 32:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ready, _, _ = select.select([fd], [], [], remaining)

            if ready:
                buf = []
                try:
                    buf = os.read(fd, 4096)
                except BlockingIOError:
                    continue

                event, ovf = parse_inotify_buffer(buf)

                overflow = overflow or ovf

                if len(event) + len(events) > 32:
                    truncated = True
                # slicing will stop at the end of event automatically
                events.extend(event[: 32 - len(events)])

            else:
                break

        duration_seconds = time.monotonic() - start

    finally:
        os.close(fd)

    return result(
        source="Linux inotify",
        data={
            "path": target.relative_to(ROOT).as_posix(),
            "events": events,
            "requested_seconds": float(seconds),
            "duration_seconds": duration_seconds,
            "truncated": truncated,
            "overflow": overflow,
        },
        kind="observation",
        units={
            "requested_seconds": "seconds",
            "duration_seconds": "seconds",
            "events": "count",
        },
        limitations=[
            "inotify watches a single directory level only (non-recursive).",
            "Kernel may coalesce identical consecutive events.",
            "Does not identify the originating PID or per-read byte counts.",
            "Zero observed events does not prove no access occurred outside the watch window or scope.",
        ],
    )


def simulate_disk_allocation(
    strategy="contiguous", blocks=24, operations=None, block_size=4096
) -> dict:
    """【已提供调用框架】学生实现A3后，本工具自动得到教学分配结果。"""
    return result(
        "students.algorithms.disk_allocate",
        disk_allocate(strategy, blocks, operations, block_size),
        kind="simulation",
        units={"space": "abstract blocks"},
    )


if __name__ == "__main__":
    buf1 = struct.pack("iIII", 1, 0x20, 0, 12) + b"notes.txt\x00\x00\x00"
    buf2 = struct.pack("iIII", 1, 0x02 | 0x08, 0, 12) + b"sample.csv\x00\x00"
    print(parse_inotify_buffer(buf1))
    print(parse_inotify_buffer(buf2))
