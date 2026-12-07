#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务二（实验二）助教自动核对脚本。

用途：在学生本人云机上一次跑完三个模块可自动核对的验收点（a、b 两组），
      助教只需看结果，再做现场改参、代码讲解和提问。
范围：只调用学生工程里已有的工具入口，不修改学生源码，不调用云模型；
      本脚本不含任何算法实现，只有题库输入和预期数值。

放置与运行（学生云机、普通用户、已激活 .venv）：
    cd ~/oslab2403/代码工程
    python ta_task2_check.py                  # 三个模块，题库组 A
    python ta_task2_check.py --set B          # 题库组 A/B/C/D，在学生之间轮换
    python ta_task2_check.py --module memory  # 只核对一个模块（memory/filesystem/process）
    python ta_task2_check.py --c3 process     # 现场改参：先让学生预测，再运行
    python ta_task2_check.py --pages 1,2,3,1,4 --frames 3          # 助教临时指定引用串
    python ta_task2_check.py --jobs A:0:4,B:1:5,C:2:1 --quantum 2  # 助教临时指定作业表
    python ta_task2_check.py --blocks 32      # 默认操作序列换一个磁盘块数

结果同时写入 evidence/live/ta-task2-*.json。验收结束后请删除本脚本。
"建议分"只覆盖能自动核对的 a、b 两组；c、d 两组和扩展加分由助教现场判定。
"""
import argparse
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

SCRIPT_VERSION = "2026-11-21"

# 以下两个环境变量只用于脚本自身的离线测试，现场不要设置。
PROC = Path(os.environ.get("TA_PROC_ROOT", "/proc"))
IS_LINUX = platform.system() == "Linux" or os.environ.get("TA_FORCE_LINUX") == "1"

# ---------------------------------------------------------------------------
# 题库：只有输入和预期数值。FIFO/LRU/OPT 与 FCFS/SJF/RR 的结果是确定的；
# CLOCK 为参考口径（装入置 1、命中置 1、扫描时清 0），学生规则自洽即可。
# 调度题都避开了"时间片用尽与新任务同时到达"，该边界单独在 b2 核对。
# ---------------------------------------------------------------------------
BANK = {
    "A": {
        "pages": [1, 2, 3, 1, 4, 1, 2],
        "frames": 3,
        "faults": {"FIFO": 6, "LRU": 5, "OPT": 4, "CLOCK": 6},
        "jobs": [{"id": "A", "arrival": 0, "burst": 5}, {"id": "B", "arrival": 1, "burst": 6}, {"id": "C", "arrival": 5, "burst": 2}],
        "quantum": 3,
        "sched": {"FCFS": {"timeline": [["A", 0, 5], ["B", 5, 11], ["C", 11, 13]], "jobs": {"A": [0, 0, 5], "B": [4, 4, 10], "C": [6, 6, 8]}}, "SJF": {"timeline": [["A", 0, 5], ["C", 5, 7], ["B", 7, 13]], "jobs": {"A": [0, 0, 5], "B": [6, 6, 12], "C": [0, 0, 2]}}, "RR": {"timeline": [["A", 0, 3], ["B", 3, 6], ["A", 6, 8], ["C", 8, 10], ["B", 10, 13]], "jobs": {"A": [3, 0, 8], "B": [6, 2, 12], "C": [3, 3, 5]}}},
        "blocks": 16,
        "ops": [{"action": "create", "name": "A", "blocks": 4}, {"action": "create", "name": "B", "blocks": 4}, {"action": "create", "name": "C", "blocks": 4}, {"action": "delete", "name": "A"}, {"action": "delete", "name": "C"}, {"action": "create", "name": "D", "blocks": 9}],
        "disk": {"contiguous": {"success": [True, True, True, True, True, False], "free": 12}, "linked": {"success": [True, True, True, True, True, True], "free": 3}, "indexed": {"success": [True, True, True, True, True, True], "free": 1}},
    },
    "B": {
        "pages": [3, 0, 3, 1, 0, 2, 3],
        "frames": 2,
        "faults": {"FIFO": 5, "LRU": 6, "OPT": 5, "CLOCK": 5},
        "jobs": [{"id": "A", "arrival": 0, "burst": 5}, {"id": "B", "arrival": 1, "burst": 7}, {"id": "C", "arrival": 2, "burst": 3}, {"id": "D", "arrival": 7, "burst": 1}],
        "quantum": 3,
        "sched": {"FCFS": {"timeline": [["A", 0, 5], ["B", 5, 12], ["C", 12, 15], ["D", 15, 16]], "jobs": {"A": [0, 0, 5], "B": [4, 4, 11], "C": [10, 10, 13], "D": [8, 8, 9]}}, "SJF": {"timeline": [["A", 0, 5], ["C", 5, 8], ["D", 8, 9], ["B", 9, 16]], "jobs": {"A": [0, 0, 5], "B": [8, 8, 15], "C": [3, 3, 6], "D": [1, 1, 2]}}, "RR": {"timeline": [["A", 0, 3], ["B", 3, 6], ["C", 6, 9], ["A", 9, 11], ["B", 11, 14], ["D", 14, 15], ["B", 15, 16]], "jobs": {"A": [6, 0, 11], "B": [8, 2, 15], "C": [4, 4, 7], "D": [7, 7, 8]}}},
        "blocks": 12,
        "ops": [{"action": "create", "name": "A", "blocks": 4}, {"action": "create", "name": "B", "blocks": 4}, {"action": "create", "name": "C", "blocks": 4}, {"action": "delete", "name": "B"}, {"action": "create", "name": "D", "blocks": 5}],
        "disk": {"contiguous": {"success": [True, True, True, True, False], "free": 4}, "linked": {"success": [True, True, True, True, False], "free": 4}, "indexed": {"success": [True, True, False, True, True], "free": 1}},
    },
    "C": {
        "pages": [1, 2, 3, 4, 2, 1, 5, 2],
        "frames": 3,
        "faults": {"FIFO": 7, "LRU": 6, "OPT": 5, "CLOCK": 7},
        "jobs": [{"id": "A", "arrival": 0, "burst": 3}, {"id": "B", "arrival": 1, "burst": 6}, {"id": "C", "arrival": 3, "burst": 4}, {"id": "D", "arrival": 5, "burst": 2}],
        "quantum": 3,
        "sched": {"FCFS": {"timeline": [["A", 0, 3], ["B", 3, 9], ["C", 9, 13], ["D", 13, 15]], "jobs": {"A": [0, 0, 3], "B": [2, 2, 8], "C": [6, 6, 10], "D": [8, 8, 10]}}, "SJF": {"timeline": [["A", 0, 3], ["C", 3, 7], ["D", 7, 9], ["B", 9, 15]], "jobs": {"A": [0, 0, 3], "B": [8, 8, 14], "C": [0, 0, 4], "D": [2, 2, 4]}}, "RR": {"timeline": [["A", 0, 3], ["B", 3, 6], ["C", 6, 9], ["D", 9, 11], ["B", 11, 14], ["C", 14, 15]], "jobs": {"A": [0, 0, 3], "B": [7, 2, 13], "C": [8, 3, 12], "D": [4, 4, 6]}}},
        "blocks": 20,
        "ops": [{"action": "create", "name": "A", "blocks": 5}, {"action": "create", "name": "B", "blocks": 3}, {"action": "create", "name": "C", "blocks": 5}, {"action": "create", "name": "D", "blocks": 3}, {"action": "delete", "name": "B"}, {"action": "delete", "name": "D"}, {"action": "create", "name": "E", "blocks": 8}],
        "disk": {"contiguous": {"success": [True, True, True, True, True, True, False], "free": 10}, "linked": {"success": [True, True, True, True, True, True, True], "free": 2}, "indexed": {"success": [True, True, True, True, True, True, False], "free": 8}},
    },
    "D": {
        "pages": [2, 3, 2, 1, 5, 2, 4, 5, 3, 2, 5, 2],
        "frames": 3,
        "faults": {"FIFO": 9, "LRU": 7, "OPT": 6, "CLOCK": 8},
        "jobs": [{"id": "A", "arrival": 0, "burst": 6}, {"id": "B", "arrival": 3, "burst": 7}, {"id": "C", "arrival": 5, "burst": 2}, {"id": "D", "arrival": 7, "burst": 1}],
        "quantum": 2,
        "sched": {"FCFS": {"timeline": [["A", 0, 6], ["B", 6, 13], ["C", 13, 15], ["D", 15, 16]], "jobs": {"A": [0, 0, 6], "B": [3, 3, 10], "C": [8, 8, 10], "D": [8, 8, 9]}}, "SJF": {"timeline": [["A", 0, 6], ["C", 6, 8], ["D", 8, 9], ["B", 9, 16]], "jobs": {"A": [0, 0, 6], "B": [6, 6, 13], "C": [1, 1, 3], "D": [1, 1, 2]}}, "RR": {"timeline": [["A", 0, 4], ["B", 4, 6], ["A", 6, 8], ["C", 8, 10], ["B", 10, 12], ["D", 12, 13], ["B", 13, 16]], "jobs": {"A": [2, 0, 8], "B": [6, 1, 13], "C": [3, 3, 5], "D": [5, 5, 6]}}},
        "blocks": 10,
        "ops": [{"action": "create", "name": "A", "blocks": 3}, {"action": "create", "name": "B", "blocks": 3}, {"action": "delete", "name": "A"}, {"action": "create", "name": "C", "blocks": 4}, {"action": "create", "name": "A", "blocks": 2}, {"action": "create", "name": "A", "blocks": 1}],
        "disk": {"contiguous": {"success": [True, True, True, True, True, False], "free": 1}, "linked": {"success": [True, True, True, True, True, False], "free": 1}, "indexed": {"success": [True, True, True, True, False, False], "free": 1}},
    },
}

# 所有题库组都要核对的固定题
PATTERNS = [  # (引用序列, 平均复用间隔, 相邻页号比例)
    ([10, 20, 10, 20, 10, 20], 2.0, 0.0),
    ([1, 2, 3, 4, 5, 6], None, 1.0),
    ([1, 2, 3, 2, 1, 4, 5, 4], 8 / 3, 6 / 7),
]
DEFAULT_DISK = {  # 代码默认操作序列（建 A8、B5、C6，删 B，建 D7），24 块
    "contiguous": {"success": [True, True, True, True, False], "free": 10},
    "linked": {"success": [True, True, True, True, True], "free": 3},
    "indexed": {"success": [True, True, True, True, True], "free": 0},
}
IDLE_JOBS = [{"id": "A", "arrival": 0, "burst": 2}, {"id": "B", "arrival": 5, "burst": 3}, {"id": "C", "arrival": 5, "burst": 1}]
IDLE_TIMELINE = [["A", 0, 2], ["IDLE", 2, 5], ["B", 5, 8], ["C", 8, 9]]
BOUNDARY_JOBS = [{"id": "A", "arrival": 0, "burst": 4}, {"id": "C", "arrival": 2, "burst": 1}]
BOUNDARY_TIMELINE = [["A", 0, 2], ["C", 2, 3], ["A", 3, 5]]        # 契约：先新到达，再放回时间片用尽的任务
BOUNDARY_REVERSED = [["A", 0, 4], ["C", 4, 5]]
IO_JOBS = [{"id": "A", "arrival": 0, "bursts": [2, 3, 2]}, {"id": "B", "arrival": 0, "burst": 4}]
IO_TIMELINE = [["A", 0, 2], ["B", 2, 6], ["A", 6, 8]]
IO_EXPECT = {"A": {"waiting": 1, "turnaround": 8, "cpu_time": 4, "io_time": 3}, "B": {"waiting": 2, "turnaround": 6, "cpu_time": 4, "io_time": 0}}
IO2_JOBS = [{"id": "A", "arrival": 0, "bursts": [1, 4, 1]}, {"id": "B", "arrival": 0, "burst": 3}]
IO2_TIMELINE = [["A", 0, 1], ["B", 1, 4], ["IDLE", 4, 5], ["A", 5, 6]]

# 现场改参（c3）
C3_PAGES = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
C3_FAULTS = {("FIFO", 3): 9, ("FIFO", 4): 10, ("LRU", 3): 10, ("LRU", 4): 8}
C3_JOBS = [{"id": "A", "arrival": 0, "burst": 6}, {"id": "B", "arrival": 1, "burst": 2}, {"id": "C", "arrival": 4, "burst": 1}]
C3_RR = {2: {"timeline": [["A", 0, 2], ["B", 2, 4], ["A", 4, 6], ["C", 6, 7], ["A", 7, 9]], "wait": 2.0, "resp": 1.0},
         3: {"timeline": [["A", 0, 3], ["B", 3, 5], ["A", 5, 8], ["C", 8, 9]], "wait": 8 / 3, "resp": 2.0}}
C3_DISK = {24: {"last_success": False, "free": 10}, 32: {"last_success": True, "free": 11}}

MODULE_NAMES = {"memory": "内存管理", "filesystem": "文件系统", "process": "进程调度"}


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------
class ToolTimeout(Exception):
    pass


def run_tool(fn, *args, seconds=12):
    """调用学生工具（经 server.py 的统一错误包装）。返回 (结果字典或 None, 失败说明)。"""
    use_alarm = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()

    def on_alarm(signum, frame):
        raise ToolTimeout()

    if use_alarm:
        old = signal.signal(signal.SIGALRM, on_alarm)
        signal.alarm(int(seconds))
    try:
        value = fn(*args)
    except ToolTimeout:
        return None, f"超过 {seconds} 秒没有返回"
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # 学生代码抛出了框架不会包装的异常
        return None, f"抛出未被包装的异常 {type(exc).__name__}: {str(exc)[:120]}"
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    if not isinstance(value, dict) or "ok" not in value:
        return None, "返回值不是统一结果（缺 ok 字段）"
    return value, ""


class Item:
    """一个验收子项的核对结果。"""

    def __init__(self, module, code, title, full):
        self.module, self.code, self.title, self.full = module, code, title, full
        self.problems, self.infos = [], []
        self.todo = self.na = self.script_error = False
        self.suggest = None          # 数值建议分；None 表示按默认规则
        self.suggest_note = ""
        self.raw = {}

    def check(self, condition, problem):
        if not condition:
            self.problems.append(problem)
        return bool(condition)

    def info(self, text):
        self.infos.append(text)

    @property
    def status(self):
        if self.script_error:
            return "脚本未能核对"
        if self.na:
            return "本机不适用"
        if self.todo:
            return "未实现"
        return "不符" if self.problems else "通过"

    def suggested(self):
        """返回 (建议分或 None, 说明)。"""
        if self.script_error or self.na:
            return None, "请手工核对"
        if self.todo:
            return 0.0, ""
        if self.suggest is not None:
            return self.suggest, self.suggest_note
        if not self.problems:
            return self.full, ""
        if len(self.problems) == 1:
            return self.full / 2, "一处不符，按一半；请助教确认"
        return 0.0, "多处不符；主体可用时助教可给一半"


def base_fail(item, value, err):
    """处理未返回、未实现、平台不支持、ok=false 四种情况。返回 True 表示不用继续核对。"""
    if value is None:
        item.problems.append(err)
        return True
    if value.get("error") == "NOT_IMPLEMENTED":
        item.todo = True
        item.info(f"任务 {value.get('task', '?')} 仍是 TODO")
        return True
    if value.get("error") == "UNSUPPORTED_PLATFORM" and not IS_LINUX:
        item.na = True
        return True
    if not value.get("ok"):
        item.problems.append(f"返回 ok=false：{str(value.get('error'))[:140]}")
        return True
    if not isinstance(value.get("data"), dict):
        item.problems.append("成功结果的 data 不是字典")
        return True
    return False


def guarded(fn):
    """核对函数自身出错时不让整个脚本中断。"""

    def wrap(S, item):
        try:
            fn(S, item)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            item.script_error = True
            item.info(f"脚本核对时出错 {type(exc).__name__}: {str(exc)[:120]}")
        return item

    return wrap


def merged_timeline(timeline):
    """把相邻的同名时间段合并，便于和预期比较。"""
    out = []
    for seg in timeline or []:
        ident, start, end = seg.get("id"), seg.get("start"), seg.get("end")
        if out and out[-1][0] == ident and out[-1][2] == start:
            out[-1][2] = end
        else:
            out.append([ident, start, end])
    return out


def fmt_timeline(tl):
    return " ".join(f"{i}[{s},{e})" for i, s, e in tl)


def close(a, b, tol=1e-3):
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def is_int(x):
    return type(x) is int


def read_proc_stat_faults(pid):
    """脚本自己的读取，用于交叉核对：返回 (minflt, majflt)。"""
    text = (PROC / str(pid) / "stat").read_text()
    fields = text.rsplit(")", 1)[1].split()
    return int(fields[7]), int(fields[9])


class Session:
    def __init__(self, code_dir, bank_key):
        self.code_dir = code_dir
        self.bank = BANK[bank_key]
        self.bank_key = bank_key
        import server          # 学生工程：16 个工具的统一入口（含已提供的错误包装）
        import lab_common
        import psutil
        self.server, self.lab, self.psutil = server, lab_common, psutil
        self.root = Path(lab_common.ROOT)
        self.uid = os.getuid() if hasattr(os, "getuid") else None
        self.pid = os.getpid()


# ---------------------------------------------------------------------------
# 内存模块
# ---------------------------------------------------------------------------
@guarded
def m_a1(S, it):
    v, err = run_tool(S.server.list_top_processes, 3)
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    rows = d.get("processes")
    if not it.check(isinstance(rows, list) and 1 <= len(rows) <= 3, "processes 应为 1—3 条的列表"):
        return
    good_rows = all(isinstance(r, dict) and is_int(r.get("pid")) and is_int(r.get("rss")) and "ppid" in r and "name" in r for r in rows)
    if not it.check(good_rows, "每条应含整数 pid、rss 以及 ppid、name"):
        return
    in_order = it.check([r["rss"] for r in rows] == sorted((r["rss"] for r in rows), reverse=True), "没有按 rss 从大到小排序")
    foreign = []
    for r in rows:
        try:
            if S.psutil.Process(r["pid"]).uids().real != S.uid:
                foreign.append(r["pid"])
        except S.psutil.Error:
            pass
    it.check(not foreign, f"列出了其他用户的进程 pid={foreign}")
    mine = []
    for p in S.psutil.process_iter(["pid", "uids", "memory_info"]):
        try:
            if p.info["uids"].real == S.uid and p.info["memory_info"]:
                mine.append((p.info["memory_info"].rss, p.pid))
        except (S.psutil.Error, AttributeError):
            pass
    mine.sort(reverse=True)
    if mine and in_order:
        top_pids = {pid for _, pid in mine[:5]}
        it.check(rows[0]["pid"] in top_pids or rows[0]["rss"] >= 0.5 * mine[0][0],
                 f"首项不是同用户 RSS 最高的进程之一（脚本看到的最高约 {mine[0][0] / 2**20:.1f} MiB）")
    it.check(is_int(d.get("excluded")) and d["excluded"] >= 0, "excluded 应为非负整数")
    it.check((v.get("units") or {}).get("rss") == "bytes", "units 未标明 rss 单位为 bytes")
    it.info(f"首项 {rows[0].get('name')}(pid {rows[0]['pid']}) RSS {rows[0]['rss'] / 2**20:.1f} MiB")


@guarded
def m_a2(S, it):
    v, err = run_tool(S.server.get_process_memory, S.pid, 3)
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    it.check(d.get("pid") == S.pid, "data.pid 与请求的 PID 不一致")
    mem = d.get("memory")
    real_rss = S.psutil.Process(S.pid).memory_info().rss
    if it.check(isinstance(mem, dict) and is_int(mem.get("rss")), "data.memory.rss 应为整数（字节）"):
        ratio = mem["rss"] / real_rss if real_rss else 0
        it.check(0.6 <= ratio <= 1.6, f"memory.rss={mem['rss']} 与实际 RSS {real_rss} 相差过大（单位可能不是字节）")
    maps = d.get("maps")
    if IS_LINUX:
        it.check(isinstance(d.get("maps_partial"), bool), "maps_partial 应为布尔值")
        if it.check(isinstance(maps, list) and 1 <= len(maps) <= 3, "Linux 下 maps 应为 1—3 条（本次 max_maps=3）"):
            ok_shape = all(isinstance(m, dict) and "address" in m and "permissions" in m and "label" in m for m in maps)
            it.check(ok_shape, "每条映射应含 address、permissions、label")
            if ok_shape:
                it.check(all("/" not in str(m["label"]) for m in maps), "label 泄露了完整路径（应只保留文件基名）")
                it.check(any(k.endswith("_KiB") for m in maps for k in m), "映射缺少 *_KiB 指标（Size/Rss/Pss/Private_Dirty）")
                bad = [m for m in maps if is_int(m.get("Rss_KiB")) and is_int(m.get("Size_KiB")) and m["Rss_KiB"] > m["Size_KiB"]]
                it.check(not bad, "出现 Rss_KiB 大于 Size_KiB 的映射，解析可能错位")
            it.info(f"RSS {real_rss / 2**20:.1f} MiB，返回 {len(maps)} 条映射")
    else:
        it.info("非 Linux，未核对 smaps 映射")
    v2, err2 = run_tool(S.server.get_process_memory, 1, 3)
    it.raw["pid1"] = v2
    it.check(v2 is not None and v2.get("ok") is False and v2.get("error") != "NOT_IMPLEMENTED",
             "pid=1（其他用户进程）没有被拒绝：已提供的同用户检查可能被移除")


@guarded
def m_a3(S, it):
    v, err = run_tool(S.server.sample_process_memory, S.pid, 3, 0.1)
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    rows = d.get("samples")
    if not it.check(isinstance(rows, list) and len(rows) == 3, "samples 应正好 3 行（本次 samples=3）"):
        return
    need = ["sampled_at", "monotonic_seconds", "rss_bytes", "system_swap_in_bytes", "system_swap_out_bytes"]
    if IS_LINUX:
        need += ["minor_faults", "major_faults"]
    missing = sorted({k for r in rows for k in need if not isinstance(r, dict) or k not in r})
    if not it.check(not missing, f"采样行缺少字段 {missing}"):
        return
    mono = [r["monotonic_seconds"] for r in rows]
    it.check(all(b - a >= 0.08 for a, b in zip(mono, mono[1:])), "monotonic_seconds 没有按约 0.1 秒递增（可能未真实等待）")
    delta = d.get("delta")
    if it.check(isinstance(delta, dict), "delta 应为字典"):
        it.check(delta.get("rss_bytes") == rows[-1]["rss_bytes"] - rows[0]["rss_bytes"], "delta.rss_bytes 不等于末行减首行")
        if IS_LINUX:
            it.check(delta.get("minor_faults") == rows[-1]["minor_faults"] - rows[0]["minor_faults"], "delta.minor_faults 不等于末行减首行")
    if IS_LINUX:
        try:
            now_minor, _ = read_proc_stat_faults(S.pid)
            it.check(0 <= rows[-1]["minor_faults"] <= now_minor, f"minor_faults={rows[-1]['minor_faults']} 与 /proc 中的累计值 {now_minor} 对不上")
        except (OSError, IndexError, ValueError):
            it.info("脚本未能读取 /proc 交叉核对缺页计数")
        comm_boundary(S, it)


def comm_boundary(S, it):
    """M4a 边界：进程名含空格和括号时，缺页计数仍应解析正确。"""
    code = ("import ctypes,time\n"
            "ctypes.CDLL(None).prctl(15, b'ta (x) app', 0, 0, 0)\n"
            "print('ready', flush=True)\n"
            "time.sleep(4)\n")
    child = None
    try:
        child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if child.stdout.readline().strip() != "ready":
            it.info("未能启动改名测试进程，已跳过进程名边界测试")
            return
        comm = (PROC / str(child.pid) / "comm").read_text().strip()
        if comm != "ta (x) app":
            it.info("测试进程改名未生效，已跳过进程名边界测试")
            return
        v, err = run_tool(S.server.sample_process_memory, child.pid, 2, 0.1)
        it.raw["comm_boundary"] = v
        expect_minor, _ = read_proc_stat_faults(child.pid)
        ok = bool(v) and v.get("ok") and isinstance(v.get("data"), dict) and v["data"].get("samples")
        got = v["data"]["samples"][-1].get("minor_faults") if ok else None
        it.check(ok and is_int(got) and abs(got - expect_minor) <= 20,
                 f"进程名含空格和括号时缺页计数解析出错（学生 {got}，实际 {expect_minor}；{err or (v or {}).get('error')}）")
    except OSError as exc:
        it.info(f"进程名边界测试未执行：{exc}")
    finally:
        if child:
            child.kill()
            child.wait()
            if child.stdout:
                child.stdout.close()


@guarded
def m_b1(S, it):
    pages, frames, expect = S.bank["pages"], S.bank["frames"], S.bank["faults"]
    alg_ok, todo_count, log_ok, shown = {}, 0, True, []
    for alg in ["FIFO", "LRU", "CLOCK", "OPT"]:
        v, err = run_tool(S.server.simulate_page_fault, alg, frames, pages, 42)
        it.raw[alg] = v
        if v is None:
            alg_ok[alg] = False
            it.problems.append(f"{alg}：{err}")
            continue
        if v.get("error") == "NOT_IMPLEMENTED":
            alg_ok[alg] = False
            todo_count += 1
            it.problems.append(f"{alg} 未实现")
            continue
        if not v.get("ok") or not isinstance(v.get("data"), dict):
            alg_ok[alg] = False
            it.problems.append(f"{alg} 返回失败：{str(v.get('error'))[:80]}")
            continue
        d = v["data"]
        log = d.get("log")
        faults = d.get("faults")
        shown.append(f"{alg} {faults}")
        shape = (isinstance(log, list) and len(log) == len(pages)
                 and all(isinstance(s, dict) and {"step", "page", "hit", "evicted", "frames"} <= s.keys() for s in log))
        if not shape:
            log_ok = False
            it.problems.append(f"{alg} 的逐步日志不完整（应每次引用一步，含 step/page/hit/evicted/frames）")
        else:
            if faults != sum(not s["hit"] for s in log) or not close(d.get("fault_rate"), faults / len(pages), 1e-6):
                log_ok = False
                it.problems.append(f"{alg} 的 faults 或 fault_rate 与日志不一致")
            if [s["page"] for s in log] != pages or any(len(s["frames"]) > frames for s in log):
                log_ok = False
                it.problems.append(f"{alg} 的日志与输入不符（页号顺序或页框数）")
        if alg == "CLOCK":
            alg_ok[alg] = shape
            if faults != expect[alg]:
                it.info(f"CLOCK 缺页 {faults}，参考口径为 {expect[alg]}：请学生说明引用位规则，自洽即可")
        else:
            alg_ok[alg] = faults == expect[alg]
            if faults != expect[alg]:
                it.problems.append(f"{alg} 缺页 {faults}，应为 {expect[alg]}")
    if todo_count == 4:
        it.todo = True
        it.problems.clear()
        return
    v1, _ = run_tool(S.server.simulate_page_fault, "FIFO", 1, [0, 0, 1], 42)
    single = bool(v1 and v1.get("ok") and isinstance(v1.get("data"), dict) and v1["data"].get("faults") == 2
                  and (v1["data"].get("log") or [{}])[-1].get("evicted") == 0)
    it.check(single, "单页框、淘汰页号 0 的边界（引用 0,0,1）结果不对")
    v2, _ = run_tool(S.server.simulate_page_fault, "FIFO", 2, [0, 5000], 42)
    rejected = bool(v2 and v2.get("ok") is False and v2.get("error") != "NOT_IMPLEMENTED")
    it.check(rejected, "非法页号 5000 没有被拒绝（应返回 ok=false）")
    it.suggest = 0.5 * sum(alg_ok.values()) + (0.5 if log_ok and any(alg_ok.values()) else 0) + 0.25 * single + 0.25 * rejected
    it.suggest_note = "四算法各 0.5，日志与不变量 0.5，两个边界各 0.25"
    it.info(f"引用串 {pages}，页框 {frames}：" + "，".join(shown))


@guarded
def m_b2(S, it):
    right = 0
    for pages, reuse, adjacent in PATTERNS:
        v, err = run_tool(S.server.analyze_memory_patterns, pages)
        it.raw[str(pages)] = v
        if v is not None and v.get("error") == "NOT_IMPLEMENTED":
            it.todo = True
            return
        if v is None or not v.get("ok") or not isinstance(v.get("data"), dict):
            it.problems.append(f"序列 {pages}：{err or str((v or {}).get('error'))[:80]}")
            continue
        d = v["data"]
        good = (close(d.get("mean_reuse_interval"), reuse) and close(d.get("adjacent_page_ratio"), adjacent)
                and d.get("length") == len(pages) and d.get("distinct_pages") == len(set(pages))
                and d.get("repeated_references") == len(pages) - len(set(pages)))
        if good:
            right += 1
        else:
            want = "null" if reuse is None else f"{reuse:.3f}"
            it.problems.append(f"序列 {pages}：复用间隔 {d.get('mean_reuse_interval')}（应 {want}），相邻比例 {d.get('adjacent_page_ratio')}（应 {adjacent:.3f}）")
        if v.get("kind") != "simulation":
            it.info("结果的 kind 不是 simulation")
    it.suggest = {3: 1.0, 2: 0.5}.get(right, 0.0)
    it.suggest_note = "三条序列全对 1，对两条 0.5"


# ---------------------------------------------------------------------------
# 文件系统模块
# ---------------------------------------------------------------------------
@guarded
def f_a1(S, it):
    v, err = run_tool(S.server.get_filesystem_info, ".")
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    st = os.statvfs(S.root)
    it.check(isinstance(d.get("path"), str) and not d["path"].startswith("/"), "path 应是相对允许根目录的路径，不应是绝对路径")
    cap = d.get("capacity")
    if it.check(isinstance(cap, dict) and all(isinstance(cap.get(k), (int, float)) for k in ("total", "used", "free")), "capacity 应含 total、used、free"):
        total = st.f_blocks * st.f_frsize
        it.check(abs(cap["total"] - total) <= 0.01 * total, f"capacity.total={cap['total']} 与文件系统总容量 {total} 不符")
        frees = [st.f_bavail * st.f_frsize, st.f_bfree * st.f_frsize]
        it.check(any(abs(cap["free"] - f) <= 0.05 * total for f in frees), "capacity.free 与文件系统空闲量不符")
    keys = ["inodes_total", "inodes_free", "inodes_used"]
    if it.check(all(is_int(d.get(k)) for k in keys), "应含整数 inodes_total、inodes_free、inodes_used"):
        it.check(d["inodes_used"] == d["inodes_total"] - d["inodes_free"], "inodes_used 不等于 inodes_total − inodes_free")
        if st.f_files:
            it.check(abs(d["inodes_total"] - st.f_files) <= max(2000, 0.01 * st.f_files), f"inodes_total={d['inodes_total']} 与文件系统的 {st.f_files} 不符")
            it.check(abs(d["inodes_free"] - st.f_ffree) <= max(2000, 0.01 * st.f_files), "inodes_free 与文件系统的空闲 inode 数不符（是否用了 f_favail）")
        it.info(f"总容量 {st.f_blocks * st.f_frsize / 2**30:.1f} GiB，已用 inode {d['inodes_used']}")


def small_bucket(buckets):
    for key, val in (buckets or {}).items():
        if "<1K" in str(key).upper().replace(" ", ""):
            return val
    return None


@guarded
def f_a2(S, it):
    tmp = S.root / "_ta_tiny.log"
    if tmp.exists():
        tmp.unlink()
    v0, err = run_tool(S.server.analyze_file_distribution, ".", 500)
    it.raw["baseline"] = v0
    if base_fail(it, v0, err):
        return
    d0 = v0["data"]
    need = ["count_by_extension", "logical_bytes_by_extension", "allocated_bytes_by_extension", "size_bucket_counts",
            "modification_age_counts", "largest_files", "entries_scanned", "skipped", "partial"]
    missing = [k for k in need if k not in d0]
    if not it.check(not missing, f"缺少字段 {missing}"):
        return
    entries = list(os.scandir(S.root))
    has_dirs = any(e.is_dir(follow_symlinks=False) for e in entries)
    plain = sum(1 for e in entries if e.is_file(follow_symlinks=False) and not e.is_symlink())
    count0 = sum((d0["count_by_extension"] or {}).values())
    if not has_dirs:
        it.check(count0 == plain, f"文件数 {count0} 与目录中实际的普通文件数 {plain} 不符（目录、符号链接不应计入）")
    try:
        tmp.write_bytes(b"x")
        alloc_before = os.lstat(tmp).st_blocks * 512
        v1, err1 = run_tool(S.server.analyze_file_distribution, ".", 500)
        it.raw["with_tiny"] = v1
        if v1 is None or not v1.get("ok"):
            it.problems.append(f"加入 1 字节文件后调用失败：{err1 or (v1 or {}).get('error')}")
        else:
            d1 = v1["data"]
            before, after = (d0["count_by_extension"] or {}).get(".log", 0), (d1.get("count_by_extension") or {}).get(".log", 0)
            it.check(after == before + 1, f"加入 _ta_tiny.log 后 .log 文件数应加 1（{before}→{after}）")
            b0, b1 = small_bucket(d0["size_bucket_counts"]), small_bucket(d1.get("size_bucket_counts"))
            it.check((b1 or 0) == (b0 or 0) + 1, f"1 字节文件应落入 <1KiB 桶（{b0}→{b1}）")
            lg0 = (d0["logical_bytes_by_extension"] or {}).get(".log", 0)
            lg1 = (d1.get("logical_bytes_by_extension") or {}).get(".log", 0)
            it.check(lg1 - lg0 == 1, f".log 的逻辑字节应增加 1（实际增加 {lg1 - lg0}）")
            al0 = (d0["allocated_bytes_by_extension"] or {}).get(".log", 0)
            al1 = (d1.get("allocated_bytes_by_extension") or {}).get(".log", 0)
            real_alloc = os.lstat(tmp).st_blocks * 512
            it.check(al1 - al0 in (real_alloc, alloc_before), f".log 的分配字节应增加 {real_alloc}（st_blocks×512），实际增加 {al1 - al0}")
            it.info(f"1 字节文件：逻辑 1 字节，分配 {real_alloc} 字节")
        v2, err2 = run_tool(S.server.analyze_file_distribution, ".", 2)
        it.raw["max_files_2"] = v2
        if v2 is None or not v2.get("ok"):
            it.problems.append(f"max_files=2 调用失败：{err2 or (v2 or {}).get('error')}")
        else:
            d2 = v2["data"]
            it.check(d2.get("partial") is True, "max_files=2 时 partial 应为 true")
            it.check(is_int(d2.get("entries_scanned")) and d2["entries_scanned"] <= 2, f"max_files=2 时 entries_scanned 应不超过 2（实际 {d2.get('entries_scanned')}）")
    finally:
        if tmp.exists():
            tmp.unlink()


@guarded
def f_a3(S, it):
    if not IS_LINUX:
        v, err = run_tool(S.server.trace_file_access, ".", 0.3)
        it.raw["result"] = v
        if v is not None and v.get("error") == "NOT_IMPLEMENTED":
            it.todo = True
        else:
            it.na = True
        return
    notes, tmp = S.root / "notes.txt", S.root / "_ta_evt.tmp"

    def toucher():
        time.sleep(0.4)
        for _ in range(3):
            try:
                notes.read_bytes()
            except OSError:
                pass
            time.sleep(0.1)
        try:
            tmp.write_bytes(b"x")
            tmp.unlink()
        except OSError:
            pass

    th = threading.Thread(target=toucher, daemon=True)
    th.start()
    t0 = time.monotonic()
    v, err = run_tool(S.server.trace_file_access, ".", 1.5, seconds=8)
    elapsed = time.monotonic() - t0
    th.join(3)
    if tmp.exists():
        tmp.unlink()
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    events = d.get("events")
    if it.check(isinstance(events, list) and len(events) <= 32 and all(isinstance(e, dict) and "name" in e and isinstance(e.get("events"), list) for e in events),
                "events 应为不超过 32 条的列表，每条含 name 和 events"):
        kinds = {(e["name"], k) for e in events for k in e["events"]}
        it.check(("notes.txt", "ACCESS") in kinds, "监听期间读取了 notes.txt，但没有捕获到它的 ACCESS 事件")
        it.check(("_ta_evt.tmp", "CREATE") in kinds and ("_ta_evt.tmp", "DELETE") in kinds, "监听期间创建并删除了 _ta_evt.tmp，但没有捕获到 CREATE 和 DELETE")
        it.info(f"捕获 {len(events)} 条事件，类型 {sorted({k for _, k in kinds})}")
    it.check(1.2 <= elapsed <= 3.5, f"请求监听 1.5 秒，实际 {elapsed:.1f} 秒后才返回")
    it.check(isinstance(d.get("truncated"), bool) and isinstance(d.get("overflow"), bool), "应含布尔字段 truncated 和 overflow")
    it.check(isinstance(d.get("duration_seconds"), (int, float)) and close(d.get("requested_seconds"), 1.5), "应含 duration_seconds，且 requested_seconds 为请求值")
    t1 = time.monotonic()
    v2, err2 = run_tool(S.server.trace_file_access, ".", 0.5, seconds=8)
    idle = time.monotonic() - t1
    it.raw["idle"] = v2
    it.check(v2 is not None and v2.get("ok") and idle <= 2.5, f"没有任何访问时应按时返回空结果（实际 {idle:.1f} 秒，{err2 or (v2 or {}).get('error')}）")


def disk_case(S, strategy, blocks, ops, expect):
    """返回 (是否符合, 说明, 数据)。"""
    v, err = run_tool(S.server.simulate_disk_allocation, strategy, blocks, ops, 4096)
    if v is None:
        return False, err, None, False
    if v.get("error") == "NOT_IMPLEMENTED":
        return False, "未实现", None, True
    if not v.get("ok") or not isinstance(v.get("data"), dict):
        return False, f"返回失败：{str(v.get('error'))[:80]}", None, False
    log = v["data"].get("log")
    n = len(expect["success"])
    if not (isinstance(log, list) and len(log) == n and all(isinstance(s, dict) and isinstance(s.get("map"), list) for s in log)):
        return False, f"log 应有 {n} 步且每步含 map", v["data"], False
    flags = [bool(s.get("success")) for s in log]
    if flags != expect["success"]:
        return False, f"各步成败 {['成' if f else '败' for f in flags]}，应为 {['成' if f else '败' for f in expect['success']]}", v["data"], False
    last = log[-1]
    if last.get("free_blocks") != expect["free"]:
        return False, f"最后空闲 {last.get('free_blocks')} 块，应为 {expect['free']}", v["data"], False
    for s in log:
        if len(s["map"]) != blocks or s.get("free_blocks") != sum(x is None for x in s["map"]):
            return False, "块图长度或空闲块数与块图不一致", v["data"], False
    return True, "", v["data"], False


@guarded
def f_b1(S, it):
    good, todo = {}, 0
    for strategy in ["contiguous", "linked", "indexed"]:
        ok1, why1, data1, t1 = disk_case(S, strategy, 24, None, DEFAULT_DISK[strategy])
        ok2, why2, data2, t2 = disk_case(S, strategy, S.bank["blocks"], S.bank["ops"], S.bank["disk"][strategy])
        it.raw[strategy] = {"default24": data1, "bank": data2}
        todo += t1 and t2
        good[strategy] = ok1 and ok2
        if not ok1:
            it.problems.append(f"{strategy} 默认序列 24 块：{why1}")
        if not ok2:
            it.problems.append(f"{strategy} 题库序列 {S.bank['blocks']} 块：{why2}")
    if todo == 3:
        it.todo = True
        it.problems.clear()
        return
    it.suggest = {3: 2.0, 2: 1.0, 1: 0.5}.get(sum(good.values()), 0.0)
    it.suggest_note = "三种策略全对 2，错一种 1，错两种 0.5"
    it.info("默认序列 24 块：连续分配 D 失败、链接和索引成功；另核对了题库序列")


@guarded
def f_b2(S, it):
    ops = [{"action": "create", "name": "A", "blocks": 1}, {"action": "create", "name": "B", "blocks": 2}]
    v, err = run_tool(S.server.simulate_disk_allocation, "contiguous", 2, ops, 4096)
    it.raw["rollback"] = v
    if v is not None and v.get("error") == "NOT_IMPLEMENTED":
        it.todo = True
        return
    rollback = False
    if v is None or not v.get("ok"):
        it.problems.append(f"回滚用例调用失败：{err or (v or {}).get('error')}")
    else:
        log = v["data"].get("log") or []
        rollback = (len(log) == 2 and log[1].get("success") is False and log[0].get("map") == log[1].get("map")
                    and (log[0].get("map") or [None])[0] == "A")
        it.check(rollback, "2 块磁盘上建 A1 再建 B2：B 应失败且块图不变，A 应占 0 号块")
    ops2 = [{"action": "delete", "name": "X"}, {"action": "create", "name": "A", "blocks": 2}, {"action": "create", "name": "A", "blocks": 1}]
    v2, err2 = run_tool(S.server.simulate_disk_allocation, "linked", 8, ops2, 4096)
    it.raw["errors"] = v2
    recorded = False
    if v2 is None or not v2.get("ok"):
        it.problems.append(f"错误记录用例调用失败：{err2 or (v2 or {}).get('error')}")
    else:
        log = v2["data"].get("log") or []
        recorded = (len(log) == 3 and [bool(s.get("success")) for s in log] == [False, True, False]
                    and bool(log[0].get("error")) and bool(log[2].get("error")) and log[1].get("map") == log[2].get("map"))
        it.check(recorded, "删除不存在的文件、重复创建同名文件：应记为失败并有 error，且不破坏块图")
    it.suggest = 1.0 if rollback and recorded else 0.5 if rollback else 0.0
    it.suggest_note = "回滚正确且有错误记录 1；只有回滚正确 0.5；残留部分分配 0"


@guarded
def f_b3(S, it):
    fields = ["metadata_bytes", "internal_waste_bytes", "largest_free_run", "free_run_fragmentation", "logical_bytes", "allocated_fraction"]
    shown, numbers_ok, todo = [], True, 0
    for strategy in ["contiguous", "linked", "indexed"]:
        v, err = run_tool(S.server.simulate_disk_allocation, strategy, 24, None, 4096)
        if v is not None and v.get("error") == "NOT_IMPLEMENTED":
            todo += 1
            continue
        if v is None or not v.get("ok"):
            it.problems.append(f"{strategy}：{err or (v or {}).get('error')}")
            continue
        last = (v["data"].get("log") or [{}])[-1]
        missing = [k for k in fields if k not in last]
        it.check(not missing, f"{strategy} 的 log 缺少空间指标 {missing}")
        shown.append(f"{strategy} 元数据 {last.get('metadata_bytes')} 字节")
        one = [{"action": "create", "name": "A", "size_bytes": 5000}]
        v2, _ = run_tool(S.server.simulate_disk_allocation, strategy, 8, one, 4096)
        it.raw[strategy + "_size_bytes"] = v2
        if v2 is None or not v2.get("ok"):
            numbers_ok = False
            it.problems.append(f"{strategy} 不支持按 size_bytes 创建文件")
            continue
        step = (v2["data"].get("log") or [{}])[-1]
        want_free = 5 if strategy == "indexed" else 6
        if step.get("free_blocks") != want_free:
            numbers_ok = False
            it.problems.append(f"{strategy} 创建 5000 字节文件后应剩 {want_free} 块，实际 {step.get('free_blocks')}")
        waste = step.get("internal_waste_bytes")
        if strategy != "linked" and waste != 3192:
            numbers_ok = False
            it.problems.append(f"{strategy} 5000 字节文件的尾块浪费应为 3192 字节，实际 {waste}")
        if strategy == "linked":
            shown.append(f"linked 尾块浪费 {waste} 字节（参考口径 3176）")
    if todo == 3:
        it.todo = True
        it.problems.clear()
        return
    it.suggest = None if it.problems else 1.0
    it.suggest_note = "字段和数值通过；学生讲不清口径时给 0.5" if not it.problems else ""
    it.info("；".join(shown) + "（参考口径：连续 0、链接 168、索引 12288）")


# ---------------------------------------------------------------------------
# 进程调度模块
# ---------------------------------------------------------------------------
@guarded
def p_a1(S, it):
    v, err = run_tool(S.server.get_process_tree, 50)
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    nodes = d.get("nodes")
    if not it.check(isinstance(nodes, list) and nodes and all(isinstance(n, dict) and is_int(n.get("pid")) and "ppid" in n and "name" in n for n in nodes),
                    "nodes 应为非空列表，每项含 pid、ppid、name"):
        return
    pids = [n["pid"] for n in nodes]
    it.check(len(set(pids)) == len(pids), "nodes 中有重复的 pid")
    it.check(is_int(d.get("omitted")) and d["omitted"] >= 0, "omitted 应为非负整数")
    if d.get("omitted") == 0 and len(nodes) < 50:
        it.check(S.pid in pids, "结果中找不到当前进程（同用户进程应在范围内）")
    wrong_parent, foreign = [], []
    for n in nodes[:15]:
        try:
            p = S.psutil.Process(n["pid"])
            if p.ppid() != n["ppid"]:
                wrong_parent.append(n["pid"])
            if p.uids().real != S.uid:
                foreign.append(n["pid"])
        except S.psutil.Error:
            pass
    it.check(not wrong_parent, f"这些进程的 ppid 与系统不一致：{wrong_parent[:5]}")
    it.check(not foreign, f"列出了其他用户的进程：{foreign[:5]}")
    it.check(not any("cmdline" in n or "environ" in n for n in nodes), "不应返回完整命令行或环境变量")
    it.info(f"{len(nodes)} 个节点，omitted={d.get('omitted')}")


def start_workload(S, mode, seconds=3):
    p = subprocess.Popen([sys.executable, str(S.code_dir / "workload.py"), "--mode", mode, "--seconds", str(seconds)],
                         stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    if not line.startswith("PID="):
        p.kill()
        p.wait()
        raise OSError("已提供的 workload.py 没有正常启动")
    return p


def stop_workload(p):
    """采样完成后立即结束脚本自己启动的限时负载。"""
    if p is None:
        return
    if p.poll() is None:
        p.terminate()
    try:
        p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    if p.stdout:
        p.stdout.close()


@guarded
def p_a2(S, it):
    v, err = run_tool(S.server.monitor_context_switches, None, 0.3)
    it.raw["global"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    el, delta, rate = d.get("elapsed_seconds"), d.get("delta"), d.get("rate_per_second")
    global_ok = (isinstance(el, (int, float)) and 0.25 <= el <= 1.5 and is_int(delta) and delta >= 0
                 and isinstance(rate, (int, float)) and close(rate, delta / el, max(1e-3, 0.001 * abs(rate))))
    it.check(global_ok, f"全局模式：应有实测 elapsed_seconds、非负整数 delta，且 rate=delta÷elapsed（elapsed={el}, delta={delta}, rate={rate}）")
    work = None
    pid_ok = False
    try:
        work = start_workload(S, "sleep")
        time.sleep(0.3)
        v2, err2 = run_tool(S.server.monitor_context_switches, work.pid, 0.5)
        it.raw["pid"] = v2
        if v2 is not None and v2.get("error") == "NOT_IMPLEMENTED":
            it.problems.append("按 PID 采样的模式未实现")
        elif v2 is None or not v2.get("ok") or not isinstance(v2.get("data"), dict):
            it.problems.append(f"按 PID 采样失败：{err2 or (v2 or {}).get('error')}")
        else:
            d2 = v2["data"]
            dl, rt, el2 = d2.get("delta"), d2.get("rate_per_second"), d2.get("elapsed_seconds")
            shape = (isinstance(dl, dict) and isinstance(rt, dict) and isinstance(el2, (int, float)) and el2 > 0
                     and all(is_int(dl.get(k)) and dl[k] >= 0 for k in ("voluntary", "involuntary"))
                     and all(close(rt.get(k), dl[k] / el2, max(1e-3, 0.001 * abs(rt.get(k) or 0))) for k in ("voluntary", "involuntary")))
            pid_ok = it.check(shape, "按 PID 模式：delta 和 rate_per_second 应按 voluntary、involuntary 分项，且 rate=delta÷elapsed")
            if shape and IS_LINUX:
                pid_ok = it.check(dl["voluntary"] >= 20 and dl["voluntary"] > dl["involuntary"],
                                  f"对休眠型负载采样 0.5 秒，自愿切换应明显多于非自愿（voluntary={dl['voluntary']}, involuntary={dl['involuntary']}）")
            if shape:
                it.info(f"全局约 {rate:.0f} 次/秒；休眠负载自愿 {rt['voluntary']:.0f} 次/秒、非自愿 {rt['involuntary']:.0f} 次/秒")
    finally:
        stop_workload(work)
    it.suggest = 1.5 if global_ok and pid_ok else 0.75 if global_ok or pid_ok else 0.0
    it.suggest_note = "两种模式都对 1.5，只对一种 0.75"


@guarded
def p_a3(S, it):
    v, err = run_tool(S.server.analyze_scheduling, 0.3)
    it.raw["idle"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    raw = d.get("raw_delta_ticks")
    names = ["user_percent", "system_percent", "idle_percent", "iowait_percent", "steal_percent"]
    if not it.check(isinstance(raw, list) and len(raw) == 8 and all(is_int(x) and x >= 0 for x in raw), "raw_delta_ticks 应为 8 个非负整数"):
        return
    it.check(d.get("total_ticks") == sum(raw), "total_ticks 不等于 8 项差值之和")
    if it.check(all(isinstance(d.get(k), (int, float)) for k in names), f"应含 {names}"):
        it.check(abs(sum(d[k] for k in names) - 100) < 0.01, "五个百分比之和不是 100")
        total = sum(raw) or 1
        it.check(close(d["user_percent"], 100 * (raw[0] + raw[1]) / total, 0.01), "user_percent 应为 (user+nice)÷总差值")
        it.check(close(d["system_percent"], 100 * (raw[2] + raw[5] + raw[6]) / total, 0.01), "system_percent 应为 (system+irq+softirq)÷总差值")
    work = None
    try:
        work = start_workload(S, "cpu")
        time.sleep(0.3)
        v2, err2 = run_tool(S.server.analyze_scheduling, 0.5)
        it.raw["busy"] = v2
        if v2 is None or not v2.get("ok"):
            it.problems.append(f"忙循环期间采样失败：{err2 or (v2 or {}).get('error')}")
        else:
            busy = v2["data"].get("user_percent")
            ncpu = os.cpu_count() or 1
            floor = 50.0 / ncpu
            it.check(isinstance(busy, (int, float)) and busy >= floor,
                     f"启动 1 个忙循环后 user_percent={busy}，在 {ncpu} 个 CPU 上至少应接近 {100 / ncpu:.0f}%")
            if isinstance(busy, (int, float)):
                it.info(f"空闲时 user {d.get('user_percent', 0):.1f}%，1 个忙循环时 {busy:.1f}%（{ncpu} 个 CPU）")
    finally:
        stop_workload(work)


@guarded
def p_a4(S, it):
    v, err = run_tool(S.server.get_process_schedstat, S.pid, 0.2)
    it.raw["result"] = v
    if base_fail(it, v, err):
        return
    d = v["data"]
    need = ["pid", "elapsed_seconds", "runtime_ns", "runqueue_wait_ns", "timeslices", "schedstats_enabled", "mean_runqueue_wait_ns"]
    missing = [k for k in need if k not in d]
    if not it.check(not missing, f"缺少字段 {missing}"):
        return
    it.check(all(is_int(d[k]) and d[k] >= 0 for k in ("runtime_ns", "runqueue_wait_ns", "timeslices")), "runtime_ns、runqueue_wait_ns、timeslices 应为非负整数（区间差）")
    flag = PROC / "sys" / "kernel" / "sched_schedstats"
    system = flag.read_text().strip() if flag.exists() else "unknown"
    student = {True: "1", False: "0"}.get(d["schedstats_enabled"], str(d["schedstats_enabled"]).strip())
    it.check(student == system or (system == "unknown" and student not in ("1",)), f"schedstats_enabled={d['schedstats_enabled']}，系统实际为 {system}")
    if system != "1" or d["timeslices"] == 0:
        it.check(d["mean_runqueue_wait_ns"] is None, "调度统计未启用或没有时间片样本时，mean_runqueue_wait_ns 应为 null，不能是 0")
    it.info(f"系统 sched_schedstats={system}，mean_runqueue_wait_ns={d['mean_runqueue_wait_ns']}")


def sched_case(S, alg, quantum, jobs):
    v, err = run_tool(S.server.simulate_scheduler, alg, quantum, jobs, 20)
    if v is None:
        return None, err, False
    if v.get("error") == "NOT_IMPLEMENTED":
        return None, "未实现", True
    if not v.get("ok") or not isinstance(v.get("data"), dict):
        return None, f"返回失败：{str(v.get('error'))[:80]}", False
    return v["data"], "", False


@guarded
def p_b1(S, it):
    jobs, q, expect = S.bank["jobs"], S.bank["quantum"], S.bank["sched"]
    alg_ok, todo, metrics_ok, complete_ok, shown = {}, 0, True, True, []
    for alg in ["FCFS", "SJF", "RR"]:
        d, why, is_todo = sched_case(S, alg, q, jobs)
        it.raw[alg] = d
        if d is None:
            alg_ok[alg] = False
            todo += is_todo
            it.problems.append(f"{alg}：{why}")
            continue
        tl = merged_timeline(d.get("timeline"))
        rows = {j.get("id"): j for j in d.get("jobs") or [] if isinstance(j, dict)}
        got = {i: [rows.get(i, {}).get(k) for k in ("waiting", "response", "turnaround")] for i in expect[alg]["jobs"]}
        same = tl == expect[alg]["timeline"] and got == expect[alg]["jobs"]
        alg_ok[alg] = same
        if not same:
            if tl != expect[alg]["timeline"]:
                it.problems.append(f"{alg} 时间线 {fmt_timeline(tl)}，应为 {fmt_timeline(expect[alg]['timeline'])}")
            else:
                it.problems.append(f"{alg} 各任务 等待/响应/周转 {got}，应为 {expect[alg]['jobs']}")
        n = len(rows) or 1
        try:
            means = (close(d.get("mean_waiting"), sum(r["waiting"] for r in rows.values()) / n)
                     and close(d.get("mean_response"), sum(r["response"] for r in rows.values()) / n)
                     and close(d.get("mean_turnaround"), sum(r["turnaround"] for r in rows.values()) / n)
                     and all(r["turnaround"] == r["waiting"] + r["cpu_time"] + r["io_time"] for r in rows.values()))
        except (KeyError, TypeError):
            means = False
        if not means:
            metrics_ok = False
            it.problems.append(f"{alg} 的均值与各任务指标不一致，或缺少 cpu_time/io_time（周转应等于等待＋CPU＋IO）")
        lacking = [k for k in ("timeline", "jobs", "events", "mean_waiting", "mean_response", "mean_turnaround", "cpu_utilization", "assumptions") if k not in d]
        if lacking:
            complete_ok = False
            it.problems.append(f"{alg} 的输出缺少 {lacking}")
        if isinstance(d.get("mean_waiting"), (int, float)):
            shown.append(f"{alg} 平均等待 {d['mean_waiting']:.2f}")
    if todo == 3:
        it.todo = True
        it.problems.clear()
        return
    any_ok = any(alg_ok.values())
    it.suggest = 0.5 * sum(alg_ok.values()) + (0.5 if metrics_ok and any_ok else 0) + (0.5 if complete_ok and any_ok else 0)
    it.suggest_note = "三算法各 0.5，指标定义 0.5，输出完整 0.5"
    it.info(f"作业 {[(j['id'], j['arrival'], j['burst']) for j in jobs]}，时间片 {q}：" + "，".join(shown))


@guarded
def p_b2(S, it):
    d, why, is_todo = sched_case(S, "FCFS", 2, IDLE_JOBS)
    it.raw["idle"] = d
    if is_todo:
        it.todo = True
        return
    idle_ok = d is not None and merged_timeline(d.get("timeline")) == IDLE_TIMELINE
    it.check(idle_ok, f"没有就绪任务的时段应记为 IDLE（{why or fmt_timeline(merged_timeline((d or {}).get('timeline')))}，应为 {fmt_timeline(IDLE_TIMELINE)}）")
    d2, why2, _ = sched_case(S, "RR", 2, BOUNDARY_JOBS)
    it.raw["boundary"] = d2
    tl = merged_timeline((d2 or {}).get("timeline"))
    order_ok = tl == BOUNDARY_TIMELINE
    if not order_ok:
        if tl == BOUNDARY_REVERSED:
            it.problems.append("时间片用尽与新任务同时到达时，次序与契约相反（应先让新到达的任务入队）")
        else:
            it.problems.append(f"RR 边界用例时间线 {why2 or fmt_timeline(tl)}，应为 {fmt_timeline(BOUNDARY_TIMELINE)}")
    it.suggest = 0.25 * idle_ok + 0.25 * order_ok
    it.suggest_note = "IDLE 0.25，入队次序 0.25"


@guarded
def p_b3(S, it):
    d, why, is_todo = sched_case(S, "FCFS", 2, IO_JOBS)
    it.raw["io"] = d
    if is_todo:
        it.todo = True
        return
    if d is None:
        it.problems.append(f"不支持 CPU/IO 交替的 bursts 输入：{why}")
        it.suggest, it.suggest_note = 0.0, "不支持 bursts 记 0"
        return
    rows = {j.get("id"): j for j in d.get("jobs") or [] if isinstance(j, dict)}
    tl = merged_timeline(d.get("timeline"))
    io_right = all(rows.get(i, {}).get("io_time") == e["io_time"] and rows.get(i, {}).get("turnaround") == e["turnaround"] for i, e in IO_EXPECT.items())
    wait_right = all(rows.get(i, {}).get("waiting") == e["waiting"] for i, e in IO_EXPECT.items())
    it.check(tl == IO_TIMELINE, f"时间线 {fmt_timeline(tl)}，应为 {fmt_timeline(IO_TIMELINE)}")
    it.check(io_right, "A 的 IO 时间应为 3、周转应为 8（B 周转 6）")
    it.check(wait_right, f"等待时间不应包含 IO 阻塞：A 应为 1、B 应为 2（实际 A={rows.get('A', {}).get('waiting')}, B={rows.get('B', {}).get('waiting')}）")
    d2, _, _ = sched_case(S, "FCFS", 2, IO2_JOBS)
    it.raw["io_idle"] = d2
    if d2 is None or merged_timeline(d2.get("timeline")) != IO2_TIMELINE:
        it.info("提示：任务在 IO 期间而没有其他就绪任务时，应记 IDLE（第二个用例与预期不同，不单独扣分）")
    it.suggest = 1.0 if not it.problems else 0.5 if io_right else 0.0
    it.suggest_note = "全部正确 1；支持 bursts 但等待算错 0.5"
    a = rows.get("A", {})
    it.info(f"A=[CPU2,IO3,CPU2]：等待 {a.get('waiting')}，CPU {a.get('cpu_time')}，IO {a.get('io_time')}，周转 {a.get('turnaround')}")


PLAN = {
    "memory": [("a1", "高 RSS 进程列表 list_top_processes", 1.5, m_a1),
               ("a2", "进程内存与映射 get_process_memory", 2.0, m_a2),
               ("a3", "区间采样与缺页 sample_process_memory", 1.5, m_a3),
               ("b1", "页面置换 FIFO/LRU/CLOCK/OPT", 3.0, m_b1),
               ("b2", "引用模式分析 analyze_memory_patterns", 1.0, m_b2)],
    "filesystem": [("a1", "容量与 inode get_filesystem_info", 1.5, f_a1),
                   ("a2", "文件分布 analyze_file_distribution", 2.0, f_a2),
                   ("a3", "访问事件 trace_file_access", 1.5, f_a3),
                   ("b1", "三种分配与释放 simulate_disk_allocation", 2.0, f_b1),
                   ("b2", "失败回滚与错误记录", 1.0, f_b2),
                   ("b3", "空间成本指标", 1.0, f_b3)],
    "process": [("a1", "进程树 get_process_tree", 1.0, p_a1),
                ("a2", "上下文切换 monitor_context_switches", 1.5, p_a2),
                ("a3", "CPU 时间比例 analyze_scheduling", 1.5, p_a3),
                ("a4", "调度统计 get_process_schedstat", 1.0, p_a4),
                ("b1", "调度 FCFS/SJF/RR", 2.5, p_b1),
                ("b2", "到达边界与入队次序", 0.5, p_b2),
                ("b3", "CPU/IO 交替与守恒", 1.0, p_b3)],
}


# ---------------------------------------------------------------------------
# 已提供的检查器与测试（子进程运行，不影响本脚本）
# ---------------------------------------------------------------------------
def target_environment():
    text = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else ""
    fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    ident, version = fields.get("ID", "").strip('"'), fields.get("VERSION_ID", "").strip('"')
    return ident == "openEuler" and version == "24.03", f"{ident or platform.system()} {version}".strip()


def run_validate(code_dir, on_target):
    out = code_dir / "evidence" / "live" / "ta-validate-all.json"
    cmd = [sys.executable, "validate_lab.py", "--stage", "all", "--output", str(out)]
    if on_target:
        cmd += ["--require-openeuler", "--require-version", "24.03"]
    try:
        done = subprocess.run(cmd, cwd=code_dir, capture_output=True, text=True, timeout=120)
        lines = [x for x in done.stdout.splitlines() if x.strip().startswith("{")]
        summary = json.loads(lines[-1]) if lines else {}
        return f"{summary.get('status', '无结果')}（通过 {summary.get('passed', '?')} 次调用；待实现 {summary.get('pending') or '无'}）"
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        return f"未能运行：{type(exc).__name__}"


def run_unittest(code_dir, module):
    try:
        done = subprocess.run([sys.executable, "-m", "unittest", module, "-v"], cwd=code_dir, capture_output=True, text=True, timeout=120)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"error": type(exc).__name__, "lines": []}
    tests = []
    for line in (done.stderr + done.stdout).splitlines():
        if " ... " not in line:
            continue
        head, _, tail = line.partition(" ... ")
        tail = tail.strip()
        state = "跳过" if tail.startswith("skipped") else "通过" if tail == "ok" else "失败" if tail in ("FAIL", "ERROR") else tail[:20]
        tests.append((head.split(" (")[0].strip(), state))
    return {"ok": sum(s == "通过" for _, s in tests), "skipped": sum(s == "跳过" for _, s in tests),
            "failed": sum(s == "失败" for _, s in tests), "lines": [f"{name}：{state}" for name, state in tests]}


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def fmt_score(x):
    return "—" if x is None else f"{x:g}"


def print_module(module, items):
    print(f"\n【{MODULE_NAMES[module]}】")
    total, full, pending = 0.0, 0.0, False
    for it in items:
        score, note = it.suggested()
        full += it.full
        if score is None:
            pending = True
        else:
            total += score
        print(f"  {it.code} {it.title}：{it.status}　建议 {fmt_score(score)}/{it.full:g}" + (f"（{note}）" if note else ""))
        for p in it.problems:
            print(f"       ✗ {p}")
        for i in it.infos:
            print(f"       · {i}")
    tail = "，另有需手工核对的子项" if pending else ""
    print(f"  ——a、b 组建议小计 {total:g}/{full:g}{tail}；c1 c2 c3 d1 d2（共 6 分）由助教现场判定")
    return total


def print_copy_line(results):
    print("\n抄到记录表的建议分（助教可调整）：")
    for module, items in results.items():
        cells = " ".join(f"{it.code}={fmt_score(it.suggested()[0])}" for it in items)
        print(f"  {MODULE_NAMES[module]}：{cells}")


def do_c3(S, module):
    print(f"== 现场改参（{MODULE_NAMES[module]}）：请先让学生说出预测，再看下面的结果 ==")
    if module == "memory":
        print(f"引用串 {C3_PAGES}，页框 3 改为 4")
        for alg in ["FIFO", "LRU"]:
            got = []
            for frames in (3, 4):
                v, err = run_tool(S.server.simulate_page_fault, alg, frames, C3_PAGES, 42)
                got.append(v["data"].get("faults") if v and v.get("ok") else f"失败({err or (v or {}).get('error')})")
            print(f"  {alg}：学生 {got[0]} → {got[1]} 次缺页；预期 {C3_FAULTS[(alg, 3)]} → {C3_FAULTS[(alg, 4)]}")
        print("  要点：FIFO 页框增加缺页反而变多（Belady 异常）；LRU 不会出现。")
    elif module == "filesystem":
        print("默认操作序列（建 A8、B5、C6，删 B，建 D7），连续分配，24 块改为 32 块")
        for blocks in (24, 32):
            v, err = run_tool(S.server.simulate_disk_allocation, "contiguous", blocks, None, 4096)
            if v and v.get("ok"):
                last = v["data"]["log"][-1]
                print(f"  {blocks} 块：学生 建 D7 {'成功' if last.get('success') else '失败'}，剩余 {last.get('free_blocks')} 块；"
                      f"预期 {'成功' if C3_DISK[blocks]['last_success'] else '失败'}，剩余 {C3_DISK[blocks]['free']} 块")
            else:
                print(f"  {blocks} 块：调用失败 {err or (v or {}).get('error')}")
        print("  要点：24 块时空闲 10 块但分成两段各 5 块；32 块时尾部有足够长的连续空洞。")
    else:
        print(f"作业 {[(j['id'], j['arrival'], j['burst']) for j in C3_JOBS]}，RR 时间片 2 改为 3")
        for q in (2, 3):
            d, why, _ = sched_case(S, "RR", q, C3_JOBS)
            if d is None:
                print(f"  q={q}：调用失败 {why}")
                continue
            tl = merged_timeline(d.get("timeline"))
            mark = "一致" if tl == C3_RR[q]["timeline"] else "与预期不同"
            print(f"  q={q}：学生 {fmt_timeline(tl)}，平均等待 {d.get('mean_waiting'):.2f}、响应 {d.get('mean_response'):.2f}；"
                  f"预期平均等待 {C3_RR[q]['wait']:.2f}、响应 {C3_RR[q]['resp']:.2f}（时间线{mark}）")
        print("  要点：时间片变大后平均等待和响应都变差，越来越接近 FCFS；并非时间片越大越好。")


def do_custom(S, args):
    if args.pages:
        pages = [int(x) for x in args.pages.split(",")]
        print(f"== 自定义引用串 {pages}，页框 {args.frames}（只显示学生结果，预期值见验收手册题库）==")
        for alg in ["FIFO", "LRU", "CLOCK", "OPT"]:
            v, err = run_tool(S.server.simulate_page_fault, alg, args.frames, pages, 42)
            if v and v.get("ok"):
                steps = " ".join(f"{s['page']}{'·' if s['hit'] else '×'}" for s in v["data"]["log"])
                print(f"  {alg}：缺页 {v['data']['faults']}　逐步（×缺页 ·命中）：{steps}")
            else:
                print(f"  {alg}：{err or (v or {}).get('error')}")
    if args.jobs:
        jobs = []
        for part in args.jobs.split(","):
            ident, arrival, burst = part.split(":")
            jobs.append({"id": ident, "arrival": int(arrival), "burst": int(burst)})
        print(f"== 自定义作业表 {args.jobs}，时间片 {args.quantum}（只显示学生结果）==")
        for alg in ["FCFS", "SJF", "RR"]:
            d, why, _ = sched_case(S, alg, args.quantum, jobs)
            if d is None:
                print(f"  {alg}：{why}")
            else:
                print(f"  {alg}：{fmt_timeline(merged_timeline(d.get('timeline')))}　平均等待 {d.get('mean_waiting'):.2f}　平均响应 {d.get('mean_response'):.2f}")
    if args.blocks:
        print(f"== 默认操作序列，{args.blocks} 块（只显示学生结果）==")
        for strategy in ["contiguous", "linked", "indexed"]:
            v, err = run_tool(S.server.simulate_disk_allocation, strategy, args.blocks, None, 4096)
            if v and v.get("ok"):
                log = v["data"]["log"]
                marks = "".join("成" if s.get("success") else "败" for s in log)
                last = log[-1]
                print(f"  {strategy}：各步 {marks}　剩余 {last.get('free_blocks')} 块　最大连续空洞 {last.get('largest_free_run')}　元数据 {last.get('metadata_bytes')} 字节")
            else:
                print(f"  {strategy}：{err or (v or {}).get('error')}")


def main():
    ap = argparse.ArgumentParser(description="任务二助教自动核对（a、b 组）")
    ap.add_argument("--code-dir", default=".", help="学生工程目录（含 server.py），默认当前目录")
    ap.add_argument("--set", dest="bank", choices=sorted(BANK), default="A", help="题库组，在学生之间轮换")
    ap.add_argument("--module", choices=["all", *PLAN], default="all")
    ap.add_argument("--c3", choices=list(PLAN), help="现场改参对照：先让学生预测再运行")
    ap.add_argument("--pages", help="自定义引用串，如 1,2,3,1,4")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--jobs", help="自定义作业表，如 A:0:4,B:1:5,C:2:1")
    ap.add_argument("--quantum", type=int, default=2)
    ap.add_argument("--blocks", type=int, help="默认操作序列使用的磁盘块数")
    ap.add_argument("--skip-provided", action="store_true", help="不运行已提供的 validate_lab 和 unittest")
    args = ap.parse_args()

    code_dir = Path(args.code_dir).resolve()
    if not (code_dir / "server.py").exists() or not (code_dir / "students").is_dir():
        sys.exit(f"在 {code_dir} 找不到学生工程（server.py 和 students/）。请进入“代码工程”目录再运行。")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        sys.exit("请用普通实验用户运行，不要用 root。")
    os.chdir(code_dir)
    sys.path.insert(0, str(code_dir))
    os.environ.setdefault("OSLAB_ROOT", str(code_dir / "lab-data"))
    try:
        from prepare_fixtures import prepare
        prepare()
        S = Session(code_dir, args.bank)
    except Exception as exc:
        sys.exit(f"无法载入学生工程：{type(exc).__name__}: {exc}\n请确认已激活 .venv，并且 students/ 下的文件没有语法错误。")

    if args.c3:
        do_c3(S, args.c3)
        return
    if args.pages or args.jobs or args.blocks:
        do_custom(S, args)
        return

    on_target, env_name = target_environment()
    live = code_dir / "evidence" / "live"
    live.mkdir(parents=True, exist_ok=True)
    print(f"== 任务二自动核对 | 题库组 {args.bank} | {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} | 脚本版本 {SCRIPT_VERSION}")
    print(f"== 环境：{env_name}" + ("（目标环境）" if on_target else "（不是 openEuler 24.03：真实观测类结果不能用于正式验收）")
          + f" | 用户 uid={S.uid} | Python {platform.python_version()}")
    provided = {}
    if not args.skip_provided:
        provided["validate_all"] = run_validate(code_dir, on_target)
        print(f"== 已提供的分模块检查 validate_lab --stage all：{provided['validate_all']}")
        acc, cus = run_unittest(code_dir, "test_student_acceptance"), run_unittest(code_dir, "test_student_custom")
        provided["acceptance"], provided["custom"] = acc, cus
        print(f"== 公开样例 test_student_acceptance：通过 {acc.get('ok', 0)}，跳过 {acc.get('skipped', 0)}，失败 {acc.get('failed', 0)}（应为通过 5）")
        print(f"== 本人测试 test_student_custom：通过 {cus.get('ok', 0)}，跳过 {cus.get('skipped', 0)}，失败 {cus.get('failed', 0)}（c2：每模块至少 1 项通过且不是跳过）")
        for line in cus.get("lines", []):
            print(f"       {line}")

    modules = list(PLAN) if args.module == "all" else [args.module]
    results = {}
    started = time.monotonic()
    for module in modules:
        items = []
        for code, title, full, fn in PLAN[module]:
            item = Item(module, code, title, full)
            fn(S, item)
            items.append(item)
        results[module] = items
        print_module(module, items)
    print_copy_line(results)
    print(f"\n用时 {time.monotonic() - started:.0f} 秒。现场改参：python {Path(sys.argv[0]).name} --c3 memory（或 filesystem、process）")
    print("提醒：通过只说明可观察的运行结果正确；能否讲清实现和边界，要靠 d 组的讲解和提问。")

    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((code_dir / "students").glob("*.py"))}
    report = {
        "script_version": SCRIPT_VERSION, "bank": args.bank, "time": datetime.now().astimezone().isoformat(),
        "environment": env_name, "on_target": on_target, "uid": S.uid, "students_sha256_16": hashes, "provided": provided,
        "items": [{"module": m, "code": it.code, "title": it.title, "full": it.full, "status": it.status,
                   "suggest": it.suggested()[0], "problems": it.problems, "infos": it.infos, "raw": it.raw}
                  for m, items in results.items() for it in items],
    }
    out = live / f"ta-task2-{args.bank}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"详细结果已写入 {out.relative_to(code_dir)}")


if __name__ == "__main__":
    main()
