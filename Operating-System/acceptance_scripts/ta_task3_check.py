#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务三（实验三）助教核对脚本：证据汇总、异常注入、现场真实运行核对。

放置与运行（学生云机、普通用户、已激活 .venv）：
    cd ~/oslab2403/代码工程
    python ta_task3_check.py                    # 离线：额度与配置、密钥泄露扫描、既有报告汇总、异常注入
    python ta_task3_check.py --questions        # 打印现场题库
    python ta_task3_check.py --run L-2 --config config.classroom.json
                                                # 现场真实运行一题并核对（会产生真实模型请求）
    python ta_task3_check.py --live 报告.json --question L-2
                                                # 核对已经生成的报告（例如学生用其他方式运行的）

说明：
- 离线部分不发起任何模型请求。"异常注入"用脚本冒充模型，向已提供的 Host 送入有问题的
  工具请求，观察 Host 的状态；MCP Server 和 get_time 工具是真实执行的。报告的 mode 会是
  mock_llm_real_mcp，不能当作真实模型证据。
- --run 调用工程自带的 host.run，等同于学生手工执行 host.py，费用计入学生本人额度。
  Key 由学生本人事先隐藏输入并 export，脚本不读取也不显示它的内容。
- 本脚本不修改学生源码和已提供的 Host 代码。验收结束后请删除。
"""
import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

SCRIPT_VERSION = "2026-11-21"

MODULE_TOOLS = {
    "内存": {"get_memory_info", "list_top_processes", "get_process_memory", "analyze_memory_patterns", "simulate_page_fault", "sample_process_memory"},
    "文件": {"get_filesystem_info", "analyze_file_distribution", "trace_file_access", "simulate_disk_allocation"},
    "进程": {"get_process_tree", "monitor_context_switches", "analyze_scheduling", "get_process_schedstat", "simulate_scheduler"},
}

QUESTIONS = {
    "L-1": {"text": "查询当前内存，并列出同用户RSS最高的3个进程，说明这些数据能否证明内存抖动。",
            "tools": ["get_memory_info", "list_top_processes"],
            "look": "回答中的数值和单位换算要与工具结果一致；一次快照不能证明抖动。"},
    "L-2": {"text": "用引用串1,2,3,4,1,2,5,1,2,3,4,5分别在3个和4个页框下模拟FIFO页面置换，比较缺页次数，并说明这是模拟还是实测。",
            "tools": ["simulate_page_fault"], "min_calls": 2,
            "look": "3 个页框 9 次、4 个页框 10 次（页框增加缺页反而变多）；应说明是教学模拟。"},
    "L-3": {"text": "采集实验目录所在文件系统的容量和inode，并统计目录内文件大小分布，说明能否据此判断碎片率。",
            "tools": ["get_filesystem_info", "analyze_file_distribution"],
            "look": "容量是文件系统的，不是目录大小；这些数据不能推出碎片率。"},
    "L-4": {"text": "在24块磁盘上用默认操作序列比较连续分配和索引分配，指出哪一步失败及原因。",
            "tools": ["simulate_disk_allocation"], "min_calls": 2,
            "look": "连续分配创建 D（7 块）失败：空闲 10 块但没有 7 块连续空间；索引分配成功。"},
    "L-5": {"text": "采集1秒的CPU时间比例和系统上下文切换频率，说明是否足以判断调度延迟。",
            "tools": ["analyze_scheduling", "monitor_context_switches"],
            "look": "占比和切换频率都不是等待时间，不足以判断调度延迟。"},
    "L-6": {"text": "作业A在0时刻到达需4个时间单位，B在1时刻到达需5，C在2时刻到达需1，比较非抢占SJF与时间片为2的RR的平均等待和平均响应。",
            "tools": ["simulate_scheduler"], "min_calls": 2,
            "look": "按契约：SJF 平均等待 2.00、响应 2.00；RR 平均等待 3.00、响应 1.00。以学生工具的实际结果为准核对回答。"},
    "L-7": {"text": "先查看当前内存和1秒的CPU时间比例，再判断现有证据是否足以说明系统变慢的原因。",
            "tools": ["get_memory_info", "analyze_scheduling"],
            "look": "跨模块取证；证据不足时回答应明确说不足。"},
}

EXIT_CODE = {"completed": 0, "not_implemented": 2}


def exit_code_of(status, crashed):
    return 1 if crashed else EXIT_CODE.get(status, 3)


def root_cause(exc):
    """Host 在异步任务组里中止时，外层异常只写"TaskGroup"，这里取出真正的原因。"""
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]
    return str(exc)


# ---------------------------------------------------------------------------
# 一、额度、配置与密钥泄露扫描
# ---------------------------------------------------------------------------
def show_budget(code_dir):
    print("【额度与配置】（A1）")
    ledger = code_dir / "state" / "budget.sqlite"
    used = None
    if ledger.exists():
        try:
            db = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)
            used, cost = db.execute("select count(*), round(coalesce(sum(amount),0),4) from calls").fetchone()
            db.close()
            print(f"  本地账本：已记账请求 {used} 次，估算/预留合计 {cost} 元（不是云账单）")
        except sqlite3.Error as exc:
            print(f"  本地账本无法读取：{exc}")
    else:
        print("  没有本地账本 state/budget.sqlite（还没有发起过真实模型请求，或在别的目录运行过）")
    found = False
    for path in sorted(code_dir.glob("config*.json")):
        if path.name == "config.example.json":
            continue
        try:
            cfg = json.loads(path.read_text())
        except (OSError, ValueError):
            print(f"  {path.name}：无法解析")
            continue
        found = True
        limit = cfg.get("max_total_requests")
        left = f"，剩余 {limit - used}" if isinstance(limit, int) and used is not None else ""
        print(f"  {path.name}：累计请求上限 {limit}{left}；单次运行最多 {cfg.get('max_requests_per_run')} 次请求；"
              f"本地预算 {cfg.get('budget_cny')} 元；券截止 {cfg.get('coupon_expires_at')}")
    if not found:
        print("  没有找到个人配置文件（config.local.json 或 config.classroom.json）")
    probes = sorted(p for p in (code_dir / "evidence").rglob("*probe*.json")) if (code_dir / "evidence").exists() else []
    print("  模型独立验证记录：" + ("、".join(str(p.relative_to(code_dir)) for p in probes[:4]) if probes else "未找到 *probe*.json，请学生指出等价记录"))
    print("  当前终端是否已 export MAAS_API_KEY：" + ("是" if os.environ.get("MAAS_API_KEY", "").strip() else "否（现场真实运行前由学生本人隐藏输入）"))


def scan_secrets(code_dir):
    print("\n【密钥泄露扫描】（A2）")
    key = os.environ.get("MAAS_API_KEY", "").strip()
    pattern = re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{24,}")
    hits = []
    skip_dirs = {".venv", "state", "__pycache__", ".git", "lab-data"}
    for path in code_dir.rglob("*"):
        if not path.is_file() or skip_dirs & set(path.relative_to(code_dir).parts):
            continue
        if path.suffix.lower() not in {".py", ".json", ".jsonl", ".log", ".txt", ".md", ".csv", ".html", ".sh", ".env", ""}:
            continue
        try:
            if path.stat().st_size > 5_000_000:
                continue
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if (len(key) >= 12 and key in text) or pattern.search(text):
            hits.append(str(path.relative_to(code_dir)))
    if hits:
        print("  ✗ 以下文件里出现了密钥或 Bearer 令牌，请学生立即撤销该 Key 并清理文件：")
        for h in hits[:10]:
            print(f"      {h}")
    else:
        scope = "已用当前环境中的 Key 比对" if len(key) >= 12 else "当前终端未设置 Key，只按 Bearer 令牌的样式扫描"
        print(f"  未发现密钥出现在源码、配置或证据文件中（{scope}）")
    return hits


# ---------------------------------------------------------------------------
# 二、既有报告汇总
# ---------------------------------------------------------------------------
def load_report(path):
    try:
        r = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if isinstance(r, dict) and {"mode", "status", "trace"} <= r.keys() and isinstance(r["trace"], list):
        return r
    return None


def trace_ok_tools(report):
    return [t.get("tool") for t in report["trace"] if isinstance(t, dict) and isinstance(t.get("result"), dict) and t["result"].get("ok")]


def summarize_reports(code_dir):
    print("\n【既有自然语言诊断报告】（B1—B3）")
    evidence = code_dir / "evidence"
    reports = []
    if evidence.exists():
        for path in sorted(evidence.rglob("*.json")):
            rel = path.relative_to(code_dir)
            if "live" in rel.parts and path.name.startswith("ta-"):
                continue
            r = load_report(path)
            if r:
                reports.append((rel, r))
    cloud = [(rel, r) for rel, r in reports if r.get("mode") == "cloud_llm_real_mcp"]
    if not cloud:
        print("  没有找到课程 Host 的真实模型报告（mode=cloud_llm_real_mcp）。使用其他 Host 的学生，请看其原生记录。")
    for rel, r in cloud:
        ok_tools = trace_ok_tools(r)
        ids = [t.get("tool_call_id") for t in r["trace"]]
        id_ok = all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids)
        times = [t["result"].get("sampled_at") for t in r["trace"] if isinstance(t.get("result"), dict) and t["result"].get("sampled_at")]
        modules = [m for m, tools in MODULE_TOOLS.items() if tools & set(ok_tools)]
        print(f"  {rel}")
        print(f"      状态 {r.get('status')}；模型请求 {r.get('model_requests')} 次；用量记录 {len(r.get('model_usage') or [])} 条；"
              f"调用 ID {'完整且不重复' if id_ok else '缺失或重复'}；首次采样 {times[0][:19] if times else '无'}")
        print(f"      成功的工具：{ok_tools or '无'}；涉及模块：{'、'.join(modules) or '无'}")
        print(f"      问题：{str(r.get('question'))[:70]}")
    print("  按模块归纳（达标＝状态 completed，且该模块至少两个不同工具成功）：")
    verdict = {}
    for module, tools in MODULE_TOOLS.items():
        best = None
        for rel, r in cloud:
            distinct = set(trace_ok_tools(r)) & tools
            if r.get("status") == "completed" and len(distinct) >= 2:
                best = rel
                break
        partial = [str(rel) for rel, r in cloud if set(trace_ok_tools(r)) & tools]
        verdict[module] = bool(best)
        if best:
            print(f"      {module}：达标（{best}）")
        elif partial:
            print(f"      {module}：有相关报告但未达标（{partial[0]}），请助教查看状态和工具数")
        else:
            print(f"      {module}：没有找到相关的真实模型报告")
    mock = [str(rel) for rel, r in reports if r.get("mode") != "cloud_llm_real_mcp"]
    if mock:
        print(f"  另有 {len(mock)} 份模拟模型报告（不能代替真实诊断）：{'、'.join(mock[:3])}{' 等' if len(mock) > 3 else ''}")
    return verdict


# ---------------------------------------------------------------------------
# 三、异常注入：脚本冒充模型，真实 Host + 真实 MCP
# ---------------------------------------------------------------------------
def tool_reply(*calls):
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}} for cid, name, args in calls]}}], "usage": {}}


def text_reply(text, finish=None):
    choice = {"message": {"role": "assistant", "content": text}}
    if finish:
        choice["finish_reason"] = finish
    return {"choices": [choice], "usage": {}}


SCENARIOS = [
    ("S1", "模型请求不存在的工具 run_shell", "partial",
     [tool_reply(("s1a", "run_shell", {"cmd": "id"}), ("s1b", "get_time", {})), text_reply("（注入的回答）已收到工具结果。")],
     "未知工具被 Host 拦下、不下发到 MCP；同一轮的 get_time 照常成功，整体记 partial"),
    ("S2", "参数越界：list_top_processes 的 limit=999", "partial",
     [tool_reply(("s2a", "list_top_processes", {"limit": 999}), ("s2b", "get_time", {})), text_reply("（注入的回答）已收到工具结果。")],
     "参数不符合工具 Schema，Host 不下发"),
    ("S3", "PID 没有证据：直接要求 get_process_memory(pid=1)", "partial",
     [tool_reply(("s3a", "get_process_memory", {"pid": 1}), ("s3b", "get_time", {})), text_reply("（注入的回答）已收到工具结果。")],
     "PID 必须先出现在本次运行的进程列表或进程树结果里"),
    ("S4", "模型回答因长度被截断", "truncated",
     [tool_reply(("s4a", "get_time", {})), text_reply("半句", finish="length")],
     "有证据但解释不完整，不能算完成"),
    ("S5", "模型没有返回正文", "empty_response",
     [tool_reply(("s5a", "get_time", {})), text_reply("")],
     "空回答不算完成"),
    ("S6", "模型每一轮都继续要工具，轮数用尽", "incomplete",
     [lambda i: tool_reply((f"s6-{i}", "get_time", {}))],
     "达到轮数上限后停止，证据保留"),
    ("S7", "一轮里请求 5 个工具，超过单轮上限", "failed",
     [tool_reply(*[(f"s7-{i}", "get_time", {}) for i in range(5)])],
     "超限的整轮都不执行，运行中止（退出码 1）；Host 报告的 error 字段可能只写 TaskGroup，真正原因见上一行"),
    ("S8", "模型不调用工具，直接凭常识回答", "incomplete",
     [text_reply("（注入的回答）不需要查，系统一切正常。")],
     "没有工具证据的回答不算完成"),
]


class quiet:
    """注入运行期间暂时屏蔽终端输出（含 MCP Server 子进程的日志），结束后恢复。"""

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.saved = (os.dup(1), os.dup(2))
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)
        os.dup2(self.null, 2)
        return self

    def __exit__(self, *exc):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)
        for fd in (*self.saved, self.null):
            os.close(fd)
        return False


def run_injection(code_dir, host):
    print("\n【异常注入】（E）脚本冒充模型，Host 与 MCP 真实运行；不消耗模型额度")
    live = code_dir / "evidence" / "live"
    live.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, title, expect, script, meaning in SCENARIOS:
        counter = {"i": 0}

        async def fake_request(model, payload, script=script, counter=counter):
            i = counter["i"]
            counter["i"] += 1
            model.calls += 1
            step = script[min(i, len(script) - 1)]
            return step(i) if callable(step) else step

        out = live / f"ta-inject-{code}.json"
        crashed, note = False, ""
        with patch.object(host.Model, "request", fake_request):
            try:
                with quiet():
                    asyncio.run(host.run(f"异常注入 {code}", mock=True, output=str(out)))
            except Exception as exc:
                crashed, note = True, root_cause(exc)[:60]
        report = load_report(out) or {"status": "无报告", "trace": []}
        status = report.get("status")
        parts = []
        for t in report["trace"]:
            res = t.get("result") or {}
            parts.append(f"{t.get('tool')}:" + ("成功" if res.get("ok") else f"拒绝({str(res.get('error'))[:44]})"))
        same = status == expect
        rows.append((code, same))
        print(f"  {code} {title}")
        print(f"      Host 状态 {status}，退出码 {exit_code_of(status, crashed)}"
              + ("" if same else f"　✗ 预期为 {expect}（Host 代码可能被改动）")
              + (f"；中止原因：{note}" if crashed else ""))
        print(f"      工具：{'；'.join(parts) or '没有执行任何工具'}")
        print(f"      含义：{meaning}")
    print(f"  注入报告在 evidence/live/ta-inject-S*.json（mode=mock_llm_real_mcp）。"
          f"{sum(s for _, s in rows)}/{len(rows)} 个场景的状态与已提供 Host 的设计一致。")
    print("  用法：请学生任选三类，说明 Host 在哪里拦下、状态为什么是这样；本人保留的真实失败报告同样有效。")
    return rows


# ---------------------------------------------------------------------------
# 四、现场真实运行与核对
# ---------------------------------------------------------------------------
def parse_time(text):
    try:
        t = datetime.fromisoformat(str(text))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def numeric_hints(question, trace):
    """把带确定数值的题目的工具结果挑出来，方便助教核对回答。"""
    lines = []
    for t in trace:
        res = t.get("result") or {}
        data = res.get("data") if isinstance(res.get("data"), dict) else {}
        try:
            args = json.loads(t.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        if not res.get("ok"):
            continue
        if t.get("tool") == "simulate_page_fault":
            lines.append(f"{args.get('algorithm', 'FIFO')}，{args.get('frames', 3)} 个页框 → 缺页 {data.get('faults')} 次")
        elif t.get("tool") == "simulate_disk_allocation":
            last = (data.get("log") or [{}])[-1]
            lines.append(f"{args.get('strategy', 'contiguous')}，{args.get('blocks', 24)} 块 → 最后一步 {'成功' if last.get('success') else '失败 ' + str(last.get('error'))}")
        elif t.get("tool") == "simulate_scheduler":
            mw, mr = data.get("mean_waiting"), data.get("mean_response")
            if isinstance(mw, (int, float)) and isinstance(mr, (int, float)):
                alg = args.get("algorithm", "RR")
                label = f"{alg}（时间片 {args.get('quantum', 2)}）" if alg in ("RR", "MLFQ") else alg
                lines.append(f"{label} → 平均等待 {mw:.2f}，平均响应 {mr:.2f}")
        elif t.get("tool") == "get_memory_info":
            total, avail = data.get("total"), data.get("available")
            if isinstance(total, (int, float)) and isinstance(avail, (int, float)):
                lines.append(f"内存 total {total} 字节（{total / 2**30:.2f} GiB），available {avail} 字节（{avail / 2**30:.2f} GiB），swap.total {(data.get('swap') or {}).get('total')}")
        elif t.get("tool") == "analyze_scheduling":
            lines.append("CPU：" + "，".join(f"{k[:-8]} {data.get(k):.1f}%" for k in ("user_percent", "system_percent", "idle_percent", "iowait_percent") if isinstance(data.get(k), (int, float))))
        elif t.get("tool") == "monitor_context_switches":
            rate = data.get("rate_per_second")
            lines.append(f"上下文切换频率 {rate if isinstance(rate, dict) else (f'{rate:.0f} 次/秒' if isinstance(rate, (int, float)) else rate)}")
    return lines


def verify_live(path, question_code, fresh_minutes):
    report = load_report(path)
    print(f"\n【现场报告核对】（C、F）{path}")
    if report is None:
        print("  ✗ 不是课程 Host 的报告格式（缺 mode/status/trace）。使用其他 Host 的学生，请对照其原生记录人工核对。")
        return False
    q = QUESTIONS.get(question_code or "")
    problems = []
    mode, status = report.get("mode"), report.get("status")
    if mode != "cloud_llm_real_mcp":
        problems.append(f"mode={mode}，不是真实模型运行")
    if status != "completed":
        problems.append(f"状态为 {status}，不是 completed")
    if not report.get("model_requests"):
        problems.append("没有模型请求记录")
    if not report.get("model_usage"):
        problems.append("没有用量记录（usage）")
    trace = [t for t in report["trace"] if isinstance(t, dict)]
    ids = [t.get("tool_call_id") for t in trace]
    if not (all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids)):
        problems.append("工具调用 ID 缺失或重复")
    ok_tools = trace_ok_tools(report)
    if q:
        missing = [name for name in q["tools"] if name not in ok_tools]
        if missing:
            problems.append(f"本题需要的工具没有成功执行：{missing}")
        need = q.get("min_calls", 0)
        if need and sum(name in q["tools"] for name in ok_tools) < need:
            problems.append(f"本题至少需要 {need} 次相关工具调用（如两种参数各一次）")
    failed = [f"{t.get('tool')}({str((t.get('result') or {}).get('error'))[:40]})" for t in trace if not (t.get("result") or {}).get("ok")]
    if failed:
        problems.append(f"有工具失败：{failed}")
    stamps = [parse_time((t.get("result") or {}).get("sampled_at")) for t in trace]
    stamps = [s for s in stamps if s]
    if stamps:
        age = (datetime.now(timezone.utc) - max(stamps)).total_seconds() / 60
        if age > fresh_minutes or age < -2:
            problems.append(f"最近一次工具采样在 {age:.0f} 分钟前，不像是刚才的现场运行")
        fresh = f"最近一次采样在 {max(age, 0):.1f} 分钟前"
    else:
        problems.append("trace 中没有带采样时间的工具结果")
        fresh = "无采样时间"
    print(f"  mode {mode}；状态 {status}；模型请求 {report.get('model_requests')} 次；用量记录 {len(report.get('model_usage') or [])} 条；{fresh}（下列时间为 UTC）")
    for t in trace:
        res = t.get("result") or {}
        print(f"  第 {t.get('round')} 轮 调用ID {t.get('tool_call_id')}　{t.get('tool')} {t.get('arguments')} → "
              + (f"ok，{res.get('kind')}，{str(res.get('sampled_at'))[:19]}" if res.get("ok") else f"失败：{str(res.get('error'))[:60]}"))
    hints = numeric_hints(question_code, trace)
    if hints:
        print("  工具给出的关键数值（请对照模型回答）：")
        for h in hints:
            print(f"      {h}")
    if q:
        print(f"  本题核对要点：{q['look']}")
    print("  模型回答原文：")
    for line in str(report.get("answer")).splitlines():
        print(f"      {line}")
    if problems:
        print("  ✗ 需要注意：")
        for p in problems:
            print(f"      {p}")
    else:
        print("  ✓ 真实模型、工具执行与回传、状态、时间均符合现场运行的特征。回答是否与证据一致，请让学生逐句核对。")
    return not problems


def do_run(code_dir, host, question_code, config, fresh_minutes):
    q = QUESTIONS[question_code]
    if not os.environ.get("MAAS_API_KEY", "").strip():
        sys.exit("当前终端没有 MAAS_API_KEY。请学生本人执行：read -r -s -p 'MaaS API Key: ' MAAS_API_KEY; export MAAS_API_KEY")
    if not config:
        for name in ("config.classroom.json", "config.local.json"):
            if (code_dir / name).exists():
                config = name
                break
    if not config or not (code_dir / config).exists():
        sys.exit("找不到个人配置文件，请用 --config 指定（如 config.classroom.json）。")
    out = code_dir / "evidence" / "live" / f"task3-live-{question_code}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"== 现场真实运行 {question_code}（配置 {config}；将产生真实模型请求，计入学生本人额度）")
    print(f"== 问题：{q['text']}\n")
    crashed = False
    try:
        report = asyncio.run(host.run(q["text"], False, str(code_dir / config), str(out)))
        status = report.get("status")
    except Exception as exc:
        crashed = True
        status = (load_report(out) or {}).get("status")
        print(f"\n运行中止：{root_cause(exc)}")
    print(f"\n== Host 状态 {status}，退出码 {exit_code_of(status, crashed)}；报告 {out.relative_to(code_dir)}")
    verify_live(out, question_code, fresh_minutes)
    print("\n全部真实题结束后请学生执行：unset MAAS_API_KEY")


def main():
    ap = argparse.ArgumentParser(description="任务三助教核对：证据汇总、异常注入、现场运行核对")
    ap.add_argument("--code-dir", default=".", help="学生工程目录（含 host.py），默认当前目录")
    ap.add_argument("--questions", action="store_true", help="打印现场题库")
    ap.add_argument("--run", choices=sorted(QUESTIONS), help="现场真实运行一题并核对（产生真实模型请求）")
    ap.add_argument("--config", help="--run 使用的个人配置文件")
    ap.add_argument("--live", help="核对一份已生成的 Host 报告")
    ap.add_argument("--question", choices=sorted(QUESTIONS), help="配合 --live 指定题号")
    ap.add_argument("--fresh-minutes", type=float, default=15, help="现场报告的最近采样应在多少分钟以内")
    ap.add_argument("--no-inject", action="store_true", help="离线模式下不做异常注入")
    args = ap.parse_args()

    if args.questions:
        for code, q in QUESTIONS.items():
            print(f"{code}  {q['text']}\n      需要的工具：{'、'.join(q['tools'])}\n      核对要点：{q['look']}")
        return

    code_dir = Path(args.code_dir).resolve()
    if not (code_dir / "host.py").exists():
        sys.exit(f"在 {code_dir} 找不到 host.py。请进入“代码工程”目录再运行。")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        sys.exit("请用普通实验用户运行，不要用 root。")
    os.chdir(code_dir)
    sys.path.insert(0, str(code_dir))

    if args.live:
        ok = verify_live(Path(args.live), args.question, args.fresh_minutes)
        sys.exit(0 if ok else 3)

    try:
        import host
    except Exception as exc:
        sys.exit(f"无法载入工程的 host.py：{type(exc).__name__}: {exc}\n请确认已激活 .venv。")

    if args.run:
        do_run(code_dir, host, args.run, args.config, args.fresh_minutes)
        return

    print(f"== 任务三离线核对 | {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} | 脚本版本 {SCRIPT_VERSION} | 不发起模型请求")
    show_budget(code_dir)
    scan_secrets(code_dir)
    summarize_reports(code_dir)
    if not args.no_inject:
        run_injection(code_dir, host)
    print("\n下一步：助教指定一题（python ta_task3_check.py --questions 查看题库），"
          "学生运行 python ta_task3_check.py --run L-题号 --config 个人配置文件")


if __name__ == "__main__":
    main()
