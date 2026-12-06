"""学生算法实现区：只提供契约、输入样例和约束，不含完整算法答案。"""

from lab_common import integer, StudentTaskPending
from collections import deque

import math

REFERENCE = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2]

JOBS = [
    dict(id="A", arrival=0, burst=5),
    dict(id="B", arrival=1, burst=3),
    dict(id="C", arrival=2, burst=1),
]
DISK_OPS = [
    ("create", "A", 8),
    ("create", "B", 5),
    ("create", "C", 6),
    ("delete", "B", 0),
    ("create", "D", 7),
]


def replace_fifo(pages: list, frames: int) -> dict:
    slots = deque()
    log = []
    faults = 0
    for step, page in enumerate(pages, 1):
        if page in slots:
            hit = True
            evicted = None
        else:
            hit = False
            evicted = None
            faults += 1
            if len(slots) == frames:
                evicted = slots.popleft()

            slots.append(page)

        log.append(
            {
                "step": step,
                "page": page,
                "hit": hit,
                "evicted": evicted,
                "frames": list(slots),
            }
        )

    return {
        "frame_count": frames,
        "faults": faults,
        "fault_rate": faults / len(pages),
        "log": log,
    }


def replace_lru(pages: list, frames: int) -> dict:
    slots = deque()
    log = []
    faults = 0
    for step, page in enumerate(pages, 1):
        if page in slots:
            hit = True
            evicted = None
            slots.remove(page)
            slots.append(page)
        else:
            hit = False
            evicted = None
            faults += 1
            if len(slots) == frames:
                evicted = slots.popleft()

            slots.append(page)

        log.append(
            {
                "step": step,
                "page": page,
                "hit": hit,
                "evicted": evicted,
                "frames": list(slots),
            }
        )

    return {
        "frame_count": frames,
        "faults": faults,
        "fault_rate": faults / len(pages),
        "log": log,
    }


def replace_opt(pages: list, frames: int) -> dict:
    slots = []
    faults = 0
    log = []

    for step, page in enumerate(pages, 1):
        if page in slots:
            hit = True
            evicted = None
        else:
            hit = False
            evicted = None
            faults += 1

            if len(slots) == frames:
                future = pages[step:]
                furthest_distance = -1
                furthest = slots[0]
                for p in slots:
                    try:
                        distance = future.index(p)
                    except ValueError:
                        distance = float("inf")

                    if distance > furthest_distance:
                        furthest_distance = distance
                        furthest = p

                    if furthest_distance == float("inf"):
                        break

                slots.remove(furthest)
                evicted = furthest

            slots.append(page)

        log.append(
            {
                "step": step,
                "page": page,
                "hit": hit,
                "evicted": evicted,
                "frames": list(slots),
            }
        )

    return {
        "frame_count": frames,
        "faults": faults,
        "fault_rate": faults / len(pages),
        "log": log,
    }


def replace_clock(pages: list, frames: int) -> dict:

    slots = []
    faults = 0
    log = []
    ref_bits = [0] * frames
    hand = 0

    for step, page in enumerate(pages, 1):
        try:
            idx = slots.index(page)
            hit = True
            evicted = None
            cleared_slots = []
            ref_bits[idx] = 1

        except ValueError:
            hit = False
            faults += 1
            cleared_slots = []

            if len(slots) == frames:
                while ref_bits[hand] == 1:
                    ref_bits[hand] = 0
                    cleared_slots.append(hand)
                    hand = (hand + 1) % frames

                evicted = slots[hand]
                slots[hand] = page
                ref_bits[hand] = 1
                hand = (hand + 1) % frames
            else:
                evicted = None
                slots.append(page)
                ref_bits[len(slots) - 1] = 1
                hand = (hand + 1) % frames

        log.append(
            {
                "step": step,
                "page": page,
                "hit": hit,
                "evicted": evicted,
                "frames": list(slots),
                "reference_bits": list(ref_bits),
                "hand": hand,
                "cleared_slots": cleared_slots,
            }
        )

    return {
        "frame_count": frames,
        "faults": faults,
        "fault_rate": faults / len(pages),
        "log": log,
    }


VALID_ALGORITHM = {
    "FIFO": replace_fifo,
    "LRU": replace_lru,
    "CLOCK": replace_clock,
    "OPT": replace_opt,
    "RANDOM": None,
    "SECOND_CHANCE": None,
    "HYBRID": None,
}


def page_replace(pages, frames=3, algorithm="FIFO", seed=42) -> dict:
    """【TODO A1】页面置换教学模拟，纯函数，不读真实内存、不改内核。

    基础FIFO/LRU/CLOCK/OPT；进阶RANDOM/SECOND_CHANCE/HYBRID按课程要求实现。
    若暂未实现某策略，必须继续抛StudentTaskPending，勿假借其他算法的结果。
    输入1..128页号(0..4095)，frames=1..16；bool不可作为整数；固定seed。
    输出至少：algorithm、selected_algorithm、seed、frame_count、faults、fault_rate、
    log、assumptions。log每步含step(从1)、page、hit、evicted(无则None)、frames。
    CLOCK/SECOND_CHANCE另保留reference_bits、hand、cleared_slots以支持推演。
    空闲页框先填充，命中不增加faults；fault_rate=缺页次数/引用长度。
    边界：单页框、全重复、淘汰页号0、同优先级、非法算法、局部随机源。
    OPT可预知未来，须说明假设；HYBRID启发式自行定义规则，不能宣称总更优。
    提示：先手算短序列并保存逐步状态，再写策略；不要只返回一个缺页总数。
    """
    integer(frames, 1, 16, "frames")
    integer(seed, 0, 2**32 - 1, "seed")
    # TODO：输入校验、策略状态与每次引用的轨迹。可分阶段完成各算法。

    if not isinstance(pages, (list, tuple)) or not 1 <= len(pages) <= 128:
        raise ValueError(
            "pages must be a list or tuple with a length between 1 and 128 inclusive"
        )

    if algorithm not in VALID_ALGORITHM:
        raise ValueError("unsupported algorithm")
    else:
        if not VALID_ALGORITHM[algorithm]:
            raise StudentTaskPending(
                "A1", f"students/algorithms.py:page_replace:{algorithm}"
            )

    pages = [integer(page, 0, 4095, "page") for page in pages]

    result = VALID_ALGORITHM[algorithm](pages, frames)

    # prepare return
    assumptions = ["pure simulation"]
    if algorithm == "OPT":
        assumptions.append("OPT uses future knowledge")

    result["algorithm"] = algorithm
    result["selected_algorithm"] = algorithm
    result["seed"] = seed
    result["assumptions"] = assumptions

    return result


def scheduler(jobs, algorithm="RR", quantum=2, boost_interval=20) -> dict:
    """【TODO A2】单CPU离散tick调度：FCFS/SJF/RR基础，MLFQ进阶。

    jobs为1..12字典，每项id(唯一、1..12字符、禁用IDLE)、arrival(0..50)、
    burst或bursts二选一。bursts是奇数长度1..9的CPU/IO交替列表，每项1..30，
    每任务总量<=90。priority(0/1/2)为MLFQ初始级，默认0。
    SJF在已到达就绪任务中选下一段CPU最短，采用非抢占；不能先运行未来任务。
    RR边界先处理新到达/IO完成，再放回时间片用尽任务；保留稳定输入顺序。
    MLFQ进阶规则：q/2q/4q三级、耗尽配额降级、高优先级抢占、周期提升，
    boost_interval=0关闭提升；IO返回配额规则须明确，与自己的报告保持一致。
    输出algorithm、timeline([{id,start,end}])、jobs逐任务指标、events、
    mean_waiting、mean_response、mean_turnaround、cpu_utilization、assumptions。
    每任务含completion/turnaround/waiting/response/cpu_time/io_time/max_ready_wait。
    响应=首次运行-到达；周转=完成-到达；等待不含IO；周转=等待+CPU+IO。
    无就绪任务记录IDLE；固定模拟上限避免无限循环。只比较有限输入，不证明无饥饿。
    """
    integer(quantum, 1, 10, "quantum")
    integer(boost_interval, 0, 100, "boost_interval")
    # TODO：校验输入，维护pending/ready/running/blocked/done，生成轨迹和指标。
    raise StudentTaskPending("A2", "students/algorithms.py:scheduler")


def normalize_ops(ops_raw) -> list[dict]:
    normalized = []
    for item in ops_raw:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            action, name, count = item[0], item[1], item[2]
            op = {"action": action, "name": name}
            if action == "create":
                op["blocks"] = count
        elif isinstance(item, dict):
            op = dict(item)
        else:
            raise ValueError("invalid operation format")

        action = op.get("action")
        name = op.get("name")
        if action not in {"create", "delete"} or not isinstance(name, str) or not name:
            raise ValueError("invalid action or name")
        if action == "create":
            has_b, has_s = "blocks" in op, "size_bytes" in op
            if has_b == has_s:  # both present OR both missing
                raise ValueError("create requires exactly one of blocks or size_bytes")
            key = "blocks" if has_b else "size_bytes"
            integer(op[key], 1, 10**9, key)
        normalized.append(op)
    return normalized


def pick_block(
    strategy: str, disk: list, data_blocks: int, block_size: int
) -> tuple[list, int | None, str | None]:
    """Given strategy, disk, requested number of data blocks, and block size, return ([chosen indices], index block, error)"""
    match strategy:
        case "contiguous":
            curr = 0
            for idx, slot in enumerate(disk):
                if slot == None:
                    curr += 1
                    if curr == data_blocks:
                        return (list(range(idx - data_blocks + 1, idx + 1)), None, None)
                else:
                    curr = 0
            return ([], None, "insufficient contiguous blocks")

        case "linked":
            free = [idx for idx, slot in enumerate(disk) if slot is None]
            if len(free) < data_blocks:
                return ([], None, "insufficient free blocks")
            return (free[:data_blocks], None, None)

        case "indexed":
            if (
                data_blocks > block_size // 8
            ):  # 1 index block can contain up to ground(block_size//8) pointers to data blocks
                return ([], None, "exceeds single-level index capacity")

            free = [idx for idx, slot in enumerate(disk) if slot is None]
            if len(free) < data_blocks + 1:
                return ([], None, "insufficient free blocks")
            return (free[: data_blocks + 1], free[0], None)
        case _:
            raise ValueError("unexpected strategy")


def disk_allocate(
    strategy="contiguous", blocks=24, operations=None, block_size=4096
) -> dict:
    """【TODO A3】抽象磁盘块的连续/链接/单级索引分配，不改真实磁盘。

    operations=None采用DISK_OPS。每项action=create/delete、name；create的blocks与
    size_bytes二选一。blocks表示请求的数据块数量；size_bytes表示准确逻辑字节。
    允许1..128块、1..32操作、block_size=64..65536。链接指针8字节，索引块一块，
    单索引容量为block_size//8。分别记录逻辑字节、元数据和尾块浪费。
    创建失败不得留下部分分配；删除不存在/重复创建需记录错误；块号0有效。
    输出strategy、block_count、block_size_bytes、files、log、assumptions。
    每步log含operation、success、error、map、allocated_this_step、index_block、
    free_blocks、largest_free_run、free_run_fragmentation、logical_bytes、
    internal_waste_bytes、metadata_bytes、allocated_fraction。
    free_run_fragmentation按1-最大空闲连续段/总空闲定义，无空闲时为0，
    必须说明它是模拟指标。选做toy_head_path/distance不能标为SSD延迟。
    提示：先设计空闲块表示和事务式分配，画出同操作序列下三种策略的块图。
    """
    integer(blocks, 1, 128, "blocks")
    integer(block_size, 64, 65536, "block_size")
    # TODO：分配、释放、失败回滚、空间成本与逐步块图。
    ops_raw = DISK_OPS if operations is None else operations

    # normalize ops
    ops = normalize_ops(ops_raw)

    files: dict[str, dict] = {}
    log = []
    disk: list[None | str] = [None] * blocks

    for op in ops:
        success = True
        error = None
        allocated_this_step = []  # idx of slots allocated in this step
        index_block = None  # under the indexed allocation, the idx of index block

        # create
        if op["action"] == "create":
            # if already exist, error
            if op["name"] in files:
                error = f"{op['name']} already exist in disk"
                success = False
            else:
                # calculate metrics
                usable = block_size - 8 if strategy == "linked" else block_size
                if "blocks" in op:
                    data_blocks = op["blocks"]
                    file_logical = data_blocks * block_size
                    file_waste = 0
                else:
                    data_blocks = math.ceil(op["size_bytes"] / usable)
                    file_logical = op["size_bytes"]
                    file_waste = data_blocks * block_size - file_logical

                file_meta = (
                    0
                    if strategy == "contiguous"
                    else 8 * data_blocks if strategy == "linked" else block_size
                )

                # try to allocate blocks
                chosen, index_block, error = pick_block(
                    strategy, disk, data_blocks, block_size
                )

                if error is None:
                    # success, update disk
                    for i in chosen:
                        disk[i] = op["name"]

                    # update files
                    files[op["name"]] = {
                        "blocks": chosen,
                        "index_block": index_block,
                        "logical_bytes": file_logical,
                        "internal_waste_bytes": file_waste,
                        "metadata_bytes": file_meta,
                    }

                    allocated_this_step = chosen
                else:
                    success = False

        # delete:
        else:
            try:
                # remove from files
                file = files.pop(op["name"])
                # update disk
                for i in file["blocks"]:
                    disk[i] = None

            except KeyError:
                success = False
                error = f"{op['name']} does not exist"

        free_blocks = 0
        largest_free_run = 0
        curr = 0
        for slot in disk:
            if slot is None:
                curr += 1
                free_blocks += 1
                largest_free_run = max(largest_free_run, curr)
            else:
                curr = 0

        # append log
        log.append(
            {
                "operation": op,
                "success": success,
                "error": error,
                "map": list(disk),
                "allocated_this_step": allocated_this_step,  # list[int]
                "index_block": index_block,  # int or None
                "free_blocks": free_blocks,
                "largest_free_run": largest_free_run,
                "free_run_fragmentation": (
                    0.0 if free_blocks == 0 else 1.0 - largest_free_run / free_blocks
                ),
                "logical_bytes": sum(f["logical_bytes"] for f in files.values()),
                "internal_waste_bytes": sum(
                    f["internal_waste_bytes"] for f in files.values()
                ),
                "metadata_bytes": sum(f["metadata_bytes"] for f in files.values()),
                "allocated_fraction": (blocks - free_blocks) / blocks,
            }
        )

    # Final return dict:
    return {
        "strategy": strategy,
        "block_count": blocks,
        "block_size_bytes": block_size,
        "files": files,
        "log": log,
        "assumptions": [
            "Pure discrete block-allocation simulation; does not write to real disk.",
            "free_run_fragmentation is a simulation proxy metric, not real filesystem fragmentation.",
            "Linked allocation reserves 8 bytes per block for the next-block pointer; single-level indexed allocation uses 1 index block holding up to block_size // 8 block pointers.",
        ],
    }


if __name__ == "__main__":
    disk = [None, None, "B", "B", None, None, None]
    print(normalize_ops(DISK_OPS))
    print(pick_block("contiguous", disk, 3, 4096))
    print(pick_block("linked", disk, 5, 4096))
    print(pick_block("indexed", disk, 4, 4096))

    import json

    with open(
        "/home/rin/Local/Github/XJTU-Labs/Operating-System/src/students/result.json",
        "w",
    ) as file:
        file.write(
            json.dumps(
                disk_allocate(
                    operations=(
                        [
                            {
                                "action": "create",
                                "name": "A",
                                "size_bytes": 4096 * 12 - 5,
                            },
                            {
                                "action": "create",
                                "name": "B",
                                "size_bytes": 4096 * 12 - 3,
                            },
                            {
                                "action": "delete",
                                "name": "B",
                                "size_bytes": 4096,
                            },
                            {
                                "action": "create",
                                "name": "C",
                                "size_bytes": 1024,
                            },
                        ]
                    )
                ),
                indent=2,
            )
        )
