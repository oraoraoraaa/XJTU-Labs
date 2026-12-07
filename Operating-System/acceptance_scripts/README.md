# 助教脚本说明

两个脚本都在**学生本人的云机**上运行，用来自动核对能核对的验收点。它们只调用学生工程里已有的入口，不改学生源码；脚本里只有题库输入和预期数值，没有任何算法实现。

| 文件 | 用途 | 是否发模型请求 |
|---|---|---|
| `ta_task2_check.py` | 任务二：三个模块的 a、b 两组验收点；现场改参；助教临时指定输入 | 否 |
| `ta_task3_check.py` | 任务三：额度与配置、密钥泄露扫描、既有报告汇总、异常注入；现场真实运行一题并核对 | 只有 `--run` 会发（等同学生自己运行 `host.py`） |
| `manual_commands.md` | 不用脚本时的逐条命令，用于学生对脚本结果有异议时当面复核 | 否 |

## 怎么放到学生云机

学生在自己电脑上执行（脚本文件由助教当场提供；`YOUR_EIP` 是学生自己的公网地址）：

```bash
scp -i ~/.ssh/oslab_course ta_task2_check.py ta_task3_check.py oslab@YOUR_EIP:~/oslab2403/代码工程/
```

然后在云机上（普通用户）：

```bash
cd ~/oslab2403/代码工程
source .venv/bin/activate
```

脚本必须放在工程目录（和 `server.py`、`host.py` 同一层），用 `.venv` 里的 `python` 运行。用 root 运行会被拒绝。

## 任务二

```bash
python ta_task2_check.py --set A          # 候场时运行；题库组 A/B/C/D 在学生之间轮换；云机实测约 8 秒
python ta_task2_check.py --c3 memory      # 验收台：现场改参，先让学生预测再运行（memory / filesystem / process）
python ta_task2_check.py --module process # 学生改了代码后只重查一个模块
python ta_task2_check.py --skip-provided  # 不重复运行教学包自带的 validate_lab 和 unittest
```

助教临时想换输入时（只显示学生的结果，不给预期值）：

```bash
python ta_task2_check.py --pages 3,0,3,1,0,2,3 --frames 2
python ta_task2_check.py --jobs A:0:4,B:1:5,C:2:1 --quantum 3
python ta_task2_check.py --blocks 32
```

脚本做了什么：

- 先运行教学包自带的 `validate_lab.py --stage all`（带 openEuler 24.03 限制）、公开样例测试和学生本人测试，把结论写在开头。
- 再逐项调用学生的工具，和系统实际情况或题库预期值比对。真实观测类的核对包括：和 `psutil`、`statvfs`、`/proc` 交叉比对；在 `lab-data` 里临时放一个 1 字节文件再删掉；监听期间读取、创建、删除文件；启动教学包自带的 `workload.py` 限时负载（休眠型、计算型各一次，3 秒内结束）；启动一个进程名带空格和括号的测试进程。这些临时文件和进程脚本都会自己清理。
- 每个工具调用有 8—12 秒的超时，学生的工具卡住不会拖死脚本。
- 结果打印在终端，详细内容（含每次调用的原始返回）写到 `evidence/live/ta-task2-组号.json`。

## 任务三

```bash
python ta_task3_check.py                                        # 候场时运行；不发模型请求；云机实测约 5 秒
python ta_task3_check.py --questions                            # 打印现场题库
python ta_task3_check.py --run L-2 --config config.classroom.json   # 验收台：现场真实运行一题并核对
python ta_task3_check.py --live evidence/某报告.json --question L-2  # 核对一份已有的报告
python ta_task3_check.py --no-inject                            # 离线核对时跳过异常注入
```

- `--run` 之前，学生要自己在这个终端里隐藏输入 Key：`read -r -s -p "MaaS API Key: " MAAS_API_KEY; export MAAS_API_KEY`。脚本不读取、不显示 Key 的内容。配置文件名以学生实际用的为准，不写 `--config` 时脚本会依次找 `config.classroom.json`、`config.local.json`。
- “异常注入”是脚本冒充模型，向教学包自带的 Host 送 8 种有问题的工具请求。Host 和 MCP Server 是真实运行的，`get_time` 真实执行。注入的报告在 `evidence/live/ta-inject-S*.json`，`mode` 是 `mock_llm_real_mcp`，不能当真实模型证据。
- “密钥泄露扫描”在工程目录（不含 `.venv`、`state`、`lab-data`）里找当前环境变量中的 Key 和 Bearer 令牌样式的字符串，只报文件名。
- “既有报告”只认课程 Host 的报告格式。学生用其他 Host 时脚本会说找不到，这时看学生的原生记录。

## 验收完

```bash
unset MAAS_API_KEY
rm ta_task2_check.py ta_task3_check.py
```

`evidence/live/` 下的结果留着，有疑问时可以回看。

## 实测范围

- 2026-11-21 在华为云 openEuler 24.03（2 核、Python 3.11.16、MCP 1.30.0）上实际运行过，详见 `../cloud_test_20261121/cloud_test_record.md`。
- `ta_task2_check.py` 云机上运行的版本与本目录文件完全一致。`ta_task3_check.py` 在云机实测后改了一行显示文字（SJF 的结果不再附带时间片），这一行只在本机测过。
- 没有在真实学生的代码上跑过。学生的实现千差万别，脚本报“不符”但学生讲得出道理时（比如 CLOCK 的规则不同、链接分配的尾块浪费口径不同），以助教的判断为准。
- 脚本对字段名的要求来自各 TODO 的 docstring 和《接口契约.md》。学生改了字段名会被报“缺少字段”，这属于没按契约做，但功能是对的可以酌情给部分分。
