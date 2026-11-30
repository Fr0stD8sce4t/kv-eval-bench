"""随机输入检查的回归（不联网、不依赖模型）。

    python tests/test_noise.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capbench.noise import gen_prompts, summarize

FAILED = []


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'}  {name:<52} got={got!r}")
    if not ok:
        FAILED.append((name, got, want))


# ---------------------------------------------------------------- 生成
a = gen_prompts(2026, 5, "ids", length=32)
b = gen_prompts(2026, 5, "ids", length=32)
check("同 seed 生成同一批", a, b)
check("条数正确", len(a), 5)
check("每条长度正确", sorted({len(x["ids"]) for x in a}), [32])
check("id 在 [100, vocab) 内",
      all(100 <= i < 30000 for x in a for i in x["ids"]), True)

c = gen_prompts(2026, 5, "ids", length=32, vocab=500)
check("vocab 上限生效", all(i < 500 for x in c for i in x["ids"]), True)

d = gen_prompts(3, 4, "text")
check("text 模式有正文", all(x.get("text") for x in d), True)
check("text 模式确定性", d, gen_prompts(3, 4, "text"))

try:
    gen_prompts(1, 1, "bogus")
    check("未知模式报错", "没抛", "ValueError")
except ValueError:
    check("未知模式报错", "ValueError", "ValueError")

# ---------------------------------------------------------------- 汇总
recs = [
    {"id": "a", "text": "x", "latency_ms": 10.0, "finish": "length", "round": 0},
    {"id": "a", "text": "x", "latency_ms": 12.0, "finish": "length", "round": 1},
    {"id": "b", "text": "y", "latency_ms": 20.0, "finish": "length", "round": 0},
    {"id": "b", "text": "z", "latency_ms": 30.0, "finish": "stop", "round": 1},
    {"id": "c", "error": "HTTP 500", "latency_ms": 0.0, "round": 0},
]
s = summarize(recs, repeat=2)
check("总数", s["n"], 5)
check("成功数", s["ok"], 4)
check("失败数", s["errors"], 1)
check("成功率", s["success_rate"], 80.0)
check("确定性（a 一致、b 不一致）", s["deterministic_rate"], 50.0)
check("p50 延迟", s["latency_p50_ms"], 20.0)
check("错误被记录", s["first_errors"][0], "HTTP 500")
check("finish 分布", s["finish_reasons"], {"length": 3, "stop": 1})

s2 = summarize([{"id": "a", "text": "", "latency_ms": 5.0, "finish": "stop",
                 "round": 0}], repeat=1)
check("单轮不评确定性", s2["deterministic_rate"], None)
check("空输出率被统计", s2["empty_rate"], 100.0)

print()
if FAILED:
    print(f"{len(FAILED)} 项失败")
    for n, g, w in FAILED:
        print(f"  - {n}: got={g!r} want={w!r}")
    sys.exit(1)
print("全部通过")