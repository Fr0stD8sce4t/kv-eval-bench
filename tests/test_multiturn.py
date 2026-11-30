"""多轮对话测试的回归。

三件事：题的结构、逐轮检查规则、以及 run_turns 是否真的把历史带上。

    python tests/test_multiturn.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capbench.runner import (ContextOverflow, _looks_like_context_error,
                             over_context, run_turns)
from capbench.client import ClientError, Model
from capbench.scoring import check_spec, score_multiturn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "multi_turn.jsonl"

FAILED = []


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'}  {name:<52} got={got!r}")
    if not ok:
        FAILED.append((name, got, want))


# ---------------------------------------------------------------- 规则
check("number 命中", check_spec({"type": "number", "value": "1234567"},
                               "答案是 1234567。"), True)
check("number 取最后一个", check_spec({"type": "number", "value": "7654321"},
                                  "先 1111111，后 7654321"), True)
check("number 不匹配", check_spec({"type": "number", "value": "1234567"},
                                "7654321"), False)
check("endswith", check_spec({"type": "endswith", "value": "[ok7]"},
                             "cache is fast [ok7]"), True)
check("endswith 带尾空格", check_spec({"type": "endswith", "value": "[ok7]"},
                                   "answer [ok7]  "), True)
check("no_upper 通过", check_spec({"type": "no_upper"}, "all lowercase"), True)
check("no_upper 抓到缩写", check_spec({"type": "no_upper"}, "use TCP here"), False)
check("contains", check_spec({"type": "contains", "value": "42"}, "x42y"), True)
check("all 组合", check_spec({"type": "all", "items": [
    {"type": "no_upper"}, {"type": "endswith", "value": "[k]"}]}, "done [k]"), True)
check("all 有一个不满足就不算", check_spec({"type": "all", "items": [
    {"type": "no_upper"}, {"type": "endswith", "value": "[k]"}]}, "Done [k]"), False)

# ---------------------------------------------------------------- 整段判分
row = {"checks": {"1": {"type": "number", "value": "42"},
                  "3": {"type": "endswith", "value": "[x]"}}}
s = score_multiturn(row, ["ok", "42", "闲聊", "done [x]"])
check("全部满足才算对", s["correct"], True)
check("逐轮明细", s["check_detail"], {"1": True, "3": True})

s = score_multiturn(row, ["ok", "42", "闲聊", "done"])   # 最后一轮缺结尾
check("有一轮不满足就整段算错", s["correct"], False)
check("失败轮标注", s["check_detail"]["3"], False)

s = score_multiturn(row, [None, None, None, None])
check("回复缺失算错", s["correct"], False)

# ---------------------------------------------------------------- run_turns
class FakeClient:
    """记录每次发出的 messages，按顺序返回预设回复。"""

    def __init__(self, replies, cached=100):
        self.replies = list(replies)
        self.sent = []
        self.cached = cached

    def complete(self, msgs, mt, t, p):
        self.sent.append([dict(m) for m in msgs])   # 快照，防止后续被改
        return {"text": self.replies.pop(0), "reasoning": "", "logprobs": None,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 50,
                          "prompt_tokens_details": {"cached_tokens": self.cached}},
                "latency_ms": 1.5}


row2 = {"turns": ["t1", "t2", "t3"],
        "checks": {"2": {"type": "number", "value": "777"}}}
c = FakeClient(["ok", "ok", "777"])
rec = run_turns(c, row2, {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64})

check("每轮发一次请求", len(c.sent), 3)
check("第 2 轮带上了第 1 轮的历史",
      [m["role"] for m in c.sent[1]], ["user", "assistant", "user"])
check("第 3 轮带满 4 条历史", len(c.sent[2]), 5)
check("历史内容正确", c.sent[2][1]["content"], "ok")
check("逐轮缓存被记录", [d["cached"] for d in rec["turns_detail"]], [100, 100, 100])
check("判分通过", rec["correct"], True)
check("末尾回复进 chosen", rec["chosen"], "777")
check("总延迟是各轮之和", rec["latency_ms"], 4.5)

# 回复被截断时要计数
c2 = FakeClient(["a" * 10, "b" * 10, "777"])
c2.complete = (lambda orig: (lambda *a: dict(orig(*a), finish_reason="length")))(c2.complete)
rec2 = run_turns(c2, row2, {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64})
check("截断轮次被计数", rec2["n_truncated"], 3)

# ---------------------------------------------------------------- 超窗
row_big = {"turns": ["x" * 30000, "y" * 30000, "z" * 30000]}
small = Model(name="m", maxlen=8192, max_tokens=256)
big = Model(name="m", maxlen=1048576, max_tokens=256)
check("多轮超窗预检能拦住", over_context(row_big, small, 256), True)
check("窗口够大就不拦", over_context(row_big, big, 256), False)
check("识别 context length 类报错",
      _looks_like_context_error("HTTP 400: The input is too long: context length"), True)
check("普通错误不误判", _looks_like_context_error("connection refused"), False)

class OverflowClient:
    def complete(self, *a, **kw):
        raise ClientError("HTTP 400: maximum context length exceeded")

try:
    run_turns(OverflowClient(), {"turns": ["a", "b"], "checks": {}}, 
              {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8})
    check("撑破窗口抛 ContextOverflow", "没抛", "ContextOverflow")
except ContextOverflow:
    check("撑破窗口抛 ContextOverflow", "ContextOverflow", "ContextOverflow")

# ---------------------------------------------------------------- 数据
if DATA.exists():
    rows = [json.loads(l) for l in DATA.open(encoding="utf-8")]
    fams = {r["meta"]["family"] for r in rows}
    check("族齐全", sorted(fams), ["persistence", "retention", "revision"])
    check("persistence 分两档",
          sorted({r["meta"]["difficulty"] for r in rows
                  if r["meta"]["family"] == "persistence"}), ["easy", "hard"])
    long_fam = [r for r in rows if r["meta"]["family"] in ("retention", "revision")]
    check("记忆/更新族有长度阶梯", len({r["meta"]["target_len"] for r in long_fam}) >= 3, True)
    # 上下文真的到了设定量级（允许丢掉首尾少量）
    short = [r for r in long_fam
             if r["meta"]["ctx_chars"] >= r["meta"]["target_len"] * 2.5]
    check("上下文达到目标长度的 80% 以上", len(short), len(long_fam))
    bad = 0
    for r in rows:
        for k in (r.get("checks") or {}):
            if not (0 <= int(k) < len(r["turns"])):
                bad += 1
    check("检查轮次下标都在范围内", bad, 0)
    check("每段都有检查项", all(r.get("checks") for r in rows), True)
    check("revision 新旧值不同",
          all(r["meta"]["superseded"] != r["answer"] for r in rows
              if r["meta"]["family"] == "revision"), True)
    check("persistence 检查覆盖第 1 轮之后所有轮",
          all(all(str(i) in r["checks"] for i in range(1, len(r["turns"])))
              for r in rows if r["meta"]["family"] == "persistence"), True)
else:
    print("跳过数据检查：还没有 data/multi_turn.jsonl")

print()
if FAILED:
    print(f"{len(FAILED)} 项失败")
    for n, g, w in FAILED:
        print(f"  - {n}: got={g!r} want={w!r}")
    sys.exit(1)
print("全部通过")