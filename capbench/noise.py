"""随机输入检查：健壮性 + 约定性（不是准确率）。

随机输入没有标准答案，所以它**测不了能力**。它只回答三个问题：

1. **服务会不会崩**：随机 token / 随机文本下是否 5xx、超时、连接中断；
2. **输出是否确定**：`temperature=0` 时同一输入重复两次，输出应当完全一致
   ——`--repeat 2` 打开这项；
3. **延迟是否异常**：随机输入会绕过语义规律，容易命中长尾分支。

为什么它对 KV 工作有用：真实 prompt 里模型"顺着语义往下写"，掩盖了数值路径的
差异；随机 token 没有语义可依赖，缓存/并行改动一旦破坏数值一致性，更容易暴露。

两种模式：

    ids    随机 token id，直接打 /v1/completions（不经 tokenizer）
    text   随机字符/词元拼接，走 /v1/chat/completions

    python -m capbench noise --model X --n 20 --length 256
    python -m capbench noise --model X --mode text --n 20 --repeat 2
"""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import Client, ClientError, Model

# 保守的词表范围：多数 tokenizer 的常用区都在 [100, 30000)，
# 越界会直接 400，反而测不到想测的东西。需要更宽用 --vocab。
DEFAULT_VOCAB = 30000
_WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
          "eiusmod tempor incididunt ut labore et dolore magna aliqua").split()
_SYMS = list("{}[]<>|/\\@#$%^&*()_+-=~`;:'\",.<>?") + ["\u4e2d", "\u6587", "\U0001f600"]


def gen_prompts(seed: int, n: int, mode: str = "ids", length: int = 128,
                vocab: int = DEFAULT_VOCAB) -> list[dict]:
    """生成 n 条随机输入。同 seed 同参数必然得到同一批，便于复现问题。"""
    rng = random.Random(f"{seed}:noise")
    out = []
    for i in range(n):
        if mode == "ids":
            hi = max(200, min(int(vocab), 200000))
            out.append({"id": f"noise-id-{i:03d}",
                        "ids": [rng.randrange(100, hi) for _ in range(length)]})
        elif mode == "text":
            parts = []
            for _ in range(max(4, length // 4)):
                r = rng.random()
                if r < 0.6:
                    parts.append(rng.choice(_WORDS))
                elif r < 0.85:
                    parts.append(rng.choice(_SYMS))
                else:
                    parts.append(f"{rng.randrange(10**rng.randint(1, 12))}")
            out.append({"id": f"noise-txt-{i:03d}", "text": " ".join(parts)})
        else:
            raise ValueError(f"未知模式 {mode}")
    return out


def _one(client: Client, p: dict, mode: str, max_tokens: int) -> dict:
    rec = {"id": p["id"]}
    try:
        if mode == "ids":
            r = client.complete_ids(p["ids"], max_tokens, 0.0, 1.0)
        else:
            r = client.complete([{"role": "user", "content": p["text"]}],
                                max_tokens, 0.0, 1.0)
        rec.update({"text": r.get("text") or "", "finish": r.get("finish_reason"),
                    "latency_ms": round(r.get("latency_ms", 0.0), 1),
                    "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                    "completion_tokens": (r.get("usage") or {}).get("completion_tokens")})
    except ClientError as e:
        rec.update({"error": str(e)[:300], "latency_ms": 0.0})
    except Exception as e:  # 非 HTTP 异常也要记下来，别让整批中断
        rec.update({"error": f"{type(e).__name__}: {e}"[:300], "latency_ms": 0.0})
    return rec


def run(model: Model, prompts: list[dict], mode: str, concurrency: int = 4,
        max_tokens: int = 64, repeat: int = 1) -> list[dict]:
    client = Client(model)
    recs: list[dict] = []
    for k in range(max(1, repeat)):
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            batch = list(ex.map(lambda p: _one(client, p, mode, max_tokens), prompts))
        for r in batch:
            r["round"] = k
        recs += batch
    return recs


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    i = min(len(s) - 1, max(0, int(round(q / 100 * (len(s) - 1)))))
    return s[i]


def summarize(recs: list[dict], repeat: int) -> dict:
    total = len(recs)
    errs = [r for r in recs if r.get("error")]
    ok = [r for r in recs if not r.get("error")]
    lat = [r["latency_ms"] for r in ok]
    empty = sum(1 for r in ok if not (r.get("text") or "").strip())

    # 确定性：同一 id 在不同轮次的输出是否完全一致
    deterministic = None
    if repeat > 1:
        by_id: dict[str, list[str]] = {}
        for r in ok:
            by_id.setdefault(r["id"], []).append(r.get("text") or "")
        same = sum(1 for v in by_id.values() if len(set(v)) == 1)
        deterministic = round(same / len(by_id) * 100, 2) if by_id else None

    reasons: dict[str, int] = {}
    for r in ok:
        k = str(r.get("finish") or "-")
        reasons[k] = reasons.get(k, 0) + 1

    return {
        "n": total,
        "ok": len(ok),
        "errors": len(errs),
        "success_rate": round(len(ok) / total * 100, 2) if total else 0.0,
        "empty_rate": round(empty / len(ok) * 100, 2) if ok else None,
        "latency_p50_ms": _pct(lat, 50),
        "latency_p99_ms": _pct(lat, 99),
        "deterministic_rate": deterministic,
        "finish_reasons": reasons,
        "first_errors": [r["error"] for r in errs[:3]],
    }


def print_report(s: dict, mode: str, repeat: int) -> None:
    print()
    print(f"[noise] mode={mode}  请求 {s['n']}  成功 {s['ok']}  "
          f"失败 {s['errors']}  ({s['success_rate']}%)")
    if s.get("latency_p50_ms") is not None:
        print(f"  延迟 p50 {s['latency_p50_ms']} ms   p99 {s['latency_p99_ms']} ms")
    if s.get("empty_rate") is not None:
        print(f"  空输出 {s['empty_rate']}%（随机输入下不算错，仅供参考）")
    if s.get("finish_reasons"):
        print(f"  finish_reason 分布：{s['finish_reasons']}")
    if repeat > 1:
        print(f"  两次输出完全相同：{s['deterministic_rate']}%"
              "（temperature=0 下应为 100%）")
    for e in s.get("first_errors") or []:
        print(f"  ! {e[:160]}")
    print()
    if s["errors"]:
        print("  结论：服务在随机输入下**不稳定**，先解决失败请求再谈其他。")
    elif repeat > 1 and s.get("deterministic_rate") not in (None, 100.0):
        print("  结论：随机输入下输出不确定。若这是无损改动后的回归，"
              "说明数值路径被改动了。")
    else:
        print("  结论：随机输入下无失败请求。这只说明服务健壮，"
              "不代表能力——能力看四项准确率。")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")