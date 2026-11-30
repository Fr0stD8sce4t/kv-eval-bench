"""生成与汇总。

`generate` 跑一批题并判分，`summarize` 出汇总。`pred.py` 和 CLI 都调这两个。

解码参数优先级：**模型配置 > 任务官方值 > 全局默认**。
任务官方值来自各自官方实现（见 `tasks.py` 的 `decode`），例如 LongBench v2
官方只给 128 输出 token——对思考模型不够，这种情况必须在报告里写明。
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .client import Client, Model
from .scoring import score, score_multiturn
from .stats import mean, se_pp
from .tasks import TASKS


def load_rows(data_dir: Path, task: str) -> list[dict]:
    p = Path(data_dir) / f"{task}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"缺少数据文件 {p}，先跑 `python -m capbench build --tasks {task}`")
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_exemplars(splits_dir: Path) -> dict:
    p = Path(splits_dir) / "exemplars_mmlu_pro.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def filter_length(rows: list[dict], spec: str | None) -> list[dict]:
    """按 meta.length（short/medium/long）过滤，只对长上下文数据生效。"""
    if not spec:
        return rows
    want = {s.strip().lower() for s in spec.split(",") if s.strip()}
    kept = [r for r in rows if str((r.get("meta") or {}).get("length", "")).lower() in want]
    return kept or rows


def over_context(row: dict, model: Model, gen_tokens: int) -> bool:
    """超窗预检：按字符数估 token，算上生成长度后仍超 maxlen 就跳过。

    不做截断——截断会让「超窗」变成「看起来答完了」，分数里看不出丢了什么。
    跳过的题单独统计（`over_ctx`），不进准确率分母，报告里必须一并给出。
    """
    ratio = max(model.chars_per_token, 0.5)
    if row.get("turns"):
        # 多轮：每轮都把历史重发，助手回复也累积。按「用户侧全文 + 每轮生成」
        # 估上界，宁可略保守也不要跑到一半被服务端拒。
        chars = sum(len(t) for t in row["turns"])
        est = chars / ratio + len(row["turns"]) * gen_tokens * 0.5
    else:
        est = (len(row.get("context") or "") + len(row.get("question") or "")) / ratio
    return est + gen_tokens > model.maxlen


def effective_decode(model: Model, task: str) -> dict:
    """模型配置里的解码参数优先，其次任务官方值。"""
    official = dict(TASKS[task].decode or {})
    temp = model.decode.get("temperature", official.get("temperature", model.temperature))
    top_p = model.decode.get("top_p", official.get("top_p", model.top_p))
    mt = model.max_tokens if model.lock_max_tokens else \
        (official.get("max_tokens") or model.max_tokens)
    return {"temperature": float(temp), "top_p": float(top_p), "max_tokens": int(mt)}


class ContextOverflow(RuntimeError):
    """上下文撑破模型窗口（服务端拒绝）。与网络错误区分开：前者是设计问题，
    后者是环境问题。"""


_CTX_HINTS = ("context length", "maximum context", "context_length_exceeded",
              "too long", "input length", "exceeds the maximum", "prompt is too long")


def _looks_like_context_error(msg: str) -> bool:
    low = msg.lower()
    return any(k in low for k in _CTX_HINTS)


def run_turns(client: Client, row: dict, dec: dict) -> dict:
    """按轮执行一段多轮对话，返回单条记录需要更新的字段。

    每轮都把「此前全部消息 + 本轮用户消息」发出去，助手回复追加进历史。
    逐轮记录 cached_tokens —— 多轮是"前缀一轮比一轮长"，这是观察会话内
    前缀复用是否生效的唯一途径。
    """
    msgs: list[dict] = []
    replies: list[str | None] = []
    detail: list[dict] = []
    truncated = 0
    total_chars = 0
    for i, user in enumerate(row["turns"]):
        msgs.append({"role": "user", "content": user})
        total_chars += len(user)
        try:
            resp = client.complete(msgs, dec["max_tokens"], dec["temperature"],
                                   dec["top_p"])
        except Exception as e:
            if _looks_like_context_error(str(e)):
                raise ContextOverflow(f"第 {i} 轮撑破窗口：{e}") from e
            raise
        text = resp.get("text") or ""
        msgs.append({"role": "assistant", "content": text})
        replies.append(text)
        total_chars += len(text)
        if resp.get("finish_reason") == "length":
            truncated += 1
        usage = resp.get("usage") or {}
        ptd = usage.get("prompt_tokens_details")
        # 端点不回填时记 None：报表要能区分"字段缺失"与"命中为 0"
        cached = ptd.get("cached_tokens") if isinstance(ptd, dict) else None
        detail.append({
            "turn": i,
            "cached": cached,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "chars": len(text),
            "latency_ms": round(resp.get("latency_ms", 0.0), 1),
            "finish": resp.get("finish_reason"),
        })

    s = score_multiturn(row, replies)
    last_usage = {}
    return {
        "prompt_chars": total_chars,
        "correct": None if s.get("correct") is None else bool(s["correct"]),
        "scored": s.get("correct") is not None,
        "chosen": s.get("chosen"), "parse": s.get("parse"),
        "official": s.get("official"),
        "check_detail": s.get("check_detail"),
        "output_text": (replies[-1] or "")[:4000],
        "finish_reason": detail[-1]["finish"] if detail else None,
        "usage": last_usage,
        "cached_tokens": detail[-1]["cached"] if detail else None,
        "latency_ms": round(sum(d["latency_ms"] for d in detail), 1),
        "turns_detail": detail,
        "n_truncated": truncated,
    }


def generate(model: Model, task: str, rows: list[dict],
             render: Callable[[dict], tuple[str, str]],
             concurrency: int = 16, limit: int | None = None,
             on_progress: Callable[[int, int], None] | None = None) -> list[dict]:
    """逐题生成并判分，返回记录列表（不落盘）。单题失败不中断整批。"""
    if limit:
        rows = rows[:limit]
    client = Client(model)
    dec = effective_decode(model, task)
    lock = threading.Lock()
    out: list[dict] = []
    total = len(rows)

    def work(pair):
        _, row = pair
        tpl_name = ""
        try:
            rec = {"task": task, "item_id": row["id"], "model": model.name,
                   "revision": model.revision, "template": "",
                   "answer": row.get("answer"), "meta": row.get("meta") or {},
                   "decode": dec, "maxlen": model.maxlen}
            if row.get("turns"):
                # 多轮：每轮都发"此前全部历史 + 本轮"，逐轮记录缓存命中
                rec["template"] = "chat"
                if over_context(row, model, dec["max_tokens"]):
                    rec.update({"skipped": "over_context", "correct": None,
                                "scored": False, "output_text": "",
                                "latency_ms": 0.0, "finish_reason": "skipped",
                                "skip_reason": "预检估算超出 maxlen"})
                else:
                    rec.update(run_turns(client, row, dec))
            else:
                prompt, tpl_name = render(row)
                rec["template"] = tpl_name
                if over_context(row, model, dec["max_tokens"]):
                    rec.update({"skipped": "over_context", "correct": None, "scored": False,
                                "output_text": "", "latency_ms": 0.0,
                                "finish_reason": "skipped"})
                else:
                    resp = client.complete([{"role": "user", "content": prompt}],
                                           dec["max_tokens"], dec["temperature"], dec["top_p"])
                    s = score(row, resp)
                    usage = resp.get("usage") or {}
                    rec.update({
                        "prompt_chars": len(prompt),
                        "correct": None if s.get("correct") is None else bool(s["correct"]),
                        "scored": s.get("correct") is not None,
                        "chosen": s.get("chosen"), "parse": s.get("parse"),
                        "official": s.get("official"),
                        "margin": s.get("margin"),
                        "output_text": (resp.get("text") or "")[:4000],
                        "reasoning_text": (resp.get("reasoning") or "")[:2000],
                        "finish_reason": resp.get("finish_reason"),
                        "usage": usage,
                        "cached_tokens": (usage.get("prompt_tokens_details")
                                          or {}).get("cached_tokens", 0),
                        "latency_ms": round(resp.get("latency_ms", 0.0), 1),
                    })
        except ContextOverflow as e:
            rec = {"task": task, "item_id": row.get("id"), "model": model.name,
                   "revision": model.revision, "template": tpl_name,
                   "skipped": "over_context", "correct": None, "scored": False,
                   "output_text": "", "latency_ms": 0.0,
                   "finish_reason": "skipped", "skip_reason": str(e)}
        except Exception as e:
            rec = {"task": task, "item_id": row.get("id"), "model": model.name,
                   "revision": model.revision, "template": tpl_name,
                   "error": f"{type(e).__name__}: {e}", "latency_ms": 0.0}
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with lock:
            out.append(rec)
            if on_progress:
                on_progress(len(out), total)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        list(ex.map(work, list(enumerate(rows))))
    return sorted(out, key=lambda r: str(r.get("item_id")))


def summarize(task: str, model: Model, recs: list[dict]) -> dict:
    ok = [r for r in recs if "error" not in r and not r.get("skipped")]
    scored = [r for r in ok if r.get("scored")]
    correct = sum(1 for r in scored if r["correct"])
    margins = [r["margin"] for r in scored if r.get("margin") is not None]
    acc = correct / len(scored) if scored else None
    official_hits = sum(1 for r in scored if r.get("official"))
    dec = recs[0].get("decode") if recs else {}

    return {
        "task": task, "model": model.name, "revision": model.revision,
        "n": len(recs),
        "n_error": sum(1 for r in recs if "error" in r),
        "over_ctx": sum(1 for r in recs if r.get("skipped") == "over_context"),
        "n_scored": len(scored),
        "accuracy": round(acc * 100, 2) if acc is not None else None,
        "se_pp": round(se_pp(acc, len(scored)), 2) if acc is not None else None,
        "margin_mean": round(mean(margins), 4) if margins else None,
        "n_truncated": sum(1 for r in ok
                           if r.get("finish_reason") == "length" or r.get("n_truncated")),
        "n_unparsed": sum(1 for r in scored if r.get("chosen") in ("?", None)),
        "official_parse_rate": (round(official_hits / len(scored) * 100, 2)
                                if scored else None),
        "avg_latency_ms": round(mean([r["latency_ms"] for r in ok]), 1) if ok else None,
        "cache_hit_rate": (round(sum(1 for r in ok if r.get("cached_tokens")) / len(ok) * 100, 2)
                           if ok else None),
        "template": (scored or ok or [{}])[0].get("template"),
        "decode": dec,
        "maxlen": (recs[0].get("maxlen") if recs else None) or model.maxlen,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def group_by(recs: list[dict], keys: tuple[str, ...]) -> dict[str, dict]:
    """按 meta 里的字段分组算准确率（用于按学科 / 长度档看）。"""
    buckets: dict[str, list[dict]] = {}
    for r in recs:
        if "error" in r or r.get("skipped") or not r.get("scored"):
            continue
        meta = r.get("meta") or {}
        label = " / ".join(str(meta.get(k, "-")) for k in keys)
        buckets.setdefault(label, []).append(r)
    out = {}
    for label, rs in sorted(buckets.items()):
        c = sum(1 for r in rs if r["correct"])
        out[label] = {"n": len(rs), "accuracy": round(c / len(rs) * 100, 2)}
    return out
