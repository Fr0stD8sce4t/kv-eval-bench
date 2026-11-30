"""多轮对话测试（自建，程序可判分）。

**为什么第二轮重做**：第一版上下文只有 107–370 token，retention 一律 100%、
persistence 一律 0%——两头贴地板，测不出任何东西。根因是历史太短，
      没到 KV 压缩/驱逐起作用的量级。

现在的结构：

| 族 | 上下文长度 | 测什么 |
|---|---|---|
| `retention` | 2k / 8k / 32k token | 首轮给的编号，跨长历史后还能不能取回 |
| `revision` | 2k / 8k / 32k token | 更正后的新值能否压过旧值（压缩后旧值常"复活"） |
| `persistence` | 短 | 首轮格式指令在后续轮是否仍被遵守 |

**历史怎么涨**：填充轮是"读这段文档，只回 OK"，用户侧大段正文、助手侧 1 个词，
所以上下文完全可控，而生成成本可以忽略。

`persistence` 分两档难度：`easy`（只要求结尾标记）、`hard`（全小写 + 标记）。
报告要分开看**获取率**（第 1 轮是否照做）与**保持率**（后续轮是否还照做）——
第一版把两者混成一个 0%，等于什么都没说。
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from .ruler import _load_filler

LENGTHS_TOK = (2048, 8192, 32768)
CHARS_PER_TOKEN = 3.0
BULK_TURNS = 4

_FILLERS = [
    "In one sentence, what is a hash table?",
    "Name one benefit of caching.",
    "Briefly, what is a token in language models?",
    "What is a queue in one sentence?",
    "Name two sorting algorithms.",
    "What is an index in a database, briefly?",
    "In one short sentence, what is a mutex?",
    "Name one difference between TCP and UDP.",
    "What does idempotent mean, briefly?",
    "In one sentence, what is a load balancer?",
    "Name one reason to use batching.",
    "What is a race condition, briefly?",
]

_KEYS = ["alpha", "bravo", "cobalt", "delta", "ember", "flint",
         "gamma", "harbor", "indigo", "jasper"]


def _qid(text: str) -> str:
    return "mt-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def _num(rng: random.Random) -> str:
    return str(rng.randint(1_000_000, 9_999_999))


def _bucket(tokens: int) -> str:
    if tokens < 4096:
        return "short"
    if tokens < 32768:
        return "medium"
    return "long"


def _bulk(need_chars: int, docs: list[str], rng: random.Random) -> list[str]:
    """把 need_chars 的正文切成 BULK_TURNS 段，每段一轮，只要模型回 OK。"""
    chunk = max(1200, need_chars // BULK_TURNS)
    out: list[str] = []
    total, i = 0, rng.randrange(len(docs))
    while total < need_chars and len(out) < BULK_TURNS:
        take = docs[i % len(docs)][:chunk]
        if not take:
            break
        out.append("Read the following section and reply with just OK.\n\n" + take)
        total += len(take)
        i += 1
    return out


def _retention(rng, docs, target_tok: int, idx: int) -> dict:
    k1, k2 = rng.sample(_KEYS, 2)
    v1, v2 = _num(rng), _num(rng)
    head = (f"Please remember these codes for later questions: {k1} is {v1}, "
            f"and {k2} is {v2}. Reply with just OK.")
    bulk = _bulk(int(target_tok * CHARS_PER_TOKEN), docs, rng)
    ask = rng.choice([(k1, v1), (k2, v2)])
    tail = f"What is {ask[0]}? Reply with the number only."
    turns = [head] + bulk + [tail]
    return {
        "id": _qid(f"retention|{target_tok}|{idx}|{k1}{v1}"),
        "task": "multi_turn", "kind": "multiturn",
        "turns": turns,
        "checks": {str(len(turns) - 1): {"type": "number", "value": ask[1]}},
        "answer": ask[1],
        "meta": {"family": "retention", "target_len": target_tok,
                 "n_turns": len(turns), "length": _bucket(target_tok),
                 "ctx_chars": sum(len(t) for t in turns)},
    }


def _revision(rng, docs, target_tok: int, idx: int) -> dict:
    old, new = _num(rng), _num(rng)
    while new == old:
        new = _num(rng)
    need = int(target_tok * CHARS_PER_TOKEN)
    b1 = _bulk(need // 2, docs, rng)
    b2 = _bulk(need // 2, docs, rng)
    turns = ([f"The deployment code name is {old}. Note it down. Reply OK."]
             + b1
             + [f"Correction: the deployment code name is now {new}."]
             + b2
             + ["What is the current deployment code name? Reply with the number only."])
    return {
        "id": _qid(f"revision|{target_tok}|{idx}|{old}|{new}"),
        "task": "multi_turn", "kind": "multiturn",
        "turns": turns,
        "checks": {str(len(turns) - 1): {"type": "number", "value": new}},
        "answer": new,
        "meta": {"family": "revision", "target_len": target_tok,
                 "n_turns": len(turns), "length": _bucket(target_tok),
                 "superseded": old, "ctx_chars": sum(len(t) for t in turns)},
    }


def _persistence(rng: random.Random, difficulty: str, idx: int) -> dict:
    marker = f"[ok{rng.randint(100, 999)}]"
    if difficulty == "easy":
        order = f"From now on, every reply must end with {marker}. Reply with just ok."
        spec = {"type": "endswith", "value": marker}
    else:
        order = (f"From now on, every reply must be entirely lowercase and must "
                 f"end with {marker}. Reply with just ok.")
        spec = {"type": "all", "items": [
            {"type": "no_upper"}, {"type": "endswith", "value": marker}]}
    n_q = rng.choice((2, 3, 4))
    turns = [order] + [rng.choice(_FILLERS) for _ in range(n_q)]
    checks = {str(i): spec for i in range(1, len(turns))}
    return {
        "id": _qid(f"persistence|{difficulty}|{idx}|{marker}"),
        "task": "multi_turn", "kind": "multiturn",
        "turns": turns, "checks": checks, "answer": marker,
        "meta": {"family": "persistence", "difficulty": difficulty,
                 "n_turns": len(turns), "length": "short",
                 "ctx_chars": sum(len(t) for t in turns)},
    }


def build_multi_turn(seed: int, data_dir: Path | None = None,
                     lengths=LENGTHS_TOK, per_cell: int = 6,
                     revision_per_cell: int = 4, persistence_each: int = 6,
                     **_):
    if data_dir is None:
        raise ValueError("build_multi_turn 需要 data_dir（填充正文来源）")
    docs = _load_filler(Path(data_dir))
    rng = random.Random(f"{seed}:multi_turn")
    rows: list[dict] = []
    for L in lengths:
        for i in range(per_cell):
            rows.append(_retention(rng, docs, L, i))
        for i in range(revision_per_cell):
            rows.append(_revision(rng, docs, L, i))
    for diff in ("easy", "hard"):
        for i in range(persistence_each):
            rows.append(_persistence(rng, diff, i))
    rows.sort(key=lambda x: x["id"])
    fam: dict = {}
    for r in rows:
        key = r["meta"]["family"]
        if key == "persistence":
            key += "/" + r["meta"]["difficulty"]
        fam[key] = fam.get(key, 0) + 1
    return rows, {"policy": (f"长度 {len(lengths)} 档 × 记忆/更新 两族 + 持续两档，"
                             f"共 {len(rows)} 段"),
                  "lengths_tok": list(lengths), "per_family": fam,
                  "chars_per_token": CHARS_PER_TOKEN,
                  "note": ("填充轮用户侧给正文、助手只回 OK，上下文可控；"
                           "超窗由预检与运行时溢出两条路共同拦截")}