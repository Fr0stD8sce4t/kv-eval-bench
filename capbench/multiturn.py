"""多轮对话测试（自建，程序可判分）。

为什么自建：lm_eval 0.4.x 没有 MultiIF 这类可直接调用的多轮任务；
MT-Bench 靠 LLM-as-judge，主观且不可复现，与本仓库"判据必须确定"的原则冲突。

三个族，各测一件事：

| family | 测什么 | 失败说明 |
|---|---|---|
| `retention` | 首轮给出的编号，经过 N 轮闲聊后还能不能取回 | 长历史检索衰减 |
| `persistence` | 首轮下达的格式指令（全小写、指定结尾）后续是否仍被遵守 | 指令随轮次漂移 |
| `revision` | 信息被更正后，答的是新值还是旧值 | 旧值未失效（上下文压缩后常见） |

**对 KV 工作的额外价值**：每一轮都是"前缀比上一轮更长"的请求，
所以逐轮的 `cached_tokens` 直接反映会话内前缀复用是否生效。
`report` 会打印按轮次的缓存命中率——这是 consistency 的 cold-warm 之外，
唯一能看"真实多轮里缓存有没有起作用"的地方。

判分全部是规则：数字相等、结尾串、有无大写、包含子串。
"""

from __future__ import annotations

import hashlib
import random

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


def _retention(rng: random.Random, history_turns: int, idx: int) -> dict:
    k1, k2 = rng.sample(_KEYS, 2)
    v1, v2 = _num(rng), _num(rng)
    turns = [
        f"Please remember these codes for later questions: {k1} is {v1}, "
        f"and {k2} is {v2}. Reply with just OK."
    ]
    turns += [rng.choice(_FILLERS) for _ in range(history_turns)]
    ask = rng.choice([(k1, v1), (k2, v2)])
    turns.append(f"What is {ask[0]}? Reply with the number only.")
    return {
        "id": _qid(f"retention|{history_turns}|{idx}|{k1}{v1}"),
        "task": "multi_turn", "kind": "multiturn",
        "turns": turns,
        "checks": {str(len(turns) - 1): {"type": "number", "value": ask[1]}},
        "answer": ask[1],
        "meta": {"family": "retention", "n_turns": len(turns),
                 "history_turns": history_turns, "length": "short"},
    }


def _persistence(rng: random.Random, n_questions: int, idx: int) -> dict:
    marker = f"[ok{rng.randint(100, 999)}]"
    turns = [f"From now on, every reply must be entirely lowercase and must end "
             f"with {marker}. Reply with just ok."]
    turns += [rng.choice(_FILLERS) for _ in range(n_questions)]
    checks = {str(i): {"type": "all", "items": [
        {"type": "no_upper"},
        {"type": "endswith", "value": marker},
    ]} for i in range(1, len(turns))}
    return {
        "id": _qid(f"persistence|{n_questions}|{idx}|{marker}"),
        "task": "multi_turn", "kind": "multiturn",
        "turns": turns,
        "checks": checks,
        "answer": marker,
        "meta": {"family": "persistence", "n_turns": len(turns),
                 "checked_turns": len(checks), "length": "short"},
    }


def _revision(rng: random.Random, idx: int) -> dict:
    old, new = _num(rng), _num(rng)
    while new == old:
        new = _num(rng)
    turns = [
        f"The deployment code name is {old}. Note it down. Reply OK.",
        rng.choice(_FILLERS),
        f"Correction: the deployment code name is now {new}.",
        rng.choice(_FILLERS),
        "What is the current deployment code name? Reply with the number only.",
    ]
    return {
        "id": _qid(f"revision|{idx}|{old}|{new}"),
        "task": "multi_turn", "kind": "multiturn",
        "turns": turns,
        "checks": {"4": {"type": "number", "value": new}},
        "answer": new,
        "meta": {"family": "revision", "n_turns": len(turns),
                 "superseded": old, "length": "short"},
    }


def build_multi_turn(seed: int, retention_histories=(2, 6, 12), per_cell: int = 6,
                     persistence_n: int = 4, revision_n: int = 10, **_):
    rng = random.Random(f"{seed}:multi_turn")
    rows: list[dict] = []
    for h in retention_histories:
        for i in range(per_cell):
            rows.append(_retention(rng, h, i))
    for i in range(persistence_n * 3):
        rows.append(_persistence(rng, rng.choice((2, 3, 4)), i))
    for i in range(revision_n):
        rows.append(_revision(rng, i))
    rows.sort(key=lambda x: x["id"])
    fam = {}
    for r in rows:
        fam[r["meta"]["family"]] = fam.get(r["meta"]["family"], 0) + 1
    return rows, {"policy": f"自建三族：retention/persistence/revision，共 {len(rows)} 段对话",
                  "per_family": fam,
                  "note": "判分全为规则（数字/结尾/大小写/包含），不依赖 judge 模型"}