#!/usr/bin/env python3
"""Deterministic long-output (max_tokens=2048) prompt upgrade for e2e-80k-reuse datasets.

Guarantees:
  1. Removes all brevity constraints ("Be direct and concise.", "Be concise.", etc.)
     and appends a comprehensive deep-dive report instruction so DeepSeek-V4.1-Flash
     naturally generates ~1,550-1,850 tokens (targeting >=2,000 tok/s at C64 on 1P1D)
     under natural EOS with `max_tokens=2048`.
  2. Deterministic transform applied identically to EVERY `role == "user"` message
     in `messages` (and ONLY after the last prompt section marker), so:
       - RAG 80K document prefixes remain 100% byte-identical across turns 0..5.
       - Multi-turn & Agent prefix messages (`messages[:-1]`) remain 100% byte-identical
         across all turns of every session.
       - Zero fabricated assistant turns (all recorded `assistant` turns untouched).
  3. Verifies 100% prefix match invariant across all sessions & turns after rewriting.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MARKERS = [
    "\n\n[Engineering Investigation — Step 0]\n",
    "\n\n[Step ",
    "\n\n[Document Analysis — Turn 0]\n",
    "\n\n[Turn ",
    "\n\n[Knowledge Base Query ",
    "[Follow-up Verification Branch #",
]

DEEP_DIVE_DIRECTIVE = (
    "\nProvide a thorough, well-structured technical explanation with numbered sections, "
    "supporting citations from the source material, key edge cases, and concrete verification steps."
)

BREVITY_REPLACEMENTS = [
    (" Be direct and concise.", ""),
    (" Be concise and concrete.", ""),
    (" Be concise.", ""),
    ("Be direct and concise.", ""),
    ("Be concise and concrete.", ""),
    ("Be concise.", ""),
    ("compact regression checklist covering the top 3 invariants", "comprehensive regression checklist covering all critical invariants"),
    ("crisp engineering sign-off summary", "comprehensive engineering sign-off report"),
    ("concise engineering sign-off summary", "comprehensive engineering sign-off report"),
    ("crisp executive table", "comprehensive analytical breakdown and detailed Markdown table"),
    ("brief decision memo", "comprehensive decision report"),
    ("concise decision brief", "comprehensive decision report"),
    ("concise bulleted list", "comprehensive structured report and detailed table"),
    ("concise bullets", "comprehensive structured sections"),
    ("brief technical audit checklist", "comprehensive technical audit report and verification checklist"),
    ("concise technical FAQ (4 key questions and evidence-backed answers)", "comprehensive technical FAQ (8 detailed questions and deeply evidence-backed answers)"),
    ("top 3 architectural bottlenecks", "top 6 architectural bottlenecks"),
    ("top 3 concrete actions", "top 6 concrete actions"),
]


def upgrade_user_content(content: str, directive: str = DEEP_DIVE_DIRECTIVE) -> str:
    best_pos = -1
    for mk in MARKERS:
        pos = content.rfind(mk)
        if pos > best_pos:
            best_pos = pos
    if best_pos < 0:
        raise ValueError(f"No known prompt marker found in tail: {content[-200:]!r}")

    prefix = content[:best_pos]
    tail = content[best_pos:]

    # Idempotency guard: strip prior directive if re-run
    for anchor in (
        "\nProvide an exhaustive, deeply detailed technical analysis",
        "\nProvide a thorough, detailed technical analysis",
        "\nProvide a thorough, well-structured technical explanation",
    ):
        if anchor in tail:
            tail = tail.split(anchor, 1)[0]

    for old, new in BREVITY_REPLACEMENTS:
        tail = tail.replace(old, new)

    # Clean trailing whitespace before appending directive
    tail = re.sub(r"[ \t]+\n", "\n", tail).rstrip()
    return prefix + tail + directive


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def est_tokens_accurate(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(1 for c in text if ord(c) > 127)
    ascii_n = len(text) - non_ascii
    return max(1, int(round(ascii_n / 3.8 + non_ascii * 0.65)))


def verify_prefix_invariants(records: list[dict[str, Any]], label: str) -> None:
    by_sess: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    for r in records:
        by_sess[r["session_id"]][int(r["turn"])] = r

    checked = 0
    for sid, turns in by_sess.items():
        t0 = turns[0]
        kind = t0["business_type"]
        if kind == "rag":
            m0 = t0["body"]["messages"][0]["content"]
            doc0 = m0.split("\n\n[Knowledge Base Query", 1)[0]
            for t, rec in turns.items():
                if t == 0:
                    continue
                mt = rec["body"]["messages"][0]["content"]
                doct = mt.split("\n\n[Knowledge Base Query", 1)[0]
                assert doc0 == doct, f"[{label}] RAG prefix mismatch on {sid} turn {t}"
                checked += 1
        else:
            sorted_t = sorted(turns.keys())
            for t in sorted_t[1:]:
                msgs = turns[t]["body"]["messages"]
                # Every prior turn's messages[0..2k] must match messages[0..2k] of turn t
                # (except branched turns that share anchor_msgs[:-1])
                t0_msg = t0["body"]["messages"][0]
                assert msgs[0] == t0_msg, f"[{label}] msg[0] mismatch on {sid} turn {t}"
                # Also verify all shared messages with turn t-1 match
                prev_msgs = turns[t - 1]["body"]["messages"]
                shared_len = min(len(prev_msgs), len(msgs)) - 1
                if shared_len > 0:
                    assert msgs[:shared_len] == prev_msgs[:shared_len], (
                        f"[{label}] shared prefix mismatch on {sid} turn {t} vs {t-1} (shared_len={shared_len})"
                    )
                checked += 1
    print(f"  [OK] {label}: verified {len(by_sess)} sessions / {checked} reuse prefix invariants (100% byte-identical)")


def upgrade_dataset_dir(
    src_dir: Path,
    dst_dir: Path,
    max_tokens: int = 2048,
    directive: str = DEEP_DIVE_DIRECTIVE,
) -> dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest_src = src_dir / "manifest.json"
    manifest = json.loads(manifest_src.read_text(encoding="utf-8")) if manifest_src.exists() else {}

    for c in (8, 16, 32, 64):
        src_p = src_dir / f"c{c}.requests.jsonl.gz"
        dst_p = dst_dir / f"c{c}.requests.jsonl.gz"
        rows: list[dict[str, Any]] = []
        with gzip.open(src_p, "rt", encoding="utf-8") as gz:
            for line in gz:
                rec = json.loads(line)
                new_msgs = []
                for m in rec["body"]["messages"]:
                    if m["role"] == "user":
                        new_msgs.append({"role": "user", "content": upgrade_user_content(m["content"], directive)})
                    else:
                        new_msgs.append(m)
                rec["body"]["messages"] = new_msgs
                rec["body"]["max_tokens"] = max_tokens
                # Update est_total_input_tokens cleanly
                in_tok = sum(est_tokens_accurate(m["content"]) for m in new_msgs)
                delta = in_tok - int(rec.get("est_total_input_tokens", in_tok))
                rec["est_total_input_tokens"] = in_tok
                if rec["turn"] == 0:
                    rec["est_cached_tokens"] = 0
                    rec["est_non_cached_tokens"] = in_tok
                else:
                    # Only the last user turn adds ~100 new tokens; prior user turns are cached
                    rec["est_non_cached_tokens"] = max(1, int(rec.get("est_non_cached_tokens", 1024)) + 105)
                    rec["est_cached_tokens"] = max(0, in_tok - rec["est_non_cached_tokens"])
                rows.append(rec)

        verify_prefix_invariants(rows, f"c{c}")
        tmp_p = dst_p.with_suffix(".gz.tmp")
        with tmp_p.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_f, mtime=0) as gz:
                for rec in rows:
                    gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        tmp_p.replace(dst_p)

        sha = sha256_file(dst_p)
        if "levels" in manifest and f"c{c}" in manifest["levels"]:
            manifest["levels"][f"c{c}"]["sha256"] = sha
            manifest["levels"][f"c{c}"]["max_tokens"] = max_tokens
            manifest["levels"][f"c{c}"]["avg_est_input_tokens"] = round(
                sum(r["est_total_input_tokens"] for r in rows) / len(rows), 1
            )
            manifest["levels"][f"c{c}"]["est_cached_hit_pct"] = round(
                100.0 * sum(r["est_cached_tokens"] for r in rows) / max(1, sum(r["est_total_input_tokens"] for r in rows)),
                2,
            )
        print(f"  [WROTE] {dst_p.name} ({len(rows)} reqs, max_tokens={max_tokens}, sha256={sha[:12]})")

    manifest["profile"] = "plan-b-6x-uniform-longout2048-v3"
    manifest["max_tokens_uniform"] = max_tokens
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["output_prompt_policy"] = (
        "Removed all brevity constraints ('Be direct and concise', etc.) across all user turns "
        "while preserving 100% byte-identical prefix matching; added comprehensive deep-dive report "
        f"directive with uniform max_tokens={max_tokens} under natural EOS."
    )
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=2048)
    args = p.parse_args()
    upgrade_dataset_dir(args.src, args.dst, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
