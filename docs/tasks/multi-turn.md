# 多轮对话（自建）

**维度**：多轮对话 · **题数**：40 段对话 · **判分**：本地（规则判定，无 judge 模型）

## 为什么自建

- `lm_eval` 0.4.x 没有可直接调用的 MultiIF 类多轮任务；
- MT-Bench 靠 LLM-as-judge，主观、不可复现，与「判据必须确定」的原则冲突。

所以按仓库里 RULER 的做法自建：题目结构固定、判分全是规则，且**每轮的
`cached_tokens` 都被记录下来**——这是观察「真实多轮里前缀缓存有没有生效」的
唯一途径，比合成压测更接近线上。

## 三个族

| family | 结构 | 测什么 | 失败说明 |
|---|---|---|---|
| `retention` | 首轮给 2 个「key → 7 位编号」，中间 2/6/12 轮闲聊，末轮问其中一个 | 长历史检索 | 历史被压缩/驱逐后取不回 |
| `persistence` | 首轮下令「全部小写 + 每条回复以 `[okNNN]` 结尾」，之后 2–4 轮普通提问，**每轮都检查** | 指令持续 | 指令随轮次漂移、被后续内容冲淡 |
| `revision` | 首轮给旧代号，第 3 轮更正为新代号，末轮问「现在的」 | 信息更新 | 答旧值（压缩后旧值未失效） |

`persistence` 的多轮检查合起来是 **prompt-level strict**：任何一轮不满足整段算错。

## 数据格式

```json
{"id": "mt-9a8b7c6d5e", "task": "multi_turn", "kind": "multiturn",
 "turns": ["Please remember ... Reply with just OK.",
           "What is a hash table?",
           "What is alpha? Reply with the number only."],
 "checks": {"2": {"type": "number", "value": "1234567"}},
 "answer": "1234567",
 "meta": {"family": "retention", "n_turns": 3, "history_turns": 1, "length": "short"}}
```

- `turns` 只含**用户**消息；助手回复由模型生成并自动追加进历史。
- `checks` 的键是 `turns` 的下标（字符串），值是判定规则。

## 判定规则

| type | 判据 |
|---|---|
| `number` | 正文最后一个数字串等于给定值（容忍千分位） |
| `endswith` | 去尾空格后以给定串结尾 |
| `contains` | 包含给定子串 |
| `no_upper` | 不含任何大写 ASCII 字母 |
| `all` | `items` 里全部满足 |

规则都实现于 `capbench/scoring.py::check_spec`，`tests/test_multiturn.py` 逐条覆盖。

## 会话内缓存

`report` 会打印：

```
[multi_turn] 按族，以及逐轮的会话内缓存命中
  persistence   12 段       0%
  retention     18 段      39%
  revision      10 段     100%
    轮次      缓存命中   prompt_tokens
     0        0%              31
     1      100%              46
```

**第 0 轮命中率为 0 是正常的**（新会话，无前缀可复用）。之后逐轮上升说明
会话内前缀复用生效；**一直为 0 说明缓存没起作用**，此时这项只验证了模型行为，
没验证缓存路径。

## 已知限制

- **规则判分只看表面**：`no_upper` 会误伤「TCP」「JSON」这类正当缩写——
  这是故意的，指令就是"全部小写"，模型应当照做。
- **助手回复长度不可控**：模型若长篇大论，历史会涨得快。默认
  `max_tokens=512`（任务级 decode），且 `n_truncated` 会计数被截断的轮次。
- **题量小（40 段）**：族级 n=10–18，SE 8–15pp。它用来发现「整族崩了」，
  不适合看 2–3pp 的细微差别；细微差别交给前四项的 `compare` 配对。
- **不是 MT-Bench**：没有主观质量、没有 Elo。它测的是可判定的会话能力。