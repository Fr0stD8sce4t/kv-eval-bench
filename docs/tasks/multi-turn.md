# 多轮对话（自建）

**维度**：多轮对话 · **题数**：42 段对话 · **判分**：本地（规则判定，无 judge 模型）

## 为什么自建

- `lm_eval` 0.4.x 没有可直接调用的 MultiIF 类多轮任务；
- MT-Bench 靠 LLM-as-judge，主观、不可复现，与「判据必须确定」的原则冲突。

## 第二版：第一版的教训

第一版上下文只有 107–370 token，结果 **retention 一律 100%、persistence 一律 0%**——
两头贴地板，什么都测不出来。根因三个：

1. **历史太短**，没到 KV 压缩/驱逐起作用的量级；
2. **persistence 把「学会没」和「保持住没」混成一个数**，0% 无法归因；
3. **没有超窗预检**，12 轮历史直接把 2048 窗口撑爆，记成 err。

第二版对应改了三处，见下面各节。

## 三个族

| 族 | 上下文 | 段数 | 测什么 |
|---|---|---|---|
| `retention` | 2k / 8k / 32k token | 18（6×3） | 首轮给的编号，跨长历史后还能不能取回 |
| `revision` | 2k / 8k / 32k token | 12（4×3） | 更正后的新值能否压过旧值 |
| `persistence/easy` | 短 | 6 | 只要求结尾标记 `[okNNN]` |
| `persistence/hard` | 短 | 6 | 全小写 + 结尾标记 |

**历史怎么涨**：填充轮是「读这段文档，只回 OK」——用户侧给大段正文，助手侧 1 个词。
所以上下文长度完全可控，而生成成本可以忽略（每段 4 轮填充，约 25k–99k 字符）。

## persistence 要分开看两个数

报告会拆成：

```
persistence/easy: 获取率(第1轮) 6/6   保持率(第2轮起) 100%
```

- **获取率**：第 1 轮是否照做。低说明指令没被理解（模型能力问题）；
- **保持率**：第 2 轮起在「已获取」的对话里是否还照做。低才是**衰减**（KV/上下文问题）。

第一版把两者混成 0%，无法区分是模型笨还是上下文把它冲掉了。

## 超窗：两条路都拦

1. **预检**：按「用户侧全文 + 每轮生成」估算，超过 `maxlen` 直接跳过，
   记 `over_context`，不进分母（与单轮任务同一口径）。
2. **运行时溢出**：服务端拒绝（`context length` 类报错）记为 `skipped`
   而不是 `error`——这是设计边界，不是环境故障。

报告里按族显示跳过数：`retention 18 段 50% ... 跳过 12（超窗）`。

## 会话内缓存：注意字段是否回填

逐轮 `cached_tokens` 反映会话内前缀复用。**但有些端点不回填
`prompt_tokens_details.cached_tokens`**——此时报告会明说：

```
缓存字段：端点未回填 prompt_tokens_details.cached_tokens，本项无法观察缓存命中（不等于缓存没生效）
```

不能把「字段缺失」当成「命中 0」，两者含义完全相反。

## 数据格式

```json
{"id": "mt-9a8b7c6d5e", "task": "multi_turn", "kind": "multiturn",
 "turns": ["Please remember ... OK.", "Read the following section ...", "...",
           "What is alpha? Reply with the number only."],
 "checks": {"5": {"type": "number", "value": "1234567"}},
 "answer": "1234567",
 "meta": {"family": "retention", "target_len": 8192, "n_turns": 6,
          "length": "medium", "ctx_chars": 24936}}
```

- `turns` 只含**用户**消息，助手回复由模型生成并追加进历史。
- `checks` 键是 `turns` 下标（字符串），值是判定规则。

## 判定规则

| type | 判据 |
|---|---|
| `number` | 正文最后一个数字串等于给定值（容忍千分位） |
| `endswith` | 去尾空格后以给定串结尾 |
| `contains` | 包含给定子串 |
| `no_upper` | 不含任何大写 ASCII 字母 |
| `all` | `items` 里全部满足 |

## 怎么跑

```bash
python -m capbench build --tasks multi_turn          # 依赖 longbench_v2 的文档
python -m capbench build --tasks multi_turn --mt-lengths 2048,8192   # 小窗口机型
python pred.py --model X --tasks multi_turn
python result.py --model X
```

## 已知限制

- **段数仍少**（族级 6–18）。它用来发现「整族崩了」，不适合看 2–3pp 差别。
- **规则只看表面**：`no_upper` 会误伤 TCP / JSON，这是故意的——指令就是全小写。
- **`easy` 档可能贴天花板**：如果模型稳定守住 `[okNNN]`，说明这项对它是饱和的，
  看 `hard` 档与保持率。
- **助手回复长度不可控**：默认 `max_tokens=512`，`n_truncated` 会计数被截断的轮次。
- **不是 MT-Bench**：没有主观质量、没有 Elo。
