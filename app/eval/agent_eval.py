"""端到端 Agent 评测（通过 HTTP 调真实运行中的服务，走完整 SSE + 落库链路）。

不直接 import graph / retriever，因此不会与正在运行的服务争抢 Milvus Lite 文件锁。
指标：
- 路由准确率（turn 级 + case 级全对率 + 4x4 混淆矩阵）
- 工具触发符合率（该调时调用率 / 不该调时误调率）与工具调用成功率
- 回答格式违规率（job_match 泄漏 [文件名#编号] 或 score=）
- 首 token 延迟 TTFT（avg / p50 / p95）与总时延
- Token 消耗与 DeepSeek 官方价格成本估算（区分意图分类开销与缓存命中）
- 消息落库一致性（SSE 收到的轮次与数据库保存的 user/assistant 条数一致）

用法（先确保本地服务已在 8000 端口运行）：
    python -m app.eval.agent_eval --limit 2          # 冒烟
    python -m app.eval.agent_eval                   # 全量评测
"""

import argparse
import json
import re
import time
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent
GOLDEN_FILE = BASE_DIR / "agent_golden.jsonl"
REPORT_DIR = BASE_DIR / "reports"

# DeepSeek 官方 deepseek-flash 价格（元 / 百万 tokens）：
# 空闲时段：输入未命中 1、缓存命中 0.02、输出 4；高峰时段均为空闲的 2 倍
PRICES_OFFPEAK = (1.0, 0.02, 4.0)
PRICES_PEAK = (2.0, 0.04, 8.0)

LEAK_PATTERN = re.compile(r"\[[^\]\n]+\.md#\d+\]|score\s*=", re.IGNORECASE)
INTENTS = ["chat", "resume_review", "mock_interview", "job_match"]


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def _stats(values: list[float]) -> dict:
    if not values:
        return {"avg": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "avg": round(sum(values) / len(values), 1),
        "p50": _pct(values, 0.50),
        "p95": _pct(values, 0.95),
    }


def _cost(usage: dict, prices: tuple[float, float, float]) -> float:
    p_in, p_cache, p_out = prices
    inp = usage.get("input_tokens", 0)
    cached = min(usage.get("cache_read", 0), inp)
    uncached = max(inp - cached, 0)
    out = usage.get("output_tokens", 0)
    return (uncached * p_in + cached * p_cache + out * p_out) / 1_000_000


def load_golden(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _as_list(value, n: int) -> list:
    if isinstance(value, list):
        return value
    return [value] * n


def run_turn(client: httpx.Client, cid: str, message: str) -> dict:
    url = f"/api/conversations/{cid}/chat/stream"
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    text_parts: list[str] = []
    tools: list[dict] = []
    intents: list[str] = []
    error: str | None = None
    done_data: dict = {}
    got_done = False

    with client.stream("POST", url, json={"message": message}) as resp:
        if resp.status_code != 200:
            return {
                "ok": False,
                "text": "",
                "intent": "",
                "intents": [],
                "tools": [],
                "ttft_ms": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "usage": {},
                "answer_usage": {},
                "classify_usage": {},
                "error": f"HTTP {resp.status_code}: {resp.read().decode('utf-8', 'ignore')[:200]}",
            }

        event_name, data_lines = "message", []

        def handle(ev: str, data: str) -> None:
            nonlocal ttft_ms, error, got_done, done_data
            payload = json.loads(data)
            if ev == "intent":
                intents.append(payload.get("intent", ""))
            elif ev == "tool":
                tools.append(payload)
            elif ev == "token":
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
                text_parts.append(payload.get("text", ""))
            elif ev == "error":
                error = payload.get("message", "unknown error")
            elif ev == "done":
                got_done = True
                done_data = payload

        for raw in resp.iter_lines():
            line = raw.rstrip("\r")
            if line == "":
                if data_lines:
                    handle(event_name, "\n".join(data_lines))
                    event_name, data_lines = "message", []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            handle(event_name, "\n".join(data_lines))

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    text = "".join(text_parts)
    return {
        "ok": got_done and error is None and bool(text.strip()),
        "text": text,
        "intent": done_data.get("intent") or (intents[-1] if intents else ""),
        "intents": intents,
        "tools": tools,
        "ttft_ms": ttft_ms,
        "latency_ms": total_ms,
        "usage": done_data.get("usage") or {},
        "answer_usage": done_data.get("answer_usage") or {},
        "classify_usage": done_data.get("classify_usage") or {},
        "error": error or (None if got_done else "stream closed without done"),
    }


def evaluate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    golden = load_golden(Path(args.golden))
    if args.filter:
        golden = [g for g in golden if args.filter in g["id"] or args.filter in g["tags"]]
    if args.limit:
        golden = golden[: args.limit]

    results: list[dict] = []
    timeout = httpx.Timeout(180.0, connect=10.0)
    with httpx.Client(base_url=args.base_url, timeout=timeout) as client:
        for idx, item in enumerate(golden, start=1):
            n = len(item["turns"])
            exp_intents = _as_list(item["expect_intent"], n)
            # 非 job_match 分支默认不应触发任何工具；显式传 expect_tool 时以它为准
            default_tool = False
            exp_tools = _as_list(item.get("expect_tool", default_tool), n)

            resp = client.post("/api/conversations")
            resp.raise_for_status()
            cid = resp.json()["id"]

            case = {
                "id": item["id"],
                "tags": item.get("tags", []),
                "conversation_id": cid,
                "turns": [],
                "persist_ok": False,
            }
            print(f"[{idx}/{len(golden)}] {item['id']} ...", flush=True)

            for t_i, msg in enumerate(item["turns"]):
                r = run_turn(client, cid, msg)
                e_int = exp_intents[t_i]
                e_tool = exp_tools[t_i]
                intent_ok = r["intent"] == e_int
                tool_ok = True if e_tool is None else (len(r["tools"]) > 0) == e_tool
                leak = bool(LEAK_PATTERN.search(r["text"])) if r["intent"] == "job_match" or e_int == "job_match" else False
                turn_pass = r["ok"] and intent_ok and tool_ok and not leak
                r.update(
                    {
                        "user": msg,
                        "expected_intent": e_int,
                        "expected_tool": e_tool,
                        "intent_ok": intent_ok,
                        "tool_ok": tool_ok,
                        "format_leak": leak,
                        "pass": turn_pass,
                    }
                )
                case["turns"].append(r)
                status = "OK" if turn_pass else f"FAIL(intent={r['intent']},tools={len(r['tools'])},err={r['error']})"
                print(f"  turn {t_i + 1}: {status} ttft={r['ttft_ms']}ms total={r['latency_ms']}ms", flush=True)

            # 校验落库：每轮应恰好写入 user + assistant 两条非空消息
            m_resp = client.get(f"/api/conversations/{cid}/messages")
            saved = m_resp.json() if m_resp.status_code == 200 else []
            expected_rows = 2 * sum(1 for t in case["turns"] if t["ok"])
            case["persist_ok"] = (
                len(saved) == expected_rows and all(m["content"].strip() for m in saved)
            )
            case["pass"] = all(t["pass"] for t in case["turns"]) and case["persist_ok"]

            if not args.keep_conversations:
                client.delete(f"/api/conversations/{cid}")
            results.append(case)

    summary = summarize(results)
    return summary, results


def summarize(results: list[dict]) -> dict:
    turns = [t for c in results for t in c["turns"]]
    n_turns = len(turns)
    n_cases = len(results)

    confusion = {e: {a: 0 for a in INTENTS} for e in INTENTS}
    for t in turns:
        e, a = t["expected_intent"], t["intent"] or "unknown"
        confusion[e].setdefault(a, 0)
        confusion[e][a] += 1

    by_cat = {}
    for cat in INTENTS:
        sub = [t for t in turns if t["expected_intent"] == cat]
        if sub:
            by_cat[cat] = {
                "n": len(sub),
                "routing_acc": round(sum(t["intent_ok"] for t in sub) / len(sub), 3),
                "ttft_ms": _stats([t["ttft_ms"] for t in sub if t["ttft_ms"] is not None]),
                "latency_ms": _stats([t["latency_ms"] for t in sub]),
            }

    exp_tool_turns = [t for t in turns if t["expected_tool"] is True]
    no_tool_turns = [t for t in turns if t["expected_tool"] is False]
    called_turns = [t for t in turns if t["tools"]]
    jm_turns = [t for t in turns if t["expected_intent"] == "job_match"]

    total_in = sum(t["usage"].get("input_tokens", 0) for t in turns)
    total_out = sum(t["usage"].get("output_tokens", 0) for t in turns)
    total_cache = sum(t["usage"].get("cache_read", 0) for t in turns)
    cls_tok = sum(
        t["classify_usage"].get("input_tokens", 0)
        + t["classify_usage"].get("output_tokens", 0)
        for t in turns
    )
    cost_off = sum(_cost(t["usage"], PRICES_OFFPEAK) for t in turns)
    cost_peak = sum(_cost(t["usage"], PRICES_PEAK) for t in turns)

    ttfts = [t["ttft_ms"] for t in turns if t["ttft_ms"] is not None]
    lats = [t["latency_ms"] for t in turns]

    return {
        "cases": n_cases,
        "turns": n_turns,
        "case_pass_rate": round(sum(c["pass"] for c in results) / max(n_cases, 1), 4),
        "routing_acc_turn": round(sum(t["intent_ok"] for t in turns) / max(n_turns, 1), 4),
        "exec_ok_rate": round(sum(t["ok"] for t in turns) / max(n_turns, 1), 4),
        "persist_ok_rate": round(sum(c["persist_ok"] for c in results) / max(n_cases, 1), 4),
        "tool_expected_n": len(exp_tool_turns),
        "tool_recall_when_expected": (
            round(sum(len(t["tools"]) > 0 for t in exp_tool_turns) / len(exp_tool_turns), 4)
            if exp_tool_turns
            else None
        ),
        "tool_false_trigger_rate": (
            round(sum(len(t["tools"]) > 0 for t in no_tool_turns) / len(no_tool_turns), 4)
            if no_tool_turns
            else None
        ),
        "tool_call_success_rate": (
            round(sum(t["ok"] and bool(t["text"].strip()) for t in called_turns) / len(called_turns), 4)
            if called_turns
            else None
        ),
        "job_match_format_leak_rate": (
            round(sum(t["format_leak"] for t in jm_turns) / len(jm_turns), 4) if jm_turns else None
        ),
        "ttft_ms": _stats(ttfts),
        "latency_ms": _stats(lats),
        "by_category": by_cat,
        "confusion_matrix": confusion,
        "tokens": {
            "avg_input": round(total_in / max(n_turns, 1), 1),
            "avg_output": round(total_out / max(n_turns, 1), 1),
            "avg_cache_read": round(total_cache / max(n_turns, 1), 1),
            "cache_hit_ratio_of_input": round(total_cache / max(total_in, 1), 4),
            "classify_token_share": round(cls_tok / max(total_in + total_out, 1), 4),
            "total_input": total_in,
            "total_output": total_out,
        },
        "cost_cny": {
            "total_offpeak": round(cost_off, 4),
            "avg_offpeak_per_turn": round(cost_off / max(n_turns, 1), 5),
            "total_peak": round(cost_peak, 4),
            "avg_peak_per_turn": round(cost_peak / max(n_turns, 1), 5),
        },
    }


def write_reports(summary: dict, results: list[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "latest.json").write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 端到端 Agent 评测 Badcase 清单",
        "",
        f"- 规模：{summary['cases']} 个会话 / {summary['turns']} 轮",
        f"- Case 全通过率：{summary['case_pass_rate']:.1%}，Turn 级路由准确率：{summary['routing_acc_turn']:.1%}",
        f"- 工具触发率（应调时）：{summary['tool_recall_when_expected']}，格式泄漏率（job_match）：{summary['job_match_format_leak_rate']}",
        "",
    ]
    bad = [c for c in results if not c["pass"]]
    if not bad:
        lines.append("本次评测没有自动规则判定的 badcase。")
    for c in bad:
        lines.append(f"## {c['id']}（tags: {', '.join(c['tags'])}）")
        lines.append(f"- 落库一致性：{'通过' if c['persist_ok'] else '失败'}")
        for i, t in enumerate(c["turns"], start=1):
            reasons = []
            if not t["ok"]:
                reasons.append(f"执行失败：{t['error']}")
            if not t["intent_ok"]:
                reasons.append(f"意图错误：期望 {t['expected_intent']}，实际 {t['intent']}")
            if not t["tool_ok"]:
                reasons.append(
                    f"工具不符：期望调用={t['expected_tool']}，实际调用 {[x['name'] for x in t['tools']]}"
                )
            if t["format_leak"]:
                reasons.append("回答泄漏了 [文件名#编号] 或 score= 内部标记")
            if reasons:
                lines.append(f"### Turn {i}：{'；'.join(reasons)}")
            else:
                lines.append(f"### Turn {i}（仅落库/其他检查未过）")
            lines.append(f"- 用户输入：{t['user']}")
            lines.append(
                f"- 时延：TTFT={t['ttft_ms']}ms，总时延={t['latency_ms']}ms；token={t['usage']}"
            )
            excerpt = t["text"].replace("\n", " ")[:600]
            lines.append(f"- 回答摘录：{excerpt}")
        lines.append("")
    (REPORT_DIR / "badcases.md").write_text("\n".join(lines), encoding="utf-8")


def print_summary(summary: dict) -> None:
    print("\n===== 端到端评测汇总 =====")
    print(f"规模：{summary['cases']} 会话 / {summary['turns']} 轮")
    print(f"Case 全通过率：{summary['case_pass_rate']:.1%}  |  Turn 路由准确率：{summary['routing_acc_turn']:.1%}")
    print(f"执行成功率：{summary['exec_ok_rate']:.1%}  |  落库一致率：{summary['persist_ok_rate']:.1%}")
    print(
        f"工具触发率(应调)：{summary['tool_recall_when_expected']}  |  "
        f"工具误调率(不应调)：{summary['tool_false_trigger_rate']}  |  "
        f"工具调用成功率：{summary['tool_call_success_rate']}"
    )
    print(f"job_match 内部标记泄漏率：{summary['job_match_format_leak_rate']}")
    print(f"TTFT(ms)：{summary['ttft_ms']}  |  总时延(ms)：{summary['latency_ms']}")
    print("分类指标：")
    for cat, v in summary["by_category"].items():
        print(
            f"  {cat:<15} n={v['n']:<3} 路由准确率={v['routing_acc']:.3f} "
            f"TTFT_avg={v['ttft_ms']['avg']}ms 总时延_avg={v['latency_ms']['avg']}ms"
        )
    print("混淆矩阵（行=期望，列=预测）：")
    for e, row in summary["confusion_matrix"].items():
        print(f"  {e:<15} -> {row}")
    print(f"Token：{summary['tokens']}")
    print(f"成本估算(元)：{summary['cost_cny']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offer 陪跑 Agent 端到端评测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--golden", default=str(GOLDEN_FILE))
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    parser.add_argument("--filter", default="", help="按 id 或 tag 过滤")
    parser.add_argument("--keep-conversations", action="store_true", help="保留测试会话不删除")
    cli_args = parser.parse_args()

    s, r = evaluate(cli_args)
    write_reports(s, r)
    print_summary(s)
    print(f"\n报告已写入：{REPORT_DIR / 'latest.json'} 和 {REPORT_DIR / 'badcases.md'}")
