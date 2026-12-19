"""Token accounting per session from the stream-json transcript: result messages, else partial-message usage, else assistant events (lower bound)."""
import json

KEYS = ("input", "cache_write", "cache_write_1h", "cache_write_5m", "cache_read", "output", "thinking")


def _from_usage(u):
    cc = u.get("cache_creation") or {}
    return dict(input=u.get("input_tokens") or 0, cache_write=u.get("cache_creation_input_tokens") or 0,
                cache_write_1h=cc.get("ephemeral_1h_input_tokens") or 0, cache_write_5m=cc.get("ephemeral_5m_input_tokens") or 0,
                cache_read=u.get("cache_read_input_tokens") or 0, output=u.get("output_tokens") or 0,
                thinking=(u.get("output_tokens_details") or {}).get("thinking_tokens"))


def _sum(rows):
    out = {k: 0 for k in KEYS}
    for r in rows:
        for k in KEYS:
            out[k] += r.get(k) or 0
    return out


def session_tokens(transcript, prices=None):
    """prices: (input, output, cache read, cache write 1h) per token in USD, for a list-price estimate."""
    final, partial_ids, assistant, results, cur = {}, set(), {}, [], None
    with open(transcript) as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = d.get("type")
            if t == "stream_event":
                e = d.get("event") or {}
                if e.get("type") == "message_start":
                    msg = e.get("message") or {}
                    cur = msg.get("id"); partial_ids.add(cur)
                    final[cur] = _from_usage(msg.get("usage") or {})
                elif e.get("type") == "message_delta" and cur is not None and e.get("usage"):
                    r = _from_usage(e["usage"])
                    for k in KEYS:                       # the delta carries the final counts; keep start values it omits
                        if r.get(k):
                            final[cur][k] = r[k]
            elif t == "assistant":
                msg = d.get("message") or {}
                if msg.get("usage"):
                    assistant[msg.get("id")] = _from_usage(msg["usage"])
            elif t == "result":
                results.append(d)
    stream_rows = [final[i] for i in final] + [assistant[i] for i in assistant if i not in partial_ids]
    stream = dict(_sum(stream_rows), n_messages=len(set(final) | set(assistant)), n_messages_partial=len(partial_ids),
                  output_complete=bool(partial_ids) and all(i in partial_ids for i in assistant))
    # several result messages per session are possible; each usage covers its own segment (total_cost_usd is cumulative): sum them
    res = None
    rs = [r for r in results if r.get("usage")]
    if rs:
        res = _sum(_from_usage(r["usage"]) for r in rs)
        res.update(n_result_messages=len(rs), total_cost_usd_last=rs[-1].get("total_cost_usd"))
        mu = rs[-1].get("modelUsage") or {}
        res["by_model_last_result"] = {m: dict(input=v.get("inputTokens"), output=v.get("outputTokens"), cache_read=v.get("cacheReadInputTokens"),
                                               cache_write=v.get("cacheCreationInputTokens"), thinking=v.get("thinkingTokens"), cost_usd=v.get("costUSD"))
                                       for m, v in mu.items()}
        # messages after the last result (session ended by the runner) are only in the partial-message stream
        if stream["output_complete"] and stream["cache_read"] > res["cache_read"]:
            res = None
    best, source = (res, "result") if res else (stream, "stream_partial" if stream["output_complete"] else "stream_lower_bound")
    out = dict(best={k: best.get(k) for k in KEYS}, source=source, stream=stream, result=res,
               output_note="output includes thinking (API accounting)")
    if prices:
        pi, po, pr, pw = prices
        b = out["best"]
        out["list_cost_estimate"] = round(b["input"] * pi + b["output"] * po + b["cache_read"] * pr + b["cache_write"] * pw, 4)
    return out
