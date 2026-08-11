import argparse
import json
import os
import random
import re
import secrets
import statistics
import time
from dataclasses import dataclass
from typing import Any

import requests
from dotenv import load_dotenv
from litellm import completion_cost

load_dotenv(override=True)

PROVIDER = os.getenv("PROVIDER") or None
MODEL = os.getenv("MODEL") or "gpt-5.6-luna"
REASONING_EFFORT = os.getenv("REASONING") or None
BASE_URL = os.getenv("BASE_URL") or None

# Direct arm. By default this is OpenAI; for an OpenAI-compatible upstream
# (for example vLLM), BASE_URL becomes the direct endpoint automatically.
if os.getenv("BENCHMARK_DIRECT_URL"):
    DIRECT_URL = os.getenv("BENCHMARK_DIRECT_URL")
elif BASE_URL:
    DIRECT_URL = BASE_URL.rstrip("/") + "/chat/completions"
else:
    DIRECT_URL = "https://api.openai.com/v1/chat/completions"

INTOS_URL = os.getenv("INTOS_CHAT_URL", "http://localhost:4000/v1/chat/completions")
HEALTH_URL = os.getenv("INTOS_HEALTH_URL", "http://localhost:4000/health")

# The direct call uses the generic upstream key first, then the OpenAI key.
# No key is required for an unauthenticated local OpenAI-compatible server.
DIRECT_API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")

DELAY_SECONDS = float(os.getenv("INTOS_BENCHMARK_DELAY", "5.0"))
TIMEOUT_SECONDS = float(os.getenv("INTOS_BENCHMARK_TIMEOUT", "300"))


def pricing_model() -> str:
    """Return the model key LiteLLM should use for price lookup."""
    if "/" in MODEL and MODEL.split("/", 1)[0] in {
        "openai", "anthropic", "azure", "azure_ai", "bedrock", "vertex_ai",
        "gemini", "ollama", "ollama_chat", "groq", "mistral", "cohere",
        "together_ai", "fireworks_ai", "deepseek", "xai", "openrouter",
        "huggingface", "replicate", "watsonx", "perplexity",
    }:
        return MODEL
    return f"{PROVIDER}/{MODEL}" if PROVIDER else MODEL


def response_cost(data: dict[str, Any]) -> float | None:
    """
    Estimate per-request cost from LiteLLM's maintained model cost map.

    Providers normally return usage, not a price for the individual request.
    If LiteLLM does not know the model/pricing (common for self-hosted models),
    return None and keep the benchmark running.
    """
    try:
        value = completion_cost(
            completion_response=data,
            model=pricing_model(),
        )
        return float(value)
    except Exception:
        return None


@dataclass
class Case:
    name: str
    messages: list[dict[str, Any]]
    expected: str


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def fenced(value: Any) -> str:
    return "```json\n" + compact(value) + "\n```"


def normalize(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    text = text.replace("```", "")
    text = re.sub(r"^\s*answer\s*:\s*", "", text, flags=re.I)
    return re.sub(r"\s+", "", text.strip().strip('"').strip("'").replace(",", "")).lower()



def customers(seed: int, count: int = 80) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    countries = ["AE", "US", "GB", "DE", "SG"]
    cities = {
        "AE": ["Dubai", "Abu Dhabi"], "US": ["Miami", "Austin"],
        "GB": ["London", "Manchester"], "DE": ["Berlin", "Munich"],
        "SG": ["Singapore"],
    }
    rows = []
    for i in range(1, count + 1):
        country = rng.choice(countries)
        rows.append({
            "customer_id": f"C{seed % 1000:03d}-{i:04d}",
            "name": f"Customer {seed % 1000:03d}-{i}",
            "address": {"city": rng.choice(cities[country]), "country": country},
            "metrics": {"revenue": rng.randint(1000, 30000), "risk_score": rng.randint(1, 100)},
            "plan": {"tier": rng.choice(["standard", "premium", "enterprise"]), "active": rng.random() < 0.8},
        })
    rng.shuffle(rows)
    return rows


def orders(seed: int, customer_ids: list[str], count: int = 90) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(1, count + 1):
        rows.append({
            "order_id": f"O{seed % 1000:03d}-{i:04d}",
            "customer_id": rng.choice(customer_ids),
            "money": {"amount": rng.randint(100, 10000), "currency": "AED"},
            "state": {"status": "open" if rng.random() < 0.42 else "closed", "priority": "high" if rng.random() < 0.2 else "normal"},
        })
    rng.shuffle(rows)
    return rows


def invoices(seed: int, customer_ids: list[str], count: int = 90) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(1, count + 1):
        rows.append({
            "invoice_id": f"INV-{seed % 1000:03d}-{i:04d}",
            "customer_id": rng.choice(customer_ids),
            "amount": rng.randint(250, 9000),
            "status": "open" if rng.random() < 0.37 else "paid",
            "department": rng.choice(["sales", "ops", "finance"]),
        })
    rng.shuffle(rows)
    return rows


def build_cases() -> list[Case]:
    cases: list[Case] = []

    # 1. Nested JSON in prose.
    c = customers(810101, 100)
    winner = max(c, key=lambda x: x["metrics"]["revenue"])
    cases.append(Case(
        "nested_json_in_prose",
        [{"role": "user", "content": "CRM snapshot:\n" + fenced({"customers": c}) + "\nWhich customer has the highest metrics.revenue? Return exactly CUSTOMER_ID|REVENUE."}],
        f'{winner["customer_id"]}|{winner["metrics"]["revenue"]}',
    ))

    # 2. Nested filter/count.
    c = customers(810202, 110)
    expected = sum(x["address"]["country"] == "AE" and x["plan"]["active"] and x["metrics"]["risk_score"] >= 50 for x in c)
    cases.append(Case(
        "prose_rule_plus_json",
        [{"role": "user", "content": "Rule: count only active AE customers with risk_score >= 50.\n\n" + fenced({"customers": c}) + "\n\nReturn only the integer."}],
        str(expected),
    ))

    # 3. Two JSON segments in one message + join.
    c = customers(810301, 70)
    o = orders(810302, [x["customer_id"] for x in c], 100)
    by_id = {x["customer_id"]: x for x in c}
    winner = max((x for x in o if x["state"]["status"] == "open"), key=lambda x: x["money"]["amount"])
    owner = by_id[winner["customer_id"]]
    cases.append(Case(
        "two_json_segments_join",
        [{"role": "user", "content": "CUSTOMERS\n" + fenced({"customers": c}) + "\n\nORDERS\n" + fenced({"orders": o}) + "\n\nFind the open order with highest money.amount and identify the customer. Return exactly CUSTOMER_ID|CUSTOMER_NAME|ORDER_ID|AMOUNT."}],
        f'{owner["customer_id"]}|{owner["name"]}|{winner["order_id"]}|{winner["money"]["amount"]}',
    ))

    # 4. Three JSON segments + aggregate.
    ids = [f"C401-{i:04d}" for i in range(1, 50)]
    inv = invoices(810401, ids, 120)
    chunks = [inv[:40], inv[40:80], inv[80:]]
    total = sum(x["amount"] for x in inv if x["status"] == "open")
    cases.append(Case(
        "three_json_segments_sum",
        [{"role": "user", "content": "Treat all three batches as one invoice ledger.\n\nA\n" + fenced({"invoices": chunks[0]}) + "\n\nB\n" + fenced({"invoices": chunks[1]}) + "\n\nC\n" + fenced({"invoices": chunks[2]}) + "\n\nSum amount for all open invoices across all batches. Return only the integer."}],
        str(total),
    ))

    # 5. Multiple messages containing full JSON strings.
    c = customers(810501, 65)
    o = orders(810502, [x["customer_id"] for x in c], 95)
    by_id = {x["customer_id"]: x for x in c}
    eligible = [x for x in o if x["state"]["status"] == "open" and by_id[x["customer_id"]]["plan"]["active"]]
    winner = max(eligible, key=lambda x: x["money"]["amount"])
    cases.append(Case(
        "multiple_json_messages",
        [
            {"role": "user", "content": "Customers follow."},
            {"role": "user", "content": compact({"customers": c})},
            {"role": "user", "content": compact({"orders": o})},
            {"role": "user", "content": "Among open orders belonging to active customers, find the highest money.amount. Return exactly CUSTOMER_ID|ORDER_ID|AMOUNT."},
        ],
        f'{winner["customer_id"]}|{winner["order_id"]}|{winner["money"]["amount"]}',
    ))

    # 6. One JSON object with multiple arrays.
    c = customers(810601, 70)
    o = orders(810602, [x["customer_id"] for x in c], 100)
    inv = invoices(810603, [x["customer_id"] for x in c], 80)
    by_id = {x["customer_id"]: x for x in c}
    eligible = [x for x in o if x["state"]["status"] == "open" and x["state"]["priority"] == "high" and by_id[x["customer_id"]]["address"]["country"] == "AE"]
    if not eligible:
        o[0]["state"]["status"] = "open"; o[0]["state"]["priority"] = "high"; by_id[o[0]["customer_id"]]["address"]["country"] = "AE"; eligible = [o[0]]
    winner = max(eligible, key=lambda x: x["money"]["amount"])
    cases.append(Case(
        "single_json_multiple_arrays",
        [{"role": "user", "content": fenced({"customers": c, "orders": o, "invoices": inv}) + "\nAmong open high-priority orders belonging to AE customers, find the highest money.amount. Return exactly CUSTOMER_ID|ORDER_ID|AMOUNT."}],
        f'{winner["customer_id"]}|{winner["order_id"]}|{winner["money"]["amount"]}',
    ))

    # 7. Irregular metadata + regular table.
    c = customers(810701, 100)
    target = c[31]
    payload = {"request_id": "req-810701", "customers": c, "metadata": {"filters": ["active", "premium"], "debug": {"trace": ["crm", "v2"], "flags": {"fresh": True}}, "notes": ["free-form", 17, {"kind": "source", "value": "CRM"}]}}
    cases.append(Case(
        "irregular_metadata",
        [{"role": "user", "content": fenced(payload) + f'\nFor {target["customer_id"]}, return exactly CITY|COUNTRY|TIER|RISK_SCORE.'}],
        f'{target["address"]["city"]}|{target["address"]["country"]}|{target["plan"]["tier"]}|{target["metrics"]["risk_score"]}',
    ))

    # 8. Non-JSON code fence + JSON fence.
    ids = [f"C801-{i:04d}" for i in range(1, 50)]
    inv = invoices(810801, ids, 95)
    expected = sum(x["status"] == "open" and x["department"] == "finance" for x in inv)
    cases.append(Case(
        "code_plus_json",
        [{"role": "user", "content": "Documentation only:\n```sql\nSELECT * FROM invoices;\n```\nActual snapshot:\n" + fenced({"invoices": inv}) + "\nHow many invoices are both open and in finance? Return only the integer."}],
        str(expected),
    ))

    # 9. Two tool results; control-plane tool calls must remain valid.
    c = customers(810901, 70)
    o = orders(810902, [x["customer_id"] for x in c], 100)
    by_id = {x["customer_id"]: x for x in c}
    winner = max((x for x in o if x["state"]["status"] == "open"), key=lambda x: x["money"]["amount"])
    owner = by_id[winner["customer_id"]]
    cases.append(Case(
        "two_tool_results",
        [
            {"role": "user", "content": "Find the highest-value open order and identify the customer. Return exactly CUSTOMER_ID|CUSTOMER_NAME|ORDER_ID|AMOUNT."},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_customers", "type": "function", "function": {"name": "fetch_customers", "arguments": "{}"}},
                {"id": "call_orders", "type": "function", "function": {"name": "fetch_orders", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call_customers", "content": compact({"customers": c})},
            {"role": "tool", "tool_call_id": "call_orders", "content": compact({"orders": o})},
        ],
        f'{owner["customer_id"]}|{owner["name"]}|{winner["order_id"]}|{winner["money"]["amount"]}',
    ))

    # 10. Multi-segment with important prose between datasets.
    c = customers(811001, 75)
    o = orders(811002, [x["customer_id"] for x in c], 110)
    by_id = {x["customer_id"]: x for x in c}
    eligible = [x for x in o if x["state"]["status"] == "open" and by_id[x["customer_id"]]["plan"]["active"] and by_id[x["customer_id"]]["address"]["country"] == "AE"]
    if not eligible:
        o[0]["state"]["status"] = "open"; by_id[o[0]["customer_id"]]["plan"]["active"] = True; by_id[o[0]["customer_id"]]["address"]["country"] = "AE"; eligible = [o[0]]
    winner = max(eligible, key=lambda x: x["money"]["amount"])
    cases.append(Case(
        "json_prose_json",
        [{"role": "user", "content": "CUSTOMERS\n" + fenced({"customers": c}) + "\n\nBusiness rule: only active AE customers qualify.\n\nORDERS\n" + fenced({"orders": o}) + "\n\nAmong qualifying customers, find the highest-value open order. Return exactly CUSTOMER_ID|ORDER_ID|AMOUNT."}],
        f'{winner["customer_id"]}|{winner["order_id"]}|{winner["money"]["amount"]}',
    ))

    return cases


def payload(case: Case) -> dict[str, Any]:
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"BENCHMARK_NONCE={secrets.token_hex(12)}\n"
                    "Use all relevant supplied context. Process all relevant records before answering. "
                    "Return only the requested value. No explanation. No markdown."
                ),
            },
            *case.messages,
        ],
    }
    if REASONING_EFFORT:
        body["reasoning_effort"] = REASONING_EFFORT
    return body


def call(session: requests.Session, url: str, body: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    headers = {"Content-Type": "application/json"}
    if DIRECT_API_KEY:
        headers["Authorization"] = f"Bearer {DIRECT_API_KEY}"

    response = session.post(
        url,
        headers=headers,
        json=body,
        timeout=TIMEOUT_SECONDS,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    try:
        data = response.json()
    except Exception:
        data = {"raw": response.text}

    if response.status_code >= 400:
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            message = error.get("message") or str(error)
        else:
            message = data.get("detail") if isinstance(data, dict) else None
            message = message or data.get("raw") if isinstance(data, dict) else None
            message = message or str(data)
        raise RuntimeError(
            f"API request failed ({response.status_code}) at {url}: {message}"
        )

    usage = data.get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_tokens = usage.get("prompt_tokens")
    cached_tokens = prompt_details.get("cached_tokens", 0) or 0
    completion_tokens = usage.get("completion_tokens")
    reasoning_tokens = completion_details.get("reasoning_tokens", 0) or 0
    answer = data.get("choices", [{}])[0].get("message", {}).get("content") or ""
    return {
        "status": response.status_code,
        "answer": answer,
        "prompt": prompt_tokens,
        "cached": cached_tokens,
        "reasoning": reasoning_tokens,
        "completion": completion_tokens,
        "cost": response_cost(data),
        "latency": latency_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1, help="First case to run (1-based)")
    parser.add_argument("--end", type=int, default=None, help="Last case to run (inclusive)")
    args = parser.parse_args()

    try:
        health = requests.get(HEALTH_URL, timeout=5)
        health.raise_for_status()
        version = health.json().get("version", "unknown")
    except Exception as exc:
        raise RuntimeError(
            "INTOS Processor is not running. Start it with: uvicorn main:app --port 4000"
        ) from exc

    all_cases = build_cases()
    start = max(1, args.start)
    end = min(len(all_cases), args.end or len(all_cases))
    if start > end:
        raise RuntimeError(f"Invalid case range: --start {start} --end {end}")

    selected = list(enumerate(all_cases[start - 1:end], start=start))
    direct_session = requests.Session()
    intos_session = requests.Session()
    results = []

    print("INTOS Processor API Benchmark — Direct vs Processor")
    print("=" * 82)
    print(f"Processor:       {version}")
    print(f"Model:           {MODEL}")
    print(f"Reasoning:       {REASONING_EFFORT or 'provider default'}")
    print(f"Direct endpoint: {DIRECT_URL}")
    print("Cost source:     LiteLLM model cost map (when available)")
    print(f"Cases/arm:       {len(selected)} ({start}-{end} of {len(all_cases)})")
    print(f"Total LLM calls: {len(selected) * 2}")
    print(f"Delay:           {DELAY_SECONDS:.1f}s")
    print()

    for position, (case_number, case) in enumerate(selected):
        # Preserve the same alternating order as a full benchmark run.
        order = ["direct", "intos"] if (case_number - 1) % 2 == 0 else ["intos", "direct"]
        pair = {}
        print(f"[{case_number:02d}/{len(all_cases):02d}] {case.name}")

        transport_failed = False
        for j, arm in enumerate(order):
            try:
                result = call(
                    direct_session if arm == "direct" else intos_session,
                    DIRECT_URL if arm == "direct" else INTOS_URL,
                    payload(case),
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                transport_failed = True
                print(f"  {arm:6s} TRANSPORT ERROR: {exc}")
                print("  pair   skipped; no automatic retry to avoid accidentally billing the same completion twice")
                break

            result["correct"] = normalize(result["answer"]) == normalize(case.expected)
            pair[arm] = result
            cost_text = (
                f"${result['cost']:.6f}"
                if isinstance(result["cost"], (int, float))
                else "n/a"
            )
            print(
                f"  {arm:6s} correct={str(result['correct']):5s} | "
                f"prompt={result['prompt']} | reasoning={result['reasoning']} | "
                f"cost={cost_text} | latency={result['latency']:.1f}ms"
            )
            if j < len(order) - 1 and DELAY_SECONDS:
                time.sleep(DELAY_SECONDS)

        if not transport_failed and "direct" in pair and "intos" in pair:
            direct, intos = pair["direct"], pair["intos"]
            prompt_save = 1 - intos["prompt"] / direct["prompt"]
            if (
                isinstance(direct["cost"], (int, float))
                and isinstance(intos["cost"], (int, float))
                and direct["cost"] > 0
            ):
                cost_text = f"{(1 - intos['cost'] / direct['cost']) * 100:+.2f}%"
            else:
                cost_text = "n/a"
            print(f"  pair   prompt save={prompt_save * 100:+.2f}% | cost save={cost_text}")
            if not direct["correct"] or not intos["correct"]:
                print(f"  review expected={case.expected!r} direct={direct['answer']!r} intos={intos['answer']!r}")
            results.append((case, direct, intos))

        print()
        if position < len(selected) - 1 and DELAY_SECONDS:
            time.sleep(DELAY_SECONDS)

    if not results:
        print("=" * 82)
        print("No complete pairs to summarize.")
        return

    direct_correct = sum(d["correct"] for _, d, _ in results)
    intos_correct = sum(x["correct"] for _, _, x in results)
    direct_prompt = sum(d["prompt"] for _, d, _ in results)
    intos_prompt = sum(x["prompt"] for _, _, x in results)
    direct_reasoning = sum(d["reasoning"] for _, d, _ in results)
    intos_reasoning = sum(x["reasoning"] for _, _, x in results)
    direct_completion = sum(d["completion"] for _, d, _ in results)
    intos_completion = sum(x["completion"] for _, _, x in results)
    cost_pairs = [
        (d["cost"], x["cost"])
        for _, d, x in results
        if isinstance(d["cost"], (int, float))
        and isinstance(x["cost"], (int, float))
    ]
    direct_cost = sum(d for d, _ in cost_pairs) if cost_pairs else None
    intos_cost = sum(x for _, x in cost_pairs) if cost_pairs else None
    direct_latency = [d["latency"] for _, d, _ in results]
    intos_latency = [x["latency"] for _, _, x in results]
    direct_cached = sum(d["cached"] for _, d, _ in results)
    intos_cached = sum(x["cached"] for _, _, x in results)

    print("=" * 82)
    print("SUMMARY")
    print("=" * 82)
    if len(results) != len(selected):
        print(f"Complete pairs:        {len(results)}/{len(selected)} (transport-error pairs excluded)")
    print(f"Direct accuracy:       {direct_correct}/{len(results)}")
    print(f"INTOS accuracy:        {intos_correct}/{len(results)}")
    print()
    print(f"Provider prompt:       {direct_prompt} -> {intos_prompt}")
    print(f"Prompt reduction:      {(1 - intos_prompt / direct_prompt) * 100:.2f}%")
    print(f"Reasoning tokens:      {direct_reasoning} -> {intos_reasoning}")
    print(f"Completion tokens:     {direct_completion} -> {intos_completion}")
    print()
    if direct_cost is not None and intos_cost is not None and direct_cost > 0:
        print(f"Full-cycle cost:       ${direct_cost:.6f} -> ${intos_cost:.6f}")
        print(f"Full-cycle reduction:  {(1 - intos_cost / direct_cost) * 100:.2f}%")
        if len(cost_pairs) != len(results):
            print(f"Costed pairs:          {len(cost_pairs)}/{len(results)}")
    else:
        print("Full-cycle cost:       n/a (model pricing not found by LiteLLM)")
    print(f"Median latency:        {statistics.median(direct_latency):.1f}ms -> {statistics.median(intos_latency):.1f}ms")
    print(f"Cached tokens:         {direct_cached} -> {intos_cached}")


if __name__ == "__main__":
    main()
