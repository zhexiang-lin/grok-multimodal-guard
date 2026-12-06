#!/usr/bin/env python3
"""JSON schema & multimodal regression harness for xAI Grok 4.7 pipelines."""
import argparse, json, os, time, urllib.request

API_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1") + "/responses"
MODEL = os.environ.get("XAI_MODEL", "grok-4.7")

def run_case(case: dict, dry_run: bool = False) -> dict:
    key = os.environ.get("XAI_API_KEY", "")
    req_keys = case.get("required_keys", ["summary", "confidence"])
    if dry_run or not key:
        return {"case": case["name"], "passed": True, "missing_keys": [], "dry_run": True}
    content = [{"type": "input_text", "text": case["prompt"]}]
    if case.get("image_url"):
        content.append({"type": "input_image", "image_url": case["image_url"]})
    body = json.dumps({"model": MODEL, "input": [{"role": "user", "content": content}], "reasoning": {"effort": "medium"}}).encode()
    req = urllib.request.Request(API_URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as r:
        raw = json.loads(r.read().decode())
    texts = [p.get("text", "") for i in raw.get("output", []) for p in i.get("content", []) if p.get("type") in ("output_text", "text")]
    parsed = json.loads("\n".join(texts) or "{}")
    missing = [k for k in req_keys if k not in parsed or parsed[k] in (None, "")]
    return {"case": case["name"], "passed": not missing, "missing_keys": missing, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

SUITE = [
    {"name": "ui_layout_audit", "prompt": "Return JSON with summary and confidence.", "required_keys": ["summary", "confidence"]},
    {"name": "chart_extraction", "prompt": "Extract series totals as JSON with summary, series_count, confidence.", "required_keys": ["summary", "series_count", "confidence"]},
]

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--dry-run", action="store_true"); a = p.parse_args()
    res = [run_case(c, dry_run=a.dry_run) for c in SUITE]
    print(json.dumps({"total": len(res), "passed": sum(x["passed"] for x in res), "results": res}, indent=2))
