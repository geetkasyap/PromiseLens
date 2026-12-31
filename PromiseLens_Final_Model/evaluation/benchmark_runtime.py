"""Windows & CPU/GPU hardware qualification harness (Audit §09, Windows Design §09).

Measures what is genuinely available on the current machine (never fabricates LLM throughput!):
- Always records OS, CPU, visible & free RAM, GPU (if `nvidia-smi` present), Python version.
- Always measures warm parse + strict validate + fail-closed policy latency (p50/p95/p99).
- Optional `--gguf` mode wraps `llama-bench` with `-p 687 -n 146` and thread sweeps (`2,4,6`).
- Enforces the Windows Design §09 trial reserve rule (estimated peak + 1.5 GiB <= available RAM).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "inference"))

from scheduler import DEFAULT_LEAD_MINUTES, schedule_events  # noqa: E402
from validator import parse_and_validate  # noqa: E402


def _percentile(sorted_vals: list[float], pct: int) -> float:
    idx = max(0, math.ceil(len(sorted_vals) * pct / 100) - 1)
    return round(sorted_vals[idx], 3)


def collect_host_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    if sys.platform == "win32":
        try:
            ps = (
                "Get-CimInstance Win32_OperatingSystem | "
                "Select-Object Caption,@{n='TotalGiB';e={[math]::Round($_.TotalVisibleMemorySize/1MB,2)}},"
                "@{n='FreeGiB';e={[math]::Round($_.FreePhysicalMemory/1MB,2)}} | ConvertTo-Json -Compress"
            )
            raw = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=15).strip()
            info["windows_memory"] = json.loads(raw)
        except Exception as exc:
            info["windows_memory_error"] = str(exc)
        try:
            cpu = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=15,
            ).strip()
            info["cpu_name"] = cpu
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            info["nvidia_gpu"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
                text=True,
                timeout=10,
            ).strip()
        except Exception as exc:
            info["nvidia_gpu_error"] = str(exc)
    return info


def measure_policy_component(rounds: int = 10) -> dict[str, Any]:
    rows = []
    for sp, name in [("test", "test"), ("challenge", "challenge"), ("ood", "realworld_ood_probe")]:
        gmap = {
            json.loads(l)["id"]: json.loads(l)
            for l in (ROOT / f"benchmark/{name}.jsonl").read_text("utf-8").splitlines()
            if l.strip()
        }
        pmap = [
            json.loads(l)
            for l in (ROOT / f"results/final_test/s2_{sp}.jsonl").read_text("utf-8").splitlines()
            if l.strip()
        ]
        for p in pmap:
            rows.append((gmap[p["id"]]["input"], p["raw_prediction"]))

    timings_us: list[float] = []
    for _ in range(rounds):
        for inp, raw in rows:
            t0 = perf_counter_ns()
            obj, errs = parse_and_validate(raw, inp)
            if errs or obj is None:
                raise RuntimeError(f"Unexpected invalid stored output: {errs}")
            schedule_events(obj, inp["current_user_id"], inp.get("scheduling_policy"), lead_minutes=DEFAULT_LEAD_MINUTES, input_obj=inp, policy_mode="hardened")
            timings_us.append((perf_counter_ns() - t0) / 1000.0)
    timings_us.sort()
    return {
        "component": "strict_parse_validate_decide_hardened_only",
        "note": "No model load, tokenization, DB write, sync, UI, or notification included.",
        "calls": len(timings_us),
        "p50_us": _percentile(timings_us, 50),
        "p95_us": _percentile(timings_us, 95),
        "p99_us": _percentile(timings_us, 99),
    }


def memory_fit_gate(free_gib: float | None, artifact_gib: float, reserve_gib: float = 1.5) -> dict[str, Any]:
    if free_gib is None:
        return {"pass": None, "reason": "free_memory_unknown"}
    needed = round(artifact_gib + reserve_gib, 2)
    return {
        "free_gib": free_gib,
        "estimated_artifact_plus_runtime_gib": artifact_gib,
        "reserve_gib": reserve_gib,
        "total_needed_gib": needed,
        "pass": free_gib >= needed,
        "recommendation": "eligible_for_trial" if free_gib >= needed else "default_to_manual_or_smaller_model",
    }


def run_llama_bench(gguf_path: Path, llama_bench_bin: str = "llama-bench", threads: str = "2,4,6", ngl: int = 0) -> dict[str, Any]:
    cmd = [llama_bench_bin, "-m", str(gguf_path), "-ngl", str(ngl), "-t", threads, "-p", "687", "-n", "146", "-r", "5", "-o", "json"]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=600)
        return {"status": "ok", "command": cmd, "raw": json.loads(out)}
    except FileNotFoundError:
        return {"status": "unavailable", "reason": f"{llama_bench_bin} not found on PATH", "command": cmd}
    except Exception as exc:
        return {"status": "error", "reason": str(exc), "command": cmd}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, default=None, help="Optional converted GGUF artifact to run via llama-bench")
    parser.add_argument("--llama-bench", default="llama-bench")
    parser.add_argument("--threads", default="2,4,6")
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    host = collect_host_info()
    free_gib = host.get("windows_memory", {}).get("FreeGiB")
    rep: dict[str, Any] = {
        "host": host,
        "policy_component_timing": measure_policy_component(rounds=10),
        "memory_fit_estimates_hypothetical": {
            "4b_fp32_cpu_14.90gib_plus_runtime": memory_fit_gate(free_gib, 15.5),
            "4b_fp16_7.45gib_plus_runtime": memory_fit_gate(free_gib, 8.5),
            "4b_q4_1.86gib_plus_runtime_est": memory_fit_gate(free_gib, 3.0),
            "2b_q4_0.93gib_plus_runtime_est": memory_fit_gate(free_gib, 1.8),
            "0.8b_q4_0.37gib_plus_runtime_est": memory_fit_gate(free_gib, 1.0),
        },
        "llama_bench": run_llama_bench(args.gguf, args.llama_bench, args.threads, args.ngl) if args.gguf else {"status": "not_run_no_gguf"},
        "disclaimer": "Only policy_component_timing and host metrics are measured locally. LLM throughput requires exported GGUF/merged runtime.",
    }
    txt = json.dumps(rep, indent=2)
    print(txt)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
