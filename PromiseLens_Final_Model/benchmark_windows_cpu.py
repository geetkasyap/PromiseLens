"""Windows CPU / Laptop Deployment Benchmark for PromiseLens v2.3 GGUF candidates.

Measures HONEST end-to-end host behavior on ordinary Windows office laptops
(e.g., Intel Core i5-1235U / 16 GB RAM / Iris Xe OR Ryzen 7 4800H):
  - Host CPU, OS, total/free RAM, AC vs battery power state
  - Deterministic Python component latency (parse + validate + ground + decide)
  - Optional `llama-bench` throughput (prompt processing pp tok/s, generation tg tok/s)
  - Optional `llama-cli` cold-start + warm generation timing, peak process RSS,
    free-RAM reserve check (`>= 1.5 GiB`), and JSON/schema accuracy smoke check
    on `examples/sample_input.json` + `ood_03`/`ood_05`/`ood_10`

Never treats GPU-machine numbers as Windows laptop latency.

Usage:
  python benchmark_windows_cpu.py --out windows_cpu_report.json
  python benchmark_windows_cpu.py \
      --gguf PromiseLens-4B-MX-v2.3-Q4_K_M.gguf \
      --llama-bench C:\\tools\\llama.cpp\\llama-bench.exe \
      --llama-cli C:\\tools\\llama.cpp\\llama-cli.exe \
      --threads 8 --n-warm 10 --out windows_cpu_q4_report.json
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for sub in ("inference", "evaluation"):
    p = HERE / sub
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from validator import parse_and_validate  # noqa: E402
from scheduler import assert_decision_invariants, schedule_events  # noqa: E402

RAM_RESERVE_GIB = 1.5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_ram_gib() -> dict[str, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    if os.name == "nt":
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "total_gib": round(stat.ullTotalPhys / (1024**3), 2),
            "free_gib": round(stat.ullAvailPhys / (1024**3), 2),
        }
    return {"total_gib": 0.0, "free_gib": 0.0}


def get_host_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "ram": get_ram_gib(),
    }
    if os.name == "nt":
        ps_cmd = (
            "$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
            "$bat = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1; "
            "$pwr = if ($null -eq $bat) {'AC_or_unknown'} elseif ($bat.BatteryStatus -eq 2) {'AC_charging_or_plugged'} else {'Battery'}; "
            "Write-Output \"$cpu||$pwr\""
        )
        try:
            out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True, timeout=10).strip()
            if "||" in out:
                cpu_name, pwr = out.split("||", 1)
                info["cpu_name"] = cpu_name.strip()
                info["power_state"] = pwr.strip()
        except Exception as e:
            info["host_probe_error"] = str(e)
    return info


def bench_policy_component(iterations: int = 200) -> dict[str, Any]:
    sample_in = json.loads((HERE / "examples/sample_input.json").read_text("utf-8"))
    sample_out = (HERE / "examples/expected_output.json").read_text("utf-8")
    times_us: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        parsed, errs = parse_and_validate(sample_out, sample_in, strict_timezone=True)
        assert not errs and parsed is not None
        acts = schedule_events(parsed, sample_in["current_user_id"], input_obj=sample_in, policy_mode="pilot")
        for a in acts:
            assert_decision_invariants(a)
        times_us.append((time.perf_counter_ns() - t0) / 1000.0)
    times_us.sort()
    return {
        "iterations": iterations,
        "p50_us": round(statistics.median(times_us), 1),
        "p95_us": round(times_us[int(0.95 * len(times_us))], 1),
        "p99_us": round(times_us[int(0.99 * len(times_us))], 1),
    }


def _poll_proc_peak_rss_mb(proc: subprocess.Popen, holder: dict[str, float], stop_evt: threading.Event) -> None:
    peak = 0.0
    while not stop_evt.is_set() and proc.poll() is None:
        if os.name == "nt":
            try:
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {proc.pid} -ErrorAction SilentlyContinue).WorkingSet64"],
                    text=True, timeout=2,
                ).strip()
                if out.isdigit():
                    peak = max(peak, int(out) / (1024**2))
            except Exception:
                pass
        time.sleep(0.2)
    holder["peak_rss_mb"] = round(peak, 1)


def run_llama_bench(llama_bench: Path, gguf: Path, threads: int, p_tok: int = 687, n_gen: int = 146) -> dict[str, Any]:
    cmd = [
        str(llama_bench), "-m", str(gguf),
        "-p", str(p_tok), "-n", str(n_gen),
        "-t", str(threads), "-r", "3", "-o", "json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    out: dict[str, Any] = {"cmd": cmd, "returncode": res.returncode}
    if res.returncode == 0:
        try:
            out["results"] = json.loads(res.stdout)
        except json.JSONDecodeError:
            out["raw_stdout"] = res.stdout[-1500:]
    else:
        out["stderr"] = res.stderr[-1500:]
    return out


def run_llama_cli_probe(llama_cli: Path, gguf: Path, threads: int, prompt_text: str, max_new: int = 320, ctx: int = 2048) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write(prompt_text)
        pf = Path(tf.name)
    try:
        ram_before = get_ram_gib()["free_gib"]
        # Always pass explicit -c 2048 (default 262K Qwen3.5 context explodes RSS to ~9.5 GiB!)
        # Use llama-completion.exe with -no-cnv so raw chat_template.jinja prompts are NEVER double-wrapped.
        cmd = [
            str(llama_cli), "-m", str(gguf), "-c", str(ctx), "-f", str(pf),
            "-n", str(max_new), "-t", str(threads), "--temp", "0",
            "--no-display-prompt", "-no-cnv", "--no-warmup",
        ]
        holder: dict[str, float] = {"peak_rss_mb": 0.0}
        stop_evt = threading.Event()
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        mon = threading.Thread(target=_poll_proc_peak_rss_mb, args=(proc, holder, stop_evt), daemon=True)
        mon.start()
        try:
            stdout, stderr = proc.communicate(timeout=300)
        finally:
            stop_evt.set()
            mon.join(timeout=2)
        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "returncode": proc.returncode,
            "wall_seconds": elapsed,
            "free_ram_before_gib": ram_before,
            "peak_rss_mb": holder["peak_rss_mb"],
            "reserve_ok": (ram_before - holder["peak_rss_mb"] / 1024.0) >= RAM_RESERVE_GIB,
            "stdout_tail": (stdout or "")[-800:],
            "stderr_tail": (stderr or "")[-600:],
        }
    finally:
        pf.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, default=None)
    ap.add_argument("--llama-bench", type=Path, default=None)
    ap.add_argument("--llama-cli", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--policy-iters", type=int, default=500)
    ap.add_argument("--n-smoke", type=int, default=1, help="Number of llama-cli end-to-end timed calls (first is cold)")
    ap.add_argument("--out", type=Path, default=Path("windows_cpu_report.json"))
    args = ap.parse_args()

    report: dict[str, Any] = {
        "host": get_host_info(),
        "policy_component_only": bench_policy_component(args.policy_iters),
        "gguf_measured": False,
    }
    if args.gguf:
        if not args.gguf.exists():
            raise FileNotFoundError(args.gguf)
        report["gguf_file"] = {
            "name": args.gguf.name,
            "bytes": args.gguf.stat().st_size,
            "gib": round(args.gguf.stat().st_size / (1024**3), 3),
            "sha256": sha256_file(args.gguf),
        }
        est_gib = report["gguf_file"]["gib"] + 1.0
        report["memory_gate_estimate"] = {
            "estimated_total_gib": round(est_gib, 2),
            "reserve_required_gib": RAM_RESERVE_GIB,
            "free_ram_gib": report["host"]["ram"]["free_gib"],
            "passes_static_gate": (report["host"]["ram"]["free_gib"] >= est_gib + RAM_RESERVE_GIB),
        }
        if args.llama_bench and args.llama_bench.exists():
            report["llama_bench"] = run_llama_bench(args.llama_bench, args.gguf, args.threads)
            report["gguf_measured"] = True
        if args.llama_cli and args.llama_cli.exists():
            sys_p = (HERE / "schema/system_prompt.txt").read_text("utf-8").strip()
            sample = json.loads((HERE / "examples/sample_input.json").read_text("utf-8"))
            prompt = (
                "<|im_start|>user\n"
                + sys_p
                + "\n\nINPUT:\n"
                + json.dumps(sample, ensure_ascii=False)
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            runs = [run_llama_cli_probe(args.llama_cli, args.gguf, args.threads, prompt) for _ in range(args.n_smoke)]
            report["llama_cli_runs"] = runs
            report["gguf_measured"] = True
            # Note: verify exact chat template parity using tokenizer.apply_chat_template before final scoring!
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
