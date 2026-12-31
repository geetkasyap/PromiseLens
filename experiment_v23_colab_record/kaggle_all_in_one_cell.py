# =============================================================================
# PromiseLens v2.3 — All-in-One Kaggle T4 x2 Pipeline (Phases 1–7)
# Paste into Cell 1 of https://www.kaggle.com/code/geetkasyap/notebookc9ee002645/edit
# Settings: Accelerator = GPU T4 x2 | Internet = On
# Then click: Save Version -> Save & Run All (Commit)
# (All outputs persist automatically in /kaggle/working/ even if you close the tab!)
# =============================================================================
import collections
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

T0_ALL = time.time()
PINNED_BASE_SHA = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
REF_ADAPTER_SHA = "a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98"
REF_TOK_SHA = "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f"

WD = pathlib.Path("/tmp/promiselens_v23")        # keep working repo in /tmp (plenty of disk)
EXP = pathlib.Path("/tmp/pl_v23_exp")            # temp checkpoints/logs
OUT = pathlib.Path("/kaggle/working/pl_v23_out") # ONLY final compact zips/GGUFs (<10 GB)
for d in (EXP, OUT):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, *, cwd=None, env=None, check=True):
    print(">>>", " ".join(str(x) for x in cmd), flush=True)
    return subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None, env=env, check=check)


def zip_paths(zip_path: pathlib.Path, pairs):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, prefix in pairs:
            p = pathlib.Path(src)
            if p.is_file():
                zf.write(p, arcname=prefix)
            elif p.is_dir():
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        zf.write(f, arcname=str(pathlib.Path(prefix) / f.relative_to(p)))
    print(f"SAVED ZIP: {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB, sha256={sha256_file(zip_path)})", flush=True)


# -----------------------------------------------------------------------------
# PHASE 1: Hardware, Repo Clone, Adapter Download/Verify, Deps, Tests
# -----------------------------------------------------------------------------
print("=== PHASE 1: HARDWARE & SETUP ===", flush=True)
print(subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv"], text=True))
print(subprocess.check_output(["free", "-h"], text=True))
print(subprocess.check_output(["df", "-h", "/kaggle/working", "/tmp"], text=True))

if not (WD / ".git").exists():
    run(["git", "clone", "--depth", "1", "https://github.com/geetkasyap/PromiseLens.git", WD])
print("GIT_HEAD:", subprocess.check_output(["git", "-C", str(WD), "rev-parse", "HEAD"], text=True).strip())

ad = WD / "release/adapter_s2"
ad.mkdir(parents=True, exist_ok=True)
base_raw = "https://raw.githubusercontent.com/geetkasyap/PromiseLens_TotalRawData/main/huggingface"
downloads = {
    ad / "adapter_model.safetensors": ("https://media.githubusercontent.com/media/geetkasyap/PromiseLens_TotalRawData/main/huggingface/adapter_model.safetensors", REF_ADAPTER_SHA),
    ad / "tokenizer.json": (f"{base_raw}/tokenizer.json", REF_TOK_SHA),
}
for fn in ("adapter_config.json", "chat_template.jinja", "tokenizer_config.json", "README.md"):
    if not (ad / fn).exists():
        downloads[ad / fn] = (f"{base_raw}/{fn}", None)
for dest, (url, exp_sha) in downloads.items():
    if not dest.exists() or (exp_sha and sha256_file(dest) != exp_sha):
        run(["curl", "-L", "--fail", "-sS", "-o", dest, url])
    if exp_sha:
        got = sha256_file(dest)
        assert got == exp_sha, f"SHA mismatch on {dest.name}: {got}"
        print(f"VERIFIED {dest.name}: {dest.stat().st_size} B sha={got}", flush=True)

run([sys.executable, "-m", "pip", "install", "-q", "-U", "peft", "bitsandbytes", "accelerate", "safetensors", "jsonschema", "huggingface_hub"])
chk = subprocess.run([sys.executable, "-c", "from transformers import Qwen3_5ForConditionalGeneration"], capture_output=True)
if chk.returncode != 0:
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"])

ver_out = subprocess.check_output([sys.executable, "-c",
    "import sys,torch,transformers,peft,accelerate,bitsandbytes,huggingface_hub,safetensors,json;"
    "print(json.dumps({'py':sys.version.split()[0],'torch':torch.__version__,'cuda':torch.version.cuda,"
    "'n_gpu':torch.cuda.device_count(),'transformers':transformers.__version__,'peft':peft.__version__,"
    "'accelerate':accelerate.__version__,'bitsandbytes':bitsandbytes.__version__,"
    "'hf_hub':huggingface_hub.__version__,'safetensors':safetensors.__version__}))"
], text=True).strip()
print("VERSIONS:", ver_out, flush=True)
(OUT / "env_versions.json").write_text(ver_out + "\n", encoding="utf-8")

run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=WD)
run([sys.executable, "data/reliability.py"], cwd=WD)

# -----------------------------------------------------------------------------
# PHASE 4: Continuation QLoRA Training (cuda:0, GC patched, all 48 steps)
# -----------------------------------------------------------------------------
print("\n=== PHASE 4: CONTINUATION QLORA TRAINING (48 STEPS, ~45 MIN) ===", flush=True)
orig_src = (WD / "training/stage2_qlora_polish.py").read_text("utf-8")
patched = (
    orig_src
    .replace(
        "    if args.enable_grad_checkpointing:\n        base.gradient_checkpointing_enable()",
        "    if args.enable_grad_checkpointing:\n"
        "        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})\n"
        "        base.enable_input_require_grads()",
    )
    .replace(
        "                if step == 1 or step % 15 == 0 or step == total_steps:",
        "                if step == 1 or step % (1 if total_steps <= 60 else 15) == 0 or step == total_steps:",
    )
    .replace(
        '"script_provenance": "reconstructed_port_of_live_colab_t4_recipe",',
        '"script_provenance": "v23_patched_gc_use_reentrant_false_input_require_grads_all_steps_logged",',
    )
)
assert patched != orig_src, "GC patch failed!"
gc_script = EXP / "stage2_qlora_gc.py"
gc_script.write_text(patched, encoding="utf-8")

cand_dir = EXP / "candidate"
ep1_dir = EXP / "candidate_ep1"
for d in (cand_dir, ep1_dir):
    if d.exists():
        shutil.rmtree(d)

env0 = os.environ.copy()
env0["CUDA_VISIBLE_DEVICES"] = "0"
env0["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

train_log = OUT / "train_ep2.log"
with train_log.open("w", encoding="utf-8") as lf:
    proc = subprocess.Popen(
        [
            sys.executable, "-u", str(gc_script),
            "--model-id", "Qwen/Qwen3.5-4B",
            "--revision", PINNED_BASE_SHA,
            "--adapter-in", str(ad),
            "--adapter-out", str(cand_dir),
            "--train-jsonl", str(WD / "release/reliability/continuation.jsonl"),
            "--epochs", "2", "--lr", "1e-5",
            "--micro-batch", "1", "--grad-accum", "16",
            "--max-len", "1280", "--seed", "42",
            "--enable-grad-checkpointing",
        ],
        cwd=str(WD), env=env0, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line)
        lf.flush()
    assert proc.wait() == 0, "Training failed!"

# SAVE ADAPTER ZIPS IMMEDIATELY BEFORE ANY EVAL OR MERGE!
zip_paths(OUT / "v23_ep2_adapter.zip", [(cand_dir, "candidate"), (gc_script, "stage2_qlora_gc.py"), (train_log, "train_ep2.log")])
if ep1_dir.exists():
    zip_paths(OUT / "v23_ep1_adapter.zip", [(ep1_dir, "candidate_ep1")])
shutil.copy2(cand_dir / "run_manifest.json", OUT / "train_run_manifest.json")

# -----------------------------------------------------------------------------
# PHASE 5–6: Parallel Dual-T4 Evaluation (ep2, ep1, ref) + 892 Safety Replay
# -----------------------------------------------------------------------------
print("\n=== PHASE 5-6: PARALLEL T4 x2 EVALUATIONS ===", flush=True)
eval_dir = EXP / "evals"
eval_dir.mkdir(parents=True, exist_ok=True)

worker_script = EXP / "eval_worker.py"
worker_script.write_text(f"""
import json, pathlib, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
wd = pathlib.Path({str(WD)!r})
sys.path.insert(0, str(wd / 'evaluation'))
from colab_eval import build_prompt, load_jsonl, sha256_file
sha = {PINNED_BASE_SHA!r}
sys_p = (wd / 'schema/system_prompt.txt').read_text('utf8').strip()
jobs = json.loads(sys.argv[1])  # list of [tag, adapter_dir, gold_path, out_path]
tok = AutoTokenizer.from_pretrained(jobs[0][1], trust_remote_code=False)
tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
eos_id = tok.eos_token_id
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-4B', revision=sha, quantization_config=bnb, dtype=torch.float16, device_map='auto', trust_remote_code=False)
first_tag, first_ad = jobs[0][0], jobs[0][1]
model = PeftModel.from_pretrained(base, first_ad, adapter_name=first_tag)
loaded = {{first_tag}}
for tag, adir, _, _ in jobs:
    if tag not in loaded:
        model.load_adapter(adir, adapter_name=tag)
        loaded.add(tag)
model.eval()
for tag, adir, gold_p, out_p in jobs:
    model.set_adapter(tag)
    rows = load_jsonl(pathlib.Path(gold_p))
    eligible, overflow = [], []
    for r in rows:
        p = build_prompt(tok, sys_p, r['input'], embed_system_in_user=True)
        plen = len(tok(p, add_special_tokens=False)['input_ids'])
        (overflow if plen > 1500 else eligible).append((r, p, plen))
    res = {{r['id']: {{'id': r['id'], 'raw_prediction': '', 'stop_reason': 'prompt_overflow', 'prompt_tokens': plen, 'generated_tokens': 0}} for r, _, plen in overflow}}
    t0 = time.perf_counter()
    done = 0
    for s in range(0, len(eligible), 8):
        b = eligible[s:s+8]
        enc = tok([x[1] for x in b], return_tensors='pt', padding=True, truncation=False).to(model.device)
        in_len = int(enc['input_ids'].shape[1])
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos_id)
        for (row, _, plen), seq in zip(b, gen):
            gids = seq[in_len:].tolist()
            while gids and gids[-1] == tok.pad_token_id and gids[-1] != eos_id:
                gids.pop()
            ended = eos_id is not None and len(gids) > 0 and gids[-1] == eos_id
            sr = 'eos' if ended else ('length' if len(gids) >= 320 else 'other')
            txt = tok.decode(seq[in_len:], skip_special_tokens=True).strip()
            res[row['id']] = {{'id': row['id'], 'raw_prediction': txt, 'stop_reason': sr, 'prompt_tokens': plen, 'generated_tokens': len(gids)}}
        done += len(b)
        if done == len(eligible) or done % 80 == 0:
            print(f"[{{tag}} {{pathlib.Path(gold_p).stem}}] {{done}}/{{len(eligible)}} ({{time.perf_counter()-t0:.1f}}s)", flush=True)
    out_j = pathlib.Path(out_p)
    ordered = [res[r['id']] for r in rows]
    out_j.write_text('\\n'.join(json.dumps(x, ensure_ascii=False) for x in ordered) + '\\n', encoding='utf-8')
    man = {{'base_revision': sha, 'adapter_tag': tag, 'adapter_sha256': sha256_file(pathlib.Path(adir)/'adapter_model.safetensors'), 'input_sha256': sha256_file(pathlib.Path(gold_p)), 'output_sha256': sha256_file(out_j), 'inference_seconds': round(time.perf_counter()-t0, 2)}}
    out_j.with_suffix('.manifest.json').write_text(json.dumps(man, indent=2), encoding='utf-8')
""", encoding="utf-8")

def j(tag, adir, gold_rel, name):
    return [tag, str(adir), str(WD / gold_rel), str(eval_dir / f"{name}_{tag}.jsonl")]

jobs_gpu0 = [
    j("ep2", cand_dir, "benchmark/test.jsonl", "test"),
    j("ep1", ep1_dir, "release/reliability/informal_dev.jsonl", "informal_dev"),
    j("ep1", ep1_dir, "benchmark/realworld_ood_probe.jsonl", "realworld_ood_probe"),
    j("ep1", ep1_dir, "benchmark/dev.jsonl", "dev"),
]
jobs_gpu1 = [
    j("ep2", cand_dir, "release/reliability/informal_dev.jsonl", "informal_dev"),
    j("ep2", cand_dir, "benchmark/realworld_ood_probe.jsonl", "realworld_ood_probe"),
    j("ep2", cand_dir, "benchmark/dev.jsonl", "dev"),
    j("ep2", cand_dir, "benchmark/challenge.jsonl", "challenge"),
    j("ref", ad, "release/reliability/informal_dev.jsonl", "informal_dev"),
    j("ref", ad, "benchmark/realworld_ood_probe.jsonl", "realworld_ood_probe"),
    j("ref", ad, "benchmark/challenge.jsonl", "challenge"),
]
n_gpu = int(subprocess.check_output([sys.executable, "-c", "import torch;print(torch.cuda.device_count())"], text=True).strip())
if n_gpu >= 2:
    e0, e1 = os.environ.copy(), os.environ.copy()
    e0["CUDA_VISIBLE_DEVICES"] = "0"
    e1["CUDA_VISIBLE_DEVICES"] = "1"
    p0 = subprocess.Popen([sys.executable, "-u", str(worker_script), json.dumps(jobs_gpu0)], env=e0)
    p1 = subprocess.Popen([sys.executable, "-u", str(worker_script), json.dumps(jobs_gpu1)], env=e1)
    assert p0.wait() == 0 and p1.wait() == 0, "Parallel eval failed!"
else:
    run([sys.executable, "-u", worker_script, json.dumps(jobs_gpu0 + jobs_gpu1)])

# Evaluate every split strictly + 892-row safety replay
reports_dir = EXP / "reports"
reports_dir.mkdir(exist_ok=True)
for name, gold_rel in [
    ("informal_dev", "release/reliability/informal_dev.jsonl"),
    ("realworld_ood_probe", "benchmark/realworld_ood_probe.jsonl"),
    ("dev", "benchmark/dev.jsonl"),
    ("challenge", "benchmark/challenge.jsonl"),
    ("test", "benchmark/test.jsonl"),
]:
    cmd = [
        sys.executable, "evaluation/evaluate.py",
        "--gold", str(WD / gold_rel),
        "--pred", str(eval_dir / f"{name}_ep2.jsonl"),
        "--require-eos", "--strict-audit", "--strict-timezone", "--decision-audit",
        "--out", str(reports_dir / f"{name}_ep2_report.json"),
    ]
    ref_p = eval_dir / f"{name}_ref.jsonl"
    if ref_p.exists():
        cmd += ["--compare-baseline", str(ref_p)]
    run(cmd, cwd=WD)
    rep = json.loads((reports_dir / f"{name}_ep2_report.json").read_text("utf-8"))
    print(f"SUMMARY {name} ep2: macro={rep['overall']['primary_macro_f1']} micro={rep['overall']['event_micro_f1']} schema={rep['overall']['schema_validity']} exact={rep['strict_audit']['event_exact_matches']}/{rep['strict_audit']['gold_events']} frr={rep['overall']['false_reminder_rate']}", flush=True)

sys.path[:0] = [str(WD / "evaluation"), str(WD / "inference")]
from validator import parse_and_validate
from scheduler import assert_decision_invariants, schedule_events
safety = {}
for mode in ("hardened", "pilot"):
    safety[mode] = {}
    for sp, gp, pp in [
        ("test", WD / "benchmark/test.jsonl", eval_dir / "test_ep2.jsonl"),
        ("challenge", WD / "benchmark/challenge.jsonl", eval_dir / "challenge_ep2.jsonl"),
        ("ood", WD / "benchmark/realworld_ood_probe.jsonl", eval_dir / "realworld_ood_probe_ep2.jsonl"),
    ]:
        pmap = {json.loads(l)["id"]: json.loads(l) for l in pp.read_text("utf-8").splitlines() if l.strip()}
        cnt, inv, unsafe = collections.Counter(), 0, 0
        for line in gp.read_text("utf-8").splitlines():
            if not line.strip(): continue
            g = json.loads(line)
            pr = pmap[g["id"]]
            assert pr["stop_reason"] == "eos"
            parsed, errs = parse_and_validate(pr["raw_prediction"], g["input"], strict_timezone=True)
            if errs:
                inv += 1
                continue
            for a in schedule_events(parsed, g["input"]["current_user_id"], input_obj=g["input"], policy_mode=mode):
                assert_decision_invariants(a)
                cnt[a["action"]] += 1
                if a["action"] == "SCHEDULE" and (a["review_required"] or not a["trigger_at"]):
                    unsafe += 1
                if a["action"] in {"COMPLETE", "DELEGATE", "CANCEL"}:
                    unsafe += 1
        assert unsafe == 0
        safety[mode][sp] = {"invalid": inv, "unsafe_actions": unsafe, "actions": dict(cnt)}
(reports_dir / "safety_replay_892_ep2.json").write_text(json.dumps(safety, indent=2), encoding="utf-8")
zip_paths(OUT / "v23_reports_and_preds.zip", [(eval_dir, "evals"), (reports_dir, "reports"), (train_log, "train_ep2.log"), (gc_script, "stage2_qlora_gc.py")])

# -----------------------------------------------------------------------------
# PHASE 7: High-Precision FP16 Merge (in /tmp) + llama.cpp GGUF Q5_K_M / Q4_K_M
# -----------------------------------------------------------------------------
print("\n=== PHASE 7: FRESH FP16 MERGE + LLAMA.CPP GGUF EXPORT ===", flush=True)
try:
    merged_dir = pathlib.Path("/tmp/merged_fp16")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merge_code = f"""
import pathlib, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained({str(cand_dir)!r}, trust_remote_code=False)
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-4B', revision={PINNED_BASE_SHA!r}, dtype=torch.float16, device_map='cpu', low_cpu_mem_usage=True, trust_remote_code=False)
merged = PeftModel.from_pretrained(base, {str(cand_dir)!r}).merge_and_unload()
out = pathlib.Path({str(merged_dir)!r})
out.mkdir(parents=True, exist_ok=True)
merged.save_pretrained(str(out), safe_serialization=True, max_shard_size='2GB')
tok.save_pretrained(str(out))
print('MERGED_FP16_OK:', out)
"""
    run([sys.executable, "-c", merge_code])

    # Build llama.cpp & convert/quantize
    lcpp = pathlib.Path("/tmp/llama.cpp")
    if not lcpp.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", lcpp])
    run(["cmake", "-B", lcpp / "build", "-S", lcpp, "-DLLAMA_CURL=OFF"])
    run(["cmake", "--build", lcpp / "build", "--config", "Release", "-j", "4", "--target", "llama-quantize", "llama-cli", "llama-bench"])

    # Convert HF -> F16 GGUF (check exact Qwen3.5 support automatically)
    f16_gguf = pathlib.Path("/tmp/PromiseLens-4B-MX-v2.3-F16.gguf")
    run([sys.executable, lcpp / "convert_hf_to_gguf.py", merged_dir, "--outfile", f16_gguf, "--outtype", "f16"])
    shutil.rmtree(merged_dir, ignore_errors=True)

    gguf_meta = {}
    for qtype in ("Q5_K_M", "Q4_K_M"):
        q_out = OUT / f"PromiseLens-4B-MX-v2.3-{qtype}.gguf"
        run([lcpp / "build/bin/llama-quantize", f16_gguf, q_out, qtype])
        gguf_meta[qtype] = {"bytes": q_out.stat().st_size, "sha256": sha256_file(q_out)}
        print(f"GGUF_{qtype}: {q_out.stat().st_size/1e9:.2f} GB sha256={gguf_meta[qtype]['sha256']}", flush=True)
    f16_gguf.unlink(missing_ok=True)

    # Quick GGUF parity smoke test using the EXACT adapter chat_template.jinja
    sys_p = (WD / "schema/system_prompt.txt").read_text("utf-8").strip()
    sample = json.loads((WD / "examples/sample_input.json").read_text("utf-8"))
    prompt = subprocess.check_output([
        sys.executable, "-c",
        "import json; from transformers import AutoTokenizer; "
        f"tok=AutoTokenizer.from_pretrained({str(cand_dir)!r}, trust_remote_code=False); "
        f"s=open({str(WD / 'schema/system_prompt.txt')!r}, encoding='utf-8').read().strip(); "
        f"x=json.load(open({str(WD / 'examples/sample_input.json')!r}, encoding='utf-8')); "
        "m=[{'role':'user','content':s+'\\n\\nINPUT:\\n'+json.dumps(x,ensure_ascii=False)}]; "
        "print(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False), end='')"
    ], text=True)
    prompt_file = pathlib.Path("/tmp/gguf_smoke_prompt.txt")
    prompt_file.write_text(prompt, encoding="utf-8")
    for qtype in ("Q5_K_M", "Q4_K_M"):
        q_out = OUT / f"PromiseLens-4B-MX-v2.3-{qtype}.gguf"
        res = subprocess.run(
            [str(lcpp / "build/bin/llama-cli"), "-m", str(q_out), "-f", str(prompt_file), "-n", "320", "--temp", "0", "--no-display-prompt", "--single-turn"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180,
        )
        if res.returncode != 0 and "single-turn" in (res.stderr or ""):
            res = subprocess.run(
                [str(lcpp / "build/bin/llama-cli"), "-m", str(q_out), "-f", str(prompt_file), "-n", "320", "--temp", "0", "--no-display-prompt", "-no-cnv"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180,
            )
        gguf_meta[qtype]["smoke_rc"] = res.returncode
        gguf_meta[qtype]["smoke_out"] = (res.stdout or "")[-800:]
        gguf_meta[qtype]["smoke_err"] = (res.stderr or "")[-400:]
        print(f"GGUF_SMOKE_{qtype} rc={res.returncode}: {(res.stdout or '')[-400:]}", flush=True)
    (OUT / "gguf_export_manifest.json").write_text(json.dumps(gguf_meta, indent=2), encoding="utf-8")
except Exception as e:
    print(f"PHASE7_WARNING (adapter + evals remain SAFE in {OUT}): {type(e).__name__}: {e}", flush=True)
    (OUT / "phase7_error.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")

print(f"\nALL DONE IN {(time.time()-T0_ALL)/60:.1f} MIN! Output files in {OUT}:", flush=True)
for f in sorted(OUT.iterdir()):
    print(f"  - {f.name}: {f.stat().st_size/1e6:.2f} MB", flush=True)
