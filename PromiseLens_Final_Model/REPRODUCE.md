# PromiseLens v2.3 — Reproduction Instructions

1. **Pinned Base Model:** `Qwen/Qwen3.5-4B` @ commit **`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`** (Apache 2.0, ungated).
2. **Starting Reference Adapter:** `release/adapter_s2/adapter_model.safetensors` (`339,772,792` B, SHA-256 `a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98`, `r=64`, `lora_alpha=128`, `256` float32 tensors, `84,934,656` trainable params / `1.9795%`).
3. **Source Commit:** `https://github.com/geetkasyap/PromiseLens.git` @ `0a557a87735de84a37e7043fac81360418a68c56`.
4. **Data Generation:** `python data/reliability.py` → `144` targeted + `240` filtered rehearsal = `384` training rows (`train_sha256: f1b452cf32dc54b4d20e89e0ee248a500b556e2ad8e35ecf21a9ec0ec4ae47fd`, `max_total=1264 <= 1280`, `max_comp=299 <= 320`, `0` skipped) + `30` separate synthetic dev rows (`informal_dev.jsonl`).
5. **Memory Fix (`stage2_qlora_gc.patch`):** Without `flash-linear-attention`, `torch_chunk_gated_delta_rule` OOMs at `14.43 GiB` on 15 GB T4. Apply `gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})`, `enable_input_require_grads()`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` → peak **`6,059 MB`** (`4,616 MB` single worst-case `1,264`-token forward+backward probe, `256/256` nonzero grad tensors).
6. **Training Command (48 optimizer steps, seed 42):**
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u stage2_qlora_gc.py \
     --model-id Qwen/Qwen3.5-4B \
     --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
     --adapter-in release/adapter_s2 \
     --adapter-out candidate \
     --train-jsonl release/reliability/continuation.jsonl \
     --epochs 2 --lr 1e-5 --micro-batch 1 --grad-accum 16 --max-len 1280 --seed 42 \
     --enable-grad-checkpointing
   ```
7. **Evaluation Command (EOS-enforced, strict timezone, decision audit):**
   ```bash
   python evaluation/evaluate.py --gold <split.jsonl> --pred <preds.jsonl> \
     --require-eos --strict-audit --strict-timezone --decision-audit --out <report.json>
   ```
8. **Turnkey Kaggle Script:** `training/kaggle_all_in_one_cell.py` / `training/PromiseLens_v2_3_Final_Qual.ipynb` (Accelerator: `GPU T4 x2`, Internet: `On`).
9. **Local Policy Safety Check (no GPU needed):**
   ```powershell
   python -m unittest discover -s tests
   python evaluation/audit_replay.py --policy both --assert-safe
   ```
10. **Verified Kaggle Outputs (`run 390974827`, `geetkasyap/promiselens-v2-3-final-qual`):**
    - `adapter_ep2/adapter_model.safetensors`: `525b28e0c51187a5db62928166464a7490857ed0bc688c7c09727de1d2b3d20c`
    - `gguf/PromiseLens-4B-MX-v2.3-Q5_K_M.gguf`: `cc444337340487e536ef4613e7b4f6b4ef3f9a8271dbf4f0bd0ea4a22601742b`
    - `gguf/PromiseLens-4B-MX-v2.3-Q4_K_M.gguf`: `6f463c1df3c6e11d2e14c5ea4126c50aeec6e175ec7dd07e21b50cf056a93cce`
11. **Windows CPU Benchmark (`-c 2048` + `llama-completion.exe -no-cnv` mandatory):**
    ```powershell
    python benchmark_windows_cpu.py `
      --gguf gguf\PromiseLens-4B-MX-v2.3-Q5_K_M.gguf `
      --llama-bench C:\tools\llama.cpp\llama-bench.exe `
      --llama-cli C:\tools\llama.cpp\llama-completion.exe `
      --threads 8 --n-smoke 5 --out windows_cpu_q5_report.json
    ```
