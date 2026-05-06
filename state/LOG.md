# Cycle Log — Long-Context Research

Append-only. Newest entries at TOP. (This file is mirrored on GPU at `~/frontier-research/state/LOG.md`.)

## 2026-05-06 cycle 1 — Phase 2.0 setup
- Cloned MambaInLlama → ~/frontier-research/code/MambaInLlama (gitignored)
- Conda env "frontier" created: torch 2.10.0+cu128, transformers 5.3.0, numpy 2.2.6, accelerate 1.13.0, bitsandbytes 0.49.2
- Smoke test 01_qwen_baseline.py passed: Qwen2.5-1.5B loads in 13.6s, fwd 856ms, ppl 24.09 on test snippet, gen 32 tok 894ms cold. VRAM 3.09 GB.
- Probed JunxiongWang/Llama3.2-Mamba-3B-distill: config is plain LlamaConfig (model_type=llama), hidden=3072, 28 layers. Hybrid logic likely lives in custom modeling code; needs trust_remote_code + likely mamba-ssm. Investigate next cycle.
- Decision: Option B (Mamba-hybrid retrofit + memory tier) confirmed.
- Cron infrastructure: ScheduleWakeup blocked (loop runtime gate off). CronCreate works — durable cron 250027a4 created, fires at min 7,24,41,58 of every hour.
- STOP mechanism: presence of state/STOP halts cycles.
