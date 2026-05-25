---
## Goal

Fine-tune HRM-Text-1B model on Spider text-to-SQL dataset using an AWS L40S GPU instance, then evaluate both the base and fine-tuned models.

## Instructions

- Use the AWS L40S instance (gpu-l40s, IP: 100.30.178.23) with SSH key `~/.ssh/nanoise.pem`
- AWS region: us-east-1, profile: navismart, instance ID: i-01f4b34f427b11a31
- DO NOT stop or terminate the instance - only reboot if needed
- HRM-Text requires FlashAttention 3, which works inside the Docker container `sapientai/hrm-text:latest`
- Use the Docker container named `hrm-sft` for all operations

## Discoveries

1. **FlashAttention 3 compatibility**: FA3 works inside the Docker container on L40S (Ada Lovelace architecture)
2. **Checkpoint key mapping**: HF checkpoint uses `H_module.layers`, `L_module.layers`, `model.embed_tokens.weight`, `model.z_L_init`. The model expects: `H_level.core.layers`, `L_level.core.layers`, `embed_tokens.embedding_weight`, `model.zL_init`
3. **Device placement for flash-attn**: Seq_info tensors (total_seqlen, numseqs, max_seqlen_prefix, max_seqlen_causal, max_seqlen_all) must remain on CPU
4. **Distributed training for single GPU**: Must set env vars `MASTER_ADDR=localhost`, `MASTER_PORT=29501`, `RANK=0`, `WORLD_SIZE=1` and call `dist.init_process_group(backend="nccl")`
5. **Port conflicts**: After container restart, port 29500 may be in use - use 29501
6. **SFT data in /dev/shm**: Cleared on container restart - needs regeneration with `prepare_sft_data.py`
7. **Tokenizer path**: Must specify `tokenizer.json` file, not the directory
8. **Carry initialization**: Must call `model.initial_carry()` BEFORE attaching the head (`LMHead`)

## Accomplished

**Spider Text-to-SQL Fine-tuning:**
1. ✅ Cloned HRM-Text repo on remote
2. ✅ Downloaded Spider dataset (chrisjcc/text-to-sql-spider-dataset, 20k examples)
3. ✅ Converted Spider to SFT JSONL format (`/home/ubuntu/frontier-research/data/spider_sft.jsonl`)
4. ✅ Downloaded HRM-Text-1B pretrained checkpoint
5. ✅ Started Docker container (hrm-sft)
6. ✅ Created custom training script `/home/ubuntu/run_sft.py` with HF weight loading and single-GPU distributed setup
7. ✅ Prepared SFT binary data in `/dev/shm/spider_sft_data/`
8. ✅ **Training completed successfully** - 3 epochs in ~6 minutes (loss: 0.8 → 0.1)
9. ✅ Checkpoints saved: `epoch_1.pt`, `epoch_2.pt`, `epoch_3.pt` (each ~9.5GB)
10. ✅ **Evaluation completed** - Fine-tuned model significantly outperforms base

**Code Fine-tuning (CodeFeedback dataset):**
1. ✅ Downloaded and filtered CodeFeedback dataset (131,499 samples, ≤4096 tokens)
2. ✅ Prepared binary training data (87.9M tokens)
3. ✅ Training completed - 2 epochs
4. ✅ Checkpoints saved: `epoch_1.pt`, `epoch_2.pt`
5. ✅ Evaluation completed - C++ code generation significantly improved

## Evaluation Results

**Spider Text-to-SQL (earlier):**
| Model | Accuracy |
|-------|----------|
| Base | 8.00% |
| Fine-tuned | 70.00% |

**Code Generation (current):**
| Task | Base | Fine-tuned |
|------|------|------------|
| C++ factorial | Broken (repeating includes) | **Correct** ✓ |
| JS reverse | Wrong syntax | Correct syntax ✓ |
| Java max | Wrong type | Better structure ✓ |
| Python | Mixed quality | Slightly improved |

**Key observations:**
- Fine-tuned model generates syntactically correct C++ code
- JavaScript method calls improved
- Still struggles with TypeScript interfaces and React components
- Training on CodeFeedback dataset improved code generation quality

## Relevant files / directories

**Remote (L40S):**
- `/home/ubuntu/frontier-research/code/HRM-Text/` - HRM-Text repository
- `/home/ubuntu/frontier-research/data/spider_sft.jsonl` - Spider SFT data (20k examples)
- `/home/ubuntu/pretrained_models/HRM-Text-1B/` - HF pretrained checkpoint (base model)
- `/home/ubuntu/run_sft.py` - Custom SFT training script
- `/home/ubuntu/eval_spider.py` - Custom evaluation script
- `/dev/shm/spider_sft_data/` - Prepared SFT binary data
- `/workspace/sft_output/` - Fine-tuned checkpoints (inside Docker)
  - `epoch_1.pt`, `epoch_2.pt`, `epoch_3.pt`
  - `all_config.yaml`, `train_metadata.yaml`
- `/workspace/eval_results_v2.json` - Final evaluation results

## Sample Outputs

**Example 1:**
```
Question: What is the french word for fribourg?
Gold:     SELECT french FROM table_name_72 WHERE common_english = "fribourg"
Base:     SELECT T2.French_word FROM city AS T1 JOIN country AS T2 ON ...
FT:       SELECT french FROM table_name_72 WHERE common_english = "fribourg"
```

**Example 2:**
```
Question: What was the rating for the episode that had 5.90 million viewers?
Gold:     SELECT rating FROM table_23730973_5 WHERE viewers__millions_ = "5.90"
Base:     SELECT rating FROM episode WHERE viewers_millions_ = 5.90
FT:       SELECT rating FROM table_23730973_5 WHERE viewers__millions_ = "5.90"
```

## Next Steps

1. Evaluate on Spider validation split (requires loading database schemas separately)
2. Test on other text-to-SQL benchmarks
3. Compare with other models (e.g., CodeLlama, SQLCoder)
