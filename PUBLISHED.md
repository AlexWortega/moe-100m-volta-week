# PUBLISHED

HF Hub: https://huggingface.co/AlexWortega/ml-intern-moe100m-ufweb-en-1B-20260515-0823

- Slug: `moe100m-ufweb-en-1B`
- Stamp: 20260515-0823
- Source ckpt: `ckpts/final_ema.pt` (EMA shadow at step 6099, β=0.9999, activation at step 5490)
- Architecture: `MoEModel` from bundled single-file `model.py` (see repo)
- Config dataclass: `MoEModelConfig`
- Vocab: gpt2 tokenizer, capped at 48 000
- Final eval lm_loss (32 batches, step 6099): **3.313**
- Final train lm_loss (rolling 100): **3.323**
- Tokens consumed: 0.997 B
- Hardware: 4× Tesla V100-SXM2-32GB (kanbaru)

Quick load test:

```bash
pip install transformers safetensors huggingface_hub
python load_test.py   # bundled in the repo; downloads + forward + generation
```
