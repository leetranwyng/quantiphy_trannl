# Prior-conditioned physical experts

Open the notebooks on Kaggle (Internet enabled, GPU T4 x2) or Colab. They clone `leetranwyng/quantiphy_trannl` and load the Python implementation from `qpe/`. No project ZIP is required.

| Notebook | Default experiment | Hardware |
| --- | --- | --- |
| [01_vst_sft_smoke.ipynb](01_vst_sft_smoke.ipynb) | VST-7B-SFT, 16 QuantiPhy validation questions | T4 x2 |
| [03_metric_smoke.ipynb](03_metric_smoke.ipynb) | Qwen3-VL-8B reference-conditioned baseline, 16 questions | T4 x2 |
| [04_iris_native_smoke.ipynb](04_iris_native_smoke.ipynb) | Upstream IRIS latent dynamics, 2 native clips, K=1/5, 2 epochs | GPU |
| [05b_iris_latent_smoke.ipynb](05b_iris_latent_smoke.ipynb) | Experimental IRIS latent transfer with VST grounding and fallback, 16 questions | T4 x2 |
| [06_metricreasoner_lora_plan.ipynb](06_metricreasoner_lora_plan.ipynb) | Optional independent-data QLoRA GRPO pilot; training disabled by default | A100 40/80 GB |

## Run

1. Start with `01`, then `03`. Run all cells in order; the notebooks download official QuantiPhy validation metadata and selected videos automatically. If using attached data, set `LOCAL_CSV` and `LOCAL_VIDEOS` together.
2. Set `LIMIT = None` for the full split in the QuantiPhy notebooks, and use a different `RUN_NAME`. Set `SPLIT = 'test'` only for prediction export; no withheld answers are assumed.
3. If FP16 inference runs out of memory, try `INT4 = True` with a new `RUN_NAME`. The same notebook can run VST-RL or VST-3B-SFT by setting `EXPERT` to `vst-rl` or `vst-3b` respectively.
4. Run `04` before `05b` to verify the real upstream IRIS code on the native dataset. `05b` is an experimental adaptation, not the published IRIS benchmark method or a pretrained IRIS checkpoint.
5. Read [TRAINING_PLAN.md](../../TRAINING_PLAN.md) before enabling notebook `06`. Provide independent labelled train/dev JSONL manifests; QuantiPhy/Metric-Bench evaluation data must not be used for training. The `03` notebook can load an exported adapter via its `ADAPTER` option.

`03` is intentionally labelled `metric-base`, not MetricReasoner: the original trained checkpoint was not verified. To test a verified checkpoint, explicitly set `EXPERT = 'metric-checkpoint'`, `MODEL_ID`, and a distinct run name.

## Outputs

QuantiPhy runs write `outputs/<RUN_NAME>/` under `/kaggle/working` or `/content`, including predictions, metrics, prompts, raw generations, sampled frames, errors, CUDA peak memory figures and repo/checkpoint revisions. IRIS transfer also saves solver-only predictions and fit details for K=1 and K=5. A ZIP is created in the working directory after scoring; download it for offline analysis.

CPU checks from the repo root:

```bash
python -m unittest discover -s tests -v
```

The smoke runs are the first end-to-end GPU compatibility checks; successful CPU tests do not establish checkpoint or GRPO compatibility on Kaggle/Colab.
