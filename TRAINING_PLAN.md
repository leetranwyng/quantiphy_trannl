# MetricReasoner: parameter-efficient adaptation plan

## Decision gate

Try an official trained checkpoint first if one becomes verifiably available. No replacement backbone is labelled MetricReasoner. Start with Qwen3-VL-8B-Instruct reference-conditioned zero-shot and compare with VST-7B-SFT.

The paper reports Qwen3-VL-8B and GRPO with format, exponential-precision, and binned proximity rewards. The paper's complete exact training settings, original training split and public weights have not been verified. Retain the architecture, reference-conditioned prompt, GRPO and three reward components. Do not treat pilot defaults as authors' settings.

## Independent data

Build or acquire independent physical measurement supervision. Use synthetic scenes with rendered images/video and known object dimensions, velocities, accelerations; vary viewpoint, scale, object identity, motion, camera and query units. Hold out complete scenes, motion families where possible, and assets. Avoid test images, duplicate videos, overlapping questions, leaderboard answers, and benchmark evaluation GT. The public Metric-Bench dataset listing is test-only. Do not train on its published test set. QuantiPhy validation is evaluation/development only for the independent-transfer experiment.

Manifest JSONL contract (one record per question). Example structure, values illustrative:

```json
{"source":"synthetic_v1","scene_id":"train_scene_0001","images":["frames/0001_0.png","frames/0001_1.png"],"times":[0.0,0.2],"question":"What is the object's average velocity in m/s?","prior":"The object's width is 0.25 m.","answer":1.2}
```

Paths are relative to manifest. All answers must be numeric in requested question unit, valid images, explicit physical prior. Train and dev scene IDs disjoint. The script checks this and source names, but independent provenance, video/scene deduplication and answer integrity must be audited by the dataset author. For static-only pilot use one image and time [0.0].

## Experiments

| Config | Setting |
|---|---|
| Base model | Qwen/Qwen3-VL-8B-Instruct |
| Method | QLoRA GRPO; 4-bit NF4, BF16 compute on A100 |
| Trainable | Language attention + MLP projection LoRA; frozen vision tower, projector and base language weights |
| LoRA | r=16, alpha=32, dropout=.05; proposed pilot settings |
| GRPO | G=4, LR 1e-5, effective generation batch 4; proposed settings |
| Max completion | 256 tokens initially; ablate 512 |
| Reward A | Format + exponential absolute error + binned absolute error (MetricReasoner-inspired) |
| Reward B | Same terms using relative error for QuantiPhy-style transfer |
| GPU | Colab A100 ≥40 GB, preferably 80 GB; no full fine-tune |

Reward coefficients and intermediate BP tiers are adaptation defaults in qpe/rewards.py, not verified exact original values. Absolute error assumes consistent units; train A with SI-normalized answers/questions. Train B for heterogeneous units. Format checks require numeric output. The reward-only smoke uses a synthetic scalar example.

1. Use ~32 independent examples and 2 steps to verify GRPO multimodal batching and adapter parameter freeze.
2. If stable, use ~500–2,000 diverse independent examples with scene-disjoint dev, 100–300 steps, monitor reward, numeric parsing and held-out MRA by prior and target.
3. Compare r=8/16/32, absolute vs relative reward, G=4 vs 8 only after measuring memory. Keep the same backbone.
4. Stop on dev stagnation. Export only adapter and processor configuration. Load adapter using ADAPTER path in 03 notebooks with MODEL_ID set to the original base model and separate RUN_NAME.
5. Evaluate full QuantiPhy validation on identical frames/prompts and held-out test once decisions frozen.

The optional training notebook is disabled by default. A labelled independent train/dev manifest is not included. TRL 0.24 documents multimodal GRPO, but Qwen3-VL compatibility in this exact notebook environment is unverified; the 2-step pilot is mandatory before long training. If multimodal GRPO fails, use a compatible TRL version validated on A100 and record commit/dependencies before considering longer runs. No full-model training fallback is provided.
