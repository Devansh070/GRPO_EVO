# 🧬 GRPO + One-Step Semantic Evolution — Experiment Log

> *Fine-tuning a language model to be better at being helpful, using reinforcement learning and evolutionary pressure — all in a single Python file, on a free GPU.*

---

## What Is This?

This repository contains a **single-file trainer** that combines two powerful ideas into one experimental loop:

1. **GRPO (Group Relative Policy Optimization)** — a critic-free reinforcement learning algorithm that trains a language model by comparing groups of its own completions against each other, nudging the policy toward responses that score higher on a reward function.

2. **One-Step Semantic Evolution** — a lightweight augmentation layer that, after scoring a group of completions, takes the top-performing responses and attempts to *mutate* them into something even better using targeted rewriting operators (improve, concise, correct, rephrase). If a mutation beats the original, it replaces it in the training batch. Think of it as applying a single generation of evolutionary selection pressure on top of RL.

The idea is straightforward but exciting: **don't just reward good outputs — actively try to make them better before the gradient update even happens.** Each training step is simultaneously a policy gradient update *and* a micro-evolutionary search over response quality.

The whole system is implemented in one portable Python file designed to run on a Colab free-tier T4 GPU, with QLoRA 4-bit quantization, reward caching, adaptive KL control, full metrics logging, and checkpoint resumption.

---

## Model & Setup

| Component | Detail |
|---|---|
| **Base Model** | `Qwen/Qwen2.5-0.5B-Instruct` |
| **Quantization** | 4-bit NF4 via bitsandbytes (QLoRA) |
| **LoRA Rank** | 16, alpha 32, applied to all attention + MLP projection layers |
| **Dataset** | `Anthropic/hh-rlhf` — real human preference dialogues |
| **Samples Used** | 128 (constrained by compute budget) |
| **Reward Function** | Heuristic: length score, repetition penalty, helpfulness proxy | OpenAssistant/reward-model-deberta-v3-large-v2 |
| **Reference Policy** | Frozen copy of the base model; used for KL regularization throughout training |
| **Hardware** | Google Colab free tier — NVIDIA T4 (15GB VRAM) |

---

## Architecture: How It All Fits Together

```
For each training step:
  ┌─────────────────────────────────────────────────────┐
  │  Sample a prompt from hh-rlhf                        │
  │                                                      │
  │  Generate GROUP_SIZE=4 completions (temperature 0.6) │
  │                                                      │
  │  Score all completions via heuristic reward          │
  │                                                      │
  │  ── Evolution (5% chance per step) ──────────────    │
  │  │  Take top-k=2 completions                         │
  │  │  Apply random mutation operator:                  │
  │  │    • improve_answer                               │
  │  │    • alternative_reasoning                        │
  │  │    • concise_refinement                           │
  │  │    • correctness_refinement                       │
  │  │    • style_variation                              │
  │  │  Re-score mutant; replace original if better      │
  │  ──────────────────────────────────────────────────  │
  │                                                      │
  │  Compute batch-normalized advantages from rewards    │
  │                                                      │
  │  Compute clipped PPO-style policy loss               │
  │  + K1 KL penalty vs frozen reference policy          │
  │                                                      │
  │  Backprop → AdamW step → adaptive KL update          │
  └─────────────────────────────────────────────────────┘
```

Several non-obvious stabilization choices were made to keep training from collapsing early:

- **K1 KL estimator** (`logp - ref_logp`) instead of K3 — K3 can blow up exponentially when the policy drifts away from the reference early in training, creating runaway KL that destabilizes everything downstream.
- **Group size 4 instead of 2** — with only 2 completions, group-normalized advantages collapse to exactly ±1 with zero variance. Group size 4 gives meaningful gradient signal.
- **Reduced policy learning rate** (`5e-7` vs a naive `5e-6`) — with a large KL coefficient and noisy heuristic rewards, a high LR caused oscillation rather than learning.
- **Expanded warmup** (10% of steps) — giving the optimizer time to stabilize before large policy updates kick in.
- **Low invalid/truncation penalties** (0.1 / 0.05) — earlier versions used penalties of 2.0 and 0.5, which exceeded the entire heuristic reward range (~0.5 max) and made every reward highly negative.
- **Old logprobs captured once per batch** — not re-computed per gradient accumulation step, which would have invalidated the importance-weight correction that GRPO relies on.

---

## Training Run

The run targeted **250 GRPO steps** and reached **103 steps (~41% completion)** before being halted due to compute constraints. Even so, the logs tell an interesting story.

### Reward Trajectory

Rewards started at a mean of **−1.93** at step 1 and ended around **−1.83** at step 103 — a modest but real upward trend. The reward signal is entirely heuristic in this run (no neural reward model loaded), which limits its precision, but the trajectory is going in the right direction. The best individual completions within groups reached as high as **−0.19** by step 40, suggesting the policy was starting to find genuinely better responses even if the group mean lagged.

### KL Divergence

KL oscillated between **0.18 and 0.62** across the run, averaging around **0.35–0.40** — above the target of 0.1, but critically, it never diverged. The adaptive KL controller held the coefficient at 1.0 throughout, keeping a firm leash on policy drift.
### Policy Ratios & Clipping

The importance-weight ratios (`π_new / π_old`) hovered close to 1.0 throughout (mean ~1.005–1.018), with clip fractions between 11% and 24%. This is healthy — it means the policy is updating meaningfully without making wild jumps that would make the PPO clipping mechanism useless.

### Evolution Results

The mutation success rate was near zero for most steps, with one notable spike to **1.0 at step 65** — meaning at that step, every attempted mutation actually improved on the original completion. The low average success rate isn't necessarily a failure: the heuristic reward function is a blunt instrument, and mutations that improve genuine quality may not always score better under a length/repetition heuristic. With a proper neural reward model, the evolutionary layer would almost certainly show more consistent wins. Further, evolution rate was kept very low to test the idea.

### Generation Quality

Looking at the raw `sample_groups.jsonl` logs, responses evolved from short, often deflecting answers (e.g. *"I'm not sure what you mean by that"*) toward slightly more engaged and coherent replies over the course of training. Response lengths stabilized around 22–27 words with a truncation fraction staying near zero for most of the run — suggesting the model learned to comfortably fit within the generation window.

### Resource Usage

| Metric | Value |
|---|---|
| GPU VRAM (allocated) | ~4.1 GB |
| GPU VRAM (reserved) | ~13.8 GB |
| Avg. time per step | ~44 seconds |
| Total elapsed (103 steps) | ~1h 29min |
| Projected full run (250 steps) | ~3h 4min |

---

## Compute Issues

This entire experiment was conducted on a **Google Colab free-tier T4 GPU**, which comes with strict session time limits and no guarantees of runtime continuity. The training run was cut short at 103/250 steps when the session was reclaimed — leaving the model partially trained and the evolutionary dynamics only partially explored.

This is a real constraint. At ~44 seconds per step, a full 250-step GRPO run is already pushing the limits of a free Colab session, and that's before accounting for SFT warmup, reward model inference, or larger batch sizes. Running with a proper neural reward model (`OpenAssistant/reward-model-deberta-v3-large-v2`) pushed VRAM usage further and slowed each step considerably.

**This experiment will be revisited with access to better compute.** The plan for a future run includes:

- Full 1000 steps run without interruption
- Enabling the neural reward model for richer reward signal
- Larger dataset (512–1024 samples) to reduce prompt repetition across steps
- Proper evaluation against a held-out preference benchmark
- Systematic ablation: GRPO alone vs. GRPO + evolution, to isolate the contribution of the evolutionary layer
- Increasing the evolution rate
- Potentially scaling to a 1.5B or 3B parameter model if A100/H100 access is available

---

## Files

```
outputs/
├── metrics.jsonl           # Per-step training metrics (reward, KL, loss, ratios, etc.)
├── metrics.csv             # Same, in CSV format for easy plotting
├── SampleGroups.jsonl     # Raw completions + rewards sampled every 20 steps
```

---

## Key Takeaways (So Far)

- **The stabilization fixes work.** With the corrected hyperparameters, training remained numerically stable across 103 steps with no KL explosion, no gradient blowups, and no OOM errors — on a 15GB consumer GPU running a 4-bit quantized model.
- **The evolutionary layer fires correctly.** Mutations are sampled, scored, and conditionally accepted. The mechanism works as designed; the limiting factor is reward signal quality, not the evolutionary logic itself.
- **Heuristic rewards are a bottleneck.** Without a neural reward model, the reward signal is too coarse to reliably distinguish genuinely helpful responses from ones that are merely the right length and non-repetitive. Future runs will address this.
- **More compute = more answers.** The most interesting question — does one-step semantic evolution meaningfully accelerate or improve GRPO training? — remains unanswered. That's what the next run is for.

---

*Built and tested May 2026. Future runs planned pending compute access.*
