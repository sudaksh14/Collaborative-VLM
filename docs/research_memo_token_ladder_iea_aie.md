# Research memo: fixed vs sampled token ladder and the IEA/AIE 2027 plan

Nov 6, 2026. Source: Claude Doc https://claude.ai/artifact/ARuketRk7VeNMJx4LZbyLF (rev 13). The two charts in the Doc (SQA raw vs clean; TextVQA by budget) are not included in this export; their numbers are in the tables below.

Two findings change the picture. Runs 1-3 trained 2 of 4 levels per step, not all 4, and run 3 still reproduces M3 on TextVQA, so sampling 2 levels is not the limit. Separately, documents padded inside an eval batch score about 0 %, which makes SQA and likely MME-P comparisons across batch sizes invalid until re-evaluated. On padding-free documents, pooling with nested LoRA leads M3 on TextVQA by 1.3 to 3.8 points and is tied or ahead elsewhere, on one seed. The padding cause is inferred from logs; a one-hour batch-1 eval would confirm it.

## 1. Recovered context

The discussion stopped on 2026-11-03 at one held decision: build a stratified 2-3-level sampler and a longer ladder only after runs 1-3 and the unseen-budget eval report. All of those have now reported.

**Session used.** `8ffccbd8-2b89-407c-a5da-8a23269f9fe6.jsonl`, turns from 2026-10-28 to 2026-11-03 14:39 UTC. A parallel session, `e475f19d-181a-4a5e-a9d9-3b438ec4c5c2.jsonl` (ending 2026-11-03 14:15 UTC), wrote the paper plan. The current session, `ab0a9569`, collected the final results and wrote `brainstorm.md` §19, but it has no ladder discussion.

**Your open question (2026-11-03 14:35 UTC, paraphrased).** Can we add levels above 256, sample at most 2-3 per step instead of one or all, and so optimise the ladder itself?

**Decisions already made**

| Decision | Date | Source |
| --- | --- | --- |
| P1 (edge vs server study) is the recommended paper, long format, TinyLlama only for baselines and ablations | 2026-11-03 | plan status box, §4.1 |
| Runs 2 and 3 moved to hipster, with `m3-pool-nolora` added as the control | 2026-11-03 | `brainstorm.md` §18.5 |
| Evaluate the existing M3 ladder at unseen budgets 324, 400, 484 and 576 first (DAS-6 job 28025) | 2026-11-03 | session `8ffccbd8`, 14:35-14:39 UTC |
| Hold the 8-level ladder until runs 1-3 report | 2026-11-03 | session `8ffccbd8`, last assistant turn |

**Proposals from that session, not decisions**

- Drop the 16-token level, on the claim that it costs the same as 64 on the board and is 9 TextVQA points worse.
- Use only perfect-square levels: your 384, 420 and 450 are not squares, so the usable values are g×g for g from 17 to 24.
- Build a stratified sampler that draws one level from a small group and one from a large group per step. The existing `n_sample_students` always includes the largest level, so a 576 top would cost a 576 forward every step.
- Drop the resampler and add a 576 level, once run 1 reports.

**The exact resume point.** The session's stated test was this: if TextVQA rises smoothly from 256 to the dense model's 41.2, extra levels have value; if it jumps only at 576, the gain is from full resolution and intermediate levels are wasted. Section 4 applies that test.

## 2. Materials reviewed

I read the plan in full, the relevant `brainstorm.md` sections, the code paths, and 140+ per-sample result files from both clusters. Nothing was inaccessible, but several items were only partly read, as marked below.

| Material | Identifier | Coverage |
| --- | --- | --- |
| Archived session, ladder discussion | `8ffccbd8-...jsonl`, 2026-10-28 to 11-03 | Assistant and user text in full; tool outputs not read |
| Archived session, paper plan | `e475f19d-...jsonl`, ends 2026-11-03 | Final 45 lines of text, plus the user answers |
| Earlier session, PARCEL build | `2fdd15ba-...jsonl`, ends 2026-10-27 | User turns only |
| Paper plan | `paper/IEA_AIE_2027_paper_plan.md` | Full, 475 lines |
| Recap | `docs/brainstorm.md` | §13 to §19 in full. §1 to §12 only through targeted search |
| Journal | `FlexLLaVA/docs/EXPERIMENT_JOURNAL.md` | §16p only (v13 long ladder) |
| Sampling code | `llava/model/elastic/{config,engine}.py`, `llava_elastic_mixin.py`, `train_elastic.py` | Relevant lines |
| Recipes and launchers | `submit_elastic_run.sh`, `finetune_elastic_slm.sh`, `finetune_elastic_slm_hipster.sh` (hipster branch), `finetune_baseline_slm.sh` | Relevant lines |
| Eval code | `eval_lmms_level.sh`, `eval_lmms_level_hipster.sh`, `eval_lmms_ladder_m3.sh`, `lmms-eval/.../llava.py`, `llava_elastic.py`, `llava_arch.py` | Relevant lines |
| **Hipster jobs** | Train 381317, 381319, 384711, 384713; evals 381318, 381320, 384712, 384714; `sacct`; `run_hipster_38471{1,3}.out` | Training logs by search; eval results and per-sample logs read |
| DAS-6 jobs | Train 28021, eval 28022; M3 evals 27973 and 28025 | Same |
| All eval summaries | 241 `results.json` files (191 DAS-6, 56 hipster; 6 unreadable or incomplete) | Metrics and batch size |
| Per-sample logs | SQA, TextVQA, MME: all runs below. GQA, POPE: M3, MQT, runs 1-3, parcel-exact | Read and re-scored |
| Manifests | `run_manifest.json`, `elastic_config.json` for runs 1-3 and parcel-exact | Sampling fields |

**Not reviewed, or a limit on what I can say**

- No file is labelled "hipster jobs". I took it to mean the job logs and eval outputs above. `FlexLLaVA/results/hipster_eval_summary.csv` has no row for the m3-pool or parcel-exact runs, so I used the logs directly.
- Jetson logs and `FINAL_REPORT.md`: not opened. Every edge number here is quoted from plan §2.4(d).
- `FlexLLaVA/publication_DATE/`, `docs/analysis.md` and earlier hipster runs (SmolLM2, MobileLLaMA): not read in detail, apart from their SQA batch-size pattern.
- FastV, final-parcel, parcel-faithful and so400m224: SQA per-sample logs only.
- The official MME-P aggregate could not be reproduced from per-sample logs. My re-computation gave 1460 where the file reports 1252 for M3 at 256 tokens. So MME below is a document-level paired difference, not a corrected MME-P score.
- No job was run for this memo. The padding finding comes from existing logs and has not been confirmed by a fresh eval.

**Tags.** OBS = read or computed from the data. INT = my interpretation. REC = a recommendation or hypothesis.

## 3. Results synthesis

The SQA gap between M3 and the elastic runs is mostly an eval artefact, and the raw MME-P gap appears to be too. Once it is removed, `m3-pool-lora` (run 2) is ahead of M3 on TextVQA and tied or ahead on the other four tasks, on one seed.

### 3.1 The padding artefact

[Chart in the Doc: per-sample scienceqa_img.json from DAS-6 and hipster eval logs, re-scored 2026-11-06. Padding simulated from lmms-eval's sort order. Unpadded document sets differ by batch size, so compare groups through the paired table below.]

- **OBS.** Every document that is padded inside its eval batch scores about 0 % on SQA, for every model I checked: 0.0 to 0.6 % across 17 evals at 256 tokens or the dense level, and 0.0 % in the 16-token evals I checked. Those documents are mostly empty answers (51-97 % empty, against 0.6-2.4 % for unpadded).
- **OBS.** Batch size is the only thing that sets how many are hit: 114 of 2017 SQA documents at batch 2, 264 at batch 4 and 494 at batch 8. Batch size follows the GPU in the eval scripts, not the method.
- **OBS.** The cluster is not the cause. The same SigLIP-384 checkpoint evaluated on DAS-6 and on hipster at batch 4 gives SQA 51.0 / 51.0, TextVQA 38.4 / 38.3 and GQA 58.9 / 58.9.
- **INT.** The likely mechanism is right-padded generation. Every checkpoint sets `tokenizer_padding_side: right`, and `llava_arch.py` pads the merged embeddings on the right. Shorter prompts would then generate from a zero embedding. `lmms-eval/.../llava.py:111` holds a commented-out assert saying batched generation is unsupported.
- **Limit.** This is inferred from logs. A fresh eval at batch 1 has not been run (section 6, item 1).

| Task | Documents | Padded at batch 2 / 4 / 8 |
| --- | --- | --- |
| SQA | 2017 | 114 / 264 / 494 |
| MME | 2374 | 4 / 12 / 24 |
| TextVQA | 5000 | 13 / 35 / 65 |
| POPE | 9000 | 2 / 6 / 10 |
| GQA | 12578 | 14 / 43 / 87 |

The other four tasks lose under 0.5 points of accuracy, so their raw comparisons are close to right. MME-P appears inflated for M3 relative to the batch-8 runs, because its aggregate is a sum over small categories.

### 3.2 Paired differences on documents unpadded in both runs

Cells are percentage points at 256 / 144 / 64 / 16 tokens. An asterisk means the 95 % bootstrap CI excludes zero. CIs cover test-set sampling only, with one training seed per run.

| Contrast (A minus B) | TextVQA | GQA | POPE | SQA | MME (document-level) |
| --- | --- | --- | --- | --- | --- |
| Run 3 minus M3 | -0.6 / -0.3 / -0.3 / +0.7 | -0.5 / -1.2\* / -1.4\* / -1.0\* | +0.6\* / +0.3 / +0.5 / +0.3 | -1.6 / -0.9 / -0.7 / +0.1 | +0.8 / +0.3 / +1.4 / +0.4 |
| Run 2 minus M3 | +1.3\* / +1.4\* / +2.1\* / +3.8\* | +0.4 / +0.2 / -0.1 / -0.2 | +1.3\* / +1.4\* / +1.3\* / 0.0 | -1.8 / -1.8 / -0.4 / +0.5 | -1.1 / -0.7 / +0.6 / +1.1 |
| Run 2 minus run 3 (LoRA, pure pooling) | +1.9\* / +1.7\* / +2.4\* / +3.1\* | +0.8\* / +1.4\* / +1.4\* / +0.8\* | +0.7\* / +1.1\* / +0.8\* / -0.3 | -0.1 / -0.9 / +0.3 / +0.5 | -1.8\* / -1.0 / -0.8 / +0.7 |
| parcel-exact LoRA minus no LoRA | +2.1\* / +1.7\* / +1.4\* / +1.2\* | +0.7\* / +0.4 / +0.7\* / +0.2 | +0.7\* / +0.5\* / +1.4\* / +2.1\* | +2.2\* / +2.3\* / +0.3 / +0.5 | -0.2 / +0.3 / +0.5 / -0.5 |
| Run 1 minus parcel-exact no LoRA | +0.7\* / +0.5 / +1.2\* / +0.4 | +1.9\* / +1.8\* / +2.1\* / +1.6\* | +0.8\* / +0.7\* / +1.7\* / +1.9\* | +0.5 / +0.1 / +0.1 / +0.2 | +1.5\* / +2.2\* / +1.0 / +1.2 |
| Run 3 minus run 1 | +7.1\* / +6.6\* / +2.6\* / +2.6\* | +0.8\* / +0.3 / -0.3 / +0.2 | +1.5\* / +1.5\* / +1.0\* / +1.1\* | +2.6\* / +3.1\* / +1.6 / +2.2\* | +0.1 / -1.2 / -0.5 / -0.1 |
| M3 minus MQT | +10.2\* / +11.6\* / +9.0\* / +2.7\* | +3.0\* / +4.0\* / +4.3\* / +3.9\* | +1.3\* / +2.7\* / +2.7\* / +3.1\* | +3.7\* / +4.3\* / +2.7\* / +1.5 | -0.5 / +1.0 / +0.3 / +0.3 |

### 3.3 What each comparison shows

- **Pipeline check (run 3 vs M3).** OBS: our elastic pipeline reproduces M3 on TextVQA, SQA and MME, with POPE slightly higher and GQA 0.5 to 1.4 lower. INT: the different Stage 1 (256 pooled tokens against 576) did little to TextVQA. It remains a candidate for the GQA gap, together with the training regime in section 4.
- **Nested LoRA (run 2 vs run 3).** OBS: +1.7 to +3.1 TextVQA and +0.8 to +1.4 GQA at every budget. MME is lower at 256 only. This is a clean one-factor contrast. It is larger than the LoRA effect on parcel-exact for TextVQA at 64 and 16.
- **Connector and order (run 3 vs run 1).** OBS: the largest TextVQA effect in this set, +6.6 to +7.1 at 256 and 144, where run 1 uses learned queries. At 64 and 16 both are pure pooling and run 3 still leads by 2.6. INT: at 64 and 16 this points at projecting before pooling, or at Stage 1. Those two are not separated.
- **Learned queries.** OBS: run 1 is flat at 27.5 / 27.5 / 27.7 TextVQA (padding-free) from 256 to 64 tokens. This replicates §17 under a different training regime.

### 3.4 Predictions and contradictions

| Source claim | Outcome |
| --- | --- |
| §18.4: run 1 lifts 64 and 16 tokens to M3's 30.6 / 21.2 TextVQA | Not met: 27.7 / 19.3 padding-free |
| §18.4: run 2 is about M3 plus 1 to 2 TextVQA | Met at 256 and 144, exceeded at 64 and 16 (+2.1, +3.8) |
| §18.5: run 3 lands near M3's 35.1 / 34.3 / 30.6 / 21.2 | Met: 34.4 / 33.9 / 30.2 / 21.7 padding-free |
| §14.2: FastV K=8 loses about 7 SQA | Artefact: K=8 ran at batch 8, K=2 and K=4 at batch 4. Padding-free 58.9 vs 59.7 and 59.3 |
| §17: SigLIP/224 is worse on SQA than CLIP by 5 to 7 | Artefact: batch 8 vs 4. Padding-free 57.3 to 57.9 vs 55.4 to 57.6 |
| §14.1: M3 beats final-parcel by 7 to 9 SQA | Overstated: batch 2 vs 4. Padding-free gap is about 4.8 at 256; other budgets not re-scored |

Still unexplained: the GQA gap of run 3 vs M3, and the fall in M3's SQA at 576 tokens (padding-free 57.8, against 60.2 at 256).

### 3.5 Corrections to `brainstorm.md` §19, which I wrote earlier today

These are my errors. They are not yet fixed in the file.

1. **§19.3 item 3.** "+2 to +5 MME-P" is wrong, and it used the wrong baseline. Run 1 has no LoRA, so its baseline is parcel-exact no LoRA.
2. **§19.3 item 3 and §18.4.** "All-levels-every-step" is wrong. Run 1 trained 2 levels per step (section 4.2).
3. **§19.3 item 1.** "Ahead on POPE at 16 (82.5 vs 82.6)" is wrong. It is 0.1 behind.
4. **§19.3 item 2.** "LoRA is worth 0 to 1 point in parcel_exact" is wrong. It is +1.2 to +2.1 TextVQA, as §17 already said.
5. **§19.3 item 4.** The hipster-environment explanation and "Stage-2 recipe is the same as M3's" are both wrong. The SQA gap is mostly batch size, and the regime differs.
6. **§19.3 item 6.** "Matches on three of five" understated run 2 and omitted MME-P from the M3 comparison.
7. **§19.4.** VQAv2 is missing because `eval_lmms_level.sh:89` leaves it out of the default tasks: about 214K questions.

I also told you earlier today that the M3 ladder includes 4 tokens. It does not. The M3 4-token model is a separate run.

## 4. Token-ladder analysis

Runs 1, 2 and 3 did not train the full ladder, contrary to §18.4. Each trained 256 tokens plus one sampled level per step. So run 3 already shows that 2 of 4 levels per step can reproduce M3 on TextVQA, at about 60 % of its Stage 2 time.

### 4.1 Terminology

`brainstorm.md` does not use "fixed ladder" or "sampled ladder". It uses "ladder", "uniform sampling" and "views per step" (§15.1, §18.2). I read your phrase as covering two separate axes, and I flag that as my reading.

- **Budget support:** training draws from a discrete ladder, or from any even budget.
- **Levels per step:** all levels, or a sample of them.

### 4.2 The regimes that were actually run

| Regime | Levels trained each step | Budgets | Chance a low level is trained in a step | Runs |
| --- | --- | --- | --- | --- |
| Full ladder | 4 of 4, CE averaged | 256, 144, 64, 16 | 100 % | M3 ladder (365681) |
| Anchored sample | 256 plus 1 random | 256, 144, 64, 16 | 33 % | Runs 1, 2, 3 (no KD); final-parcel (with KD) |
| Anchored sample, long ladder | 576 plus 1 random | 8 levels, 576 to 16 | 14 % | v13 |
| One ladder level | 1 random | 256, 144, 64, 16 | 25 % | parcel-faithful |
| Uniform range | 1 random | Any even B, 16 to 256 | 16 or 64 exactly: 0.8 % each | parcel-exact CLIP and so400m/224 |
| Stratified, 2-3 levels | Proposed only | Not built | Not applicable | None |

**Evidence for the correction (OBS)**

- `finetune_elastic_slm.sh:190` and the hipster launcher line 109 hard-code `--n_sample_students 1`.
- Stage 2 logs print `sample_student(1)`: `run_28021.out:72`, `run_hipster_384711.out:5141`, `run_hipster_384713.out:4674`.
- All three manifests record `n_sample_students: 1`.
- Setting `SINGLE_BUDGET_PER_STEP=False` selects this mode, not the full grid. The comment in the `submit_elastic_run.sh` recipe block and §18.4 both say otherwise, and I missed it when writing §19.

**Held fixed in all of these:** one epoch of the 665K mix (5197 steps), effective batch 128, frozen CLIP or vision LoRA, CE only for the recent runs. Because steps are fixed, the number of level-forwards is not. Levels are always evaluated at ladder points.

### 4.3 What each comparison can and cannot support

| Comparison | What differs | Supports (OBS or INT) | Does not support |
| --- | --- | --- | --- |
| Run 3 vs M3 | 2 vs 4 levels per step; Stage 1 at 256 vs 576; training code path | 2 of 4 reproduces M3 on TextVQA, SQA and MME; POPE slightly higher | That sampling causes the GQA gap of 0.5-1.4 |
| Run 1 vs parcel-exact no LoRA | Anchored sample vs uniform range; LR 2e-5 vs 1e-5 | That pair of changes adds GQA +1.6-2.1 and POPE +0.7-1.9, but TextVQA at most +1.2 | Whether LR or sampling is responsible. Your one-level under-convergence question stays open |
| Run 3 vs run 1 | Connector and order; Stage 1. Same regime | On TextVQA the connector matters far more than this sampling choice | Which part of the connector |
| v13 vs v8 (§16p) | Long vs short ladder; no LoRA vs LoRA | A query-based long ladder with sampled students is flat near 22 TextVQA | Anything about pooling |

**Training time (OBS).** All on 4 x RTX 6000 Ada on hipster: M3 19.7 h; run 3 13.4 h in total, about 12 h of it Stage 2; run 2 23.2 h, because the LoRA adds cost. On DAS-6 node208: parcel-exact no LoRA 29.2 h, run 1 48.0 h. So forwards per step do not map 1:1 to time, and my 2026-11-03 statement that cost follows the number of forwards was too simple. M3 also uses a different code path.

**INT.** Your concern was that one level per step under-converges. The evidence neither confirms nor rejects that. It does show the 2-level regime is not visibly limiting on TextVQA. It is also what produced our best result.

### 4.4 The resume test: does anything above 256 pay?

[Chart in the Doc: textvqa_val.json per-sample logs, M3 evals 27973 and 28025, hipster evals 384712 and 384714, DAS-6 evals 28022 and 27984, re-scored 2026-11-06. Dense: baseline-tinyllama-576tok-rerun.]

- **OBS.** M3 evaluated above its trained range is flat on TextVQA until 484, and adds 1.6 points at 576. It stays 4.5 points below the dense model, which is the same token count at 576.
- **OBS.** So neither branch of the 2026-11-03 test holds cleanly. It is not a smooth rise to 41, and the jump at 576 is small.
- **OBS, other tasks, raw at batch 2 (so comparable).** GQA 57.4-58.2 and POPE 83.7-84.9 show no trend from 256 to 576. SQA falls at 576. MME-P rises from 1252 to 1301.
- **INT.** Most of the dense model's TextVQA lead is not available by evaluating a low-ladder model at more tokens. It either needs training at 576 or comes from training at only one budget. These data do not separate the two.
- **REC.** Do not build the 8-level ladder. Levels 324, 400 and 484 show no benefit here, though they were never trained. If a level above 256 is tested at all, test 576 alone.

**The 16-token level.** OBS: run 2 at 16 tokens is 7.8 TextVQA and 2.2 GQA below its 64-token level, and plan §2.4(d) says Jetson TTFT is flat from 64 to 16. That supports the earlier proposal to drop 16 on the edge. REC: keep it until S1, because KV memory scales with tokens and the server may behave differently.

### 4.5 Unresolved design choices

1. **Is the always-on top level needed?** Anchoring on 256 gives it 0.5 of the loss and costs one extra forward. With a 576 top this cost grows, which is the reason for the stratified idea.
2. **Is uniform-range sampling's main benefit real?** Its case is arbitrary budgets, but no such model has been evaluated off-ladder. `llava_elastic.py:199` takes only a ladder index, so the claim is untested.
3. **Can pure pooling be sampled at all?** Only perfect squares are usable, so 21 values from 16 to 576. Even-B sampling does not apply. `project_before_pool` also needs pure-anchor routing.
4. **Loss weighting.** 0.5 and 0.17 in the anchored regime against 0.25 each in M3. Not tested separately.
5. **Which LoRA adapter serves a sampled budget?** `level_for_budget` picks the next level up, with a special case for small budgets. Not relevant if the ladder stays discrete.

## 5. Bridge to the IEA/AIE paper plan

P1 still stands, but today's W1 gate should not pass as written. T2 needs a re-evaluation, and the plan's headline accuracy lesson needs rewording. I found no commit since 3 Nov for S1 to S4, though I did not check the board or uncommitted work.

### 5.1 Plan claims against the evidence

| Plan claim | Location | Status | Evidence and what changes |
| --- | --- | --- | --- |
| Pooling beats every learned-query connector on all 5 tasks at all 4 budgets | §2.4(a), §3.2 P4, §4.1, §4.2 row 5.1 | **Qualified** | Holds on TextVQA, GQA and POPE. On SQA it holds at most budgets, but the size was inflated. MME shows no reliable gap, and run 1 is slightly ahead at 144 and 64 |
| Learned queries add nothing measurable | §2.4(a) | **Supported** | Run 1 is flat at 27.5-27.7 from 256 to 64 under a second regime. Run 3 leads run 1 by 7 at 256, though that is confounded with order and Stage 1 |
| FastV wins at 144 and above, collapses at 16 | §2.4(a), §5.1 | **Supported on TextVQA and MME-P** (raw) | Its SQA penalty at 256 tokens was mostly artefact, including K=8's. Only SQA was re-scored for FastV |
| M3 recipe is unverified or from another cluster | §2.6, §4.1 | **Largely resolved** | Run 3 reproduces M3 inside our pipeline on TextVQA, SQA and MME. Stage 1 at 576 is now confirmed from config and scripts. Cluster effect is negligible on the SigLIP-384 check |
| PAQ is compared; pooling is the cheapest and most accurate mechanism | §3.2 P1 item 8, §4.1 | **Challenged** | Pooling with nested LoRA is ahead of plain M3 on TextVQA and level elsewhere. "Cheapest and most accurate" no longer describes one method |
| "It is not a new method" | §3.2 P1 item 3 | **Decision needed** | Run 2 is a candidate method result. See section 7, proposal 3 |
| Unmerged adapters cost more than the token savings | §2.4(e), §4.2 row 5.4 | **Untested for run 2, now more important** | The LoRA is what gives run 2 its lead. S2 decides whether it is worth the runtime cost |
| Edge: TTFT 1.44x, flat below 64 tokens, encoder about 70 % | §2.4(d), §4.2 row 5.2 | **Not affected** | Timing does not depend on these accuracy results. Not re-read here |
| Server regime is where budgets pay | §3.2 P1, §4.2 row 5.3 | **Untested** | S1 not started. S1 must also avoid the padding fault if it reports accuracy under batching |
| Oracle crop beats any token budget | §2.4(b), §4.2 row 5.5 | **Unchanged, but on an old model** | The pilot used a model that trails pooling (§14.4 item 4). TextVQA is lightly affected by padding. I did not check the pilot's batch size |
| Every result is n = 1 | §2.4(g), §4.1 | **Still true, and now matters more** | Run 2's lead of 1.3 to 3.8 TextVQA has test-sampling CIs only. It needs a second seed before it is a headline |
| SigLIP-so400m/224 worse than CLIP on SQA | `brainstorm.md` §17; not stated in the plan itself | **Unsupported on SQA** | Batch-size artefact. The TextVQA reading stands |

### 5.2 Where the results fit in the paper

| Paper section | What goes there | Status |
| --- | --- | --- |
| 4 Methods, T1 | Add pooling with nested LoRA. State the training regime per method: 4 of 4, 256 plus 1, or 1 per step | Needs writing |
| 4 Methods, Statistics | Single fixed eval procedure with correct padding, stated explicitly | Needs S0 |
| 5.1 Accuracy, T2, F1 | All methods re-evaluated. Run 2 and run 3 added. The TextVQA chart in section 4.4 is the draft of F1 | Needs S0 |
| 5.4 Hidden overheads | LoRA benefit next to its runtime cost, from S2 | Needs S2 |
| 6 Lessons | New candidates: batched right-padded eval silently scores zero; sampling 2 of 4 levels did not limit accuracy; levels above 256 gave little without training | Only after S0 and seeds |
| 7 Limitations | Regime and Stage 1 differences between M3 and run 3; single seed; proxy data | Needs writing |

### 5.3 Effect on the schedule

INT: a full re-evaluation is compute, not new training, so it does not break the "no retraining on the critical path" rule. It does move T2 with CIs out of W1. It should run first, because S3 would otherwise put CIs on contaminated numbers.

## 6. Recommended continuation

Confirm the padding fault first: it takes under an hour and decides whether T2 must be re-run. All items below are recommendations (REC). Nothing has been submitted. Time estimates are mine unless a job is cited.

| # | Action | Cost | Decision it resolves |
| --- | --- | --- | --- |
| 1 | Evaluate run 3 at 256 tokens on SQA and MME at batch 1 and at batch 8 | Under 1 GPU-h | Is padding the cause? If padded documents recover at batch 1, the finding stands. If not, sections 3 and 5 need rethinking |
| 2 | Correct `brainstorm.md` §18.4 and §19, and the recipe comment in `submit_elastic_run.sh` | No compute | Stops the "all levels" description spreading into the paper |
| 3 | Fix the eval path (left-pad or enforce batch 1), validate against item 1, re-evaluate T2: dense, FastV K=2, M3, MQT, final-parcel, parcel-exact LoRA, runs 1-3 | About 33 level-evals: about 8 GPU-h at batch 8 if left-padding validates, up to about 66 GPU-h at batch 1 | Gives T2 numbers fit to publish. Then run S3 on the new logs |
| 4 | Run 2 and M3, second seed (extends S7) | About 23 h and 20 h on hipster (jobs 384711, 365681) | Can run 2 be a headline, or only a promising observation? |
| 5 | S2 (LoRA merge), then S1 (server batching), as planned | Plan §4.4: about 7 GPU-h | Is run 2's LoRA gain worth its runtime cost? Where do budgets pay? |
| 6 | Regime test on the run 3 recipe, changing only levels per step: 4 of 4 and 1 of ladder, same LR and Stage 1 | Two runs, roughly 12-20 h each on hipster, plus one launcher flag made configurable | Your original question: does one level per step under-converge, and is 2 enough? Also fixes the LR confound in run 1 |
| 7 | Ladder with a trained 576 top on pure pooling: only if item 6 supports sampling | About 40-45 h on hipster (session `8ffccbd8` estimate); a stratified sampler if the top level is not anchored | Does training at 576 recover the dense 41.3 inside a shared-weight ladder? |
| 8 | Evaluate parcel-exact at off-ladder budgets | Wrapper change plus evals | Only if the paper claims arbitrary budgets. Otherwise skip: this connector trails on TextVQA regardless |
| 9 | Re-run the crop pilot on the run 2 checkpoint (with item 3) | Plan §4.4: about 3 GPU-h plus days | Do crop gains hold on the best model? Only if crop stays a main contribution |

Items 1-5 are the critical path for P1. Items 6 and 7 answer the ladder question and can run in the background on hipster, because they are off the critical path. I would stop at item 6 before submission unless it comes back clearly favourable.

## 7. Proposed update to the paper plan

These are proposals. None has been applied to `paper/IEA_AIE_2027_paper_plan.md`, and none is an existing decision.

**Proposal 1. Status box: add**

> Eval artefact found 2026-11-06: documents padded within an eval batch score about 0. Batch size differed by method (2, 4 or 8), so SQA and MME-P comparisons across batch sizes are invalid until re-evaluated. Confirmation pending (S0).

**Proposal 2. §2.4(a): add rows, marked provisional until S0**

| Method | TextVQA, padding-free, 256 / 144 / 64 / 16 | Notes |
| --- | --- | --- |
| Pooling + nested LoRA (`m3-pool-lora`) | 36.3 / 35.6 / 32.6 / 24.8 | 256 + 1 sampled level per step |
| Pooling, control (`m3-pool-nolora`) | 34.4 / 33.9 / 30.2 / 21.7 | Same regime |
| parcel_exact, M3 LR and anchored sampling (`parcel-exact-m3recipe`) | 27.5 / 27.5 / 27.7 / 19.3 | No LoRA |

**Proposal 3. §2.4(a) lesson and §4.2 row 5.1: replace the wording**

> Pooling-based ladders beat learned-query connectors on TextVQA, GQA and POPE at all budgets. On SQA and MME the differences are smaller or absent once evaluation is corrected. Adding a nested vision LoRA to pooling gives a further TextVQA gain of 1.7 to 3.1 points [pending S0 and a second seed].

**Proposal 4. §3.2 P1 item 3 and §4.1: reposition (your call)**

> Main contribution stays the empirical study. A secondary result is reported: pooling with nested vision LoRA, one set of weights, compared against M3. Whether it is presented as a method depends on the second seed and on S2.

P1 then no longer needs PAQ as the lead elastic method. PAQ stays as a compared row.

**Proposal 5. §2.6: add gap 7**

> Eval batch size varies by method and GPU (`eval_lmms_level.sh`, `eval_lmms_ladder_m3.sh`), and right-padded batches corrupt shorter prompts. Fix before S3.

**Proposal 6. §2.8: update**

- Replace the name `baseline-tinyllama-4tok-pretrain` with `m3-baseline-pretrain-576tok`.
- Mark the Stage 1 token count as verified at 576 on DAS-6, from the checkpoint config and scripts.
- Add that `m3-pool-*` uses its own Stage 1 at 256 pooled tokens, with `project_before_pool` on.

**Proposal 7. §4.3: table changes**

- **T1:** add a column for levels per step (4 of 4, 256 + 1, 1 per step).
- **T2:** source becomes the S0 logs. Add the pooling + LoRA and control rows.
- **F1:** the draft is the TextVQA chart in section 4.4.

**Proposal 8. §4.4: new and changed experiments**

- **S0 (new, first, must-have):** confirm at batch 1, fix the eval path, re-evaluate T2 methods. About 8 to 66 GPU-h.
- **S3:** depends on S0. No CIs on the old logs, except as a provisional check.
- **S7 (extended):** second seed for both M3 and pooling + LoRA. Move from optional to must-have if pooling + LoRA is claimed as a result.
- **S9 (new, optional):** regime test, 4 of 4 and 1 of ladder, on the control recipe.

**Proposal 9. §5: schedule**

| Week | Change |
| --- | --- |
| W1 | Replace "T2 with CIs is done" in the 6 Nov gate with "S0 confirmation done; claim list frozen, except accuracy wording" |
| W2 | Add S0 re-evaluation and the second seeds. Add S3 at the end of W2 |
| W3 | F1 and T2 built from S0 logs |
| W4 | The 27 Nov MVP decision also covers whether pooling + LoRA is a headline |

The compute line "about 20 GPU-h" rises to about 30-90 GPU-h, plus about 43 h of optional training.

**Proposal 10. §4.1 weak points: rewrite**

- Remove "The M3 recipe came from another cluster". The SigLIP-384 repeat and the run 3 control address it.
- Add "Regimes differ between methods: M3 trains 4 levels per step and our pooling runs train 2. We report this rather than claim it is neutral."

**Proposal 11. §6: new open questions**

1. Should pooling + nested LoRA be named as a method, and under what name?
2. Is left-padding or batch 1 the standard for the re-evaluation?
3. Do you want item 6 of section 6 (regime test) run before submission?

Also, §2.7 refers to `docs/paper-plan.md`, which is now `docs/paper-plan_sensys_ARV.md`.
