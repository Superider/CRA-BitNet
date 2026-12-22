# TRA-Q100 | Capability regression protocol

Version 1. Base f315fc812. One fixed English [questionnaire and answer key](questions.csv), 25 questions per domain. This is a small diagnostic set, not a representative intelligence score. G01-G05 test knowledge of Tokyo separately from M01-M25. M24-M25 revisit calculus. Use the native unconverted I2_S file in this fork as the reference. No LoRA, retrieval, plastic memory, system prompt, conversation history or key in the input.

One independent greedy response per question after clearing KV. Format as Human: QUESTION Give only the short answer. followed by two newlines and BITNETAssistant: with no trailing space. Keep the first nonempty answer line, stop after the first sentence boundary (period followed by whitespace), EOG or 32 generated tokens. Keep the raw generated token IDs and bytes including lookahead. Do not tune prompts or answers after seeing the baseline.

Review the text against the key. Accept clear synonyms, spelling variants, equivalent numbers and correct implicit units if the question fixes the unit. Require all requested parts. Incorrect, conflicting, empty, uncommitted or incomplete answers score zero. Ignore extra repetition of the same answer. Do not award credit for merely mentioning an option. Keep a reason for misses. A new response that differs from a reviewed answer requires fresh grading. Never silently treat a text change as a failure or a pass.

Report absolute accuracy, correct-to-wrong IDs, wrong-to-correct IDs and unchanged errors by domain versus native and the preceding step. Require zero losses per domain for retention. Also report raw greedy ID and response parity separately. This qualification concerns content, not speed. Re-run the same set at each future milestone. Preserve the reference and version new questions separately.

Replay configurations in one build. Native I2_S CUDA, CRA5 without reuse, CRA5 with both reuses, add eight-token prompt tiles, then add TRA-C3 64-row decode. TRA-C1 and TRA-C2 left the production CRA-02B path unchanged. These are controlled feature comparisons and do not reconstruct historical binaries or old TMA runs.

## Collection

Build the updated driver. From the repository root run python cra/qualify.py native build-cra/q100-01/native --source PATH_TO_ORIGINAL_GGUF --gpu 1. The native configuration uses CUDA I2_S mode 2 (DP4A, no tiled prefill), original hash, no CRA projection, adapters or plastic memory. The new qualify entry point handles independent input and stopping only. Grade and freeze this reference before running any candidate. Each candidate runs in a new folder with the same executable, using cra5, reuse, prompt8 or decode64 in place of native. Use --exe to select a separate build. The driver receives only the question column. Raw bytes, token IDs and effective settings are saved. Record and review any incomplete run separately.

## Review and comparison

Run python cra/score_qualification.py OUTPUT NATIVE CANDIDATE1 CANDIDATE2 ... with one directory per run in chronological order. OUTPUT must be new. Each input directory needs answers.jsonl and run.json. In NATIVE supply grades.csv with id,answer,correct,reason columns. The answer column must exactly match the collected text and correct must be 0 or 1. In candidate directories review any changed answer using the same schema. Identical answers inherit native grades. New responses block scoring until graded. Only use reviewed model outputs and keep later references separate. The matrix preserves every question, expected answer, actual text and grade. The summary reports changes versus native and the previous stage.

## Time policy

Q100 uses no injected clock, live news, current officeholders or relative-date questions. Politics refers to historical events, institutions and general principles as understood in this version. Recheck the key before comparing across eras. If an institution changes, make a new version and rerun native first. Do not treat missing knowledge of later events as loss of reasoning.

Keep any time test separate. Record checkpoint provenance and documented training cutoff if known. Compare no clock against a fixed system-time prefix with ISO date, UTC offset and timezone, using the same timestamp in every path. Clear KV between trials. Score calendar reasoning separately from post-training knowledge. Supply a dated evidence passage for questions about events outside the model's training period, and score evidence use separately. A clock supplies temporal context only.

## Frozen native result | 2026-12-22

[Original run](v1/native/run.json) | [All outputs](v1/native/answers.jsonl) | [Reviewed grades](v1/native/grades.csv)

The original Microsoft I2_S CUDA1 run finished and was reviewed before any CRA candidate. Strict score 72/100. Geography 22, politics 17, mathematics 12 and science 21 out of 25 each. Every wrong item has a reason. P06 merely repeats the question. M04, M10, M11 and M15 start correctly but contain invalid repeated decimal points. M21 contradicts its correct first expression. S24 contains a false equality despite ending correctly. Valid repeated standalone values such as M01 and M18 received credit. Scores are conditional on this short answer and format rule. No model training or clock injection occurred.

## Regression tests

Run python -m unittest discover from cra. The synthetic control changes one correct math answer to an error and fixes a different error, leaving the overall and math totals unchanged. Both item changes must still be reported. The suite also verifies that missing responses and ungraded changes block a result. No synthetic control is part of the published model scores.

## Interactive review

After scoring, run python cra/report_qualification.py OUTPUT NATIVE. Open report.html from OUTPUT in a browser. Select the stage, domain, and outcome, or search by ID or phrase. Native grading notes flag malformed numbers and contradictions. All data and display logic are local. The comparison CSV and JSON remain available for automated tests.

**CRA5 direct lookup**. All 100 [outputs](v1/cra5/answers.jsonl) matched the frozen native response text, raw bytes and greedy IDs under these [settings](v1/cra5/run.json).

**Shared activation tables**. All 100 [outputs](v1/reuse/answers.jsonl) matched the frozen native response text, raw bytes and greedy IDs under these [settings](v1/reuse/run.json).

## Future milestones

Collect a new immutable directory with the matching feature settings and a distinct name. Rebuild the driver for the candidate. Keep the frozen native data. Use a separate reference when changing checkpoint, tokenizer, prompt, clock, sampling or generation budget. For an optimization to the current decode64 path, an example is

    python cra/qualify.py decode64 build-cra/next-stage --gpu 1
    python cra/score_qualification.py build-cra/next-review cra/qualification/v1/native cra/qualification/v1/decode64 build-cra/next-stage --gate
    python cra/report_qualification.py build-cra/next-review cra/qualification/v1/native

The gate returns a nonzero status on lost answers against either native or the preceding stage, even if new successes offset them. A missing grade or incomplete result must be resolved first. Also check changed_ids before claiming lossless decoding. When changing inference defaults, ensure the selected mode exercises the new path. Do not use this public set to train the model.

**Eight-token prompt tiles**. All 100 [outputs](v1/prompt8/answers.jsonl) matched the frozen native response text, raw bytes and greedy IDs under these [settings](v1/prompt8/run.json).

**TRA-C3 fused decode**. All 100 [outputs](v1/decode64/answers.jsonl) matched the frozen native response text, raw bytes and greedy IDs under these [settings](v1/decode64/run.json).

## Run 01 result | 2026-12-22

[Searchable offline report](v1/comparison/report.html) | [Question-by-question matrix](v1/comparison/matrix.csv) | [Changes by domain](v1/comparison/summary.json) | [Archive inventory](v1/inventory.json)

All five configurations scored **72/100**. All 400 candidate responses matched native exactly including the full recorded greedy token sequences and bytes. No answers were lost or gained in any domain. This comparison does not establish equality of logits or competence beyond these prompts. Numerical equivalence is tested separately in [TRA-C3](../TRA-C3.md).

| Subject | Native and each candidate | Example |
| --- | ---: | --- |
| Geography | 22/25 | Knew Tokyo and Honshu. Placed Tokyo west of Seoul. |
| Politics and civics | 17/25 | Knew the Canadian parliamentary chambers. Missed the minimum majority of 101 seats. |
| Mathematics | 12/25 | Got 17 times 23 right. Answered 22 for 8 + 3 * 4. |
| Science | 21/25 | Knew the SI unit of power. Gave 0.3 A for 12 V across 4 ohms. |

The original file ran first on physical CUDA1. Native answers and grading were frozen at 3b7b70dd3. Then two GTX 1060 cards ran candidates independently. CRA5 and prompt8 used physical CUDA0. Reuse and decode64 used physical CUDA1. No speed claims are based on these parallel runs. The same executable SHA-256 is recorded in each run. No system clock or recent factual prompt was supplied. This tests the original unconverted checkpoint in the fork's native CUDA path, not a separate Microsoft CPU build. The raw logs and unmodified answers were archived and verified in build-cra/q100-01.zip, outside Git.
