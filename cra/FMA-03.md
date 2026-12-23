# FMA-03 | Automatic history selection

## Step 1. Protocol before collection

Start at 14e9147da. Reuse the two exact 1536-token histories and nine questions from FMA-02. The C++ inference driver gets a flat history and the query without labels, passage offsets, field names or rules from the harness. Compare with archived full, edges, recent, initial and marked outputs. Test a separate new port assignment scenario with changing numeric distractions, different names, a reversal, a negation and a correction belonging to another project. Run a fresh full control there. These are small synthetic tests designed here, not an independent benchmark.

Freeze a deterministic line heuristic before model evaluation. Prefer unusual lines over repeating templates, rank by query overlap and recency, and preserve chronological order in at most 192 tokens. Use 256-token scratch, clearing before and after each probe. Keep base weights and standard decode unchanged. No training. Run original GGUF first and C3 second for each condition. Grade the first signed integer within eight greedy tokens. Track exact ID agreement, selected positions, time including reconstruction, allocated GPU KV and failures per key. Require the ticket and all eight bindings on both old placements and the entire new scenario before claiming a pass. Repeat the ordinary Q100 gate. No chat integration.

## Step 2. Driver

The select command in cra-bitnet runs a CPU heuristic inside the C++ driver before CUDA prefill. Split at token pieces containing a newline. Keep BOS and prioritize the first line. Use distinct lowercase ASCII words of at least three letters. Ignore numbers. Suppress lines whose word set occurs more than three times. Rank remaining lines by the sum of inverse line frequency for words also in the formatted query, newest first on ties. Pack whole positive-scoring lines up to budget and restore source order. The first line also has to fit. Read selected indices from PICK. The full arm shares its prefix. Automatic timing includes the linear history scan, selection, fresh prefill, answer and clear. This is a single-slot research command. The full token history stays on the host. This implementation is limited to English-like line structure.

Run python cra/fma_run.py ENGINE CONDITION GPU build-cra/fma03-01 for native then c3. Add --source PATH for native. Use GPU 0 for buried-auto and late-auto and GPU 1 for ports-full and ports-auto. The fixed model hashes come from run.py. The old controls used separate cards for the two placements. Compare scores across builds, not throughput.

## Step 3. Exploratory budget control

Early native results showed that filtering the repeated distractors left less than 192 tokens. Add a separate pressure case after observing those results. Keep the original three-case gate fixed. Use 33 distinct current port assignments, all with shared words. Put the eight requested assignments before all 25 distractors. No duplicate templates by word set. Compare pressure-full on GPU 0 with pressure-auto on GPU 1. Check whether the selector retains each requested line and changes the selected positions across keys. Both engines use the same GPU per arm. Scores are exploratory. The C++ selector and all prior inputs remain frozen.

## Evidence checks

After all six paired conditions run python cra/fma_selection_score.py build-cra/fma03-01 cra/results/fma03-01 from the root. Validate hashes, original histories, order, device, budget, increasing source indices, exact position parity and responses. The scorer reports the exploratory pressure arm separately from the original gate. The full arm shares its prefill so the timing columns are not comparable as total costs.

## Step 4. Results and failure analysis

**The all-task gate failed.** All 54 native/C3 pairs generated identical token IDs and used the same evidence per condition. The first two rows reuse FMA-02 full controls and the other two compare fresh full controls. Counts exclude the separate goal question.

| History | Full reads /8 | Auto reads /8 | Goal full / auto | Auto tokens | Mean C3 auto query |
| --- | ---: | ---: | --- | ---: | ---: |
| Buried revision | 2 | 8 | yes / yes | 37 to 145 | 1.90 s |
| Late revision | 6 | 8 | yes / yes | 37 to 145 | 1.88 s |
| Port changes | 1 | 5 | yes / yes | 135 | 1.66 s |
| Overflow (exploratory) | 7 | 6 | no / yes | 186 to 187 | 2.12 s |

On the old histories FMA-02 edges scored 4 and 7, recent scored 0 and 4, initial scored 4 and 4, and privileged marked scored 8 and 8. Automatic selection matched marked on these read scores. There were just two distinct selections per placement. Removing repetitive templates could explain much of the gain.

In the ports scenario all nine questions received the same 135 tokens. The reversion to Dune 38 was present but the model returned 66. It adopted Lake 96 from another project instead of 57, and gave Opal 82 instead of 63. The negation case was correct. This single example does not establish negation handling.

On overflow all nine selections differed. Every requested assignment was included alongside 24 other assignments, but Cedar and Grove both received job number 47. Retaining evidence alone was insufficient. The selective arm regained the goal and lost a correct read overall, so equal aggregate correctness would conceal the tradeoff.

Verify the selected lines with python cra/fma_line_audit.py cra/results/fma03-01 after scoring. This offline audit uses the shared line ending of the two new fixtures and checks complete lines. No answer key enters selection.

[Scores](results/fma03-01/scores.csv) | [108 responses](results/fma03-01/answers.csv) | [Positions](results/fma03-01/positions.json) | [Selected lines](results/fma03-01/selected_lines.csv) | [Evidence](results/fma03-01/evidence.json)

## Step 5. Regression and decision

All 18 unit tests passed. The normal C3 [Q100 run](qualification/v1/fma03/run.json) scored 72/100 with a byte-identical answers file to the frozen native baseline. The ordinary decode gate is separate from the failed selection gate. Both automatic and full runs allocated GPU KV, 18.75 MiB versus 300 MiB. This selector retains history on the host and rebuilds per query. No claim of complete KV elimination, speedup or generality across models.

    python cra/qualify.py decode64 build-cra/fma03-01/q100 --exe build-c3/bin/cra-bitnet.exe --gpu 0
    python cra/score_qualification.py build-cra/fma03-01/review cra/qualification/v1/native cra/qualification/v1/decode64 build-cra/fma03-01/q100 --gate
    python cra/archive_fma.py build-cra/fma03-01 cra/results/fma03-01

The [manifest](results/fma03-01/archive.json) indexes the verified local ZIP with raw inputs, logs and qualification files. Keep the selector disabled outside the select diagnostic. Next compare smaller per-query evidence budgets with explicit conflict handling, preserving all failure cases and adding unseen project scopes.
