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
