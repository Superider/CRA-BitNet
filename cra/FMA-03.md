# FMA-03 | Automatic history selection

## Step 1. Protocol before collection

Start at 14e9147da. Reuse the two exact 1536-token histories and nine questions from FMA-02. The C++ inference driver gets a flat history and the query without labels, passage offsets, field names or rules from the harness. Compare with archived full, edges, recent, initial and marked outputs. Test a separate new port assignment scenario with changing numeric distractions, different names, a reversal, a negation and a correction belonging to another project. Run a fresh full control there. These are small synthetic tests designed here, not an independent benchmark.

Freeze a deterministic line heuristic before model evaluation. Prefer unusual lines over repeating templates, rank by query overlap and recency, and preserve chronological order in at most 192 tokens. Use 256-token scratch, clearing before and after each probe. Keep base weights and standard decode unchanged. No training. Run original GGUF first and C3 second for each condition. Grade the first signed integer within eight greedy tokens. Track exact ID agreement, selected positions, time including reconstruction, allocated GPU KV and failures per key. Require the ticket and all eight bindings on both old placements and the entire new scenario before claiming a pass. Repeat the ordinary Q100 gate. No chat integration.
