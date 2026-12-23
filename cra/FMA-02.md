# FMA-02 | Can a small working state survive corrections?

Exploratory follow-up. We chose 1536 tokens after both native FMA-01 histories showed retrieval losses there. A fixed initial brief is a poor strategy if the objective changes. Test four changes to eight settings and a replacement ticket. Keep the other four settings valid. No updates to weights, chat, prompt conventions or sampling. The inference driver sees no answer key and never parses the contents of a record.

## Design before collection

Use the same brief, one update and identical ARCHIVE filler tokens in two orders. In one, the update ends the history. In the other, it starts at position 512 (zero-based). Keep total history at 1536 in both, inserting at a token boundary even when that splits a record. Do not extrapolate to unstructured dialogue.

Run the original GGUF first, then C3. Ask only the ticket and eight direct reads. Report the first number in eight greedy tokens, broken down by revised and unchanged keys, obsolete original values on revised keys, ticket and exact native/C3 token agreement. Compare the following states.

* full uses normal KV on all 1536 tokens in a 4096 context. Share the prefix, roll back each query.
* initial keeps just the original brief, a stale negative control.
* recent keeps BOS plus the last 191 tokens.
* edges keeps the first 96 and last 96 tokens.
* marked keeps the original brief and the explicit revision block. It receives their boundaries as privileged information. No search or learned detection. This tests whether perfect event selection alone handles a conflict.

The last four choices use at most 192 IDs and 256-token scratch space. Rebuild from the chosen IDs after a complete clear for each independent query. Allow normal intra-answer KV. Clear it again before the next question. Report the full cost of rebuilding included in query time. No training, model-specific layer index or generated answer enters state selection. The harness has access to the full tokenized stimulus for reproducibility. Measure the selected working state separately from host input buffers.

A useful policy must preserve the ticket and both changed and unchanged values in both placements. A tradeoff between old and new facts is a failure. Any improvement here still needs a new task family and checkpoint.

## Reproduce

Use one build of cra-bitnet for all comparisons within this experiment. Pass --exe to select it.
Each engine runs the four commands below. Supply --source PATH to the original GGUF for native.
Start C3 comparisons after the matched native controls. Log files are exclusive per engine and condition.

    python cra/fma_run.py ENGINE buried-full 0 build-cra/fma02-01
    python cra/fma_run.py ENGINE buried-views 0 build-cra/fma02-01
    python cra/fma_run.py ENGINE late-full 1 build-cra/fma02-01
    python cra/fma_run.py ENGINE late-views 1 build-cra/fma02-01

The second build used the same driver target under the output name fma2.exe so FMA-01 could finish on the original executable. No sampling changes. The program logs selected token IDs for every strategy. For compact queries it separately evaluates the state then the query, retaining no KV between questions.

Run python cra/fma_updates.py build-cra/fma02-01 cra/results/fma02-01 once collection is complete. The scorer checks the exact token slices, verifies that moving the revision was the only change, and requires matched native runs before comparisons. It records first-number scores, same-key obsolete values, missing numbers, paired generated IDs and mean time including rebuilding for the four bounded states. The full state's shared prefill time appears separately in evidence.json.

## Qualification check

The FMA-02 driver running standard C3 decode on GPU 0 repeated the frozen [100 questions](qualification/README.md). The native baseline, previous C3 run and [new output](qualification/v1/fma02/answers.jsonl) had identical answer files including byte strings and token IDs. All scored 72/100 with 0 losses and 0 gains. SHA-256 of the collected Windows JSONL was 43286e689ce68cfb4da9da1a0f1fa7e147b9cd4a2ba1845854d6fcdcbbec326e before Git newline conversion. This guards ordinary short-prompt decoding. It does not evaluate history selection on those 100 questions.

    python cra/qualify.py decode64 build-cra/fma02-01/q100 --exe build-c3/bin/fma2.exe --gpu 0
    python cra/score_qualification.py build-cra/fma02-01/review cra/qualification/v1/native cra/qualification/v1/decode64 build-cra/fma02-01/q100 --gate
