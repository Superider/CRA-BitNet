# FMA-04 | Learned fast weights for cold recall

**Decision.** Schedule B passed the narrow recall test. Both schedules failed transfer. See [the paired results](#10-results-and-decision) and [the porting recipe](#7-transfer-recipe-for-another-checkpoint). Keep the experiment isolated from chat.

## 1. Protocol before training

Base abfaa5fa3. Single-slot supervised proof of concept. Freeze the GGUF and CRA5 model. Train a small neural controller on synthetic episodes with random assignments, overwrites, reversions and obsolete records. It receives history token IDs and a question. No record parser, memory labels, correction offsets, domain-specific gates, answer shortlist or access to the test histories during training. Frozen sampled input embeddings feed learned write strengths, lag attention and query attention. Each history token can change a fixed rectangular matrix via a delta update. Inject its readout as an additive first-step residual across the entire vocabulary in the C++ diagnostic. No sampled answer or label feeds back into memory.

Compare disabled, untrained and trained arms using greedy cold questions, after clearing all historical KV. Use the original GGUF before the optimized build for the end-to-end comparison. Require exact engine ID parity, improvement over both ablations and at least 90% exact held-out single-token recalls on a fresh identifier split for a limited task pass. Report all seeds. Test transfer separately on the four published FMA-03 histories, including failures, and preserve the old full and selected baselines. Require all nine answers in each for transfer. Use first signed integer in eight tokens for the old task. These known histories are regression probes. They are not an unseen benchmark. Also check no-history restoration and Q100. Report any changes on unrelated prompts with populated memory.

This is an auxiliary fast-weight matrix at the output boundary. No claim of intermediate-layer learning, free dialogue retention, unlimited memory, or complete elimination of temporary KV. Keep web and standard generation unchanged. Reproduce the controller per checkpoint and tokenizer. Do not assume a learned adapter can move between models.

## 2. Data and model interface

Build cra-bitnet in build-c3 with CUDA as in [TRA-C3](TRA-C3.md). From the repository root use Python 3.11+ with NumPy (run used 2.5.2), set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. The encode command loads the same tokenizer as inference and returns BOS plus exact IDs. The following command requires a fresh directory. A standard Windows build via cra/build.cmd uses build-cra instead. In that case pass --exe build-cra/bin/cra-bitnet.exe to each command that launches BitNet and use a fresh results directory for each rerun. No executable override is needed during NumPy training.

    python cra/fma04_data.py PATH_TO_I2_S_GGUF build-cra/fma04-01

The checked GGUF supplies 128256 rows of width 2560. Sample 128 feature dimensions without replacement (PCG64 seed 404), center and standardize across vocabulary, clip at four standard deviations. Independently assign all vocabulary IDs 64-dimensional unit sign codes (405). The 128 input features drive the neural controller. Codes are fixed addresses and values. Regenerate the local basis from weights, never redistribute the embedding table. data.json records its digest, actual sampled columns and split.

Seed 406 shuffles the 144 one-token space-prefixed names. Reserve 16 names exclusively for evaluation. Generate 2048 training and 64 held episodes. Each includes four distinct names and nine distinct two-digit values. Random values can occur in both splits. Interleave obsolete assignments, updates and a reversal. Mix two English templates equally. Held queries balance four roles. The supervision is only the final one-token value. Known limitations include the regular event order and identical question grammar across splits. Keep the published histories out of training.

## 3. Training recipe

The slow parameters are a scalar bias, nine 128-wide write projections, eight lag scores and one 128-wide read projection (1289 FP32 values). Initialize independently with N(0,0.003 squared) and set the write bias to -2. Start the 64 by 64 FP32 fast matrix M at zero each episode. Only M changes during inference.

For each token t, compute g as the sigmoid of the bias plus the sum of projected embedding features from t through t-8. Missing vectors are zero. The key k is the weighted sum of the preceding eight sign codes, using the softmax of learned lag scores. Write M += g (code[t] - M k) k^T. The read vector r is a weighted sum of query codes with softmax weights from the learned read projection. Minimize half squared distance from M r to the target code, averaged over the batch. Backpropagate through all writes. A nine-coordinate FP64 central difference check measured max absolute error below 5e-12. No token labels are used as gate targets.

    python cra/fma04_train.py build-cra/fma04-01 41
    python cra/fma04_train.py build-cra/fma04-01 42
    python cra/fma04_train.py build-cra/fma04-01 43

Use 600 Adam updates per seed, 32 randomly sampled distinct training examples per update, independent PCG64 streams for initialization and batches both seeded by the run number. Betas 0.9 and 0.999, epsilon 1e-8, learning rate 0.015 for 450 updates then 0.003. No early stopping or held-set selection. Report full vocabulary nearest-code recall for all three final snapshots. Preselect seed 41 for integration and use a fixed logit gain of 48. The engine test uses the entire 64-example held split, the published cases and unrelated prompts. Require >=58/64 for the integrated held gate. Compare disabled, initial and trained on the same cold input. Retain the original first-token numerical target even if the model prefers emitting a leading space.

## 4. Integration

Nearest-code results on 64 held episodes were 48, 48 and 56 correct (initial controls all zero). Seed 41 remains the preselected integration run. The fourth lag took 77%, 77% and 88% of the mass respectively. Position shortcuts are possible in this grammar.

Rebuild the cra-bitnet target after adding fast04. Set RUN to build-cra/fma04-01 and GGUF to the original model path. Run python cra/fma04_run.py RUN GGUF prepare once, then python cra/fma04_run.py RUN GGUF native --gpu 0 and repeat with --gpu 1. Run both shards again with c3 after both native runs finish. Even and odd examples are independent. The cold query is evaluated once, then four probes share its logits. Disabled, initial and trained arms branch from the same KV prefix. A fourth arm uses an empty state with trained parameters and checks exact restoration of all first-step scores. The adapter adds 48 times the code similarity to each logit once. Every additional generated token uses standard decoding. Full histories are used only for fast-weight writes, never as transformer input. The harness keeps token IDs for replay. CPU code scans the 128256 codes per answer. The matrix itself occupies 16 KiB and the large reusable basis must be counted separately.

Score the 64 held cases at the first token. For FMA-03 reuse the flat ID streams and original questions with a cold Human prefix. Generate up to eight tokens. For all 100 unrelated questions pair each with a populated held history cyclically and measure first-token changes separately from standard Q100.

## 5. Exploratory schedule B

Schedule A memory-only evaluation missed 16/16 obsolete distractors for seeds 41 and 42 and 8/16 for 43. It got the three other roles right. Preserve all those results. For an exploratory follow-up use the same name split with new histories, shuffle interleaving while preserving each key's update order, vary distractor counts and balance query roles (seed 407). Use one fifth of the original learning rates for 1200 steps. This changes several factors together, so it is not a causal test of one factor. No controller code changes in inference. Run all seeds and keep 41 for the second engine run regardless of results. The fresh episodes use the same held names. Compare both schedules on both episode sets offline.

    python cra/fma04_varied.py build-cra/fma04-01 build-cra/fma04-02 PATH_TO_I2_S_GGUF
    python cra/fma04_train.py build-cra/fma04-02 41 --steps 1200

Repeat training with 42 and 43. Repeat step 4 using the second run directory.

## 6. Audit and preservation

After both experiments, run python cra/fma04_score.py RUN OTHER OUTPUT for each schedule, swapping RUN and OTHER and using fresh destinations cra/results/fma04-01 and cra/results/fma04-02. It cross-tests both parameter sets on the same held episodes, checks Python and C++ top memory codes for seed 41, verifies input and run hashes, and saves raw logs and training episodes in a local ZIP alongside each directory. Each archive excludes the regenerable checkpoint-derived basis.bin. Verify the ZIP manifest before reuse. The learned FP32 controller files and JSON loss curves are public. Standard Q100 is checked separately. Unit checks from cra/ use python -m unittest discover.

## 7. Transfer recipe for another checkpoint

A separate original model was not available. These steps are a porting procedure, not evidence that another model will perform equally well. Remain on a little-endian machine. Use a trusted local model and confirmed SHA-256. The ready-to-run path assumes a BitNet architecture accepted by cra-bitnet, compatible I2_S layout and CUDA support, FP16 or FP32 token_embd.weight with at least 128 columns, BOS insertion, and a 256-token or larger context. The tokenizer must support the single-token target task. The reference uses the repository's llama-bpe fallback for GPT-2 without pretokenizer metadata. Other tokenizers use the embedded settings.

1. Build cra-bitnet and verify the new model independently in native mode. Confirm its chat template. Adapt the Human and BITNETAssistant wrappers in both generators if needed. Keep the same question endings through comparison. Change the candidate name list if fewer than 64 names encode as one space-prefixed token. If two-digit numbers split, redesign the target set with single-token values and version the benchmark. Do not take the first subtoken as a proxy.
2. Run python cra/fma04_data.py NEW_GGUF build-cra/other-A --sha TRUSTED_LOWERCASE_SHA256 and python cra/fma04_varied.py build-cra/other-A build-cra/other-B NEW_GGUF. This regenerates IDs, features, vocabulary codes, checksums and split. Save the tokenizer metadata and exact generator revision. Never reapply the first model's token IDs.
3. Repeat the training commands with these directories. No CUDA training dependency. The controller is 1289 little-endian FP32 scalars in order (bias, 9 by 128 write projection row-major, 8 pre-softmax lag scores, 128 read projection). It is bound to the basis, data and tokenizer. Use the same 41/42/43 seeds and report all without picking on the test set.
4. Run python cra/fma04_replay.py build-cra/other-B NEW_GGUF build-cra/other-cold --seed 41 --gpu 1. This standalone native cold test uses only locally generated episodes and a new engine process. Repeat for the other seeds with new output directories. Use --export DIRECTORY for an exported snapshot with matching metadata. Keep the generated controls and first-token parity checks. Verify empty memory and unrelated content before deployment.
5. The historical FMA-03 IDs, fixed paired model hashes, GPU log strings, questions and published scores in fma04_run.py and fma04_score.py are reference-specific. Re-tokenize old source material, regenerate an independent baseline and update those validation checks before extending that suite to a new model. For a non-BitNet architecture implement the runtime bridge separately, including its embedding loader, query wrapper, vocabulary mapping and first-step logits access. Recalibrate gain on validation data only and log any new gain as an additional experiment.

The CPU feature and code tables together use 98,500,608 bytes on this checkpoint, excluding their 16-byte header. The recurrent matrix is only 16,384 bytes per slot. A streaming writer would also need eight preceding IDs. The current diagnostic recomputes the matrix from a host token buffer per question. It tests bounded neural state, not streaming throughput or persistence across independent chats.

## 8. Post-training stress test

All three schedule B controllers reached 64/64 in memory-only evaluation for both episode sets. All emphasized lag four. Keep the controllers frozen and test whether this reflects fixed wording. For the same B episodes insert the word value before each equals sign, add a neutral prefix separately, or remove the last question instruction. Re-encode using BitNet and verify target IDs are still present. This exploratory test measures full-vocabulary controller-only retrieval, without model logits. It does not alter the primary gate.

    python cra/fma04_stress.py build-cra/fma04-02 PATH_TO_I2_S_GGUF

## 9. Schedule A evidence and ordinary regression

[Training and held episodes](results/fma04-01/) | [Scores](results/fma04-01/scores.csv) | [Answers](results/fma04-01/answers.csv) | [Local archive manifest](results/fma04-01/archive.json)

Seed 41 integrated recall was 48/64. With disabled or untrained memory it was 0/64 on the strict first-token measure. This includes formatting failures such as leading whitespace, so it does not measure whether the model could eventually print the number. In the published regression tasks the trained cold read recovered 0/9 buried, 0/9 late, 0/9 ports and 4/9 overflow. The trained read changed the first token on 16/100 unrelated prompts. All 800 paired records matched between native and C3 including reset controls.

Run python cra/qualify.py decode64 build-cra/fma04-01/q100 --exe build-c3/bin/cra-bitnet.exe --gpu 0 before archiving, then python cra/score_qualification.py build-cra/fma04-01/review cra/qualification/v1/native cra/qualification/v1/decode64 build-cra/fma04-01/q100 --gate. The [standard run](qualification/v1/fma04/answers.jsonl) scored 72/100. The entire Windows JSONL matched the native file byte for byte. This qualification has no active controller. Some runs shared GPU time with the regression. CPU milliseconds in the evidence include diagnostic full-vocabulary scoring and exclude ordinary decoder work. Do not infer throughput gains from them.

## 10. Results and decision

[Schedule B scores](results/fma04-02/scores.csv) | [All answers](results/fma04-02/answers.csv) | [Cross-evaluation](results/fma04-02/cross.csv) | [Stress test](results/fma04-02/stress.csv) | [Replay](results/fma04-02/replay.json) | [Manifest](results/fma04-02/archive.json)

| Cold test, seed 41 | Schedule A | Schedule B |
| --- | ---: | ---: |
| Exact held token, own split | 48/64 | 64/64 |
| Buried update | 0/9 | 3/9 |
| Late update | 0/9 | 3/9 |
| Ports | 0/9 | 4/9 |
| Overflow | 4/9 | 5/9 |
| Unrelated first tokens changed | 16/100 | 10/100 |

All 800 paired records for B matched across engines including all four arms. With cold held queries and no controller BitNet began every B answer with a space, so the 0/64 strict baseline is format-sensitive. Trained B emitted the target ID directly. In a fresh process reloading the saved seed 41 parameters, all 256 held arm records matched the paired native run. This replay recomputed fast weights from the history. It does not establish persistence without replaying those tokens.

All three B seeds retrieved 64/64 on each held set using the memory alone. All still scored 64/64 with a neutral prefix or shortened question. Changing e.g. Current Cedar port = 49 to Current Cedar port value = 49 dropped every seed to 0/64. Roughly 90% of learned lag attention went to the fourth previous token. This is strong evidence of a positional shortcut. These memory-only checks did not rerun BitNet generation. Multiple training factors changed, and the same held names were used for both schedules.

FMA-03 selected history for transformer input and answered 9, 9, 6 and 7 out of nine respectively including the goal. FMA-04 provided the transformer only a cold question plus an output residual. These are distinct information paths. B answered 15/36 in aggregate and still interfered with unrelated prompts. A changed first token by itself does not establish a wrong answer. Neither deployment nor a speedup is justified.

Next experiment: train a content-dependent address projection across variable phrase lengths with unrelated queries included as negative examples. Reserve unseen templates and identifiers before fitting. Preserve the one-word failure as a regression. Avoid one-off parsing or corrective inference rules.

### Artifacts

The two verified local archives build-cra/fma04-01.zip and build-cra/fma04-02.zip contain 36 and 39 files, including every training episode, raw response, controller and full launch log. Git stores manifests, selected results, held examples and all six 5156-byte controller files. Rebuild the local basis and episodes to replay a published controller using python cra/fma04_replay.py build-cra/fma04-02 PATH_TO_I2_S_GGUF build-cra/replay-new --gpu 1 --export cra/results/fma04-02. This verifies matching model, basis, episode and parameter digests. The training recipes require no network service.

The [exported snapshot replay](results/fma04-02/export-replay.json) ran separately from the local-parameter replay. It matched all 256 name, arm, token ID and byte records and reproduced 64/64 trained. The reference model SHA-256 was rechecked after all runs. All 22 automated tests passed.
