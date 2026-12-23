# FMA-05 | Learning where to write

[Results](#8-results) | [Training](#2-train-the-controller) | [Porting procedure](#7-reproduce-on-another-model)

## 1. Frozen tests and criteria

Base 552c09b59. FMA-04 could recall all 64 examples in a narrow format but failed all 64 when a single word changed the value position. Replace the global lag distribution with a content-dependent neural key, train with varying distances and explicitly train a zero readout on unrelated questions. No domain parser, deterministic relevance rules, answer shortlist or training on the qualification set. Keep BitNet frozen, historical transformer KV empty, and keep the output-only diagnostic separate from normal chat.

Before fitting, reserve 64 varied-order episodes with disjoint names, four new assignment phrases and two new query forms. Keep overwrite, reversion, obsolete distractor and stable groups balanced. Also repeat the exact FMA-04 B held cases and their added-word variant, the FMA-03 challenges and 100 populated-memory controls with the same histories as B. Use native I2_S first, then C3. The C++ evaluation uses seed 41, gain 48, fixed before training. Compare untrained, trained, disabled and cleared controls. For all seeds also measure memory alone with full-vocabulary nearest-code retrieval and a key-content ablation.

Narrow gate: at least 58/64 direct first-token hits on each new, original and shifted set. Require fewer than 10 unrelated first-token changes out of 100. Report FMA-03 first-number results in eight tokens separately. General transfer requires all 36. Require matched native/C3 ID sequences and an unchanged ordinary Q100 run. Failing any gate rules out deployment. These synthetic measures do not establish conversational recall.

## Data

Use the Windows CUDA build in build-c3/bin or pass --exe to override. Use the original I2_S checkpoint as MODEL and a fresh build-cra/fma05-01 directory as RUN throughout. Use Python 3.11+ with NumPy. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 for training.

    python cra/fma05_data.py MODEL RUN

Generator seed 505. Reuse FMA-04 B assignment logic for each key, interleaving randomly. Independently sample nine training phrases and four question forms. Every fifth training question instead asks an unrelated question with a zero-vector target. Of 3200 examples, 2560 train retrieval and 640 train suppression. Reserve the original FMA-04 test name pool too. Store generated texts, exact IDs, targets and hashes. Status and question vocabulary may overlap between splits. All values are single-token numbers.

## 2. Train the controller

Use the original FMA-04 feature generator (128 standardized embedding columns from seed 404 and 64-dimensional unit sign codes from seed 405). The unchanged nine-position write projection drives a sigmoid. For each history token, score each of the preceding eight candidate tokens by the sum of a learned lag bias, a projection of that candidate's embedding and another projection of its predecessor. Missing predecessors contribute zero. Mask invalid positions. Include a null candidate with zero score and value. Take the softmax-weighted code as key k. Write M += g (value - M k) k^T with a fresh 64 by 64 matrix M per episode. The query uses two separate projections on each token and its predecessor and the same null option, without lag biases. Read M times the weighted query code. The targets are the correct value code or the zero vector for unrelated queries. This introduces no literal word match at inference.

    python cra/fma05_train.py RUN 41
    python cra/fma05_train.py RUN 42
    python cra/fma05_train.py RUN 43

Train all 1673 FP32 parameters on CPU through the full sequence with half squared distance averaged over the batch. Independent PCG64 streams for initialization (normal standard deviation 0.003, write bias -2) and minibatches use the run seed. Adam with betas 0.9, 0.999, epsilon 1e-8. Draw 24 distinct training episodes per step. Learning rate 0.003 for 1200 updates and 0.0006 for 400. No early stopping. The FP64 central-difference check on positive and negative examples had maximum absolute error below 3e-12. Ablate content after fitting by zeroing both key embedding projections with all lag biases and read projections intact. This tests dependence on content, not performance of a separately trained static model.

## 3. Integrated test

Build the new driver. The original fast04 mode remains available. fast05 shares the same frozen query forward, cache reset, raw output and full-vocabulary residual code. It adds learned content scoring inside the C++ inference process. No history tokens enter transformer KV. The controller scans a host token buffer once per query and starts with an empty 16 KiB fast matrix. The shared frozen feature and address table requires an additional 98,500,608 bytes. First-step residual gain stays at 48. Trained, initial, disabled and zero-state probes use the same query. Every reset must restore all logits.

    python cra/fma04_run.py RUN MODEL prepare --content
    python cra/fma04_run.py RUN MODEL native --content --gpu 0
    python cra/fma04_run.py RUN MODEL native --content --gpu 1
    python cra/fma04_run.py RUN MODEL c3 --content --gpu 0
    python cra/fma04_run.py RUN MODEL c3 --content --gpu 1

The harness takes even and odd independent probes on the two cards. Complete the native pair before C3. All 328 tasks are identical across engines. The FMA-04 B regression histories are reused for the populated unrelated questions. Standard Q100 stays separate.

## 4. Scoring and independent replay

    python cra/fma05_score.py RUN OUTPUT
    python cra/fma04_replay.py RUN MODEL RUN/replay --content --export OUTPUT --gpu 1
    python cra/qualify.py decode64 RUN/q100 --exe build-c3/bin/cra-bitnet.exe --gpu 0
    python cra/score_qualification.py RUN/review cra/qualification/v1/native cra/qualification/v1/decode64 RUN/q100 --gate
    python cra/fma05_score.py RUN OUTPUT --archive

Use a new OUTPUT directory. The first command checks native and C3 inputs and run hashes, GPU placement, controller hashes, complete output pairs, cold restoration and Python/C++ top memory codes on new examples. It exports the three weights and training traces and compares to the saved FMA-04 B controllers. The last command checks each raw ZIP member after writing. The local archive excludes the regenerable basis. Unit tests run with python -m unittest discover from cra/.

The three 64-example blocks use exact first token grading. A leading space is wrong even if a number might follow. Only the 36 earlier transfer cases use the first signed integer within eight tokens. A changed first token in an unrelated control is an interference signal, not proof of an incorrect answer.

## 5. Exploratory limits

After the main native recall result, freeze all snapshots and run python cra/fma05_stress.py RUN MODEL. These are memory-only tests on the same held facts, scored over the entire vocabulary. Change the question alone, substitute Active and Obsolete for all status words, increase the identifier-to-value distance beyond the eight-token key window, or put each value before its name. The last two are expected structural limits. Recheck the original tokenization and verify that the correct token remains present. Do not count these observations as independent trials or use them to select a checkpoint.

## 6. Interference and qualification

The unmodified generation path repeated [ordinary Q100](qualification/v1/fma05/answers.jsonl) with 72/100. All answer bytes and IDs matched the frozen native reference. The Windows answers.jsonl digest in both cases was 43286e689ce68cfb4da9da1a0f1fa7e147b9cd4a2ba1845854d6fcdcbbec326e.

With memory populated, the native controller changed 13/100 first tokens. This fails the interference threshold. For a qualitative inspection run python cra/fma05_controls.py RUN MODEL before archiving. It expands only the changed probes up to eight tokens per arm with identical inputs. The Nile example (G12) still named the Mediterranean Sea. In P15, the answer changed from two senators to three, a real regression. G09 began with Sydney instead of Canberra, though the eight-token sample stops during a possible correction. Do not interpret 13 changes as 13 lost answers. This is separate from the ordinary qualification.

## 7. Reproduce on another model

1. Use cra/build.cmd on Windows with CUDA 12.5, Visual Studio 2022 and CRA_ARCH set to the device capability (61 here). Pass --exe build-cra/bin/cra-bitnet.exe to every model-launching Python command when using that build location. The recorded experiments used Python 3.12, NumPy 2.5.2 and two GTX 1060 6GB cards. The standalone training and replay workflow needs only one card for tokenization and inference. Training runs on the CPU.
2. Use a supported native BitNet I2_S GGUF, a verified SHA-256 and a fresh directory. Run python cra/fma05_data.py NEW_MODEL NEW_RUN --sha TRUSTED_SHA256. The generator reads the embedding table and uses the model tokenizer. It expects BOS, at least 128 embedding columns and an FP16 or FP32 token_embd.weight. Check chat wrappers and verify single-token targets and identifiers. For other tokenizers, replace incompatible names or target ranges and version the suite. Keep the split disjoint and keep the word-insertion regression.
3. Run all three training commands from step 2 on NEW_RUN. Test via python cra/fma04_replay.py NEW_RUN NEW_MODEL NEW_RUN/replay41 --content --seed 41. Use fresh destinations for 42 and 43. This standalone native path uses only the regenerated local examples. Test interference separately on representative unrelated questions with the new model's own native answers as reference.
4. Do not reuse exported weights on another vocabulary. Each little-endian controller contains a bias, nine 128-wide write projections, eight lag scores, two 128-wide key projections and two 128-wide query projections (6692 bytes). The matrix starts at zero and is rebuilt from history in each probe. Checkpoint, feature table, episode and parameter digests bind the exported controller to its local run.
5. The paired historical benchmark and its scorer are specific to the reference checkpoints and tokenizer. For a new model regenerate the older prompts from text, recompute native baselines, regenerate the corresponding CRA5 model, and update the hash and placement checks. A non-BitNet architecture also requires its own runtime integration for tokenization, embedding export and first-step logits. No second trained base model was available here.

For the reference model repeat data generation and seed 41 training in a completely new directory with the same environment to compare episode, basis and controller SHA-256 hashes. Exact hashes may depend on numerical libraries and platform.

## 8. Results

**Narrow recall passed. Interference and general transfer failed.** No deployment change. The three seeds reached 64/64 each on all three short memory-only sets. C++ seed 41 matched those results in both engines. All 1312 paired records (328 inputs by four arms, including clear controls) agreed on token IDs and output bytes. Neither cold baseline nor the initial controller scored on these strict first-token checks. A leading space counts as a miss.

| Held question set | FMA-04 B | FMA-05 | FMA-05 without key content |
| --- | ---: | ---: | ---: |
| New grammar and names | 0/64 | 64/64 | 45-46/64 |
| Original B | 64/64 | 64/64 | 52-54/64 |
| B with added word | 0/64 | 64/64 | 52-53/64 |

These are memory-only scores with the full 128256-token output vocabulary, across all three seeds. The ablation removes the two key projections after training. Both training and architecture changed from FMA-04. This comparison does not isolate training from architecture.

| Earlier regression, including ticket or job | FMA-04 B | FMA-05 |
| --- | ---: | ---: |
| Buried update | 3/9 | 8/9 |
| Late update | 3/9 | 8/9 |
| New ports | 4/9 | 6/9 |
| Overflow | 5/9 | 7/9 |
| Total | 15/36 | 29/36 |
| Unrelated first tokens changed (lower is better) | 10/100 | 13/100 |

In the 1536-token histories the controller recovered every setting but lost the ticket in both placements. In the ports case it adopted a negated value and another project's value. Across these four histories it lost every job or ticket. The task here is numeric recall. It cannot establish reasoning gains. Normal chat was left unchanged.

### Wording boundaries

The memory alone retained all 64 answers for all seeds when only the question changed. Replacing the status words lowered recall to 40-41/64. Long gaps scored 0/64, and putting the value ahead of the name scored 1-2/64. A learned address within an eight-token window still has a local limit. This is not a replacement for transformer KV. The CPU diagnostic rebuilds the state on demand, shares some GPU time with other tests, and makes no production speed claim.

### Reproducibility and decision

Independent seed 41 regeneration matched the full dataset, embedding/code basis and controller byte for byte. The exported model was tested in a fresh process using the regenerated basis. All 256 short probe records including reset matched, with 64/64 direct trained answers. This reconstructs the transient fast matrix from history. It does not retain that matrix across restarts. The 26 automated tests passed.

- [Integrated scores](results/fma05-01/scores.csv), [all records](results/fma05-01/answers.csv), [run checks](results/fma05-01/evidence.json)
- [Offline ablation](results/fma05-01/offline.csv), [wording stress](results/fma05-01/stress.csv), [changed answers](results/fma05-01/changes.csv)
- [Reproduction hashes](results/fma05-01/retrained.json), [export replay](results/fma05-01/replay.json), [51-file local archive manifest](results/fma05-01/archive.json)
- [Controller weights, loss curves and held episodes](results/fma05-01/)

The raw ZIP is build-cra/fma05-01.zip. Run the optional stress and changed-control probes before the archive command to include them. The repetition log retrained.json records the hashes checked in the second directory. An independent run on different hardware can have different timestamps, timings, executable hashes and numerical results.

Next test learning when to leave the model's prediction alone. Include unrelated questions that share words with memory and measure the change to the entire next-token distribution, while keeping the failed status, reverse-order and long-gap cases frozen for later work.
