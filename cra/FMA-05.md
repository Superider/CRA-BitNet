# FMA-05 | Learning where to write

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
