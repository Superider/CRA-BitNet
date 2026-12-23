# FMA-05 | Learning where to write

## 1. Frozen tests and criteria

Base 552c09b59. FMA-04 could recall all 64 examples in a narrow format but failed all 64 when a single word changed the value position. Replace the global lag distribution with a content-dependent neural key, train with varying distances and explicitly train a zero readout on unrelated questions. No domain parser, deterministic relevance rules, answer shortlist or training on the qualification set. Keep BitNet frozen, historical transformer KV empty, and keep the output-only diagnostic separate from normal chat.

Before fitting, reserve 64 varied-order episodes with disjoint names, four new assignment phrases and two new query forms. Keep overwrite, reversion, obsolete distractor and stable groups balanced. Also repeat the exact FMA-04 B held cases and their added-word variant, the FMA-03 challenges and 100 populated-memory controls with the same histories as B. Use native I2_S first, then C3. The C++ evaluation uses seed 41, gain 48, fixed before training. Compare untrained, trained, disabled and cleared controls. For all seeds also measure memory alone with full-vocabulary nearest-code retrieval and a key-content ablation.

Narrow gate: at least 58/64 direct first-token hits on each new, original and shifted set. Require fewer than 10 unrelated first-token changes out of 100. Report FMA-03 first-number results in eight tokens separately. General transfer requires all 36. Require matched native/C3 ID sequences and an unchanged ordinary Q100 run. Failing any gate rules out deployment. These synthetic measures do not establish conversational recall.

## Data

Use the Windows CUDA build in build-c3/bin or pass --exe to override. Use the original I2_S checkpoint as MODEL and a fresh build-cra/fma05-01 directory as RUN throughout. Use Python 3.11+ with NumPy. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 for training.

    python cra/fma05_data.py MODEL RUN

Generator seed 505. Reuse FMA-04 B assignment logic for each key, interleaving randomly. Independently sample nine training phrases and four question forms. Every fifth training question instead asks an unrelated question with a zero-vector target. Of 3200 examples, 2560 train retrieval and 640 train suppression. Reserve the original FMA-04 test name pool too. Store generated texts, exact IDs, targets and hashes. Status and question vocabulary may overlap between splits. All values are single-token numbers.
