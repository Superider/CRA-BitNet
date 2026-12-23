# FMA-04 | Learned fast weights for cold recall

## 1. Protocol before training

Base abfaa5fa3. Single-slot supervised proof of concept. Freeze the GGUF and CRA5 model. Train a small neural controller on synthetic episodes with random assignments, overwrites, reversions and obsolete records. It receives history token IDs and a question. No record parser, memory labels, correction offsets, domain-specific gates, answer shortlist or access to the test histories during training. Frozen sampled input embeddings feed learned write strengths, lag attention and query attention. Each history token can change a fixed rectangular matrix via a delta update. Inject its readout as an additive first-step residual across the entire vocabulary in the C++ diagnostic. No sampled answer or label feeds back into memory.

Compare disabled, untrained and trained arms using greedy cold questions, after clearing all historical KV. Use the original GGUF before the optimized build for the end-to-end comparison. Require exact engine ID parity, improvement over both ablations and at least 90% exact held-out single-token recalls on a fresh identifier split for a limited task pass. Report all seeds. Test transfer separately on the four published FMA-03 histories, including failures, and preserve the old full and selected baselines. Require all nine answers in each for transfer. Use first signed integer in eight tokens for the old task. These known histories are regression probes. They are not an unseen benchmark. Also check no-history restoration and Q100. Report any changes on unrelated prompts with populated memory.

This is an auxiliary fast-weight matrix at the output boundary. No claim of intermediate-layer learning, free dialogue retention, unlimited memory, or complete elimination of temporary KV. Keep web and standard generation unchanged. Reproduce the controller per checkpoint and tokenizer. Do not assume a learned adapter can move between models.

## 2. Data and model interface

Build cra-bitnet in build-c3 with CUDA as in [TRA-C3](TRA-C3.md). From the repository root use Python 3.11+ with NumPy (run used 2.5.2), set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. The encode command loads the same tokenizer as inference and returns BOS plus exact IDs. The following command requires a fresh directory.

    python cra/fma04_data.py PATH_TO_I2_S_GGUF build-cra/fma04-01

The checked GGUF supplies 128256 rows of width 2560. Sample 128 feature dimensions without replacement (PCG64 seed 404), center and standardize across vocabulary, clip at four standard deviations. Independently assign all vocabulary IDs 64-dimensional unit sign codes (405). The 128 input features drive the neural controller. Codes are fixed addresses and values. Regenerate the local basis from weights, never redistribute the embedding table. data.json records its digest, actual sampled columns and split.

Seed 406 shuffles the 144 one-token space-prefixed names. Reserve 16 names exclusively for evaluation. Generate 2048 training and 64 held episodes. Each includes four distinct names and nine distinct two-digit values. Random values can occur in both splits. Interleave obsolete assignments, updates and a reversal. Mix two English templates equally. Held queries balance four roles. The supervision is only the final one-token value. Known limitations include the regular event order and identical question grammar across splits. Keep the published histories out of training.
