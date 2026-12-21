# CRA-02B extended validation

The [original layout comparison](PROMPT.md) measured a 128-token code prompt. This follow-up checks sustained greedy decoding, an uneven final batch and the full 4,096-token context. It compares the included CUDA I2_S implementation with CRA5 using `--reuse both --prompt-tile 8`.

| Input and decode steps | I2_S prefill | CRA5 prefill | I2_S decode | CRA5 decode | I2_S total | CRA5 total | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Python 512 + 256](results/validation-python.json) | 57.76 | 148.34 | 15.67 | 18.36 | 25.20 s | 17.40 s | 31.0% |
| [Shift notes 1551 + 128](results/validation-notes.json) | 56.14 | 142.86 | 14.21 | 18.20 | 36.63 s | 17.89 s | 51.2% |
| [Configuration 3968 + 128](results/validation-config.json) | 56.65 | 144.37 | 15.27 | 17.99 | 78.42 s | 34.60 s | 55.9% |

All rates are tokens per second. Total time includes the prompt and the stated number of decode steps. The time saved is relative to I2_S on the same input. Each case has one timed observation per path, so these are measurements on a single GPU. The shorter, repeated benchmark in the README is a separate experiment.

## What the checks cover

- Python uses a 512-token prefix of generated functions followed by 256 consecutive decode steps.
- Shift notes use a 1,551-token prefix. The final 15-token chunk exercises the odd-size fallback after 48 full chunks.
- Channel configuration uses a 3,968-token prefix. After 128 decode steps the slot contains 4,096 input tokens. The last predicted token is recorded without another forward pass.

All **66,051,840 recorded logits** matched exactly across the two formats. All **515 greedy choices** matched, including the first prediction from each prefix.

The comparison covers the logit vector after the final prompt token and after every decode step. Intermediate prompt positions are excluded. Each vector contains 128,256 FP32 values. The harness rejects non-finite values, mismatched greedy IDs, any nonzero logit difference, missing full layer offload or an unexpected token count. Fixed-length generation continues even if an end token occurs. These checks measure numerical agreement and throughput. They do not measure task accuracy or retrieval quality.

## Reproduction

Follow the [Windows setup](../README.md) and rebuild the executable. Set `$m` to the original Microsoft I2_S checkpoint. The converter's default CRA5 file must be present.

```powershell
python -m unittest discover -s cra -v
python cra/validate.py $m --gpu 0
```

The [validation script](validate.py) generates the three inputs locally. Select one with `--case python`, `--case notes` or `--case config`. Each completed pair writes `build-cra/validation-<case>.json` containing run order, timing, buffer sizes and greedy token IDs. Temporary logit files are discarded.

Measurements used a GTX 1060 6 GB on CUDA0, Windows x64, CUDA 12.5, SM 6.1, VS 2022 Release, one sequence, eight host threads, batch and microbatch 32, no mmap and a 4,096-token context. Each model runs in a new process. A correctness pass doubles as warm-up. The driver clears KV and repeats the same workload for timing, checking that the IDs match the first pass. I2_S goes first for Python and configuration. CRA5 goes first for the notes. Timing excludes model loading, tokenization, cache clearing and logit file writes. Clocks and system load were uncontrolled.
