# CRA-BitNet

**[FMA-05 learned content addressing](cra/FMA-05.md)** | The controller fixed the one-word failure on all 64 examples and recovered 29 of 36 older answers. It still interfered with unrelated predictions. This diagnostic is disabled in chat.

**[FMA-04 learned fast weights and training recipe](cra/FMA-04.md)** | A small trained controller recovered 64/64 synthetic bindings with history absent from transformer KV. An extra word in each assignment broke retrieval. General transfer failed. The experiment is isolated from chat.

**[FMA-03 automatic history selection](cra/FMA-03.md)** | A C++ diagnostic recovered all eight settings on both original histories and five of eight in a new correction task. The transfer gate failed. Standard decoding and web chat remain unchanged.

**[Context interference](cra/FMA-01.md) and [bounded state after corrections](cra/FMA-02.md)** | Native and optimized BitNet matched on 384 paired probes. Keeping a known brief and correction recovered all eight settings on a synthetic task. Selection was supplied and temporary KV remained. These experiments are isolated from chat.

Run Microsoft BitNet b1.58 2B4T with five ternary weights per byte on a single NVIDIA GPU. The CUDA dot product uses the byte directly as a lookup index. It never expands a matrix into individual weights during inference.

[TRA-Q100 capability checks](cra/qualification/README.md) compare 100 independent answers against the original I2_S checkpoint. Use the domain regression gate for new milestones.

**[TRA-C3 single-token decode](cra/TRA-C3.md)** | Add `--decode-tile 64` to the CRA5 run command. On one GTX 1060 the paired 128+64 test improved from 21.57 to 24.92 decode tokens/s with identical recorded logits. The default stays off. The converter and runner now accept alternate compatible I2_S BitNet layouts with explicit checkpoint hashes. Only one trained model has been tested.

**[Local web chat](cra/CHAT.md)** | Run `python cra/chat.py --gpu 1` after setup.

**Experimental Windows research fork.** The 210 ternary matrices take 19.99% fewer payload bytes. The complete checkpoint shrinks by 8.77% because the embedding and other tensors stay unchanged. On a GTX 1060 6 GB, the **opt-in [CRA-02B path](cra/PROMPT.md)** reduced elapsed time by 30.3% in a fixed code completion test.

| Three paired runs | I2_S | CRA5 with `--reuse both --prompt-tile 8` |
| --- | ---: | ---: |
| Prefill | 57.34 tokens/s | 148.42 tokens/s |
| Decode | 15.51 tokens/s | 17.94 tokens/s |
| 128-token prompt + 64 decode steps | 6.36 s | 4.43 s |
| CUDA model buffer | 498.59 MiB | 399.26 MiB |

All measured logits matched exactly in these runs. The [original CRA5 configuration](cra/RESULTS.md) remains the default. Use the flags above to enable the optimized path. See the [layout comparison and limitations](cra/PROMPT.md) for the separate effects of table packing and weight reuse.

## Build on Windows x64

The tested setup uses a GTX 1060 6 GB (SM 6.1), CUDA Toolkit 12.5, Visual Studio 2022 with Desktop development with C++, CMake, Ninja, Git and Python 3.12 with NumPy. Use Python 3.11 or later. Make sure CMake and Ninja are on PATH. Start in a regular PowerShell window.

```powershell
git clone https://github.com/Superider/CRA-BitNet.git
cd CRA-BitNet
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5'
python -m pip install -r cra/requirements.txt
Push-Location cra
python -m unittest discover -v
Pop-Location
.\cra\build.cmd
```

The build produces `build-cra/bin/cra-bitnet.exe`. The first build compiles the CUDA backend and can take several minutes. The default architecture is 61. For another GPU, set `$env:CRA_ARCH` to its CUDA architecture number before configuring a fresh build. Performance and correctness on other hardware are unverified.

## Convert and run

Weights are distributed separately by [Microsoft](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf). The file below is the trained reference. For compatible alternate layouts, see [TRA-C3](cra/TRA-C3.md). If you have it already, set `$m` to its path and skip the download.

```powershell
$m = 'build-cra/ggml-model-i2_s.gguf'
curl.exe -fL https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf -o $m
python cra/convert.py $m
python cra/run.py "The capital of France is" --tokens 8 --gpu 0 --reuse both --prompt-tile 8
python cra/run.py "The capital of France is" --tokens 8 --gpu 0 --original --model $m
```

The converter checks the source SHA-256, verifies every converted slab by reconstructing its packed bytes, and writes a separate `build-cra/bitnet.cra5`. It refuses to overwrite an existing file. Keep about 2.3 GB free for both checkpoints in addition to the build. The Python launcher checks the selected file against its expected hash on each invocation. Use these wrappers with trusted files.

The runner prints a greedy completion. Use `-` as the prompt for UTF-8 stdin or add `--verbose` to see CUDA placement. It uses a single sequence with 4,096 tokens including the prompt, up to 1,024 generated tokens and no chat formatting. The CUDA backend must fit the full layer offload and working buffers. This experiment retains the ordinary KV cache.

## Reproduce the comparison

```powershell
python cra/bench.py $m --long --packed8 --gpu 0
python cra/bench.py $m --long --gpu 0
python cra/bench.py $m --gpu 0
```

Both formats run in the same executable. Results go to `build-cra/prompt-paired.json`, `build-cra/long.json` and `build-cra/short.json`. The long test uses a 128-token code prefix and 64 decode steps. The short test also compares full and symmetric lookup tables. [Read the format and algorithm](cra/FORMAT.md).

### Extended validation

Run `python cra/validate.py $m --gpu 0` to check generated Python, shift notes and configuration text. The [extended validation report](cra/VALIDATION.md) includes the 256-step generation test, an uneven final prompt batch and a run through the full 4,096-token context. All 66,051,840 recorded logits and 515 greedy decisions matched I2_S exactly. In the full-context case, elapsed time fell from 78.42 to 34.60 seconds on the GTX 1060. Each extended case had one timed run per format.

## Scope and attribution

CRA5 v2 is private to this experimental runtime. Stock llama.cpp, Microsoft BitNet tools, CPU inference, multi-GPU execution and serving are outside the supported path. Use the original GGUF for other tools. No training, pruning or model weights are included.

This project preserves the history of [isHuangXin/llama.cpp at 390c307](https://github.com/isHuangXin/llama.cpp/tree/390c307752ab78fd8189f359d6954c9ba1be74af), derived from [llama.cpp](https://github.com/ggml-org/llama.cpp). It integrates BitNet I2_S support, a CUDA I2_S baseline, and the CRA5 converter, loader, kernels and test harness. See the [upstream README](README.upstream.md) for background. The [ggml MIT license](LICENSE) and [Microsoft BitNet MIT license](bitnet-src/LICENSE) are retained. See [Microsoft BitNet](https://github.com/microsoft/BitNet) for the original project. Please report CRA-specific issues in this repository.

See [CRA-01B integration readiness](cra/INTEGRATION.md) for the PMA compatibility audit, activation checks and offline tile edits.

[CRA-02 table reuse](cra/REUSE.md) adds optional `--reuse both` for shared FFN and Q/K/V input tables. The default remains off.

[CRA-03A native adapters](cra/ADAPTER.md) adds optional GGUF LoRA loading on both I2_S and CRA5 through `--adapter`.
