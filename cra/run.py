"""Common configuration for the hash-checked single-GPU runner."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from convert import SOURCE_SHA, directory, sha, validate_layout

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build-cra"
DEFAULT = BUILD / "bitnet.cra5"
COMPRESSED_SHA = "2a7834cd31644fcbc813b14344a21d0ab22d1f880568c1ef6c520157243bcced"


def check_model(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise SystemExit(f"Missing or unsupported checkpoint: {path}. See README.md for conversion.")


def verified_environment(path, expected, original, gpu, reuse, tile, decode_tile):
    check_model(path, expected.lower())
    info = {}
    with path.open("rb") as f:
        header, entries = directory(f, info)
    validate_layout(info, entries, path.stat().st_size-len(header), not original)
    env = environment(gpu, reuse=reuse, tile=tile)
    if info.get("tokenizer.ggml.pre") or info.get("tokenizer.ggml.model") != "gpt2":
        env["CRA_EMBEDDED_TOKENIZER"] = "1"
    else:
        env.pop("CRA_EMBEDDED_TOKENIZER", None)
    env["CRA_DECODE_TILE"] = str(decode_tile)
    return env


def executable():
    path = BUILD / "bin" / ("cra-bitnet.exe" if os.name == "nt" else "cra-bitnet")
    if not path.is_file():
        raise SystemExit(f"Build cra-bitnet first. Expected {path}")
    return path


def environment(gpu, full=False, longer=False, reuse=0, tile=0):
    if gpu < 0:
        raise SystemExit("--gpu must be a nonnegative device index")
    env = os.environ.copy()
    for key in ("GGML_CUDA_I2S_CPU", "GGML_CUDA_I2S_DEBUG", "CRA_FULL_TABLE", "CRA_LONG", "CRA_REUSE", "CRA_STATS", "CRA_PROMPT"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="8", GGML_CUDA_I2S_MODE="3")
    if tile:
        env["CRA_PROMPT"] = str(tile)
    if reuse:
        env["CRA_REUSE"] = str(reuse)
    if full:
        env["CRA_FULL_TABLE"] = "1"
    if longer:
        env["CRA_LONG"] = "1"
    if os.name == "nt" and "CUDA_PATH" in env:
        env["PATH"] = str(Path(env["CUDA_PATH"]) / "bin") + os.pathsep + env["PATH"]
    return env


def main():
    p = argparse.ArgumentParser(description="Greedy BitNet text completion. No chat template is applied.")
    p.add_argument("prompt", help="Text prefix, or - for UTF-8 standard input")
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--model-sha256", help="Trusted hash for an alternate compatible checkpoint")
    p.add_argument("--decode-tile", type=int, choices=(0, 64), default=0, help="Opt-in single-token CRA5 tile")
    p.add_argument("--adapter", type=Path, help="Trusted BitNet LoRA GGUF for this checkpoint")
    p.add_argument("--original", action="store_true", help="Use with --model pointing to the I2_S GGUF")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--prompt-tile", type=int, choices=(0, 2, 4, 8), default=0,
                   help="Share compressed weight reads across prompt tokens")
    variants = ("off", "ffn", "qkv", "both")
    p.add_argument("--reuse", choices=variants, default="off", help="Experimental CRA5 lookup table reuse")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    if a.original and a.decode_tile:
        p.error("--decode-tile requires CRA5")
    if a.original and a.prompt_tile:
        p.error("--prompt-tile requires CRA5")
    if a.original and a.reuse != "off":
        p.error("--reuse requires CRA5")
    if not 1 <= a.tokens <= 1024:
        p.error("Choose 1 to 1024 generated tokens")
    prompt = sys.stdin.buffer.read() if a.prompt == "-" else a.prompt.encode()
    if not prompt or len(prompt) > 65536:
        p.error("Expected a nonempty prompt of up to 65536 bytes")
    expected = a.model_sha256 or (SOURCE_SHA if a.original else COMPRESSED_SHA)
    env = verified_environment(a.model, expected, a.original, a.gpu, variants.index(a.reuse),
                               a.prompt_tile, a.decode_tile)
    with tempfile.TemporaryFile() as log:
        cmd = [executable(), "generate", a.model, str(a.tokens)]
        if a.adapter:
            cmd.extend(["--adapter", a.adapter])
        result = subprocess.run(cmd,
                                env=env, input=prompt,
                                stderr=None if a.verbose else log)
        if result.returncode:
            log.seek(0)
            sys.stderr.buffer.write(log.read()[-2048:])
            raise SystemExit(result.returncode)
        print()


if __name__ == "__main__":
    main()
