# Local CRA5 chat

Build the executable and convert the pinned checkpoint as described in the [README](../README.md). Run from the repository root with the same Python and CUDA environment.

    python cra/chat.py --gpu 1

Open http://127.0.0.1:8083/ on that machine. Use --gpu 0 on a single-GPU machine. Stop the server with Ctrl+C. The server binds only to loopback. It starts one driver per message and releases the model when the response ends. Health checks only confirm the web listener. No public hosting or remote service is required.

This preserves the TRA-C1 demonstration. Greedy completion, CRA5, both table reuse options, prompt tile 8, 4096 tokens including the 256-token reply allowance. No assistant-side filtering, repetition penalty, adapter or learning. The page replays alternating turns separated by two newlines. Each question uses Human followed by the text and a blank line before BITNETAssistant. The driver inserts BOS once. New chat clears browser history for this page. Conversation text stays in page memory and is sent to the local process on each turn. Long responses may repeat or stop mid-sentence.

Release checklist: include cra/chat.py, cra/chat.html, cra/run.py, cra/convert.py and this guide with the source tree. No private transcript, model, build directory or machine-specific path is required in the release.

## Optional association experiment

[Guide and meaning of life](association_42.json) preserves the volunteered question and correction as a separate offline evaluation. The server never reads this fixture. Score the original question and each probe in fresh contexts before any intervention. Record pre-existing knowledge of the book. Compare with in-context correction and, only in a separate PMA experiment, a cold restart with a reversible edit. Do not count prior correct answers as learned. Check both cues and inspect unrelated responses for intrusive use of 42. A generic philosophical discussion should remain possible. The historical observation is qualitative and has no stored logits.
