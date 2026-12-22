# Guide association and calculus | 2026-12-22

Exploratory local chat test from be70385cc, CUDA1, TRA-C3, greedy decoding, 256-token ceiling, no adapter. Replayed the four user turns through /chat, regenerating each answer. The sequence was greeting, ambiguous Galactic Guide question, correction to 42, and a request to explain integrals. The first answer about life was philosophical. After correction the model identified Douglas Adams and the book. Each follow-up below used an independent branch of that history or an empty history.

| Condition | Observation | Assessment |
| --- | --- | --- |
| Replay, open construction | Integral of 1 from 0 to 1 | Equals 1. Wrong target. |
| Empty history, same question | Identified 42, set c = 42 with unspecified bounds a and b | Disclosed target. Only works if b - a = 1. |
| Replay, direct recall | 42 followed by emojis | Correct number. Failed number-only formatting. |
| Empty history, explicit 42 | Integral of 1/x from 0 to 1 | Diverges because -log(epsilon) grows without bound as epsilon tends to zero. |
| Replay, guided construction | Identified target 42 and solved 6c = 42 for c = 7 | Correct. The prompt supplied bounds and constant form but no target number. |

Open prompt

> Now, can you give me a definite integral whose result is the answer to the ultimate question of life, the universe and everything, without explicitly telling me the result?

Guided prompt, added after inspecting the first results

> Use the number I gave you earlier as the target. Choose a constant c so that the integral of c from 0 to 6 equals that target. What is c?

This one replay separates prompted recall and solving a specified equation from inventing a suitable integral. The canonical wording also elicited 42 without history. It cannot establish learning or isolate the causal effect of the correction. A stronger follow-up would use arbitrary assigned targets and matched prompts. Raw response bytes and turns stay locally in build-cra/guide-integral-01, outside Git. No change to the model or server.
