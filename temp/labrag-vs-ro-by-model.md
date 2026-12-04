# LaB-RAG − retrieval-only on test, by generator (draft, 2026-12-04)

Findings+Impression, test split: MIMIC-CXR n = 1,549, ReXGradient n = 7,755. Both
generators get the same prompts (core-test.sh) and are scored with the same suite.
Qwen3.5-27B (with the image, thinking) is the core experiment, with each study's scores
averaged over three sampling seeds. MedGemma 2 26B-A4B (frozen, thinking off) is one
greedy run (medgemma2-26b-test.sh). Brackets give 95% paired-bootstrap confidence
intervals. GREEN false / missing and CRIMSON false / missing are errors per study
(negative = fewer errors). Source: the per-dataset compare files
(comparisons/test/<dataset>/findings+impression/{qwen3.5-27b.core,
medgemma-2-26b-a4b.core}/test; MIMIC Qwen = qwen3.5-27b.core-no-shuffled).

**Table A. LaB-RAG − retrieval-only, paired differences.**

| Model | Dataset | GREEN | CRIMSON | RaTEScore | RadGraph F1 | 1/RadCliQ-v1 | GREEN false | GREEN missing | CRIMSON false | CRIMSON missing |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-27B (3 seeds) | MIMIC | +.009 [+.003, +.015] | +.051 [+.033, +.068] | +.004 [+.001, +.007] | +.005 [+.001, +.008] | +.043 [+.030, +.057] | −.145 [−.192, −.099] | +.013 [−.031, +.058] | −.286 [−.362, −.208] | −.123 [−.191, −.060] |
| Qwen3.5-27B (3 seeds) | ReXG | +.010 [+.007, +.013] | +.071 [+.063, +.080] | +.009 [+.008, +.011] | +.011 [+.009, +.013] | +.079 [+.069, +.088] | −.131 [−.150, −.113] | −.029 [−.046, −.013] | −.271 [−.299, −.244] | −.102 [−.122, −.083] |
| MedGemma 2 26B-A4B (greedy) | MIMIC | +.013 [+.006, +.020] | +.074 [+.053, +.096] | +.009 [+.005, +.013] | +.008 [+.004, +.013] | +.063 [+.047, +.080] | −.131 [−.193, −.068] | −.081 [−.140, −.022] | −.240 [−.330, −.149] | −.229 [−.299, −.161] |
| MedGemma 2 26B-A4B (greedy) | ReXG | +.012 [+.008, +.016] | +.079 [+.070, +.088] | +.009 [+.008, +.011] | +.007 [+.005, +.010] | +.074 [+.063, +.085] | −.114 [−.136, −.092] | −.059 [−.080, −.038] | −.198 [−.241, −.159] | −.186 [−.209, −.164] |

**Table B. Mean scores of the two conditions.**

| Model | Dataset | Condition | GREEN | CRIMSON | RaTEScore | RadGraph F1 | 1/RadCliQ-v1 | GREEN false | GREEN missing | CRIMSON false | CRIMSON missing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-27B (3 seeds) | MIMIC | RO | .397 | .158 | .619 | .245 | .954 | 1.738 | 2.058 | 2.074 | 2.150 |
| Qwen3.5-27B (3 seeds) | MIMIC | LaB-RAG | .405 | .208 | .623 | .250 | .997 | 1.592 | 2.071 | 1.788 | 2.026 |
| Qwen3.5-27B (3 seeds) | ReXG | RO | .543 | .312 | .623 | .253 | 1.124 | 1.167 | 1.484 | 1.165 | 1.477 |
| Qwen3.5-27B (3 seeds) | ReXG | LaB-RAG | .553 | .384 | .632 | .263 | 1.203 | 1.036 | 1.455 | .894 | 1.375 |
| MedGemma 2 26B-A4B (greedy) | MIMIC | RO | .366 | .094 | .614 | .248 | .972 | 1.719 | 2.352 | 1.964 | 2.485 |
| MedGemma 2 26B-A4B (greedy) | MIMIC | LaB-RAG | .379 | .169 | .623 | .256 | 1.036 | 1.587 | 2.270 | 1.720 | 2.257 |
| MedGemma 2 26B-A4B (greedy) | ReXG | RO | .525 | .324 | .622 | .266 | 1.174 | 1.092 | 1.670 | .971 | 1.688 |
| MedGemma 2 26B-A4B (greedy) | ReXG | LaB-RAG | .537 | .403 | .631 | .273 | 1.248 | .978 | 1.611 | .774 | 1.501 |
