"""Frozen evaluation constants in one place (prereg §10.2, §10.5; digest 04 §1.0).

Values are the frozen preregistration's (tag ``prereg-v1``), never re-derived. Two are naming
choices of the Phase-2 plan where the prereg states only the content: the layer tag
``"enc_final_meanpool"`` (§10.1's terminal feature map, mean-pooled) and the probe-seed values
``(0, 1, 2)`` (§10.2's "3 per training run"). One module holds them so the probe, the mediators and the analysis cannot drift apart: a change here
is an amendment, not a refactor.
"""

# §10.1: every endpoint and mediator reads the terminal feature map, mean-pooled over tokens.
LAYER = "enc_final_meanpool"

# §10.2 linear probe: "AdamW, weight decay 0, cosine decay to 0, 100 epochs, batch 1024"; LR from
# "the symmetric grid {3e-4, 1e-3, 3e-3}" (never cut by G3, A41); 3 probe seeds per run; BN eval
# mode "running stats, momentum 0.1".
PROBE_LRS = (3e-4, 1e-3, 3e-3)
PROBE_EPOCHS = 100
PROBE_BATCH = 1024
PROBE_SEEDS = (0, 1, 2)
BN_MOMENTUM = 0.1

# §10.5 realized unstable-mode count: "κ = 1 at t = the end of epoch 5"; "pre-listed secondaries
# κ = 2 and t = epoch 2 are reported and never promoted".
KAPPA = 1.0
T_EPOCH = 5
KAPPA_SEC = 2.0
T_EPOCH_SEC = 2

# ---------------------------------------------------------------------------------------------
# Phase 3 (plan Task 1; digest A §5 A1, G-A10, G-A17; digest B R10). Values are the plan's and the
# digests' pins, written before any grid data exist: a change here is an amendment.

# kNN (G-A10): k in {10, 20, 200}, softmax weights exp(s / tau) (§10.3), float32 similarities
# in query chunks of 1024 (pinned: GEMM blocking can change bits).
KNN_KS = (10, 20, 200)
KNN_TAU = 0.07
KNN_CHUNK = 1024

# Retrieval audit (§10.3): the seeds of the two masked views, 1000 permutations, the 99.9th
# percentile of the null (RD-A2: numpy's "linear" method), encoder batches of 256.
AUDIT_MASK_SEEDS = (1001, 1002)
AUDIT_N_PERM = 1000
AUDIT_PCTL = 99.9
AUDIT_BATCH = 256

# Attentive probe (RD-A7): 4 learned queries N(0, 0.02), 4 heads, one LayerNorm (eps 1e-5).
ATT_QUERIES = 4
ATT_HEADS = 4
ATT_QUERY_STD = 0.02
ATT_LN_EPS = 1e-5

# Feature extraction batch (no grad; below the training peak, digest A §7).
EXTRACT_BATCH = 512

# G-A17: the CPU probe's thread count. A bit-pin (the result bits depend on it), not a tuning
# knob; 4 was the fastest of 1, 4 and 8 on the two measured cells.
CPU_PROBE_THREADS = 4

# §10.6: analysis streams are ``SeedSequence([20261118, ANALYSIS_NS, analysis_id, *extra])``;
# 900 cannot collide with a training key's second element, a cell id (0-25).
ANALYSIS_NS = 900
