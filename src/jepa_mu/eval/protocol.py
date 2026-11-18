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
