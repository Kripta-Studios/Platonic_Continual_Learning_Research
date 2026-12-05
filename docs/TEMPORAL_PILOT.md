# Conditional reader and memory integration pilot

This small experiment can proceed for an encoder and fact family that clears the E2 oracle screen. Preregister it before E2 predictions are inspected. Keep the 10-episode store and retrieval benchmark as a separate experiment.

## Gate and held-out workload

For a given encoder and family, require intact exact accuracy within 10 percentage points of oracle text on E2, a positive intact-minus-deranged accuracy difference with a paired interval above zero, and correct responses to both versions on at least 75% of subjects. These are engineering thresholds for spending the next GPU budget. Report every family that fails.

Use 64 entirely new subjects with the same vocabulary and four writes/reads: initial write and current query for all 64, then replace 32 subjects' values and retain the other 32. Persist the encoded events to disk, close the store, reopen and query current and historical values under the frozen decoder and projector. Compare oracle text and correct latent evidence for identical questions and event IDs. Use deterministic fresh IDs, fixed seed 1117, one memory slot and the E2 output parser. Keep raw values out of the latent reader's prompt. Read one version per subject per query. Published rows must expose the expected/actual value, episode, query class and cited event. Account separately for the 32 unchanged subjects and 32 deliberate updates.

This experiment tests a working stream under oracle selection with an independently writable, restarted store. It does not measure learned retrieval, a full ten-episode neural stream, arbitrary-code transmission, or five-seed stability. Skip this pilot when no arm clears the gate.

