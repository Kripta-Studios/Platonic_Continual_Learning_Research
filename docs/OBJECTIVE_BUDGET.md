# Prespecified 800-update follow-through

The 100-update C1 run took 28.7 seconds of measured optimizer time on the study GPU. The short-screen comparison has not yet been scored. Based on this throughput, run the proposal's 800-update budget as well. Keep batch 64, initialization, seed, optimizer, view generator, training data and binding-swap test records fixed. Train each of C1, J1 and Jbad from the same original checkpoint for all 800 updates. The C0 reference is shared between budgets. Make no hyperparameter or checkpoint choices from either evaluation. Publish both sets of results, including unfavorable effects.

At the longer budget each arm sees 51,200 presentations of the 20,000 distinct bootstrap facts. The primary longer-budget contrast remains J1 minus C1 on two-binding discrimination. J1 minus Jbad addresses removing the decisive value from one view. Report per-world paired intervals and order strata. This comparison still conditions on one initialization and training seed. The two budgets use the same test triplets and cannot be treated as independent replications.

