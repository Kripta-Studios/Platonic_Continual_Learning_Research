# Searching for positive training views of a fact

## Question and boundaries

Does selecting the description used as a positive during JEPA adaptation improve alignment to an established factual memory reader? Section 3 of Platonic Reasoning searches over the views used to train candidate encoders. Section 4 includes separate direct-decoder and text-evidence paths. Here both modalities are text, both sides encode a generated factual assignment, and the reference is MPNet with its previously trained frozen Qwen3-0.6B projector. These choices test an analogue of the mechanism on factual records. The simulation/VLM scores in the paper have different inputs, decoders and scoring rules. [Paper](https://arxiv.org/pdf/2611.41696v1)

## Fixed design before outcomes

Under the pre-fit amendment, train all four candidates afresh from the local released BERT-JEPA initialization. They share 20,000 newly generated bootstrap rows, seed 7, minibatch order, objective, 100 updates and 64 facts per update. Bootstrap inputs cover colors and four-digit strings from the original E2 training vocabulary of 256 complete codes. The four candidates differ only in the positive second training view. [Pre-fit amendment](TRAINED_VIEW_AMENDMENT.md)

- Natural sentence, preserving entity, field and value.
- Lossy sentence omitting the value.
- Explicit slots for unit, field and value.
- Explicit slots with ordered character positions for identifiers, preserving other fields whole.

All four receive the same canonical sentence at inference. The anchor-network embeddings, decoder and decoder QA labels are never used to train these four candidate networks. Freeze all neural components before calibration or evaluation.

Create 300 validation correspondences across 150 subjects, with two descriptions per subject. Make ten seeded half splits at subject level. Fit a centered linear ridge map on one half and retrieve the matching MPNet description by cosine in the other half, then swap halves. Choose one candidate by average validation recall@1, breaking exact ties by the candidate order above. Publish split membership, reward and choice before test scoring. The selection uses all 300 validation correspondences. Fit the final maps on separate anchors, using either the first ten (five per family) or all 300. For each fit, the regularizer is 0.01 times the mean squared centered source norm. The map uses the observed span with a zero prior for unobserved directions.

Use five fresh worlds, 24 new subjects per family per world and two assignments per subject. Families are eight colors and four-digit strings. Each test world's bank has 96 textual hypotheses, including both conflicting versions of the same subject. All subjects and all full codes are disjoint between calibration, validation and test, and codes exclude those in the E2 dataset. Neither question nor subject identifies the correct version. The gold description is guaranteed to be present in this bank; retrieving text is conditional on that assumption. Keep source record ID retrieval, answer-token exactness and both-versions-correct distinct.

Each held-out code pair exchanges two unequal digits among positions two through four, preserving the first digit and the full digit multiset. One quarter of code pairs start with zero. The first test world contains the requested pair 0739 and 0793.

Evaluate the selected candidate, natural and lossy candidate controls with 10 and 300 anchors; publish every candidate at both budgets. Include unaligned selected and natural JEPA, MPNet native and oracle text. Report direct latent QA with the original frozen projector and QA from top-one retrieved text for the same query. Give exact new-code performance separately. The primary contrasts are selected versus natural at 10 anchors and selected mapped versus unaligned, with color and code strata separate. Resample the five worlds and then subject pairs for intervals, fixed model weights. A repeated candidate yields an exactly zero selection contrast by construction. The independently programmed long-stream experiment tests deployment of its separately validation-selected frozen writing view. Do not equate that stream with the offline candidate-bank task or describe one intervention as a test of the other.

