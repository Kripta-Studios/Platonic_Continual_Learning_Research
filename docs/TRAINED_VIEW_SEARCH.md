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

The amendment adds a second replay of the same stream with the selected training-view encoder on all 5,000 post-switch writes. This replay holds retrieval and the pre-switch payloads fixed and compares zero, ten and 300 map anchors. [Stream replay instructions](REPRODUCE_TRAINED_STREAM.md)

Evaluate the selected candidate, natural and lossy candidate controls with 10 and 300 anchors; publish every candidate at both budgets. Include unaligned selected and natural JEPA, MPNet native and oracle text. Report direct latent QA with the original frozen projector and QA from top-one retrieved text for the same query. Give exact new-code performance separately. The primary contrasts are selected versus natural at 10 anchors and selected mapped versus unaligned, with color and code strata separate. Resample the five worlds and then subject pairs for intervals, fixed model weights. A repeated candidate yields an exactly zero selection contrast by construction. The independently programmed long-stream experiment tests deployment of its separately validation-selected frozen writing view. Do not equate that stream with the offline candidate-bank task or describe one intervention as a test of the other.

## Validation selection

The ordered-position positive won with 489/3,000 correct held-out retrievals across the repeated half splits. The individual validation descriptions recur across splits. Natural scored 476/3,000, lossy 445/3,000, and explicit slots 422/3,000. The scorer wrote the split membership and selection before encoding the five test worlds. [Validation artifact](../results/trained_views/selection.json)

## Held-out results

Each cell is an exact count out of 240 queries for that field. Bank scores require the correct description ID. The foil column gives half credit for cosine ties. The text route sends the top-ranked description to Qwen with the original question.

| Arm | Color bank | Color foil | Color direct | Color text | Code bank | Code foil | Code direct | Code text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native MPNet | 240 | 240 | 227 | 240 | 240 | 240 | 0 | 240 |
| Natural, unaligned | 5 | 120 | 0 | 39 | 5 | 120 | 0 | 5 |
| Positions, unaligned | 5 | 120 | 0 | 33 | 5 | 121 | 0 | 5 |
| Natural, 10 | 7 | 129 | 31 | 37 | 9 | 121 | 0 | 9 |
| Lossy, 10 | 8 | 131 | 31 | 36 | 8 | 120 | 0 | 8 |
| Slots, 10 | 8 | 128 | 31 | 41 | 9 | 120 | 0 | 9 |
| Positions, 10 | 12 | 134 | 31 | 50 | 8 | 121 | 0 | 8 |
| Natural, 300 | 114 | 240 | 134 | 240 | 24 | 129 | 0 | 24 |
| Lossy, 300 | 110 | 240 | 135 | 239 | 26 | 127 | 0 | 26 |
| Slots, 300 | 107 | 240 | 137 | 240 | 32 | 130 | 0 | 32 |
| Positions, 300 | 107 | 240 | 134 | 240 | 28 | 130 | 0 | 28 |

Qwen with oracle text answered 240/240 in each field. At 10 anchors, the selected candidate improved color text QA over natural by 5.42 percentage points (paired 95% bootstrap interval +0.83 to +10.42). The corresponding improvement for exact color evidence IDs was 2.08 points (0 to +5.00). The direct route scored 31/240 colors in either arm. For the selected 300-anchor arm the color text route attained 240/240 while the evidence-ID score was 107/240. Retrieved records for other subjects could contain the right color.

For four-digit codes, the selected 10-anchor arm retrieved 8/240 correct descriptions and answered 8/240 through text. The 300-anchor map reached 28/240 in both measures, recovering both versions for 2/120 subjects. The subject-conditioned foil score was 130/240. The slots candidate had the highest code evidence-ID count at that budget, 32/240. Every direct latent arm scored 0/240 codes.

For the explicit 0739/0793 pair, Qwen over oracle or native MPNet retrieved text emitted both strings with their leading zeros. The selected 10-anchor map ranked the gold descriptions 26th and 23rd and retrieved the same incorrect code, 0786, for both. With 300 anchors the gold ranks were 14th and 10th, and the text route returned 0768 and 7862. The direct reader emitted `12345678` for both selected inputs at either budget.

The archive contains both-version counts, paired bootstrap contrasts, raw generations, per-example gold and foil scores, the fitted maps and the optimization traces. [Result report](../results/trained_views/report.json) · [Reproduction commands](REPRODUCE_TRAINED_STREAM.md)
