# Architecture and hypotheses

**Research design · 5 December 2026 · RTX 5070 Ti, 12 GB VRAM; 32 GB RAM**

This chapter explains the proposed mechanism and the controls needed to interpret it. It describes no completed training experiment. The central question is whether a small language model can use newly inserted facts through a reusable latent interface, and whether that interface survives changes to its encoder.

## 1. Similar concepts are not interchangeable facts

Consider two records:

- `device norel_17 has rated voltage 23 volts.`
- `device norel_17 has rated voltage 32 volts.`

A semantic representation can reasonably place these close together: their entity, relation and vocabulary coincide. A factual memory must nevertheless preserve the difference. For the question “What voltage does norel_17 require?”, replacing one record with the other should change the answer.

This separates three properties:

| Property | What it means | Appropriate test |
| --- | --- | --- |
| Conceptual alignment | Models organize related concepts similarly. | Calibrated neighbourhood agreement. |
| Factual accessibility | A representation supports recovering a particular binding. | Exact readout on new entities and values. |
| Functional compatibility | A reader trained for one representation can use another. | Held-out question answering after a map. |

The Platonic Representation Hypothesis motivates the first property. Platonic Reasoning investigates routes from alignment to useful language interfaces. Neither automatically establishes all three for a continual factual stream. Its retrieval route and trained embedding-reader route should also be distinguished. [S1, S2]

A random six-character code makes the distinction especially clear. The reader cannot infer its assignment from a shared understanding of “device” or “code.” The assigned characters must be transmitted through stored evidence. Success with familiar concepts therefore motivates, but cannot replace, the novel-binding and novel-string experiments.

## 2. Separate retrieval from the information being read

Represent a record as a validated fact, its version metadata and its original text. Two encoders can serve different purposes:

\[
k_i=R(x_i),\qquad z_i=E_\theta(x_i).
\]

Here \(R\) produces a retrieval key; \(E_\theta\) produces the factual latent that the reader will consume. Initially keep \(R\) ordinary and frozen across every latent-reader comparison. Retrieve the same record IDs for all methods. Otherwise a change in retrieval quality could be mistaken for better latent transmission.

The memory stores keys, latent values, record versions and source references. An explicit temporal policy determines which versions can answer a current or historical query. Initially this metadata comes from the executable synthetic generator. That is a declared structured-ingestion assumption, not evidence that the model can extract trustworthy temporal facts from arbitrary documents.

For a question \(q\), let \(I(q,t)\) be the selected record IDs at time \(t\). The pure-latent answer distribution is

\[
p(a\mid q,M_t)=D_\phi\!\left(a\mid q,\{P_\psi(z_i):i\in I(q,t)\}\right).
\]

The decoder sees the question and learned prefix embeddings. Original record text, canonical answers and value-bearing metadata stay outside this path. Metadata may select evidence under the declared policy; it must not silently supply the answer to the decoder.

Start with oracle evidence: provide the exact supporting record. Once that works, introduce actual retrieval. This cleanly distinguishes “the system found the wrong record” from “the system could not read the correct record.”

## 3. What is trained, and when?

The main experiment has four stages:

| Stage | Trainable state | Frozen state |
| --- | --- | --- |
| Encoder preparation | Encoder and objective-specific training head | Language decoder |
| Reader preparation | Prefix projector | Selected encoder and language decoder |
| Continual memory stream | No neural parameters; records and indexes change | Encoder, projector and decoder |
| Separate drift study | Encoder, then a calibration map | Original reader and decoder |

The bootstrap worlds teach the interface how to communicate. Final stream entities and factual bindings are absent during that training. Whole answer strings are additionally absent in the novel-string condition. Familiar output categories may recur in the novel-binding condition; claiming otherwise would confuse two different generalization tests.

For the main 1.7B decoder, the proposed projector maps a 768-dimensional vector through a 512-dimensional hidden layer into eight 2,048-dimensional prefix embeddings:

\[
P_\psi(z)=\operatorname{reshape}_{8\times2048}
\left(W_2\operatorname{GELU}(W_1z+b_1)+b_2\right).
\]

Including biases, this design contains 8,798,720 trainable parameters. That is architectural arithmetic, not a measured capability. Four retrieved facts produce 32 prefix tokens using the same projector; they do not require four separate projectors.

Train on answer-token cross-entropy using bootstrap facts and questions. The decoder parameters have `requires_grad=False`, but its forward pass must retain autograd so gradients can reach the projector. A `no_grad` wrapper around that training pass would break the intended learning path. Freeze the projector before starting the final stream.

This is supervised interface training followed by external memory acquisition. It is not a claim that the system uses no paired supervision, nor that the frozen language-model weights permanently absorb each inserted fact.

## 4. What the JEPA objective is doing

For fact \(i\), construct two complete text views \(v_{i1},v_{i2}\). Both must preserve entity identity, relation direction, exact value, units, polarity and time. Only wording or order changes. The first experiment uses a grammar whose equivalence can be checked against generator truth.

**Use two global views and zero local views.** Disable subsequent span cropping or masking that removes critical details. This matters when reusing the original training pipeline: its defaults include additional local views and span transformations. It also matters for VRAM because “64 facts” becomes 128 encoded sequences with two views, rather than 512 with eight.

Let \(h_{iv}=E_\theta(v_{iv})\), and let \(u_{iv}=G(h_{iv})\) be the training projector output of width \(d_p\). The inspected LeJEPA implementation uses view agreement plus SIGReg:

\[
\bar u_i=\tfrac12(u_{i1}+u_{i2}),\qquad
L_{\mathrm{inv}}=\frac{1}{2Nd_p}\sum_{i,v}\|u_{iv}-\bar u_i\|_2^2,
\]

\[
L_{\mathrm{LeJEPA}}=L_{\mathrm{inv}}+\lambda L_{\mathrm{SIGReg}}.
\]

Agreement alone admits a useless constant representation. SIGReg discourages this collapse using a distributional test against an isotropic Gaussian. The inspected implementation uses random one-dimensional projections; it does not use a separate EMA teacher or the conventional learned predictive head of some other JEPAs. Pin the actual dependency revision because implementation details affect the loss. [S3]

The contrastive control uses the identical positive views. A representative directional loss is

\[
L_{\mathrm{NCE}}=-\frac1N\sum_i
\log\frac{\exp(s(u_{i1},u_{i2})/\tau)}
{\sum_j\exp(s(u_{i1},u_{j2})/\tau)},
\]

symmetrized across view directions. Contrastive learning explicitly distinguishes other records; LeJEPA obtains diversity through its regularizer. This is the intended objective difference. Match input exposures, architecture, initialization and tuning budgets, and account for any additionally generated hard negatives.

Gradient accumulation does not make several small SIGReg batches equivalent to one larger statistical batch. Record both underlying fact batch size and view-expanded forward size. If batch 64 fails, change all compared arms to 32 and retune only on validation.

Optional exact-field reconstruction must be added to both JEPA and contrastive arms with the same head and labels. Otherwise additional supervision, rather than the objective, could explain an improvement.

## 5. Exact payloads and the causal control

A useful practical system may send names, digits, units and dates as text while using latent context for other information. This avoids forcing every arbitrary character through a semantic bottleneck. It also changes the claim being tested.

For every hybrid JEPA condition, require an ordinary-embedding condition with the identical exact payload. Then remove or shuffle the latent component while preserving that payload. If accuracy remains unchanged, the payload explains the observed transmission; JEPA has not demonstrated an incremental contribution.

The pure-latent condition remains necessary for testing latent factual transmission. Its failures are informative even if the hybrid is the better product design.

Raw-text baselines also deserve equal supervision. Report both the untouched decoder with gold text and a small text-side prefix or PEFT adapter trained on the same bootstrap QA. Freeze that adapter during the stream. An advantage over only the untouched decoder could reflect task adaptation rather than a superior memory representation.

For identical questions, intervene on the evidence: substitute another value, insert a stale version, add an unrelated record, and remove memory. Answers should follow the authoritative evidence. Similarity scores alone cannot reveal whether the reader actually uses it.

## 6. Aligning an updated encoder to a fixed reader

Suppose the reader was trained on \(E_0\), while later encoding uses \(E_t\). Even if both preserve useful information, their coordinates may differ. The original projector has no automatic way to interpret the new coordinates.

Choose \(n\) bootstrap anchor texts, independent of final evaluation facts. Encode each with both models. With row-vector convention, centre their embeddings into matrices \(X\in\mathbb R^{n\times d}\) and \(Y\in\mathbb R^{n\times d}\), respectively. Fit

\[
W_t=\arg\min_W\|XW-Y\|_F^2+\lambda\|W\|_F^2.
\]

Then present the original reader with

\[
\tilde z=(E_t(x)-\mu_X)W_t+\mu_Y.
\]

For ridge regression, solve the linear system numerically; do not form an explicit matrix inverse in code. For orthogonal Procrustes, if \(X^TY=U\Sigma V^T\), the row-vector map is \(W=UV^T\). Keep centring and normalization conventions fixed between fitting and inference.

These anchor pairs require no manual labelling, but they are still correspondences between representations. Count them, reserve held-out anchors, and describe this as calibration rather than completely pair-free transfer.

### Why ten anchors are not a universal map

Centring gives \(\operatorname{rank}(X)\le n-1\). Ten anchor texts therefore constrain at most nine observed directions, even when each embedding has 768 coordinates. A full rotation can have many unconstrained completions. Ridge regularization chooses a particular extension; it does not create missing evidence.

Start with 300 anchors, then selectively test 10, 30, 100 and 1,000. Report singular spectra, held-out map error and downstream answers. For low-anchor conditions, compare low-rank fits and alternative null-space completions. Fit PCA or whitening on permitted calibration data only; test facts must not determine these transformations.

Shared initialization may make drift small enough for a simple correction. That is useful evidence about continued adaptation of one encoder. It does not establish universal compatibility between independently trained models.

## 7. Coordinates become part of the stored data

Every stored latent needs its encoder version. One clean policy maps new vectors into \(E_0\) coordinates at ingestion while retaining existing vectors unchanged. The reader then consumes one declared coordinate system throughout the stream.

If a map is refitted later, there are two different policies: retain earlier mapped vectors, or reconstruct them using the revised map. Compare these explicitly. The second may require original vectors or source text and incurs extra storage and computation.

Full historical re-encoding is an expensive reference, not a free correction. Keep retrieval keys frozen initially so value-coordinate drift is isolated. Rebuilding the retrieval index is necessary only when its keys or index organization actually change; do not charge or hide that operation indiscriminately.

Measure whether alignment restores exact answers, including codes and numbers, rather than only restoring a geometry metric. A failed correction may reflect genuinely changed information, a nonlinear coordinate change, inadequate anchors or reader sensitivity. These diagnoses require distinct controls.

## 8. Loading the released encoder safely

The reviewed 109M encoder is the `text_jepa/` directory within `galilai-group/platonic-captioner-photo`. The actual implementation is `PlatonicJEPA` in `platonic_reasoning/captioner.py`. Its exported weights are a standard `BertModel`; no custom remote model code is required. The base encoder was trained from scratch, whereas the separate 335M BERT-L release starts from pretrained BERT-large. [S4, S5]

The following is an inspected-interface sketch, **not an executed compatibility test**:

```python
from pathlib import Path
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModel, AutoTokenizer

repo = "galilai-group/platonic-captioner-photo"
revision = HfApi().model_info(repo).sha
root = Path(snapshot_download(
    repo_id=repo, revision=revision,
    allow_patterns=["text_jepa/*"],
))
path = root / "text_jepa"
tok = AutoTokenizer.from_pretrained(path)
enc = AutoModel.from_pretrained(
    path, add_pooling_layer=False
).float().eval().to("cuda")

texts = ["device norel_17 has rated voltage 23 volts."]
assert all(len(x) <= 64 for x in tok(texts)["input_ids"])
batch = tok(texts, padding="max_length", max_length=64,
            truncation=True, return_tensors="pt").to("cuda")
with torch.inference_mode():
    z = enc(**batch).last_hidden_state[:, 0].cpu()
```

Record the resolved revision. Keep the shipped uncased tokenizer and last-layer `[CLS]` readout; avoid identifiers distinguished only by capitalization. Check length before truncation, including special tokens. The wrapper does not automatically centre or normalize its default embeddings. Its optional mean file contains the key `mean`; any fresh-domain mean must be estimated on bootstrap data.

The package wrapper creates CPU inputs, so moving only its network to CUDA is insufficient. The explicit loader above moves both. Avoid loading the complete captioner: its reference path includes large decoders and image encoders unnecessary for this study. [S4]

The released checkpoint is a practical screening candidate. Causal objective comparisons instead start every arm from identical pretrained BERT-base weights. That smaller-budget adaptation study must not be presented as reproducing the released model’s original training.

## Source pointers

- **S1:** [Platonic Representation Hypothesis: author project](https://phillipi.github.io/prh/).
- **S2:** [Platonic Reasoning: primary paper](https://arxiv.org/html/2611.41696v1).
- **S3:** [LeJEPA loss implementation](https://github.com/galilai-group/stable-pretraining/blob/main/stable_pretraining/methods/lejepa.py) and [global-only wrapper](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic/lejepa.py).
- **S4:** [Actual encoder/decoder loaders](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic_reasoning/captioner.py) and [photo-bundle model card](https://github.com/galilai-group/platonic-reasoning/blob/main/release/cards/platonic-captioner-photo.md).
- **S5:** [Training launch recipes](https://github.com/galilai-group/platonic-reasoning/blob/main/scripts/slurm/wiki10m_launch.sh), [random-initialization implementation](https://github.com/galilai-group/prh-proof/blob/main/prh/models.py), and [BERT-L model card](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l).

Equations and controls above define the proposed experiments. Their usefulness and failure modes remain to be measured.
