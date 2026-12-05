# Evaluation and interpretation

**Status: proposed analysis plan; no experimental results.** This chapter explains how to turn the experiments in the accompanying research protocol and YAML specification into defensible conclusions. The distinction between factual accuracy, representation alignment, and continual acquisition must remain visible throughout the analysis.

## 1. Define the claim before measuring it

The primary system changes its external memory while the encoder, reader, and LLM remain frozen. Success means that the complete system can use persistent new information after insertion. It does not show that the frozen LLM has acquired that information in its weights. Evaluate after restarting the process and reloading memory, so a surviving conversational KV cache cannot explain the result.

Use one primary endpoint per stage:

| Stage | Primary endpoint | Question answered |
| --- | --- | --- |
| E1 | Exact factual readout on held-out entities | Are the distinctions accessible in the representation? |
| E2 | Exact new-fact answers with oracle evidence | Can the frozen decoder use those distinctions? |
| E3 | Final new-fact accuracy, with retention constrained | Does the persistent system handle the changing stream? |
| E4 | Held-out QA recovery after encoder adaptation | Does inexpensive alignment restore the functional interface? |
| E5 | Official scoring under the declared subset protocol | Does the result extend beyond the generator? |

These are different hypotheses. The original [Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html) motivates shared structure; [Platonic Reasoning](https://arxiv.org/html/2611.41696v1) demonstrates ways to exploit alignment. Neither makes exact continual factual transmission an automatic consequence.

## 2. Make truth and exact correctness executable

Represent a fact as subject, relation, value, unit, polarity, and validity interval. At logical time \(t\), a version is eligible when

\[
v_{\mathrm{from}}\leq t<v_{\mathrm{to}}.
\]

An open interval uses an explicit “no end” value. Replacements close one interval and open another. Retractions end current validity while preserving historical truth. The initial regime sets observation time equal to effective time; delayed observations are a separate extension.

Let \(y_q(t)\) be the generated answer and \(\hat y_q(t)\) the model output. With a fixed canonicalization function \(c\), correctness is

\[
e_q(t)=\mathbf{1}\{c(\hat y_q(t))=c(y_q(t))\}.
\]

Canonicalization may remove harmless whitespace or perform a declared exact unit conversion. It must preserve meaningful digits, signs, entity identity, negation, and time. Codes are strings, so leading zeroes can matter. Invalid formats and truncated responses require explicit diagnostic labels; they must not disappear from the denominator.

For fact families \(f=1,\ldots,F\), calculate

\[
A_f=\frac{1}{|Q_f|}\sum_{q\in Q_f}e_q,\qquad
A_{\mathrm{macro}}=\sum_f w_f A_f,\quad \sum_f w_f=1.
\]

Declare the weights before final testing. Publish numerators and denominators as well as percentages. Report **novel bindings** and **entirely novel output strings** separately: recognizing a familiar value assigned to a new entity is easier than transmitting a fresh arbitrary code.

## 3. Separate retrieval from reading

Let \(S_q\) be the gold supporting records and \(R_k(q)\) the retrieved records. Evidence success is

\[
r_q(k)=\mathbf{1}\{S_q\subseteq R_k(q)\}.
\]

For two-hop questions, both required records must be present. Retrieving one is partial evidence, not success. Report evidence recall, answer accuracy conditional on successful evidence retrieval, and unconditional answer accuracy.

The distinction matters because

\[
P(\mathrm{correct})=
P(r=1)P(\mathrm{correct}\mid r=1)
+P(r=0)P(\mathrm{correct}\mid r=0).
\]

Conditional reading accuracy alone hides retrieval failures. Conversely, retrieval recall alone hides failures to use the newest record. Run the same reader with oracle evidence to isolate representation and decoding. When comparing readers, share retrieved record IDs; when comparing retrievers, keep the reader fixed. Use \(k\in\{1,4,8\}\) and identical temporal filters.

The stale-versus-unrelated evidence intervention is motivated by [When Retrieval Is Not Enough](https://arxiv.org/abs/2610.36308). Include the correct latest record in both conditions. A larger error rate with stale evidence indicates a temporal evidence-use problem rather than missing evidence.

## 4. Measure updates and retention without mixing them

The stream starts with 1,000 facts and contains ten episodes of 750 insertions, 200 replacements, and 50 retractions. Protect 200 initial facts from both replacement and retraction. Evaluate 256 predeclared diagnostic questions per episode, then approximately 3,000 final questions per world: 2,000 direct new-fact questions over distinct subject clusters and 1,000 diagnostics.

For an unchanged cohort introduced at episode \(i\), let \(A(t,i)\) be accuracy after episode \(t\). Conventional final forgetting is

\[
F_i=\max_{s\in\{i,\ldots,T\}}A(s,i)-A(T,i).
\]

Average only over eligible unchanged cohorts. Also report the full \(A(t,i)\) matrix and signed protected-cohort change \(A(T,0)-A(0,0)\), which can reveal improvement as well as degradation.

Intentionally superseded facts belong in the update evaluation. They must not count as forgotten simply because the system returns the correct new value. Track:

- **Current accuracy:** correctness under the latest eligible version.
- **Obsolete-answer rate:** answers matching a superseded value when it differs from current truth.
- **Historical accuracy:** correctness for an explicit earlier time.
- **False-answer rate:** unsupported specific answers when current truth is unknown or retracted.

For frozen weights, declining retention is behavioral interference in retrieval or reading. It is not evidence that the frozen parameters were overwritten.

## 5. Test whether memory actually controls the answer

For the same question, present correct evidence, a matched wrong value, the latest plus stale version, the latest plus unrelated evidence, shuffled or zero vectors, and no evidence. Preserve schema and evidence length where possible.

A stringent counterfactual test counts a pair as successful only when both the original and changed-authority questions receive their respective correct answers. “The outputs differ” is insufficient: both could be wrong. Ensure the evidence intervention also respects timestamps and the declared authority policy.

In the pure-latent condition, canonical values, original text, and answer-bearing metadata never reach the decoder. In the hybrid condition, compare JEPA against an ordinary encoder receiving the **identical exact payload**. Remove the latent component to measure its additional contribution. If the payload alone explains success, report that engineering result directly.

When claiming an advantage over text reading, include both untouched text reading and a text-side prefix or PEFT adapter trained on the same bootstrap QA with comparable parameter and tuning budgets. Otherwise additional interface supervision can explain the apparent benefit.

## 6. Treat geometry as supporting evidence

Measure exact readout and hard-negative discrimination alongside effective rank, feature variance, calibrated neighborhood agreement, and held-out alignment error. The [Aristotelian reassessment of the PRH](https://proceedings.mlr.press/v306/groger26a.html) motivates null calibration rather than interpreting raw similarity scores alone.

For drift correction, fit a map \(A_t\) from current to original coordinates using bootstrap anchors:

\[
\min_A\sum_{j=1}^{n}\|A E_t(x_j)-E_0(x_j)\|_2^2
+\lambda\|A\|_F^2.
\]

Compare ridge regression and orthogonal Procrustes, starting with 300 anchors and considering 10, 30, 100, 300, and 1,000 in targeted runs. With centered data, observed design rank is at most \(n-1\). Regularization can select a matrix with ten anchors, but those anchors do not identify an arbitrary 768-dimensional transformation.

Fit centering, PCA, whitening, and hyperparameters using permitted training data only. Report spectrum, rank, map-fitting cost, and held-out QA recovery. Improved geometry without restored QA does not establish a functional alignment benefit. Failed linear and nonlinear probes suggest limited accessibility under those readouts, not a proof that information has been mathematically erased.

## 7. Use clustered, paired uncertainty estimates

Screen with one seed. Confirm only selected comparisons with five independent worlds and training seeds. Pair worlds, questions, initializations, and evidence across methods. Keep pilot and final world-generation namespaces distinct.

The statistical unit is not an individual paraphrase. All versions and paraphrases involving an entity share information. Two-hop questions can connect multiple entities; cluster them by connected component where practical, or use world-level robustness summaries when components become large.

For each paired contrast, use 10,000 hierarchical bootstrap resamples: resample worlds, then subject or graph clusters within each selected world, retaining all associated observations together. Recompute the same macro metric and its paired difference on every resample. Report the 95% interval, every world-level difference, and the between-world variation.

Five worlds provide limited information about variation across worlds; a large question count cannot remove that limitation. The planned 2,000 direct subject clusters and 1,000 diagnostics do not guarantee power for a one-point effect. Use pilot paired disagreement and world variance to refine sample planning before unlocking final outcomes. Do not select the best final seed or tune until a confidence interval becomes favorable.

## 8. Lock practical decision rules

The following are proposed research choices, not published standards:

| Proposed conclusion | Required evidence |
| --- | --- |
| JEPA-specific accuracy benefit | At least 3 percentage points over the strongest validation-selected matched objective baseline; paired 95% interval excludes zero |
| Useful efficiency benefit | Accuracy-difference lower 95% bound above −2 points; measured median latency no more than 75% of the declared baseline |
| Stable unchanged memory | Protected-cohort degradation within 2 points, with uncertainty reported |
| Useful drift correction | Held-out QA improves over no correction at a fixed anchor and compute budget |

The retention interval may be wide with 200 protected facts per world. Call an unresolved result inconclusive. A nonsignificant difference does not prove equivalence. The E2 pilot's within-ten-points-of-oracle-text rule is a spending gate, not evidence of final noninferiority.

Select one primary contrast. Label secondary comparisons exploratory or apply a declared multiplicity correction. Inspect numbers, identifiers, negation, and time individually; aggregate success should not conceal an unusable critical slice.

## 9. Diagnose failures before expanding the study

| Observation | Supported interpretation | Next discriminating check |
| --- | --- | --- |
| Text and latents both fail with gold evidence | Task or decoder limitation may dominate | Simplify the diagnostic task; verify parser and answer budget |
| Text succeeds; latent evidence fails | Representation or reader is inadequate under this budget | Exact probes; four/eight/sixteen-token capacity diagnostic |
| Released JEPA loses; controlled JEPA succeeds | Domain/view adaptation matters | Compare matched objectives, not release labels |
| Geometry improves; factual answers do not | Geometric agreement is insufficient here | Inspect exact-detail readouts and functional transfer |
| All latent objectives perform similarly | Latent reading works without an established JEPA advantage | Compare full compute and accuracy frontiers |
| Failure appears only with distractor growth | Retrieval/index interference is implicated | Shared oracle-record evaluation |
| Latest evidence is found; old answer persists | Temporal reading is failing | Stale-versus-unrelated intervention |
| Only the exact-payload hybrid succeeds | Payload may carry the decisive information | Remove or randomize latent context |

Preserve the original failed condition. A targeted recovery can identify its cause; silently replacing it destroys that evidence. The final claim should name the tested decoder, fact distribution, memory regime, and resource budget. No single result here establishes general intelligence gains or universal compatibility across modalities.
