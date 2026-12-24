# Learned Structural Model (LSM)

*Revised Research Program — 2026 Literature Audit*

A research program for learning computational structure directly from raw linguistic signals, with adaptive representation, structural routing, persistent memory, and controlled exploration/discovery.

Revision incorporates the citation/novelty audit supplied for the prior LSM proposal and verified recent literature through 19 August 2026.

## Executive Summary

The original LSM proposal is promising, but the literature audit materially changes where novelty can be claimed. Token-free and hierarchical representation are no longer sufficient differentiators: BLT, H-Net++, ByteFlow, Multiscale Byte Language Models, and autoregressive U-Nets already establish important pieces of learned variable-scale computation. Similarly, persistent adaptive memory is now strongly represented by Titans and the newer Nested Learning/HOPE line, while autonomous discovery systems such as Kosmos and evolutionary/self-improving systems demonstrate evaluator-driven scientific search outside the core language-model forward pass.

The revised thesis is therefore narrower and stronger: investigate whether a single trainable model can jointly learn (1) its variable-scale computational structures, (2) the relational graph over those structures, (3) selective persistence/plasticity, and (4) an internal control state that allocates exploration versus exploitation and computational depth. The key scientific claim is not that each ingredient is new; it is that their interaction may produce measurably better structural generalization and discovery efficiency at fixed compute.

### Revised central claim

```
raw signal
   ↓
learned variable-scale structures
   ↓
structural relations / graph
   ↓
state + selective memory
   ↓
control state (uncertainty, novelty, conflict, progress)
   ↓
dynamic sparse computation
   ↓
hypothesis → test → feedback → update
```

The proposed system is not intended to simulate subjective human feelings. Terms such as panic, curiosity, frustration, or satisfaction are optional shorthand for learned control regimes. The load-bearing variables are operational: uncertainty, prediction error, novelty, conflict, urgency, progress, and expected information gain.

### What changed after the audit

- Add Nested Learning / HOPE as a primary memory and self-modification precedent.
- Add Kosmos as a primary precedent for persistent world-model-based scientific discovery loops.
- Add autoregressive U-Nets and Multiscale Byte Language Models to the learned hierarchy lineage.
- Reframe novelty from “token-free hierarchy” to the coupling of learned structure, structural routing, adaptive memory, control-state-driven computation, and discovery.
- Split the experimental program into gated modules; do not build the full system until each pillar survives independent reproduction.
- Replace emotion labels as architectural primitives with measurable control variables.
- Add explicit ablations and pre-registered stopping thresholds so integration novelty is scientifically attributable.

## 1. Research Objective

Build a language model whose fundamental computational representation is not centered on a fixed, English-derived vocabulary. The system should learn variable-scale internal structures directly from raw byte/Unicode streams and use those structures as the objects of memory, routing, relational computation, and prediction.

```
raw bytes / Unicode
   ↓
continuous local states
   ↓
learned structures
   ↓
hierarchical / relational state
   ↓
selective memory + structural routing
   ↓
dynamic computation
   ↓
prediction / hypothesis generation
```

The architectural substrate must not require BPE, WordPiece, a fixed word vocabulary, English-derived boundaries, or a hand-written grammar at inference time. A Hindi-focused experiment may be used as a stress test, but the architecture should remain language-independent.

## 2. Literature Map and What We Actually Inherit

| Research line | What it establishes | LSM must not claim as novel |

|---|---|---|

| BLT | Byte-level modeling with entropy-based latent patches; tokenizer-free scaling. | Dynamic byte patches alone. |
| H-Net++ | Hierarchical dynamic chunks with morphology-aware objectives for morphologically rich language. | Hierarchical learned chunking alone. |
| ByteFlow / related byte-latent work | Learned/adaptive granularity and compute allocation in byte models. | Adaptive patching or structure learning alone. |
| MEGABYTE / multiscale byte LMs | Local byte processing plus global patch/multiscale processing. | Multi-scale byte processing alone. |
| Autoregressive U-Net | Learned multi-scale byte-to-word/group hierarchy; deeper levels predict further ahead. | Learned tokenization or coarse semantic levels alone. |
| CANINE / Charformer | Vocabulary-free characters and learned segmentation. | Removing BPE by itself. |
| Mamba / Mamba-2 / Mamba-3 / RetNet / Hyena | Efficient recurrence or long-range interaction alternatives to dense attention. | Non-attentive sequence processing alone. |
| Titans / TTT / Nested Learning / HOPE | Persistent memory, test-time adaptation, self-modifying learning, multi-timescale context. | Adaptive memory or self-modification alone. |
| MoE / self-routing / routing-free MoE | Conditional computation and non-standard routing. | Sparse experts alone. |
| Mixture-of-Depths | Selective depth / token-level compute allocation. | Dynamic depth alone. |
| Neuromodulation / intrinsic motivation / valence-arousal | Internal scalar/vector signals can modulate behavior and exploration. | “Emotion” as a human-like property. |
| Kosmos / AI Scientist / Darwin Gödel Machine / AlphaEvolve | Evaluator-driven iterative discovery and self-improvement loops. | Autonomous discovery loops alone. |

### Key precedent update: Nested Learning / HOPE

Nested Learning formalizes models as nested and/or parallel optimization problems with their own context flows. Its HOPE system combines self-modification with a Continuum Memory System and is explicitly aimed at continual learning, knowledge incorporation, few-shot generalization, and long-context reasoning. This substantially narrows LSM’s novelty on memory and self-modification: LSM must explain why structure-conditioned control and routing add something that HOPE does not already provide.

### Key precedent update: Kosmos

Kosmos demonstrates a real, long-running AI-scientist loop using a structured world model to maintain coherence across literature search, data analysis, and hypothesis generation. This means LSM cannot claim “closed-loop scientific discovery” as new in itself. The proposed contribution must instead investigate whether the discovery loop can be made intrinsic to the learned model substrate rather than orchestrated as an external multi-agent system.

## 3. Revised Novelty Boundary

The strongest defensible novelty hypothesis is integration, but integration must be treated as a scientific claim rather than a marketing claim. The proposed combination is:

A. learned variable-scale structure formation

B. a learned graph / relation space over those structures

C. memory that persists and adapts at multiple timescales

D. control variables that modulate routing, depth, exploration and memory writes

E. evaluator-driven hypothesis search operating through the same substrate

No verified prior system in the current literature audit was found that trains all five as a single coupled architecture. However, because each component exists separately, the contribution will only be credible if controlled ablations show that the interactions are necessary and not redundant.

## 4. Falsifiable Hypotheses

| ID | Hypothesis |

|---|---|

| H1 — Learned computational units | A model can discover variable-scale computational structures directly from raw bytes/Unicode that yield equal or better matched-compute likelihood than strong byte-latent baselines. |
| H2 — Structural routing | Routing over learned structures rather than fixed token positions improves quality per activated FLOP at matched parameter count. |
| H3 — Multi-scale state | Maintaining raw/local state, intermediate structural state, and persistent global state improves long-context generalization over any single-scale memory mechanism. |
| H4 — Control-state coupling | Explicitly learned control variables based on uncertainty, prediction error, novelty, conflict and progress can improve adaptive compute allocation versus static routing. |
| H5 — Plasticity without collapse | Selective state/memory updates can improve continual learning without unacceptable catastrophic drift or forgetting. |
| H6 — Compositional generalization | The learned representation supports systematic recombination of unfamiliar structural components better than fixed-token baselines. |
| H7 — Discovery diversity | An adaptive exploration controller can maintain greater hypothesis diversity at equal validation budget than greedy sampling or temperature-only baselines. |
| H8 — Discovery efficiency | The closed loop can improve the rate of validated novel findings per unit compute, not merely the number of generated hypotheses. |
| H9 — Cross-linguistic independence | Removing English-heavy vocabulary assumptions preserves useful structure formation across diverse scripts and typologies. |
| H10 — Architectural interaction | The full benefit cannot be explained by the strongest individual component; at least one positive interaction exists between structure formation and either routing, memory, or control. |

## 5. Revised LSM Architecture

                     RAW BYTE / UNICODE STREAM

                              │

                              ▼

                    ┌───────────────────┐

                    │ Local State Mixer │

                    │ conv / recurrence │

                    └─────────┬─────────┘

                              │

                              ▼

                    ┌───────────────────┐

                    │ Structure Former  │

                    │ soft boundaries   │

                    │ variable spans    │

                    └─────────┬─────────┘

                              │

                    latent structures z_i

                              │

             ┌────────────────┼────────────────┐

             ▼                ▼                ▼

        local state       relation graph    uncertainty

             │                │                │

             └────────────────┼────────────────┘

                              ▼

                     STRUCTURAL ROUTER

                              │

       ┌──────────────────────┼──────────────────────┐

       ▼                      ▼                      ▼

   local/refine          sparse experts        persistent memory

       │                      │                      │

       └──────────────────────┼──────────────────────┘

                              ▼

                    GLOBAL / CONTEXT STATE

                              │

                              ▼

                     CONTROL-STATE UPDATE

                              │

                 ┌────────────┼────────────┐

                 ▼            ▼            ▼

              exploit      explore       revise

                 │            │            │

                 └────────────┼────────────┘

                              ▼

                    next prediction / test

                              │

                              ▼

                    observed feedback / error

                              │

                              └────────── LOOP

### 5.1 Structure Former

The structure former proposes temporary latent spans rather than permanent tokens. A structure is a learned computational object defined by content, span, uncertainty, importance, and relation state. A useful implementation family includes soft boundary probabilities, pooling/aggregation operators, and optional recursive merging. The model should not be given gold morphology or syntax in the main training path.

### 5.2 Structural relation space

Instead of performing attention over every original position, the system maintains a sparse relation index between learned structures. The index may combine distance, similarity, learned compatibility, uncertainty, and memory relevance. This is the proposed “semantic/structural sparsity” axis.

### 5.3 Memory

Use multiple timescales: fast working state, intermediate structural memory, and slow persistent memory. The implementation should initially reproduce a TTT/Titans/HOPE-style memory baseline before introducing structure-conditioned writes. Memory write decisions should be measurable and auditable.

### 5.4 Conditional computation

Experts should consume learned structures rather than fixed token positions. Routing can begin with standard top-k to establish a clean baseline; variable-capacity or self-routing mechanisms should be added only after reproduction of the baseline.

## 6. “Feeling” Reframed as Control Dynamics

The proposed “feelings” should not be framed as claims about consciousness. They are control regimes emerging from internal state variables. A useful state vector is:

c_t = [uncertainty, novelty, prediction_error, conflict, urgency, progress,

       information_gain_estimate, confidence, memory_pressure]

A controller maps c_t to computation: routing distribution, number/depth of experts, memory-write probability, exploration temperature, and hypothesis budget.

| Control regime | Operational signal | Expected computation |

|---|---|---|

| Threat / high urgency | large loss, safety-critical prediction error, low time budget | narrow search; reliable experts; protect critical memory |
| Exploration | high uncertainty + high expected information gain | broader expert diversity; more hypotheses; lower exploitation bias |
| Conflict | competing internal predictions / evidence | parallel hypothesis branches; retrieve contradictory evidence |
| Confidence | low uncertainty + consistent feedback | shallower computation; exploit known pathways |
| Failure / revision | persistent prediction error | increase memory rewrite probability; reopen structure formation |
| Progress / consolidation | repeated validated success | compress and consolidate useful structures into slower memory |

These labels are descriptive, not architectural primitives. The real experiment is whether learned control variables outperform temperature, entropy, or fixed compute heuristics.

## 7. Discovery and “Jump” Mechanism

The LSM discovery claim must explicitly engage the “LLMs Can’t Jump” thesis. The relevant test is not whether the system produces surprising text. It is whether it can create a hypothesis that introduces a useful explanatory variable or relationship that was not explicitly represented in the training setup, then validate that hypothesis through an external evaluator.

observe → detect anomaly → represent uncertainty → generate diverse hypotheses

     → design test → execute evaluator → update structural state

     → retain/discard hypothesis → search next neighborhood

The evaluator must be external to the model’s language likelihood. For science-oriented experiments, this can be a simulator, theorem prover, executable program, symbolic checker, held-out dataset, or laboratory-style benchmark. Without an independent evaluator, “discovery” collapses into subjective novelty scoring.

## 8. Training Objectives

L_total = L_surface + λ_s L_structure + λ_r L_relation + λ_m L_memory

          + λ_c L_control + λ_h L_hypothesis + λ_v L_validation

The initial prototype should keep most auxiliary weights small. Surface prediction remains necessary for language competence, but auxiliary losses are designed to make intermediate structures predictive and reusable rather than merely interpretable.

- Surface loss: next-byte or multi-byte prediction.
- Structure loss: reconstruct/predict future structure states and consistency across equivalent segmentations.
- Relation loss: predict which learned structures should interact under held-out perturbations.
- Memory loss: evaluate retrieval and update usefulness, not just reconstruction.
- Control loss: reward efficient allocation of compute conditional on uncertainty and task value.
- Hypothesis loss: score hypotheses on diversity, testability, and future validation utility.
- Validation loss: train against independent outcome signals where possible.

## 9. Experimental Program — Gated Sequence

The full architecture should not be attempted first. Each phase has a pass/fail gate and a reason to stop.

| Phase | Name | Core test | Gate |

|---|---|---|---|

| E0 | Reproduction gate | Reproduce BLT/H-Net++/AU-Net-like byte-latent baselines at small scale. | If the implementation cannot match public baselines, stop architecture expansion. |
| E1 | Structure former | Compare fixed patches, entropy patches, learned soft boundaries, recursive learned structures. | Compare bits/byte, activated FLOPs, boundary stability, and generalization. |
| E2 | Structural routing | Compare token-position attention vs routing over learned structures. | Hold parameter count and active FLOPs constant. |
| E3 | Compositional generalization | Synthetic factorial tasks + natural-language minimal pairs. | Require unseen structural combinations, not merely unseen strings. |
| E4 | Persistent memory | Add TTT/Titans/HOPE-style memory baseline, then structure-conditioned memory. | Measure long-context retrieval, continual learning, forgetting and write efficiency. |
| E5 | Dynamic compute | Add control vector and compare with fixed depth / entropy-based routing / Mixture-of-Depths-style baselines. | Test performance per activated FLOP and calibration of compute decisions. |
| E6 | Exploration | Introduce hypothesis branches and novelty/information-gain control with an independent evaluator. | Measure diversity, validation yield, and compute-to-discovery. |
| E7 | Closed loop | Integrate structure + routing + memory + control + evaluator. | Only proceed if every previous component clears its gate. |
| E8 | Scientific discovery benchmark | Run on reproducible discovery tasks (symbolic, algorithmic, scientific). | Count novel validated findings and falsifications, not just generated hypotheses. |

## 10. Metrics

| Metric | Definition | Purpose |

|---|---|---|

| Matched-compute quality | Quality at fixed active FLOPs | Controls for “more compute wins” confound. |
| Structural Generalization Efficiency (SGE) | Unseen-structure performance / active compute | Primary representation metric. |
| Compositional Generalization Ratio | unseen-combination score / seen-combination score | Tests reusable structure. |
| Memory usefulness | performance gain per memory write / byte | Tests selective persistence. |
| Routing efficiency | quality / activated expert FLOPs | Tests structural sparsity. |
| Discovery yield | validated novel findings / compute | Tests actual scientific utility. |
| Hypothesis diversity | effective distinct hypotheses before validation | Tests exploration without collapse. |
| Evaluator robustness | performance under held-out evaluator / benchmark shift | Prevents reward hacking. |
| Continual retention | new-task gain versus retained old-task score | Measures plasticity/forgetting trade-off. |
| Language parity | normalized quality across language/script groups at equal byte compute | Tests language independence. |

## 11. Falsification and Ablation Plan

The prior plan was too monolithic. The revised plan requires per-pillar falsification.

| Ablation | Remove | Expected if hypothesis is true |

|---|---|---|

| A1 | Structure former → fixed patches | Structural generalization and compute efficiency should fall. |
| A2 | Structural relation graph → position-only attention | Long-range compositional tasks should degrade at matched compute. |
| A3 | Adaptive memory → frozen memory | Continual learning and long-context adaptation should degrade. |
| A4 | Control state → fixed routing/depth | Compute efficiency and exploration/validation trade-off should worsen. |
| A5 | Independent evaluator → self-score only | Novelty claims should become less reliable; exposes reward hacking. |
| A6 | English-heavy data → balanced multilingual | If the architecture is language-independent, structural efficiency should remain robust. |
| A7 | Full coupling → best single component | If H10 is true, the full system should show a positive interaction beyond additive gains. |

Recommended stopping rule for E1–E3: do not add memory or discovery modules unless the structure former reaches at least parity with the strongest reproduced byte-latent baseline on matched active FLOPs and shows a measurable improvement on unseen-combination tests. The exact threshold should be preregistered after baseline variance is measured.

## 12. Language Independence and Hindi as a Stress Test

Hindi should be one laboratory language, not the architecture definition. Its value is that case, postposition, split ergativity, agreement, and complex predicates create strong non-local structural tests. The model should receive no hand-written Hindi grammar during inference.

    raw Hindi → learned structures → relations → state → prediction

For the multilingual test suite, include scripts and typologies that differ substantially: Devanagari, Latin, Arabic-derived script, Cyrillic, CJK characters, Japanese mixed scripts, Korean, Tamil, and mixed code/math streams. A key test is whether the same learned structure-forming mechanism remains useful without English-heavy pretraining.

### 12.1 Hindi structural generalization tests

- Novel inflection combinations: unseen stem × gender/number/case combinations.
- Postposition perturbation: vary case/postposition relations while keeping lexical content stable.
- Agreement-controller tests: hold out configurations where ergative marking changes agreement behavior.
- Compound-predicate tests: hold out particular V1–V2 combinations while retaining their components separately.
- Word-order perturbations: test whether learned relations survive constituent reordering.
- Rare/Sanskrit-derived forms: test whether structure transfers to low-frequency or morphologically complex words.

## 13. Discovery Benchmarks

A credible “transcendence” claim must be operationalized. The model should be challenged on tasks where the evaluator can determine whether a proposed finding is correct.

| Benchmark family | Example evaluator | Desired result |

|---|---|---|

| Symbolic discovery | Theorem prover / algebra system | New conjecture or identity that verifies. |
| Algorithmic discovery | Executable tests | New algorithm or optimization that wins a held-out benchmark. |
| Synthetic science | Simulator with hidden laws | Recover or extend a hidden generative rule. |
| Data science | Held-out predictive evaluation | Find a new feature/relationship that improves out-of-sample results. |
| Literature-grounded science | Independent primary-source check | Hypothesis survives source/evidence verification. |

## 14. Major Risks

- Integration risk: the full system may be less stable than its components.
- Credit assignment: the controller may learn cheap proxies rather than useful internal state.
- Boundary collapse: learned structures may degenerate into bytes or very large spans.
- Memory drift: continual writes may damage stable knowledge.
- Routing collapse: experts may specialize poorly or become redundant.
- Reward hacking: the discovery loop may optimize the evaluator rather than the underlying objective.
- Anthropomorphic interpretation: emotion labels may obscure rather than explain the mechanism.
- Scale confounds: an apparent gain may simply reflect a larger effective compute budget.
- English leakage: multilingual training may still induce English-centric latent conventions.
- Novelty risk: a strong result may still be an integration improvement rather than a new primitive.

## 15. Proposed Paper Structure

1. Introduction — Why the computational unit may need to be learned

2. Literature — From BPE and BLT to hierarchical byte models, adaptive memory and scientific agents

3. Problem formulation — Joint structure formation, relation learning and adaptive computation

4. Architecture — LSM core without discovery loop

5. Structural generalization experiments

6. Persistent memory and adaptive control experiments

7. Closed-loop hypothesis generation and validation

8. Ablations and failure analysis

9. Multilingual and language-independence evaluation

10. Limitations and implications

## 16. Build Roadmap

Stage 1  — byte baseline

Stage 2  — learned structure former

Stage 3  — structural relation layer

Stage 4  — matched-compute sparse routing

Stage 5  — persistent memory baseline + adaptive writes

Stage 6  — control-state compute allocation

Stage 7  — compositional / multilingual generalization

Stage 8  — independent evaluator + hypothesis loop

Stage 9  — full LSM

Stage 10 — scale only after interaction effects are demonstrated

## 17. Conclusion

The most defensible version of LSM is not “a better tokenizer,” “an emotion model,” or “a new AGI architecture.” It is a research program testing whether the fundamental computational objects of a language model can be learned jointly with the relations among those objects and the amount/type of computation they receive.

The strongest new capability to target is not human-like feeling but adaptive internal control: uncertainty, novelty, conflict, prediction error, and progress should alter routing, memory, computation, and exploration. A successful system would therefore not merely predict continuations; it would continuously update an internal structural state and use validated feedback to search for better explanations or programs.

The paper should make a restrained claim: if the system achieves better structural generalization, memory efficiency, and validated hypothesis discovery at matched compute than carefully reproduced baselines, that is evidence for a new computational regime. Whether that regime deserves a broader claim about intelligence can only be addressed after those empirical results exist.

## References — selected primary sources

- Pagnoni et al. (2024). Byte Latent Transformer. arXiv:2412.09871. https://arxiv.org/abs/2412.09871 — Byte-level latent patches.
- Zakershahrak & Ghodratnama (2025). H-Net++. arXiv:2508.05628. https://arxiv.org/abs/2508.05628 — Hierarchical dynamic chunks for morphologically rich language.
- Deng et al. (2026). ByteFlow / ByteFlow Net. arXiv:2603.03583. — Learned byte-level multiscale structure and adaptive computation.
- Videau et al. (2025). From Bytes to Ideas: Language Modeling with Autoregressive U-Nets. arXiv:2506.14761. https://arxiv.org/abs/2506.14761 — Learned multi-scale byte hierarchy.
- Egli et al. (2025). Multiscale Byte Language Models. arXiv:2502.14553. — Hierarchical byte modeling at very long contexts.
- Gu & Dao (2023). Mamba. arXiv:2312.00752. https://arxiv.org/abs/2312.00752 — Selective state-space modeling.
- Dao & Gu (2024). Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. arXiv:2405.21060. — Mamba-2 / SSM-attention connection.
- Lahoti et al. (2026). Mamba-3. arXiv:2603.15569. — Recent state-space model extension.
- Behrouz et al. (2025). Titans. arXiv:2501.00663. — Long-term neural memory.
- Behrouz et al. (2025/2026). Nested Learning: The Illusion of Deep Learning Architectures. arXiv:2512.24695. https://arxiv.org/abs/2512.24695 — Self-modifying sequence model + Continuum Memory System / HOPE.
- Tandon et al. (2025). End-to-End Test-Time Training for Long Context. arXiv:2512.23675. https://arxiv.org/abs/2512.23675 — Continual learning at test time; constant inference latency claim.
- Sun et al. (2023). Learning to (Learn at Test Time): RNNs with Expressive Hidden States. arXiv:2310.13807. — Test-time learning.
- Raposo et al. (2024). Mixture-of-Depths. arXiv:2404.02258. https://arxiv.org/abs/2404.02258 — Selective computational depth.
- Mohamud et al. (2026). Self-Routing MoE. arXiv:2604.00421. — Alternative routing mechanisms.
- Liu et al. (2026). Routing-Free MoE. arXiv:2604.00801. — Alternative MoE routing.
- Lee et al. (2024). Lifelong RL via Neuromodulation. arXiv:2408.08446. https://arxiv.org/abs/2408.08446 — Internal modulatory signals.
- Sun et al. (2026). Valence–Arousal Subspace. arXiv:2604.03147. — Affective-like latent axes in LLM activations.
- Mitchener et al. (2025). Kosmos: An AI Scientist for Autonomous Discovery. arXiv:2511.02824. https://arxiv.org/abs/2511.02824 — Structured world model and autonomous discovery loop.
- Zahavy (2026). LLMs Can’t Jump. ICML 2026 Position Paper. Google Research. — Abduction / conceptual jump critique.
- Zweiger et al. (2025). SEAL: Self-Adapting Language Models. arXiv:2506.10943. — Self-generated edits / adaptation.
- Zhang et al. (2025/2026). Darwin Gödel Machine. arXiv:2505.22954. — Open-ended evolutionary self-improvement.
- Yamada et al. (2025). AI Scientist-v2. arXiv:2504.08066. — Automated scientific research loop.
- Novikov et al. (2025). AlphaEvolve. arXiv:2506.13131. — Evaluator-driven algorithmic discovery.
- Kallini et al. (2026). Fast Byte Latent Transformer. arXiv:2605.08044. — Efficient generation for byte-latent models.
- Clark et al. (2022). CANINE. arXiv:2103.06874. — Vocabulary-free character modeling.
- Tay et al. (2022). Charformer. arXiv:2106.12672. — Learned soft subword segmentation.
- Sun et al. (2023). Retentive Network. arXiv:2307.08621. — Recurrent/parallel retention mechanism.
- Beck et al. (2024). xLSTM. arXiv:2405.04517. — Modern recurrent memory architecture.
- Ma et al. (2023/2024). Eureka. arXiv:2310.12931. https://arxiv.org/abs/2310.12931 — LLM-generated reward/evaluation search.
- Zhou et al. (2024). Self-Discover. arXiv:2402.03620. — Reasoning procedure discovery.
- Shinn et al. (2023). Reflexion. arXiv:2303.11366. — Language-agent reflective learning.
- Wang et al. (2023). Voyager. arXiv:2305.16291. https://arxiv.org/abs/2305.16291 — Lifelong skill acquisition via iterative memory and feedback.
- MorphBPE. arXiv:2502.00894. — Morphology-aware tokenization; cite arXiv/OpenReview rather than an unverified ACL identifier.

### Citation and evidence note

The revision intentionally distinguishes “verified recent preprint” from “established peer-reviewed baseline.” Quantitative claims from fresh 2026 arXiv papers should be presented as reported results, not settled facts. In particular, the exact ACL Anthology identifier previously associated with MorphBPE was not independently confirmed in this audit; the safe citation is arXiv:2502.00894 or its OpenReview record.
