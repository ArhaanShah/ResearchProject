## Revised Paper Outline — RL-BSBF (SOSP / Middleware, 12 pages)

---

### 1. Introduction (1.5 pages)

**Paragraph 1 — Problem.** Multi-tenant GPU clusters suffer HoL blocking and chronic underutilisation under exclusive allocation. Short jobs starve behind long ones; GPU memory that could support concurrent execution sits idle. Quantify the cost briefly.

**Paragraph 2 — Limitations of prior work.** Preemptive schedulers (Tiresias, Pollux) reduce starvation but introduce migration overhead and accuracy risk. GPU sharing schedulers (Gandiva, Lucid, SJF-BSBF) avoid preemption but either restrict sharing to single-GPU jobs, ignore gradient accumulation constraints, or rely on greedy pair selection that is locally optimal by Theorem 1 but globally suboptimal when the queue contains many candidates.

**Paragraph 3 — Key insight and approach.** SJF-BSBF's analytical cost function is optimal for a single pair in isolation, but a greedy policy that evaluates pairs one at a time cannot account for downstream queue effects. Give the 3-job worked example here — this is the core motivating argument and belongs in the Introduction, not a separate section. An RL agent that observes full queue and cluster state jointly can learn when greedy decisions are suboptimal and correct them.

**Paragraph 4 — Contributions.**

- A discrete-event GPU cluster simulator validated against SJF-BSBF's physical measurements (≤5% error on JCT and makespan across all five baselines)
- An MDP formulation for joint job ordering, co-location pairing, and sub-batch size selection
- RL-BSBF: a PPO agent with GAT encoder that learns convergence-safe GPU sharing policies
- Evaluation on the Microsoft Philly trace showing X% improvement in average JCT over SJF-BSBF and 35% over Tiresias under high load, with gains amplifying at 2× offered load

---

### 2. Background and Motivation (1.5 pages)

*Fold the Motivation section into Background. SOSP reviewers do not expect a dedicated Motivation section; the key analytical argument was already made in §1.*

**2.1 Distributed DL Training.** S-SGD, AllReduce communication, and the iteration time model (Eq. 3–4 from SJF-BSBF). One short paragraph.

**2.2 Gradient Accumulation.** Why it enables GPU sharing without accuracy degradation (Eq. 7). This is the mechanism that makes RL-BSBF safe — state it precisely because it is what separates your work from naive sharing.

**2.3 SJF-BSBF.** Theorem 1 (optimal κ is 0 or t_A×i_A), Algorithm 1 (greedy pair selection), Algorithm 2 (batch size search). Be precise — this is your primary baseline.

**2.4 Why Greedy Pair Selection is Globally Suboptimal.** One figure showing a worked example: a queue of 3–4 jobs where Theorem 1's locally optimal pair decision produces a globally worse schedule than an alternative ordering. Include a secondary figure from the Philly trace — job size CDF showing workload heterogeneity sufficient to make greedy pair selection frequently suboptimal. This subsection replaces the standalone Motivation section.

---

### 3. Design (3 pages)

**3.1 System Overview.** One paragraph and one architecture figure: workload → simulator → RL agent → scheduling decisions → reward signal → policy update.

**3.2 MDP Formulation.**

- **State space:** Queue features (per-job: num_gpus, estimated duration, wait time), cluster features (per-GPU: occupancy, co-tenant if any), global features (queue length, cluster load, current time)
- **Action space:** Four-tuple — (job to schedule, sharing partner or none, sub-batch size bin, sharing start time bin). Explain why this is multi-headed discrete and why PPO handles it naturally.
- **Reward:** −JCT of completed jobs − α·avg_slowdown. Explain the α term and its role in penalising high-interference sharing. State that α is tuned via ablation.
- **Episode definition:** One episode = one full trace replay from first arrival to last completion.

**3.3 Policy Network.** GAT encoder over the job-GPU bipartite graph (two-layer, four-head attention). Four actor heads (one per action dimension). Shared critic head. Justify GAT over flat MLP — the relational structure between jobs and GPUs is exactly what attention captures.

**3.4 Interference Model.** Two components: (1) measured ξ values from SJF-BSBF Figure 3 used for simulator validation, (2) learned ξ̂ function used in full evaluation. How the interference model plugs into Algorithm 2's batch size search.

**3.5 Training Protocol.** Curriculum: Stage 1 (job ordering only, no sharing), Stage 2 (sharing with constrained interference), Stage 3 (full trace). Justify curriculum — cold-start failure is shown in ablation. PPO hyperparameters in a compact table.

---

### 4. Implementation (0.75 pages)

**4.1 Simulator.** Built on a discrete-event engine. New `gpu_env` module: `cluster.py`, `job.py`, `theorem1.py`, `sjf_bsbf.py`, `trace_loader.py`, `interference_model.py`. Event types: JOB_ARRIVE, JOB_COMPLETE, SHARING_START.

**4.2 Workload.** Microsoft Philly trace: 240/480-job samples, model parameter assignment, Poisson arrivals with mean interarrival ≈71 s.

**4.3 Training Infrastructure.** Python, PPO with 8 parallel simulator instances, CPU-only training, convergence time.

*The simulator fidelity validation table moves to §5 as the first result, which is the correct placement — validation is an empirical claim, not an implementation claim.*

---

### 5. Evaluation (4 pages)

*SOSP papers are evaluated heavily on the quality and completeness of experiments. Expand from 3 to 4 pages by tightening §2 and §4.*

**5.1 Experimental Setup.** Cluster: 4 servers × 4 GPUs = 16 GPUs. Baselines: FIFO, SJF, Tiresias, SJF-FFS, SJF-BSBF. Metrics: average JCT, median JCT, 95th-percentile JCT, makespan, GPU utilisation.

**5.2 Simulator Validation.** Table comparing your simulator against SJF-BSBF paper Table II across all five baselines (FIFO, SJF, Tiresias, SJF-FFS, SJF-BSBF). Must show ≤5% relative error on makespan and average JCT. *This is a prerequisite result — it must appear before any RL results and must pass before the paper proceeds.* Note: clearly state each conclusion three times — as a hypothesis at the section start, as a result at the section end, and in the figure/table caption.

**5.3 Main Result — JCT Comparison.** Table with all baselines × all metrics on 240-job and 480-job workloads. Lead with the 480-job result since gains are larger under higher load.

**5.4 Load Sensitivity.** Figure: average JCT vs. relative job load (0.5×–2×) for all schedulers. Your key claim — gains amplify under high load — must be directly supported here. RL-BSBF should visibly diverge from SJF-BSBF at 1.5× and 2×.

**5.5 Small vs. Large Job Analysis.** Separate average JCT and queuing time for small jobs (≤4 GPUs) and large jobs (>4 GPUs). RL-BSBF should show the largest improvement for small jobs, where HoL blocking hurts most.

**5.6 Interference Sensitivity.** Figure: average JCT vs. interference ratio ξ (1.0–2.5) for SJF-FFS, SJF-BSBF, RL-BSBF. The gap between RL-BSBF and SJF-BSBF should widen at higher ξ, where greedy pair rejection matters most.

**5.7 Ablation.** Compact table showing the contribution of each component:

- No curriculum (cold-start training)
- MLP encoder vs. GAT encoder
- Fixed ξ vs. learned ξ̂
- No slowdown penalty (α=0)
- No t_share action (always share immediately)
- Single-headed vs. joint action space

---

### 6. Related Work (0.75 pages)

Four short paragraphs:

- **Preemptive exclusive schedulers:** Tiresias, Pollux, Optimus
- **Non-preemptive GPU sharing schedulers:** Gandiva, Lucid, Zico, SJF-BSBF, MuxFlow
- **RL for cluster scheduling:** Decima, Harmony, Spear
- **GPU fragmentation and placement:** FGD, DRR

*Related Work moves before Discussion following SOSP convention. SOSP reviewers generally prefer Related Work near the end but before Discussion/Conclusion, not after.*

---

### 7. Discussion and Limitations (0.5 pages)

**Limitations.** Simulator uses synthetic interference parameters — real hardware ξ values may differ. Policy trained on the Philly distribution may require fine-tuning for different workload distributions. Current system assumes homogeneous GPUs.

**Deployment.** Policy inference latency. Separation of training from execution. Integration with Kubernetes or an existing cluster manager as a middleware layer.

---

### 8. Conclusion (0.25 pages)

Restate the thesis, approach, and three headline numbers (X% over SJF-BSBF, 35% over Tiresias, gains amplify at 2× load). One sentence on future work: heterogeneous GPU types using the Alibaba GPU trace, learned interference model using PAI co-location data.

---

## Revised Page Budget

| Section                          | Pages     |
| -------------------------------- | --------- |
| 1. Introduction                  | 1.50      |
| 2. Background & Motivation       | 1.50      |
| 3. Design                        | 3.00      |
| 4. Implementation                | 0.75      |
| 5. Evaluation                    | 4.00      |
| 6. Related Work                  | 0.75      |
| 7. Discussion & Limitations      | 0.50      |
| 8. Conclusion                    | 0.25      |
| **Subtotal (technical content)** | **12.25** |
| References (excluded from limit) | ~1.00     |

This is 0.25 pages over the hard 12-page limit — in practice this is fine because the figures budget will compress, but plan to cut approximately half a column during writing, most easily from §2 or §7.

---

## Key Changes from Original and Why

| Original                          | Revised                                                      | Reason                                                                                      |
| --------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| Standalone §3 Motivation (1 page) | Folded into §1 Introduction (worked example) and §2.4        | Systems venues expect motivation within Introduction; separate section wastes a full page   |
| Background 1.5 pages standalone   | §2 Background & Motivation merged, 1.5 pages total           | Reviewers know AllReduce and PPO; brevity is credited                                       |
| Implementation before Evaluation  | Simulator validation moved to §5.2 as first empirical result | Validation is a result, not an implementation detail                                        |
| Evaluation 3 pages                | Evaluation 4 pages                                           | SOSP papers live and die on evaluation quality; this is where to invest the recovered pages |
| Discussion last                   | Related Work before Discussion                               | SOSP/systems convention                                                                     |
| 13.5 page total                   | 12.0–12.25 page total                                        | Hard venue limit compliance                                                                 |