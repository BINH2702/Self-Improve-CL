# VG-CLoRA: Verifier-Gated Continual LoRA Distillation

Alternative title:
Verifier-Gated Online Distillation for Continual LoRA Learning

## One-sentence pitch

VG-CLoRA is a continual-learning framework where a fast student LoRA learns from a slow EMA teacher LoRA, but only when a verifier judges that correction is needed and trustworthy; optionally, only trusted corrections are stored in replay memory.

## Core claim

Most continual LoRA methods control where updates go in parameter space. VG-CLoRA controls which online supervision signals are allowed to update LoRA at all.

## Abstract

Continual learning with LoRA is attractive because it updates a small parameter subset while keeping the pretrained backbone frozen. However, sequential LoRA tuning can still forget prior skills when low-quality online supervision is repeatedly absorbed. We propose VG-CLoRA, a continual-learning framework that combines student-teacher distillation, verifier-gated correction, and optional verified replay. A fast student LoRA answers each incoming example first. A slow teacher LoRA (implemented as an exponential-moving-average copy of the same backbone and LoRA parameterization) intervenes only when a correction gate detects high uncertainty or low verifier confidence. If triggered, the teacher runs a bounded verify-refine loop: it drafts a correction, a verifier scores and critiques the draft, and the teacher revises until stopping conditions are met. The best verified correction is used as hard supervision for the student, while teacher distributions provide a soft distillation target. In the full model, only high-confidence and novel corrections are written into a small replay buffer and reused for rehearsal and optional support retrieval in future corrections. A memoryless variant disables replay and retrieval while preserving the same verify-refine mechanism, isolating the benefit of trusted long-term accumulation.

## 1. Introduction

LoRA-based continual learning keeps a pretrained backbone frozen and updates only low-rank adapters. This improves efficiency, but forgetting still occurs under sequential updates. Existing CL-LoRA lines mainly address parameter interference with adapter topology and subspace design. In parallel, self-improvement work shows that verification and refinement can improve output quality and reduce error propagation.

These lines motivate a missing idea: continual LoRA should not only constrain parameter updates, but also filter online supervision quality before each update.

Problem statement:

> In continual LoRA learning, how can a model self-generate useful supervision without repeatedly training on low-quality self-corrections?

Answer:

> Use a slow teacher LoRA to generate corrections, a verifier to judge trustworthiness, and an optional verified replay buffer to retain only reliable corrective knowledge.

### Contributions

- We introduce a LoRA-native continual-learning framework where student and teacher share one frozen backbone and differ only by fast versus slow LoRA states.
- We introduce a verifier-gated verify-refine loop for deciding when and how teacher corrections supervise the student.
- We introduce optional verified replay that stores only high-confidence and novel corrections for rehearsal and retrieval support.
- We define a memoryless ablation (VG-CLoRA-NoMem) that isolates verified replay from the rest of the method.

## 2. Related Work

### Continual learning with LoRA

Recent LoRA/PEFT continual-learning methods primarily stabilize sequential learning through parameter design (for example, orthogonal subspaces, interference-free subspaces, shared plus task-specific adapters, and decoupled update components). VG-CLoRA is complementary: it mainly changes target quality control, not adapter topology.

### Verification and self-improvement

Self-improvement work has shown gains from generation-verification-filtering-distillation pipelines. VG-CLoRA adapts that logic to continual LoRA by making verification central to whether self-generated targets are allowed to update model parameters.

## 3. Method

### 3.1 Problem setup

We observe an input stream:

$$
\mathcal{D} = \{x_t\}_{t=1}^T.
$$

A pretrained backbone $W_0$ is frozen. Only LoRA parameters are updated. Let
$F(\cdot; W_0, \Delta)$ denote the model with backbone $W_0$ and LoRA state $\Delta$.
For each adapted layer $l \in \mathcal{L}$:

$$
W_l = W_l^0 + \Delta_l, \qquad
\Delta_l = \frac{\alpha_l}{r_l} B_l A_l,
$$

where $A_l \in \mathbb{R}^{r_l \times d_l}$, $B_l \in \mathbb{R}^{d_l' \times r_l}$,
$r_l$ is LoRA rank, and $\alpha_l$ is the scaling factor.

State variables:

- Student LoRA parameters: $\Delta_t^S$
- Teacher LoRA parameters: $\Delta_t^T$
- Verifier parameters: $\psi$
- Optional replay memory: $M$

Student distribution:

$$
p_t^S(\cdot \mid x_t) = F(\cdot \mid x_t; W_0, \Delta_t^S).
$$

Teacher uses the same backbone and LoRA parameterization with slow parameters $\Delta_t^T$.

### 3.2 Student and teacher roles

- Student: fast learner, predicts first, updates every step.
- Teacher: slow EMA LoRA copy used in two modes:
- TeacherDist: produces soft targets for distillation.
- TeacherDraft/Refine: proposes and revises corrections.

### 3.3 Correction gate

Student first predicts:

$$
y_t^S \sim F(\cdot \mid x_t; W_0, \Delta_t^S).
$$

Compute uncertainty and base verification:

$$
u_t = \mathrm{Uncertainty}(x_t, \Delta_t^S), \qquad
s_t^S = \mathrm{BaseVerify}(x_t, y_t^S).
$$

Gate decision:

$$
g_t = \mathbf{1}\left[u_t > \tau_u \;\lor\; s_t^S < \tau_s\right].
$$

If $g_t = 1$, teacher correction is triggered.

### 3.4 Verified replay retrieval

If correction is triggered and memory is enabled:

$$
R_t = \operatorname{TopK}_{m \in M}\rho(m; x_t, y_t^S).
$$

Memory item format:

$$
m = (e_m, x_m, y_m^S, y_m^*, d_m^*, q_m^*, t_m),
$$

where $e_m$ is a failure-context embedding, $y_m^S$ is student output, $y_m^*$ is best verified correction, $d_m^*$ is critique, and $q_m^*$ is final score.

Example retrieval score:

$$
\rho(m; x_t, y_t^S)
= \lambda_{\mathrm{sem}}\cos(e_t,e_m)
+ \lambda_q q_m^*
- \lambda_{\mathrm{age}}\mathrm{age}(m),
$$

with $e_t = \mathrm{Embed}(x_t, y_t^S)$.

### 3.5 Verify-refine loop

Teacher drafts initial correction:

$$
z_{t,0} \sim \mathrm{TeacherDraft}(W_0,\Delta_t^T,x_t,y_t^S,R_t).
$$

For at most $J$ rounds, verifier scores and critiques each candidate:

$$
(q_{t,j}, d_{t,j})
= \mathrm{VerifyAndCritique}(V_\psi, x_t, y_t^S, z_{t,j}).
$$

Composite score:

$$
q_{t,j}
= \alpha s^{\mathrm{ext}}_{t,j}
+ \beta v_\psi(x_t,y_t^S,z_{t,j})
+ \gamma s^{\mathrm{self}}_{t,j}
+ \delta s^{\mathrm{imp}}_{t,j}.
$$

Refinement action:

$$
a_{t,j} = \pi_r(q_{t,j}, d_{t,j}, b_{t,j}), \qquad
a_{t,j} \in \{\texttt{stop},\texttt{local},\texttt{full}\}.
$$

Next candidate:

$$
z_{t,j+1} \sim \mathrm{Refine}(W_0,\Delta_t^T,x_t,y_t^S,z_{t,j},d_{t,j},a_{t,j},R_t).
$$

Select best correction:

$$
j_t^*=\arg\max_j q_{t,j}, \quad
y_t^*=z_{t,j_t^*}, \quad
q_t^*=q_{t,j_t^*}, \quad
d_t^*=d_{t,j_t^*}.
$$

### 3.6 Verified memory write gate

Write only if correction is trustworthy, improved, and novel:

$$
w_t = \mathbf{1}\left[
q_t^* \ge \tau_{\mathrm{write}}
\land (q_t^* - s_t^S) \ge \delta_{\mathrm{imp}}
\land \mathrm{Novel}(e_t,M) \ge \tau_{\mathrm{novel}}
\right].
$$

Novelty score:

$$
\mathrm{Novel}(e_t,M) = 1 - \max_{m \in M}\cos(e_t,e_m).
$$

If $w_t=1$, insert:

$$
m_t = (e_t, x_t, y_t^S, y_t^*, d_t^*, q_t^*, t).
$$

### 3.7 Student objective

Teacher provides:

- Soft distribution target
- Best verified hard target

Teacher distribution:

$$
p_t^T(\cdot \mid x_t, y_t^S, R_t)
= \mathrm{TeacherDist}(W_0,\Delta_t^T,x_t,y_t^S,R_t).
$$

Student loss:

$$
\mathcal{L}_t^S
= \lambda_{\mathrm{KD}}\,\mathrm{KL}\!\left(p_t^T \,\|\, p_t^S\right)
+ \lambda_{\mathrm{sup}}\,g_t\,\mathrm{CE}\!\left(p_t^S, y_t^*\right)
+ \lambda_{\mathrm{rep}}\,\mathcal{L}_t^{\mathrm{rep}}
+ \lambda_{\mathrm{anc}}\,\mathcal{L}_t^{\mathrm{anc}}.
$$

Replay loss:

$$
\mathcal{L}_t^{\mathrm{rep}}
= \frac{1}{|B_t|}
\sum_{m \in B_t}
\mathrm{CE}\!\left(F(\cdot \mid x_m; W_0,\Delta_t^S), y_m^*\right).
$$

LoRA anchor:

$$
\mathcal{L}_t^{\mathrm{anc}}
= \sum_{l \in \mathcal{L}}
\left\|\Delta_{l,t}^S - \operatorname{sg}(\Delta_{l,t}^T)\right\|_F^2.
$$

### 3.8 Verifier objective

Use candidate trajectory supervision with ranking plus calibration:

$$
\mathcal{L}_t^V
= \lambda_{\mathrm{rank}}
\sum_{j \neq j_t^*}
\max\!\left(0,\; m_v - v_{t,j_t^*} + v_{t,j}\right)
+ \lambda_{\mathrm{cal}}\,\mathcal{L}_{\mathrm{cal}}.
$$

Calibration target (recommended):

$$
\ell_t =
\begin{cases}
1, & \text{if external exact checker passes,}\\
0, & \text{otherwise.}
\end{cases}
$$

$$
\mathcal{L}_{\mathrm{cal}}
= \mathrm{BCE}\!\left(\sigma(v_{t,j_t^*}), \ell_t\right).
$$

When no correction is triggered, set $\mathcal{L}_t^V = 0$.

### 3.9 Teacher update

Teacher is a slow EMA copy of student:

$$
\Delta_{t+1}^T = \mu \Delta_t^T + (1-\mu)\Delta_{t+1}^S.
$$

### 3.10 Memoryless ablation

Define VG-CLoRA-NoMem:

$$
M=\varnothing,\qquad R_t=\varnothing,\qquad \lambda_{\mathrm{rep}}=0.
$$

All other components stay unchanged.

## 4. Unified Algorithm

```text
Algorithm 1: VG-CLoRA (memory enabled when capacity C > 0)

Input:
  stream D = {x_t}_{t=1}^T
  frozen backbone W0
  student LoRA Delta_0^S
  teacher LoRA Delta_0^T = Delta_0^S
  verifier V_psi
  gate policy pi_g
  refine policy pi_r
  memory M <- empty with capacity C
  max refinement rounds J

for t = 1 ... T:
  # 1) Student forward
  y_t^S <- Generate(W0, Delta_t^S, x_t)
  u_t   <- Uncertainty(W0, Delta_t^S, x_t)
  s_t^S <- BaseVerify(x_t, y_t^S)

  # 2) Gate
  g_t <- pi_g(u_t, s_t^S)

  if g_t == 1:
    # 3) Retrieve support
    R_t <- Retrieve(M, x_t, y_t^S)   # empty if memory disabled

    # 4) Draft
    z_{t,0} <- TeacherDraft(W0, Delta_t^T, x_t, y_t^S, R_t)
    Z_t <- [z_{t,0}], Q_t <- [], D_t <- []

    # 5) Verify-refine loop
    for j = 0 ... J-1:
      (q_{t,j}, d_{t,j}) <- VerifyAndCritique(V_psi, x_t, y_t^S, z_{t,j})
      append q_{t,j} to Q_t
      append d_{t,j} to D_t

      if q_{t,j} >= tau_stop or j == J-1:
        break

      a_{t,j} <- pi_r(q_{t,j}, d_{t,j}, J-j-1)
      z_{t,j+1} <- Refine(W0, Delta_t^T, x_t, y_t^S, z_{t,j}, d_{t,j}, a_{t,j}, R_t)
      append z_{t,j+1} to Z_t

    # 6) Best correction
    j_t^* <- argmax_j Q_t[j]
    y_t^* <- Z_t[j_t^*]
    q_t^* <- Q_t[j_t^*]
    d_t^* <- D_t[j_t^*]

    # 7) Optional memory write
    if C > 0 and q_t^* >= tau_write
             and (q_t^* - s_t^S) >= delta_imp
             and Novel(Embed(x_t, y_t^S), M) >= tau_novel:
      m_t <- (Embed(x_t, y_t^S), x_t, y_t^S, y_t^*, d_t^*, q_t^*, t)
      M <- Write(M, m_t, capacity=C)

    # 8) Verifier loss
    L_t^V <- VerifierLoss(V_psi, Z_t, Q_t, j_t^*)

  else:
    R_t <- empty
    y_t^* <- None
    L_t^V <- 0

  # 9) Replay sample
  B_t <- SampleReplay(M)  # empty if C == 0 or M empty

  # 10) Distributions
  p_t^T <- TeacherDist(W0, Delta_t^T, x_t, y_t^S, R_t)
  p_t^S <- StudentDist(W0, Delta_t^S, x_t)

  # 11) Student loss
  L_t^S <- lambda_KD  * KL(p_t^T || p_t^S)
         + lambda_sup * g_t * CE(p_t^S, y_t^*)
         + lambda_rep * ReplayLoss(W0, Delta_t^S, B_t)
         + lambda_anc * sum_l ||Delta_{l,t}^S - sg(Delta_{l,t}^T)||_F^2

  # 12) Update student and verifier
  Delta_{t+1}^S <- OptimStep(Delta_t^S, grad L_t^S)
  psi           <- OptimStep(psi, grad L_t^V)

  # 13) EMA teacher
  Delta_{t+1}^T <- mu * Delta_t^T + (1 - mu) * Delta_{t+1}^S

  # 14) Optional memory maintenance
  if C > 0 and t mod T_M == 0:
    M <- PruneLowestUtility(M)

return Delta_T^S, Delta_T^T, V_psi, M
```

## 5. Experimental Design

### 5.1 Main setting

Start with sequential task/skill continual learning before fully task-free open-world streaming.

Two task families:

1. Tool-verifiable tasks (math, code, symbolic reasoning, constrained QA)
2. Judgeable open-ended tasks (instruction following, explanation generation)

### 5.2 Baselines

- Sequential LoRA fine-tuning
- Sequential LoRA + naive replay
- O-LoRA
- CoLoR
- InfLoRA
- CL-LoRA style shared/task-specific adapters
- SD-LoRA
- SDFT with LoRA adaptation
- VG-CLoRA-NoMem
- Compute-matched always-refine without gate

### 5.3 Metrics

Continual-learning metrics:

- Average accuracy after each task
- Final average accuracy
- Forgetting
- Backward transfer
- Forward transfer
- Area under learning curve

Verifier metrics:

- Correction precision and recall
- AUROC (accepted vs rejected corrections)
- Calibration error

Memory metrics:

- Write precision
- Replay utility
- Retrieval hit quality
- Occupancy and churn

Efficiency metrics:

- Extra teacher passes per example
- Average refinement rounds
- Token or wall-clock overhead

### 5.4 Key ablations

1. NoMem (no replay, no retrieval)
2. NoGate (always refine)
3. NoVerify (refine without verifier scoring)
4. NoAnchor (remove LoRA anchor)
5. Hard-only (remove KL)
6. Soft-only (remove hard target)
7. Exact-only vs learned-only verifier
8. Memory size sweep
9. Refinement budget sweep ($J$)
10. Budget-matched compute baselines

### 5.5 Hypotheses

$$
H_1: \text{VG-CLoRA outperforms NoMem on final average accuracy and forgetting.}
$$

$$
H_2: \text{Memory gain increases with verifier precision.}
$$

$$
H_3: \text{Gain is larger on exact-check tasks than open-ended tasks.}
$$

$$
H_4: \text{Sparse gated refinement is more compute-efficient than always-refine.}
$$

$$
H_5: \text{Verified replay outperforms naive replay at fixed memory size.}
$$

## 6. Intended Results Narrative

1. Main result: VG-CLoRA improves final performance and forgetting versus strong CL-LoRA baselines.
2. Mechanism result: verifier improves correction precision and blocks low-quality targets.
3. Memory result: verified replay adds gains beyond verifier-only correction.
4. Compute result: gate provides better quality/compute tradeoff than always-refine.
5. Case studies: failures where naive self-correction would reinforce errors but verifier blocks updates.

## 7. Claims and Boundaries

Reasonable claims:

- Verification improves online supervision quality.
- Verifier-gated replay improves continual LoRA stability.
- Teacher support improves over time via EMA tracking plus trusted replay.

Avoid strong claims unless strongly supported:

- Universal self-improvement across domains
- Verifier superiority without exact-check subsets
- Task-free continual learning as primary validated setting
- Strong theoretical guarantees without dedicated analysis

## References

[1] O-LoRA (OpenReview): https://openreview.net/forum?id=L7ZBpZZ8Va  
[2] SDFT project page: https://self-distillation.github.io/SDFT
