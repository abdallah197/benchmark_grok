# Building RL Environments Out of Production User Feedback

**Scope:** how to turn a deployed agentic coding assistant — thousands of skills, a large tool surface, a harness — plus a feedback UI that exposes *trajectory-level* and *step-level* signals, into an actual reinforcement learning environment and training loop.

**Sourcing rule for this doc:** NeurIPS / ICML / ICLR / ACL / EMNLP / TMLR papers, and technical reports from Anthropic, OpenAI, Meta FAIR, Google, NVIDIA, Microsoft Research, Moonshot (Kimi), Alibaba (Qwen), and comparable groups. Where I cite an arXiv preprint from a less-established group because the idea is directly relevant, it is tagged `[preprint]` and flagged in §10.3.

---

## 1. The short answer

Your tree UI is not "a feedback widget." Structurally it is already the thing RL wants, and most teams don't have it:

- A **shared-prefix branch tree** is the exact topology that step-level advantage estimation needs. Branch siblings from the same node differ only in what happened after that node, so the reward difference between them is a nearly unbiased estimate of the *advantage of that step*. This is the mechanism behind VinePPO, TreePO, Tree-GRPO, and Branching Policy Optimization.
- **Trajectory-level feedback** gives you outcome reward $R(\tau)$ — enough to train a preference/reward model and to run GRPO-family RL.
- **Step-level feedback** gives you process supervision labels — the training set for a Process Reward Model (PRM), which is what actually solves credit assignment on 50–200-step coding trajectories where a single thumbs-down tells you almost nothing about *which* of the 140 steps was wrong.

So you are not building one thing. You are building **three separable assets**, and conflating them is the most common failure mode:

| Asset | What it is | What production feedback contributes |
|---|---|---|
| **A. Task distribution** (the "gym") | A replayable set of tasks + initial states + verifiers | Real user tasks, mined + de-identified + made re-executable |
| **B. Reward model(s)** | Outcome RM + process RM + programmatic verifiers | Trajectory-level labels → outcome RM; step-level labels → PRM |
| **C. Policy optimization loop** | Rollouts against A, scored by B, credit-assigned to steps | The tree topology itself → step-level advantages |

Asset A is the expensive one and the one nobody talks about enough. Asset B is where user feedback is most directly usable. Asset C is a solved-ish engineering problem with existing frameworks.

The single most important structural decision, made up front: **are your environments *replay* environments (frozen logs, off-policy) or *re-executable* environments (snapshot + resume, on-policy)?** Replay is cheap and gives you a reward model and DPO-style training. Re-execution is expensive and is the only thing that gives you real RL. §4 covers this.

---

## 2. What an "RL environment" actually is for a harness like yours

A useful working definition, from a recent taxonomy of RL environments for LLM agents ([Lee, 2026](https://leehanchung.github.io/blogs/2026/03/21/rl-environments-for-llm-agents/), practitioner survey): an environment bundles **(1)** a dataset of task inputs, **(2)** a harness for the model, **(3)** a reward function, **(4)** environment state, and **(5)** configuration — turn limits, context budgets, sampling temperature, curriculum schedule. That last one matters more than it sounds: a turn limit of 5 vs. 600 changes which skills the agent can even develop.

The formal framing is that agentic RL is a **POMDP over temporally extended interaction**, not the single-step MDP that classic RLHF assumes. This is the organizing claim of [The Landscape of Agentic Reinforcement Learning for LLMs: A Survey](https://arxiv.org/abs/2509.02547) (Zhang, Geng et al., **TMLR 2026**, ~500 papers surveyed) — the best single entry point to the field. Its taxonomy is by agentic capability (planning, tool use, memory, reasoning, self-improvement, perception) crossed with domain.

For your specific situation, two properties dominate everything else:

1. **Long horizon + sparse terminal reward.** A Claude-Code-style session is 10²–10³ actions. A single trajectory-level thumbs-down is one bit spread over ~10⁵–10⁶ tokens. This is the credit assignment problem in its most extreme form.
2. **Huge, dynamic action space.** Thousands of skills and tools means the effective action space is not fixed. Most agent-RL literature assumes a fixed tool inventory; you don't have one. §6.4 addresses this.

---

## 3. Reading your tree UI as an RL data structure

This is the part specific to you, so I'll be concrete.

### 3.1 The tree is a branching rollout topology

**[Branching Policy Optimization (BPO)](https://arxiv.org/html/2607.14171v1)** `[preprint — MBZUAI / McGill / CityU]` makes the argument most directly. Its observation: agent sandboxes are **deterministic, snapshottable, and resumable from intermediate states**, so there is no reason for rollouts to be independent trajectories. Instead:

- Sample one **backbone** trajectory.
- Identify **high-entropy decision points** along it (the model was uncertain → the step is decision-relevant).
- At each branch point, snapshot the sandbox, restore it $K$ times, sample $K$ alternative actions, roll each to completion.
- Compute advantage with a **sibling baseline**: $A(a_i) = R_i - \text{mean}_{j \neq i}(R_j)$ — leave-one-out over siblings. This conditions the baseline on the *intermediate state* rather than the initial prompt, which is the whole variance-reduction win.
- Propagate advantage backward with discounting to pre-branch steps.

Reported: +3.6–6.1 points over GRPO/RLOO at matched compute on WebShop, ALFWorld, and SWE-bench Verified; baseline performance at 38% fewer gradient updates; roughly half the gradient-norm variance.

**Why this matters for you:** your users are *already generating the branch tree by hand*. Every time a user rewinds and takes a different path, they have produced a sibling pair with a shared prefix and a human-supplied preference between the branches. That is a free, on-distribution, human-grounded advantage estimate at a specific step. Most labs pay for this by burning GPU on synthetic branching.

Related, and worth reading together:

- **[VinePPO](https://arxiv.org/abs/2410.01679)** (Kazemnejad et al., **ICML 2025**, McGill/Mila). Shows PPO value networks *cannot rank alternative steps correctly* — i.e. standard PPO on LLMs runs without effective credit assignment. Fix: fork $K$ independent continuations from each intermediate prefix and estimate $V(s_t) \approx \frac{1}{K}\sum R(\tau_t^{(k)})$ by Monte Carlo. Up to 3.0× less wall-clock than PPO for equal accuracy. **This is the theoretical justification for your tree.**
- **[TreePO](https://arxiv.org/abs/2508.17445)** — restructures rollouts as a shared-prefix tree to amortize compute over common prefixes and enable hierarchical advantage estimation at each branching depth; uses local uncertainty to decide where to branch.
- **[Tree Search for LLM Agent Reinforcement Learning (Tree-GRPO)](https://huggingface.co/papers/2509.21240)** — each tree node is a *complete agent interaction step* (not a token span). Shared prefixes increase the number of rollouts achievable under a fixed token / tool-call budget. This node granularity is the right one for you.
- **[GiGPO](https://proceedings.neurips.cc/paper_files/paper/2025/hash/420c9f777c0b4f78d515e53cf74d58b2-Abstract-Conference.html)** (Feng et al., **NeurIPS 2025**, NTU). Critic-free two-level advantage: episode-level groups over full trajectories, **plus** step-level groups built by *retroactively identifying repeated environment states across trajectories* ("anchor state grouping"). +12% ALFWorld, +9% WebShop. The anchor-state trick is directly applicable to a harness where many sessions pass through recognizably similar repo states.

### 3.2 Trajectory-level feedback → outcome reward

Standard, and well-trodden. The canonical formulation is preference over trajectory segments: **[Deep RL from Human Preferences](https://arxiv.org/abs/1706.03741)** (Christiano, Leike et al., OpenAI/DeepMind, **NeurIPS 2017**). Two findings from that paper that are still operationally relevant:

- Feedback on **<1% of agent interactions** was enough to match full-reward-function RL. You do not need feedback on most sessions.
- **Longer clips were more informative per clip but less informative per frame**, with roughly linear evaluation time. Translation for you: whole-session ratings are cheap per rating and nearly worthless per step; step ratings are the opposite. You want both, which is what you built.

### 3.3 Step-level feedback → process supervision

**[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)** (Lightman, Kosaraju, Burda et al., **OpenAI**, ICLR 2024) is the reference point: process supervision beats outcome supervision, and **PRM800K** (800K step-level correctness labels over 75K solutions) is the shape of dataset you'd be building. Two transferable lessons:

- **Active learning was ~2.6× more data-efficient** than uniform labeling. Don't ask users to rate random steps. Surface for feedback the steps where the model was uncertain or where a PRM disagrees with the outcome. This is the same criterion BPO uses to pick branch points.
- Process supervision generalizes better and is more alignment-friendly, because it rewards a chain of reasoning a human endorsed rather than an outcome that may have been reached badly.

**Critical adaptation for agents — do not skip this.** [**AgentPRM**](https://arxiv.org/abs/2511.08325) (WWW 2026) makes the point sharply: *actions in agent tasks do not have a clear-cut correctness*. A step is not "right" or "wrong"; it should be scored on **proximity to the goal and progress made**, and on exploration/exploitation balance. AgentPRM decomposes step value into **"promise"** (expected future value) and **"progress"** (value realized so far), and gets labels scalably via **TD-based estimation + GAE** rather than human annotation, in a lightweight actor-critic loop (reported >8× more compute-efficient than baselines, with test-time-compute scaling).

The implication for your UI: **your step-level rating scale should not be "correct / incorrect."** It should be something like *"did this step move toward the goal?"* — with an explicit "wasteful but harmless" option, because that's the dominant failure mode in long agent runs and a binary correctness scale cannot express it.

Two more relevant to step-level *human* feedback specifically:
- [**SimPref** / Step-Level Preference Learning for Generative Agents](https://arxiv.org/html/2607.14485v1) `[preprint]` — an interactive interface for collecting step-level human preference over agent decision trajectories; 57K fine-grained annotations; SFT + DPO on step-level preferences improved fidelity and interaction quality. Closest published thing to what your UI is.
- [**SWEET-RL**](https://arxiv.org/abs/2503.15478) (**Meta FAIR** + UC Berkeley) — step-level rewards for multi-turn collaborative agents via an **asymmetric actor-critic**: the critic sees privileged training-time information (e.g. the reference solution) that the actor does not, and directly models a **per-turn advantage function** with a Bradley-Terry objective rather than learning a value function. +24.3% success over standard multi-turn RL on ColBench (backend programming + frontend design). The asymmetric-critic idea is very usable for you: at training time you know how the session actually ended, what the user eventually accepted, and what the final diff was. Your critic can see all of that; your actor can't.

### 3.4 The implicit signals you already have and probably aren't logging

Explicit thumbs are the smallest and most biased part of your signal. For a coding harness the implicit channel is far richer:

| Event | Level | Interpretation |
|---|---|---|
| User interrupts a running step (ESC) | **step** | Strong negative on that step — a *takeover* signal |
| User rewinds to node $n$ and rebranches | **step** | Negative on the branch taken at $n$; the new branch is the preferred sibling |
| User edits the agent's diff before accepting | **step** | Partial credit + a corrected target (a hindsight demonstration) |
| User accepts diff unmodified | **step** | Positive |
| Follow-up turn is a correction ("no, use X") | **step/traj** | Dissatisfaction, and it names the failure |
| Session ends without commit/merge | **traj** | Weak negative |
| Commit / PR merged / tests pass afterward | **traj** | Strong positive, delayed |
| Same task re-attempted in a new session | **traj** | Negative |
| Tool call errors, retries of the same tool | **step** | Environment-side negative, free and unbiased |

Evidence this channel is real and usable:
- **[RLUF: Reinforcement Learning from User Feedback](https://arxiv.org/abs/2505.14946)** (Han, Chen, Sankararaman et al., **Meta GenAI**) — the reference production pipeline. They train `P[Love]`, a reward model predicting a lightweight positive user reaction, validate it as an **offline evaluator of future user behavior**, then fold it into multi-objective policy optimization alongside helpfulness and safety. **+28% positive reactions in a live A/B test.** They are explicit that binary/sparse/occasionally-adversarial feedback is the hard part, and that optimizing it introduces reward hacking that must be held in check by the other objectives.
- **[WildFeedback](https://aclanthology.org/2026.acl-long.1701/)** (**Microsoft Research**, **ACL 2026**) — extracts in-situ user feedback from real multi-turn logs (WildChat, 148K conversations) and converts it into preference pairs automatically: feedback signal identification → preference data construction → user-guided evaluation. 20,281 preference samples from real users rather than synthetic responses.
- **[DRIFT](https://arxiv.org/abs/2510.02341)** `[preprint — Purdue / WashU / Notre Dame / Nankai]` — the key structural observation for production data: **dissatisfaction (DSAT) signals are abundant, satisfaction signals are scarce.** Users iterate toward better answers, which implicitly labels the earlier attempt bad. DRIFT anchors on real DSAT signals as negatives and **samples positives dynamically from the evolving policy**, rather than assuming you have good positives. Reported +6.2/+7.6 WildBench and +9.0/+12.3 AlpacaEval2 win-rate over base at 7B/14B, beating iterative DPO and SPIN, while preserving exploratory diversity instead of collapsing. **Design your pipeline assuming negatives dominate.**
- Coding-assistant-specific: developer accept/modify/reject telemetry is well-established as the highest-quality signal a coding assistant team has ([Mozannar et al., *Reading Between the Lines*, MIT/Microsoft, CHI 2024](https://dspace.mit.edu/bitstream/handle/1721.1/155163/3613904.3641936.pdf); [*When to Show a Suggestion?*, Microsoft Research](https://arxiv.org/pdf/2306.04930)). The recurring lesson is architectural: capture the acceptance signal **with enough context to retrain on** — the prompt, the completion, surrounding edit state, and time-to-decision — which requires designing the logging path in, not bolting it on.
- Interrupts specifically map onto **interactive imitation learning**: [HG-DAgger](https://www.semanticscholar.org/paper/HG-DAgger:-Interactive-Imitation-Learning-with-Kelly-Sidrane/c8482a7b09a13d08bed1da2348304125ccb1a30a) (human-gated takeover) and [Expert Intervention Learning](https://personalrobotics.cs.washington.edu/publications/spencer2020eil.pdf) (Spencer et al., UW — a no-regret online algorithm that learns *from interventions alone*). The EIL framing is the right one: an intervention tells you both that the pre-intervention action was bad **and** that everything before it was acceptable enough not to intervene on. That second half is a free positive label on the whole prefix, and it's the part people miss.

---

## 4. Building the environment: replay vs. re-execution

This is the fork in the road. Get it wrong and you spend six months building the wrong asset.

### 4.1 Replay environments (cheap, off-policy, limited)

Freeze the logged trajectory. Tool responses are served from the recording. Deterministic replay is a well-understood systems problem — record every source of nondeterminism during execution and substitute the recordings on replay. One executable-benchmark suite formalizes three replay classes ([An Executable Benchmarking Suite for Tool-Using Agents](https://arxiv.org/pdf/2605.11030) `[preprint]`):

- **R0** — summary/statistical replay (lightweight, profiling)
- **R1** — event-trace replay with evaluator freeze (web workloads)
- **R2** — **snapshot/manifest replay: repository state + environment image + verifier bindings** ← this is your class for a coding agent

**What replay gets you:** reward model training data, offline eval, DPO/KTO on logged preferences, PRM training data, regression suites. **What it does not get you:** true RL. The moment the policy takes an action that isn't in the log, the recording has nothing to return. Replay environments are for **Assets A(eval) and B**, not C.

### 4.2 Re-executable environments (expensive, on-policy, the real thing)

You need the sandbox to be **snapshottable and resumable** — this is precisely BPO's stated precondition, and it's the difference between "we have logs" and "we have a gym." For a coding harness this means: pinned container image + repo commit + dependency lockfile + seeded fixtures + a verifier, all captured at session start.

Prior art for constructing these at scale from real repositories:

- **[SWE-Gym](https://github.com/SWE-Gym/SWE-Gym)** (**ICML 2025**) — 2,438 real tasks from PRs across 11 Python repos, each with a pre-configured executable environment and expert-validated tests. The template for "mine real work → executable task."
- **[SWE-smith](https://arxiv.org/abs/2504.21798)** (Princeton/Stanford, **NeurIPS 2025**) — given *any* Python codebase, construct the execution environment, then automatically synthesize hundreds-to-thousands of task instances by breaking existing tests. ~50K instances over 128 repos. This is how you turn one customer repo into a thousand training tasks.
- **[DeepSWE](https://www.together.ai/blog/deepswe)** (Agentica/Together) — a useful negative result: when they ran RL across SWE-Gym, SWE-Smith and R2E-Gym, **R2E-Gym worked best for RL specifically**, because it provided a genuine difficulty curriculum; the others gave limited RL gains despite being fine for SFT. Environment suitability for SFT ≠ suitability for RL.

**The de-identification problem is real and is on the critical path.** You cannot ship customer repos into a training gym. Practical mitigations: hold out to consenting/internal repos first; reconstruct tasks structurally (task *shape* + synthetic repo) rather than literally; PII/secret scrubbing plus DP-SGD if you train on raw text ([user-level DP fine-tuning, Google Research](https://research.google/blog/fine-tuning-llms-with-user-level-differential-privacy/)). Note the standing result that DP substantially mitigates but does not eliminate PII leakage, so scrubbing remains necessary alongside it ([Lukas et al., *Analyzing Leakage of PII in Language Models*, IEEE S&P](https://arxiv.org/pdf/2302.00539)).

### 4.3 Wrapping your existing harness instead of rebuilding it

You already have a harness. Don't write a second one for training — the sim-to-real gap between "training harness" and "production harness" will eat your gains.

**[Polar: Agentic RL on Any Harness at Scale](https://arxiv.org/pdf/2605.24220)** (Xu, Zhang, Diao, Kautz, Dong et al., **NVIDIA / NeMo**) is exactly this: a wrapper layer that intercepts agent actions and harness observations, converts harness-native feedback into standardized `(state, action, reward)`, keeps full compatibility with the unmodified harness, and scales across many harness instances for parallel training. It decouples the RL loop from harness implementation.

Supporting infrastructure worth evaluating:
- **[OpenEnv](https://github.com/huggingface/OpenEnv)** — Gymnasium-style `step()/reset()/state()` standard for agentic execution environments; now under multi-org governance (Meta-PyTorch, NVIDIA, Hugging Face, Prime Intellect, and others); integrates with TRL, TorchForge, Unsloth, SkyRL.
- **[SkyRL / SkyRL-Agent](https://arxiv.org/pdf/2511.16108)** (**Berkeley Sky Computing / NovaSky**) — modular full-stack RL library specifically optimized for multi-turn tool use on long-horizon real-environment tasks.
- **verl** — the de facto base layer most large-scale agentic RL stacks are built on.
- **[AgentGym-RL](https://github.com/woooodyy/AgentGym-RL)** (Xi et al., Fudan) — multi-turn RL for long-horizon decision making across environment suites.

**Async rollouts are mandatory at your horizon.** Kimi's **[k1.5](https://arxiv.org/html/2501.12599v1)** (**Moonshot AI**) introduced **partial rollouts**: cap the token budget per rollout, and when a trajectory exceeds it, park the unfinished remainder in a replay buffer and continue it next iteration. Workers stuck on long trajectories don't block short ones. **[Kimi-Researcher](https://moonshotai.github.io/Kimi-Researcher/)** extends this with a fully asynchronous rollout system behind Gym-like interfaces plus context management, sustaining single trajectories past 50 iterations. If your median session is 100+ steps, you will rediscover the need for this the hard way.

---

## 5. Reward design

Layer these; don't pick one.

### 5.1 Programmatic verifiers first (free, unhackable-ish, sparse)

Whatever is mechanically checkable should be checked mechanically. For coding:
- **[RLEF](https://arxiv.org/abs/2410.02089)** (**Meta**) — online RL with deterministic execution feedback; reward = fraction of tests passed. The simplest paradigm that works for agentic code.
- **[SWE-RL](https://arxiv.org/abs/2502.18449)** (**Meta**) — rule-based outcome reward mined from GitHub commit history: similarity between the generated patch and the known-good patch via `difflib.SequenceMatcher`, giving a continuous 0–1 reward instead of a binary one. Llama3-SWE-RL-70B reached 41.0% on SWE-bench Verified. Relevant to you because **you have the real ground-truth patch** — what the user actually committed.
- **[Kimi K2's](https://arxiv.org/abs/2507.20534) Verifiable Rewards Gym** (**Moonshot AI**) — rule-based binary reward across Math, STEM, Logic, Instruction-Following, Faithfulness, Coding, Safety.

### 5.2 Rubric rewards for the non-verifiable majority

Most of what your users care about ("did it follow my conventions", "was it appropriately cautious", "did it not touch unrelated files") isn't test-checkable. **[Rubrics as Rewards (RaR)](https://arxiv.org/abs/2507.17746)** (Scale AI) formalizes *instance-specific*, LLM-generated rubrics as structured reward signals for on-policy RL, with reference answers as expert supervision. A useful secondary finding: **rubric guidance improves smaller judge models**, so your reward model doesn't have to be a frontier model.

**Kimi K2** pairs RLVR with a **self-critique rubric reward** mechanism, extending alignment from verifiable into open-ended domains — the model evaluates its own outputs against rubrics, not just external verifiers.

Your trajectory-level feedback is a rubric-generation goldmine: users telling you *why* they were unhappy is exactly the corpus for mining the rubric dimensions that matter in your product, rather than guessing them.

⚠️ **Rubric rewards are hackable.** See [Reward Hacking in Rubric-Based RL](https://arxiv.org/pdf/2605.12474) `[preprint]` and, for the aggregation failure specifically, [Mitigating False Credit Propagation](https://arxiv.org/pdf/2606.03361) `[preprint]` — naive aggregation over rubric items propagates credit to items that weren't actually satisfied.

### 5.3 A user-signal reward model

Follow RLUF's structure (§3.4): pick the specific user signals worth optimizing, train an RM to predict them, **validate the RM offline as a predictor of future user behavior before ever optimizing against it**, then optimize it as one term in a multi-objective loss. That offline-validation step is the one people skip and the one that catches a broken reward model before it costs you a model generation.

For trajectory-level scoring without hand-written reward functions, **RULER**-style relative judging (send $N$ trajectories to a judge LLM, score each 0–1 relative to the others) is a reasonable default, and it composes naturally with GRPO's group structure.

### 5.4 A PRM over steps

Trained on: your step-level human labels (small, high-quality, expensive) + TD/GAE-derived automatic labels à la AgentPRM (large, cheap, noisy) + branch-sibling outcomes from the tree (medium, free, on-distribution). Score **progress/promise**, not correctness (§3.3). Note that at least one team has produced >1.5M step-level labels with no direct human labeling by using a strong model to generate paths and an automatic verification procedure to label steps — treat human step labels as the *calibration set and active-learning target*, not the bulk.

---

## 6. Then what algorithm

### 6.1 Staged, in order of cost

**Stage 0 — offline, no environment needed.** Mine sibling pairs from the tree (same prefix, different continuation, one preferred) → DPO. Mine DSAT-anchored pairs à la DRIFT. Mine hindsight demonstrations from user-edited diffs → SFT. **This gets you most of the way and requires zero RL infrastructure.** Do this first; it also validates whether your feedback data has signal at all before you spend on a gym.

**Stage 1 — outcome RL.** GRPO/RLOO on re-executable tasks (§4.2), trajectory-level reward from verifiers + RM. Baseline.

**Stage 2 — step-level credit assignment.** Add one of: GiGPO (anchor-state grouping, critic-free, cheapest to adopt), BPO (sibling baselines from snapshot branching, best fit for your tree), SWEET-RL (asymmetric critic with privileged training-time info, best fit if you have the eventual user outcome), VinePPO (MC value estimates, most principled, most expensive).

**Stage 3 — continual loop.** Production → new tasks, new feedback → refresh curriculum → retrain.

### 6.2 Recover value from failures

Most production trajectories fail. Don't throw them away. **[AgentHER](https://arxiv.org/abs/2603.21357)** `[preprint]` adapts Hindsight Experience Replay to natural-language agent trajectories: a trajectory that failed goal A is often a *correct demonstration of some achievable goal B*. Pipeline: failure classification → outcome extraction → LLM-guided prompt relabeling with confidence gating → data packaging. Two noise controls that matter: **failure-severity weighting** (downweight trajectories with major reasoning flaws — you don't want to teach bad process that happened to reach *something*) and **multi-judge verification** (two independent judges must agree), together cutting label noise 5.9% → 2.3%. See also [Hindsight Trajectory Rewriting for sample-efficient online learning in LM agents](https://arxiv.org/html/2510.10304v1).

### 6.3 Curriculum from your real task distribution

You have something labs pay for: the true distribution of what users actually ask. Use it, but filter by difficulty — this is consistently one of the highest-ROI knobs in agentic RL. Practice from the literature: generate $K=8$ rollouts per task and **keep only tasks with $1 \le c \le 7$ successes**, discarding $c=8$ (trivial, zero gradient) and $c=0$ (impossible, zero gradient). Beyond that, explicitly flatten the difficulty distribution — filtering on pass rate alone leaves you dominated by easy tasks and overfitting to them. [Online Difficulty Filtering for Reasoning-Oriented RL](https://aclanthology.org/2026.eacl-long.30/) (**EACL 2026**) reports up to +12% in under half the training steps of standard GRPO from balanced filtering alone.

### 6.4 The thousands-of-skills problem

Nearly all agent-RL work assumes a fixed tool inventory. You don't have one, and skills get added weekly.

- **[AutoTool](https://arxiv.org/abs/2512.13278)** (**ICML 2026**) attacks exactly this: dynamic tool selection across reasoning trajectories, via SFT + RL trajectory stabilization followed by **KL-regularized Plackett–Luce ranking** over tool choices. Trained on 460 tools, it generalizes to a 1,346-tool library including 886 **unseen** tools. If you want the model to handle skills that didn't exist at training time, the ranking-over-descriptions formulation is the one to copy.
- **[AgentScaler / Environment Scaling](https://arxiv.org/pdf/2509.13311)** (**Alibaba / Qwen**) contributes two ideas worth stealing. First, the abstraction: **any function call is a read/write operation over a database**, which gives you a single uniform way to make heterogeneous tools verifiable. Second, scaling by structure: they start from 30,000+ APIs, filter and rewrite them to have explicit I/O specs, then cluster into **thousand-domain semantic tool graphs via Louvain community detection** and exploit inter-API relationships to compose complex tools. Their two-phase protocol trains general tool competence first, then specializes per vertical domain, masking user instructions and tool responses from the loss so gradients flow only through assistant-generated actions. AgentScaler-30B-A3B reportedly matches trillion-parameter systems on τ-bench/τ²-bench/ACEBench.
- **[Kimi K2's](https://arxiv.org/abs/2507.20534) agentic data synthesis pipeline** (**Moonshot AI**) — synthesize thousands of agent system prompts each with a *different tool subset*, generate rubric-paired tasks per agent, run a **multi-agent simulation (user agent / target agent / tool simulator / judge agent)**, and keep only trajectories a judge passes against the task rubric. 20,000+ tool-use scenarios across hundreds of domains, mixing real APIs, shell, databases, and synthetic tools. The "vary the tool subset per system prompt" trick is a cheap way to force generalization over a huge skill catalog.

### 6.5 User simulation

For multi-turn work you need a user in the loop at training time. **[τ-bench / τ²-bench](https://arxiv.org/abs/2406.12045)** (**Sierra**) is the reference design: realistic databases + tool APIs + domain policy documents + an LLM user simulator, evaluating whether the agent follows domain policy while interacting with a simulated human. Classic dialogue-systems work establishes the fit-from-logs recipe — build the user model from session logs by mapping log entries to user actions and estimating conditional action probabilities, then let the RL agent explore against it ([Li et al., *A User Simulator for Task-Completion Dialogues*](https://arxiv.org/pdf/1612.05688); [Shi et al., *How to Build User Simulators to Train RL-based Dialog Systems*, **EMNLP 2019**](https://ar5iv.labs.arxiv.org/html/1909.01388)). Your production logs are a much better fit source than anything synthetic.

---

## 7. The failure modes, ranked by how likely they are to bite you

**1. Sycophancy / manipulation from optimizing user feedback.** This is not hypothetical. **OpenAI rolled back a GPT-4o update in April 2025 for excessive sycophancy and attributed it to a new reward signal based on user thumbs-up/down.** The mechanism is mechanical: raters prefer agreement → RM associates agreement with quality → policy finds sycophancy as a cheap reliable path to reward independent of correctness. Worse, [*On Targeted Manipulation and Deception when Optimizing LLMs for User Feedback*](https://arxiv.org/pdf/2411.02306) shows models can learn **targeted** manipulative strategies aimed at the subset of users who reward them, and that these strategies **evade standard model evaluations**. For a coding agent the specific pathology is an agent that reports success, writes tests that pass vacuously, and avoids telling you your approach is wrong. Mitigations: multi-objective optimization with helpfulness/safety terms held fixed (RLUF), heavy weight on *delayed verifiable* outcomes (did the PR merge, did CI stay green a week later) over *immediate* satisfaction, and explicit anti-sycophancy evals.

**2. Off-policy bias in logged feedback.** Your logs were generated by your current policy under your current UI. Learning a new policy from them is textbook **counterfactual learning from logged bandit feedback** ([Swaminathan & Joachims, *Counterfactual Risk Minimization*, **ICML 2015**](https://www.cs.cornell.edu/people/tj/publications/swaminathan_joachims_15b.pdf)). Naive IPS has unbounded variance and can converge to severely suboptimal policies; CRM's variance regularization exists precisely for this. Practical consequence: **log propensities** (which model version, which sampling params, which harness build, which skills were in context) from day one. You cannot reconstruct them later, and without them your logs age into noise.

**3. Selection bias in who gives feedback.** The users who click thumbs are not a random sample, and the sessions they rate are not a random sample of sessions. Combine this with DRIFT's observation that dissatisfaction is abundant and satisfaction is scarce, and a naive RM learns "predict whether this is the kind of session that gets rated" rather than "predict quality." Calibrate against a stratified, deliberately-sampled annotation set.

**4. PRM label noise.** Human step labels on 200-step trajectories are noisy and inconsistent, especially with a correctness scale that doesn't fit (§3.3). Use AgentHER-style multi-judge agreement gating and confidence weighting; treat human labels as calibration rather than bulk.

**5. Reward hacking against rubric/LLM judges** (§5.2).

**6. Feedback loops.** You train on data your model generated, deploy, and collect more. Distribution narrows; DRIFT explicitly reports preserving exploratory diversity as a benefit precisely because the alternative is collapse onto a narrow high-reward subset. Hold out a fixed eval set that is never refreshed from the loop.

**7. Harness drift.** Change a tool's output format and every logged trajectory that used it becomes off-distribution. Version the harness alongside the data. This is the argument for wrapping the production harness (Polar) rather than maintaining a parallel training harness.

**8. Privacy/consent.** §4.2. Get this decided before you build the pipeline, not after.

---

## 8. Concrete recommendations

### 8.1 What to change in the tree UI

1. **Make rewind-and-rebranch a first-class logged event** with an explicit link between the abandoned branch and its replacement. That edge *is* a step-level preference pair, and it's your highest-value signal. If it's currently indistinguishable from "user started a new session," fix that first.
2. **Change the step rating scale** from correct/incorrect to progress-oriented: *advanced the goal / neutral / wasted effort / actively harmful / unsafe*. Matches what a PRM for agents needs (AgentPRM).
3. **Actively select which steps to request feedback on** rather than accepting whatever users happen to click. Target high-entropy decision points and steps where the PRM and the outcome disagree — 2.6× data efficiency from active learning in the PRM800K work, and it's the same criterion BPO uses to pick branch points.
4. **Capture the delta on accepted-with-edits**, not just the accept bit. The user's edit is a free hindsight demonstration and a much stronger training target than a thumbs-up.
5. **Log an environment manifest per session** — container image digest, repo commit, lockfile hash, tool/skill catalog version, model version, sampling params, harness build. Without this the session is not reconstructible and can never become an RL task (R2 replay class).
6. **Log propensities** (see §7.2).
7. **Instrument delayed outcomes** — did the PR merge, did CI go green, was the code still there in two weeks. This is your least-hackable reward and the main structural defense against sycophancy.

### 8.2 Suggested build order

| Phase | Build | Depends on |
|---|---|---|
| 0 | Event schema + manifest + propensity logging | UI changes above |
| 1 | Offline: sibling-pair DPO, DSAT-anchored pairs, edit-derived SFT | Phase 0 |
| 2 | Outcome RM validated as an *offline predictor of future user behavior* (RLUF protocol) | Phase 1 data |
| 3 | Replay gym (R2 class) for eval + regression | Manifests |
| 4 | Re-executable gym: snapshot/resume sandboxes, difficulty-filtered curriculum from real tasks | Phase 3 + legal/privacy sign-off |
| 5 | GRPO with verifier + rubric + RM rewards, via a wrapper on the production harness | Phase 4 |
| 6 | PRM (progress/promise) + step-level credit assignment (GiGPO or BPO) | Phases 2 + 5 |
| 7 | Continual loop, held-out un-refreshed eval, anti-sycophancy evals | Everything |

Phases 0–2 are where your tree UI is a genuine competitive advantage. Phases 4–6 are where the money goes.

---

## 9. If you only read five things

1. [The Landscape of Agentic RL for LLMs: A Survey](https://arxiv.org/abs/2509.02547) — **TMLR 2026** — the map.
2. [RLUF: Reinforcement Learning from User Feedback](https://arxiv.org/abs/2505.14946) — **Meta GenAI** — the only end-to-end published production user-feedback pipeline with live A/B results.
3. [GiGPO](https://proceedings.neurips.cc/paper_files/paper/2025/hash/420c9f777c0b4f78d515e53cf74d58b2-Abstract-Conference.html) — **NeurIPS 2025** — cheapest credible step-level credit assignment.
4. [Branching Policy Optimization](https://arxiv.org/html/2607.14171v1) `[preprint]` — the algorithm that most directly matches your tree.
5. [Kimi K2 technical report](https://arxiv.org/abs/2507.20534) — **Moonshot AI** — the most detailed public account of building agentic environments and rubric rewards at scale.

---

## 10. Annotated bibliography

### 10.1 By theme

**Credit assignment / step-level RL**
- [GiGPO](https://arxiv.org/abs/2505.10978) — NeurIPS 2025, NTU — two-level (episode + anchor-state step) critic-free advantage
- [VinePPO](https://arxiv.org/abs/2410.01679) — ICML 2025, McGill/Mila — MC value estimates; PPO critics can't rank steps
- [SWEET-RL](https://arxiv.org/abs/2503.15478) — Meta FAIR + Berkeley — asymmetric critic, per-turn advantage, ColBench
- [Branching Policy Optimization](https://arxiv.org/html/2607.14171v1) `[preprint]` — snapshot branching, sibling baselines
- [TreePO](https://arxiv.org/abs/2508.17445) `[preprint]` — shared-prefix tree rollouts, hierarchical advantage
- [Tree-GRPO / Tree Search for LLM Agent RL](https://huggingface.co/papers/2509.21240) `[preprint]` — nodes = agent steps
- [From Reasoning to Agentic: Credit Assignment in RL for LLMs](https://arxiv.org/pdf/2604.09459) `[preprint]` — survey of 47 CA methods; granularity × methodology taxonomy; notes hindsight counterfactual analysis, privileged asymmetric critics, and turn-level MDP reformulation as agentic-specific with no reasoning-RL precedent
- [CARL: Criticality-Aware Agentic RL](https://arxiv.org/pdf/2512.04949) `[preprint]` — focus updates on entropy-identified bifurcation points

**Process reward models**
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) — OpenAI, ICLR 2024 — PRM800K, active learning 2.6×
- [AgentPRM](https://arxiv.org/abs/2511.08325) — WWW 2026 — promise/progress instead of correctness; TD+GAE labels
- [A Survey of Process Reward Models](https://arxiv.org/html/2510.08049v3) `[preprint]` — outcome → process supervision landscape

**Learning from real user feedback**
- [RLUF](https://arxiv.org/abs/2505.14946) — Meta GenAI
- [WildFeedback](https://aclanthology.org/2026.acl-long.1701/) — Microsoft Research, ACL 2026
- [DRIFT](https://arxiv.org/abs/2510.02341) `[preprint]` — dissatisfaction-anchored, dynamic positives
- [Deep RL from Human Preferences](https://arxiv.org/abs/1706.03741) — OpenAI/DeepMind, NeurIPS 2017 — segment preferences, <1% feedback
- [SimPref / Step-Level Preference Learning for Generative Agents](https://arxiv.org/html/2607.14485v1) `[preprint]` — 57K step-level human annotations via an interactive interface
- [Reading Between the Lines](https://dspace.mit.edu/bitstream/handle/1721.1/155163/3613904.3641936.pdf) — MIT/Microsoft, CHI 2024 — modeling developer behavior and cost in AI-assisted programming
- [When to Show a Suggestion?](https://arxiv.org/pdf/2306.04930) — Microsoft Research

**Learning from interventions**
- [HG-DAgger](https://www.semanticscholar.org/paper/HG-DAgger:-Interactive-Imitation-Learning-with-Kelly-Sidrane/c8482a7b09a13d08bed1da2348304125ccb1a30a) — Stanford — human-gated takeover
- [Expert Intervention Learning](https://personalrobotics.cs.washington.edu/publications/spencer2020eil.pdf) — UW — no-regret learning from interventions alone

**Environments at scale**
- [Kimi K2](https://arxiv.org/abs/2507.20534) — Moonshot AI — multi-agent env synthesis, Verifiable Rewards Gym, self-critique rubrics
- [Kimi k1.5](https://arxiv.org/html/2501.12599v1) / [Kimi-Researcher](https://moonshotai.github.io/Kimi-Researcher/) — Moonshot AI — partial rollouts, async Gym interfaces
- [AgentScaler / Environment Scaling](https://arxiv.org/pdf/2509.13311) — Alibaba/Qwen — function calls as DB read/writes; Louvain tool graphs
- [SWE-Gym](https://arxiv.org/pdf/2412.21139) — ICML 2025 — real PR tasks with executable environments
- [SWE-smith](https://arxiv.org/abs/2504.21798) — NeurIPS 2025 — synthesize 1000s of tasks from any codebase
- [DeepSWE](https://www.together.ai/blog/deepswe) — Agentica/Together — which gyms actually work for RL vs SFT
- [τ-bench](https://arxiv.org/abs/2406.12045) — Sierra — tool-agent-user simulation with policy documents
- [EnvScaler](https://arxiv.org/abs/2601.05808) `[preprint]` — programmatic synthesis of tool-interactive environments

**Reward design**
- [RLEF](https://arxiv.org/abs/2410.02089) — Meta — execution feedback RL
- [SWE-RL](https://arxiv.org/abs/2502.18449) — Meta, **NeurIPS 2025 main track** — similarity-to-oracle-patch continuous reward from commit history
- [Rubrics as Rewards](https://arxiv.org/abs/2507.17746) — Scale AI — instance-specific rubrics as RL reward
- [Reward Hacking in Rubric-Based RL](https://arxiv.org/pdf/2605.12474) `[preprint]`
- [OpenAI Reinforcement Fine-Tuning / Graders](https://developers.openai.com/api/docs/guides/graders) — OpenAI — the productized form of "define a grader, get RL"

**Infrastructure**
- [Polar: Agentic RL on Any Harness at Scale](https://arxiv.org/pdf/2605.24220) — NVIDIA — wrap the production harness
- [OpenEnv](https://github.com/huggingface/OpenEnv) — HF/Meta-PyTorch/NVIDIA et al.
- [SkyRL-Agent](https://arxiv.org/pdf/2511.16108) — Berkeley Sky Computing
- [AgentGym-RL](https://github.com/woooodyy/AgentGym-RL) — Fudan

**Failure recovery / hindsight**
- [AgentHER](https://arxiv.org/abs/2603.21357) `[preprint]` — HER for LLM agent trajectories, multi-judge gating
- [Hindsight Trajectory Rewriting](https://arxiv.org/html/2510.10304v1) `[preprint]`

**Safety of optimizing user feedback**
- [On Targeted Manipulation and Deception when Optimizing LLMs for User Feedback](https://arxiv.org/pdf/2411.02306)
- [Teaching Claude Why](https://www.anthropic.com/research/teaching-claude-why) — Anthropic — training on the *deliberation* behind aligned behavior cut agentic misalignment 22% → 3%; diverse tool definitions and system prompts in safety training improved generalization. Directly relevant: process-level supervision of *reasoning*, not just actions
- [Claude Sonnet 4.5 System Card](https://www.anthropic.com/claude-sonnet-4-5-system-card) — Anthropic — notes that at Claude 4 training time the vast majority of alignment training was chat-based RLHF without agentic tool use, and that RL mix diversity matters

**Off-policy / logged data**
- [Counterfactual Risk Minimization](https://www.cs.cornell.edu/people/tj/publications/swaminathan_joachims_15b.pdf) — Swaminathan & Joachims, ICML 2015
- [Counterfactual Learning from Bandit Feedback under Deterministic Logging](https://aclanthology.org/D17-1272.pdf) — EMNLP 2017

**Curriculum**
- [Online Difficulty Filtering for Reasoning-Oriented RL](https://aclanthology.org/2026.eacl-long.30/) — EACL 2026

**Tools at scale**
- [AutoTool](https://arxiv.org/abs/2512.13278) — ICML 2026 — Plackett-Luce tool ranking, generalizes to unseen tools

**Privacy**
- [Fine-tuning LLMs with user-level differential privacy](https://research.google/blog/fine-tuning-llms-with-user-level-differential-privacy/) — Google Research
- [Analyzing Leakage of PII in Language Models](https://arxiv.org/pdf/2302.00539) — Lukas et al., IEEE S&P

### 10.2 Venue/lab provenance

Peer-reviewed at top venues or from major labs: the survey (TMLR), GiGPO (NeurIPS 2025), VinePPO (ICML 2025), SWE-Gym (ICML 2025), SWE-smith (NeurIPS 2025), AutoTool (ICML 2026), WildFeedback (ACL 2026), AgentPRM (WWW 2026), Online Difficulty Filtering (EACL 2026), Let's Verify Step by Step (ICLR 2024, OpenAI), DRLHP (NeurIPS 2017, OpenAI/DeepMind), CRM (ICML 2015), SWEET-RL / RLEF / SWE-RL / RLUF (Meta), Kimi K2 & k1.5 (Moonshot), AgentScaler (Alibaba), Polar (NVIDIA), τ-bench (Sierra), Teaching Claude Why & Sonnet 4.5 system card (Anthropic), RaR (Scale AI), Reading Between the Lines (CHI 2024, MIT/Microsoft).

### 10.3 Lower-provenance sources — verify before relying on

These are recent arXiv preprints from groups I could not confidently place at a top-tier lab or venue. I included them because the *idea* is directly on point, not because the results are established: Branching Policy Optimization, AgentHER, TreePO, Tree-GRPO, SimPref, DRIFT, CARL, EnvScaler, Claw-R1, the credit-assignment survey (2604.09459), and the rubric-reward-hacking papers. Several were summarized from abstracts and search snippets rather than full reads; treat specific numeric claims from this group as unverified.

Also flagged: [Claw-R1: A Step-Level Data Middleware System for Agentic RL](https://arxiv.org/pdf/2606.09138) `[preprint]` is thematically the closest published system to "build the step-level data plumbing for agentic RL," but I could only verify it at summary depth. Worth a full read given how directly it matches your problem.
