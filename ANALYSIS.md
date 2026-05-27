# ANALYSIS.md — Project FORGE training run

> Detailed commentary on a single 100-iteration training run.
> Every number below comes from `logs/training.jsonl` for the run
> that produced the checkpoints in `checkpoints/`.

## Executive summary

Project FORGE trained for **100 iterations** of self-play + supervised
training on Connect Four, generating **7,500 self-play games** in
**~7.9 hours** of wall time on a single RTX 5090 Mobile GPU. The final
network beats a uniform-random opponent **100%** of the time and a
one-step look-ahead heuristic **89%** of the time (peaking at 96%
between iterations 30 and 50). Policy loss fell from 1.64 to 0.87,
value loss from 0.43 to 0.32, and policy entropy from 1.20 to 0.64
nats. The win-rate curve against the heuristic — the only opponent that
forces real defensive play — is the clearest evidence that the network
learned strategy, not just pattern matching.

---

## 1. The network learned what looks like strategy

![Win rates over training](analysis_plots/03_win_rates.png)

Three different opponents tell three different stories. The agent
saturates **vs random** almost immediately — it crosses 98% by
iteration 5 and reaches 100% by iteration 20. Random opponents are
a sanity check, not a benchmark; a network that fails this isn't
learning Connect Four.

The meaningful curve is **vs the one-step heuristic**, which always
plays the move that maximizes the number of in-a-row pieces. It
defends and exploits trivial threats, so beating it requires planning
beyond the next move. The agent climbed from **70% at iter 5** —
already non-trivial — to a peak of **96% between iter 30 and iter 50**,
then settled into a stable **88-92%** band for the rest of the run. The
flattening doesn't indicate the network stopped learning; it shows the
benchmark saturated. Beyond ~90%, what's left to beat is the heuristic's
occasional lucky branch.

The dashed amber **vs previous version** curve bounces around 0.5,
which is exactly the AlphaZero pattern. Each saved network is a small
increment over the one before; a 50% win rate against the immediate
predecessor means the new network is roughly as strong, which is what
"steady incremental improvement" looks like up close. This is a noisy
internal signal — not a strength measure.

The takeaway: random saturates fast, heuristic climbs and plateaus,
self-comparison bounces. That's the textbook AlphaZero shape and it
showed up here.

---

## 2. Loss curves tell a story

![Policy loss](analysis_plots/01_policy_loss.png)
![Value loss](analysis_plots/02_value_loss.png)

**Policy loss** is the cross-entropy between the network's first-pass
move probabilities and the visit distribution that MCTS converged on
after 300 simulations. It started at **1.64 nats** — the network's
opening guess was barely better than uniform over seven columns
(log(7) ≈ 1.95) — and finished at **0.87 nats**, with the EMA showing
a clean decay shape. By the end of training, the network's instant
intuition closely matches what 300 simulations of deeper search would
conclude. That's the AlphaZero "policy distillation" loop working.

**Value loss** is the MSE between the network's outcome prediction and
the actual game result. It dropped from **0.43 to 0.32**, which is a
much smaller relative move than the policy head. The interesting feature
is the **small bump around iter 20-30**, peaking at ~0.378 before
recovering. This is **non-stationary regression**: the value head is
trying to predict the outcome of self-play games, but the games it has
to predict are produced by the network it is part of. As the policy
improves, the games become harder and less predictable — early
self-play ends in short blunders that are easy to call, mature self-play
ends in long defensive grinds that aren't. The value head temporarily
falls behind the moving target, then catches up once the policy
plateaus. The same effect shows up in DeepMind's AlphaGo Zero paper,
where they noted that value-head accuracy is fundamentally bounded by
the difficulty of the games the current policy generates.

I did not anticipate seeing this bump as clearly as I did. Watching it
appear was the moment the loss plots stopped being "tutorial output"
and started being a real ML signal.

---

## 3. Game length as an emergent signal

![Mean game length](analysis_plots/04_game_length.png)

Mean game length climbed from **24.3 plies at iteration 1** to a stable
**~34 plies by iteration 60**, peaking briefly at 36.7. Connect Four's
maximum possible game length is 42 (board fills completely), so the
final agent is playing close to full-board games on average.

Game length is interpretable. Early in training, both sides drop pieces
in mostly the same column (the network's initial center bias is strong
but unrefined) and one side blunders into a 3-in-a-row by accident.
Games end fast because someone walks into a trap. Late in training,
both sides recognize and block elementary threats, so the only way
games end is by building genuinely multi-step combinations — which take
longer to set up and longer to execute.

This connects to a broader observation: **the network learns not to
lose before it learns to win.** Defensive competence shows up in the
game-length curve before offensive sophistication shows up in the
heuristic win-rate curve.

---

## 4. Policy entropy: watching the network form opinions

![Policy entropy](analysis_plots/05_policy_entropy.png)

Policy entropy is the Shannon entropy of the move distribution averaged
over positions seen during self-play. Maximum entropy is **log(7) ≈ 1.95
nats** — a perfectly uniform policy that picks among all seven columns
equally. It started at **1.20 nats** (already biased away from uniform
because of the random initialization combined with masked illegal
moves) and fell steadily to **0.64 nats** by the end.

Lower entropy means higher confidence: the network commits more weight
to its preferred move and less to alternatives. This is what learning
looks like — uncertainty being replaced by opinions. It is also where
**Dirichlet noise** earns its keep. AlphaZero injects Dirichlet noise
(α = 0.3 here) into the policy at the root of MCTS during self-play
specifically to prevent premature entropy collapse: without it, the
network would stop trying alternative lines and lock into a narrow
strategy too early. The smooth entropy decay rather than a sudden
collapse to near-zero is partly the optimizer doing its job and partly
that noise term doing its job.

---

## 5. Same position, different networks

![Test position evolution](analysis_plots/06_test_position_evolution.png)

The same six-move test position — center column stacked three high,
both sides involved — was evaluated by the network at iterations 1, 25,
50, 75, and 100. The evolution is striking.

At **iter 1**, the policy is diffuse: 28% on column 6, 17% each on
columns 2 and 3, and a value estimate of **−0.71** — the network thinks
it's almost certainly losing, and has no strong preference about what
to do. This is essentially noise.

At **iter 25**, something has changed sharply. The argmax has moved to
**column 3 (the center)** with **40% probability**, and the value
estimate has flipped to **+0.27** — the network now thinks it's
winning. It has noticed center control.

By **iter 50**, the preference shifts again — to **column 6 with 79%
confidence** — and from iter 75 onward the network commits 65-75% of
its policy mass to column 6 with a positive but more cautious value
estimate. Whether that final preference is *correct* I cannot prove
without a solver, and the shift between iter 25 and iter 50 is worth
flagging honestly: the network changed its mind about this position
mid-training. That kind of preference flip is expected during
self-play training — the agent is its own opponent and its own teacher,
and what looks like a strong move at one strength level can look
different at another.

The qualitative result is what matters: **the network went from "no
opinion" to "strong opinion" on the same position, with intermediate
states that look like a player gradually working out what the position
is about.**

---

## 6. Connections to broader machine learning

The dynamics above scale. Loss curves that drop fast then plateau,
slowly-improving evaluation metrics, a value head that lags its policy
counterpart, entropy that decreases over training — none of this is
specific to AlphaZero or to Connect Four. The same qualitative shapes
appear in supervised classifiers, in language model fine-tuning, in
imitation learning. Working through a small project where you can
watch every part of the curve makes those patterns easier to recognize
later in much larger systems.

A few honest caveats about scope. **Self-play works here because
Connect Four is a perfect-information, symmetric, two-player game.**
The "the agent improves against itself" loop doesn't translate
unmodified to single-player problems, asymmetric games, or
imperfect-information games like poker — DeepMind needed different
machinery (counterfactual regret minimization, opponent modeling) to
make analogous progress in those domains. Project FORGE also benefits
from the **bias-variance tradeoff being on easy mode**: a 301K-parameter
network is small, but Connect Four's state space is small enough that
high bias is the right call. Scaling either side breaks the simplicity.

---

## 7. Limitations and honest caveats

A short list of what this experiment is not.

- **Not a strength benchmark against optimal play.** Connect Four is
  solved; John Tromp's solver gives optimal moves from any position.
  I did not wire FORGE up against it. The 89% vs heuristic figure
  means the agent is meaningfully strong against a defendable
  opponent, not that it is near-optimal.
- **Not parallelized.** Self-play is serial (75 games per iteration on
  one GPU). DeepMind's published AlphaZero ran on 5,000 TPUs. Any
  comparison to those results would be fundamentally unfair.
- **Not bit-reproducible.** Same seed reproduces similar curves but
  not identical numbers because some CUDA kernels are non-deterministic.
  The qualitative shape of the run is stable; the precise values drift.
- **Single training run.** Every claim above comes from one run.
  Variance between runs is a real thing I have not measured here.

Acknowledging these doesn't weaken the project — it makes the claims
above mean what they say.
