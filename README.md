# gvr-model

Code for the paper

> Sh. Khudoyberdieva. *Modelling and Cost-Optimal Iteration Control of an Intelligent
> Generate–Verify–Refine System for AI-Assisted Development of Program Modules.*
> HMMOCS-2027, Lecture Notes in Networks and Systems (Springer).

The model describes a hybrid intelligent system in which an LLM generator, an imperfect
verifier (false-acceptance rate α), feedback-driven refinement (feedback efficiency γ) and
a human expert interact through an iteration controller with budget K.

## Contents

| File | Purpose |
|---|---|
| `run_all.py` | Reproduces every number, table and figure of Sect. 5 of the paper |
| `tasks.py` | Seven reference modules, weak/medium test suites and oracles (Sect. 5.3) |
| `results/` | Output of `run_all.py` (summary, tables as CSV, Fig. 2) |

## Running

```bash
pip install -r requirements.txt
python run_all.py
```

Python 3.9+; fixed seed 2026; about 30 seconds on a laptop.
All console output is also written to `results/summary.txt`.

## What is reproduced

* Sect. 5.1 – exactness of the closed forms (Monte Carlo simulation of Algorithm 1),
  Table 1, randomised checks of Props. 1–3 and of two-class mixtures, the two-type
  population of Stroebl et al.
* Sect. 5.2 – parameters estimated from published HumanEval/HumanEval+ pass@1 values.
* Sect. 5.3 – real programming tasks with a fault-injection (mutation) generator, Table 2.
* Sect. 5.4 – cost thresholds c_D* and the gain of per-class budgets.
* Fig. 2 – `results/fig2.png`, `results/fig2.pdf`.

## License

MIT
