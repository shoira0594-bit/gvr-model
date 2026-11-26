"""Reproduces every number, table and figure of Sect. 5 of

  Sh. Khudoyberdieva, "Modelling and Cost-Optimal Iteration Control of an
  Intelligent Generate-Verify-Refine System for AI-Assisted Development of
  Program Modules" (HMMOCS-2027, LNNS).

Usage:  python run_all.py            (Python 3.9+, NumPy, Matplotlib)
Output: results/summary.txt, results/table1.csv, results/table2_real_tasks.csv,
        results/real_tasks_all.csv, results/fig2.png, results/fig2.pdf
"""
import ast
import copy
import csv
import os
import time

import numpy as np

from tasks import TASKS

SEED = 2026
OUT = 'results'
LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------------------
# Closed forms, Eqs. (1)-(6)
# ---------------------------------------------------------------------------
def p_seq(p1, gamma, K):
    """Geometric feedback model, Eq. (1)."""
    return [1 - (1 - p1) * gamma ** j for j in range(K)]


def measures(ps, alpha):
    """P_acc, E[N], rho and P_acc*rho for success probabilities ps, Eqs. (2)-(4)."""
    S, EN, Pacc, D = 1.0, 0.0, 0.0, 0.0
    for p in ps:
        a = p + (1 - p) * alpha
        d = (1 - p) * alpha
        EN += S
        Pacc += a * S
        D += d * S
        S *= 1 - a
    rho = D / Pacc if Pacc > 0 else 0.0
    return Pacc, EN, rho, D


def meas(p1, alpha, gamma, K):
    return measures(p_seq(p1, gamma, K), alpha)


def cost(Pacc, EN, D, cGV, cH, cE, cD):
    """Expected cost per task, Eq. (5) (D = P_acc * rho)."""
    return cGV * EN + cH * Pacc + cE * (1 - Pacc) + cD * D


def cost_curve(p1, alpha, gamma, Kmax, c):
    return np.array([cost(*np.take(meas(p1, alpha, gamma, K), [0, 1, 3]), *c)
                     for K in range(1, Kmax + 1)])


# ---------------------------------------------------------------------------
# 5.1  Exactness of the closed forms (Monte Carlo simulation of Algorithm 1)
# ---------------------------------------------------------------------------
def simulate(p1, alpha, gamma, K, n, rng):
    ps = p_seq(p1, gamma, K)
    active = np.ones(n, bool)
    attempts = np.zeros(n)
    acc = np.zeros(n, bool)
    bad = np.zeros(n, bool)
    for j in range(K):
        idx = np.flatnonzero(active)
        attempts[idx] += 1
        correct = rng.random(idx.size) < ps[j]
        accept = correct | (rng.random(idx.size) < alpha)
        acc[idx[accept]] = True
        bad[idx[accept & ~correct]] = True
        active[idx[accept]] = False
    Pacc = acc.mean()
    return Pacc, attempts.mean(), bad.sum() / max(acc.sum(), 1)


def exactness(rng):
    say('== 5.1 Exactness of the closed forms (10^6 runs per setting, K = 5) ==')
    rows, dev = [], 0.0
    for p1 in (0.288, 0.5, 0.8):
        for alpha in (0.05, 0.20):
            for gamma in (1.0, 0.7):
                Pacc, EN, rho, _ = meas(p1, alpha, gamma, 5)
                sP, sE, sR = simulate(p1, alpha, gamma, 5, 10**6, rng)
                dev = max(dev, abs(sP - Pacc), abs(sR - rho), abs(sE - EN))
                rows.append([p1, alpha, gamma, Pacc, EN, rho, Pacc * (1 - rho), sP, sE, sR])
    say(f'largest absolute deviation (P_acc, E[N], rho): {dev:.4f}')
    with open(f'{OUT}/table1.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['p1', 'alpha', 'gamma', 'P_acc', 'E[N]', 'rho', 'P_corr', 'sim_P_acc', 'sim_E[N]', 'sim_rho'])
        for r in rows:
            w.writerow([f'{v:.3f}' if i > 2 else v for i, v in enumerate(r)])
    say('Table 1 (p1, alpha, gamma, P_acc, E[N], rho, P_corr):')
    for r in rows:
        say('  %.3f %.2f %.1f | %.3f %.2f %.3f %.3f' % tuple(r[:7]))
    return dev


# ---------------------------------------------------------------------------
# 5.1  Randomised checks of Props. 1-3 and of mixtures (Prop. 4)
# ---------------------------------------------------------------------------
def random_costs(rng):
    cGV = rng.uniform(0, 2)
    cH = rng.uniform(0, 10)
    cE = cH + rng.uniform(0, 50)
    cD = rng.uniform(0, 200)
    return cGV, cH, cE, cD


def randomised_checks(rng, n=20000):
    say('== 5.1 Randomised checks (20,000 parameter sets each) ==')
    # Prop. 1
    worst = 0.0
    for _ in range(n):
        p, a, K = rng.uniform(0.01, 1), rng.uniform(0.001, 1), int(rng.integers(1, 21))
        rho = meas(p, a, 1.0, K)[2]
        worst = max(worst, abs(rho - (1 - p) * a / (p + (1 - p) * a)))
    say(f'Prop. 1: largest deviation from (7) = {worst:.1e}')
    # Prop. 2
    viol2 = 0
    for _ in range(n):
        p1, a, g = rng.uniform(0.01, 0.99), rng.uniform(0.001, 0.999), rng.uniform(0.01, 0.999)
        r = [meas(p1, a, g, K)[2] for K in range(1, 21)]
        if any(r[k + 1] > r[k] + 1e-12 for k in range(19)) or any(x >= r[0] for x in r[1:]):
            viol2 += 1
    say(f'Prop. 2: violations = {viol2}')
    # Prop. 3 (homogeneous classes)
    viol3 = 0
    for _ in range(n):
        p1, a, g = rng.uniform(0.01, 0.99), rng.uniform(0.001, 0.999), rng.uniform(0.01, 1.0)
        Kmax = int(rng.integers(2, 21))
        C = cost_curve(p1, a, g, Kmax, random_costs(rng))
        if C.min() < min(C[0], C[-1]) - 1e-9:
            viol3 += 1
    say(f'Prop. 3: violations = {viol3}')
    # two-class mixtures, gamma = 1
    interior = 0
    for _ in range(n):
        w = rng.uniform(0, 1)
        ps, als = rng.uniform(0.01, 0.99, 2), rng.uniform(0.001, 0.999, 2)
        Kmax = int(rng.integers(2, 21))
        c = random_costs(rng)
        C = w * cost_curve(ps[0], als[0], 1.0, Kmax, c) + (1 - w) * cost_curve(ps[1], als[1], 1.0, Kmax, c)
        if C.min() < min(C[0], C[-1]) - 1e-9:
            interior += 1
    say(f'two-class mixtures: strict interior optimum in {100 * interior / n:.1f}% of cases')
    return worst, viol2, viol3, interior / n


# ---------------------------------------------------------------------------
# 5.1 / 5.4  Two-type population of Stroebl et al.
# ---------------------------------------------------------------------------
W2, P2, A2 = (0.58, 0.42), (0.87, 0.13), 0.25


def utility(p, VFP, K):
    """+1 per true positive, VFP per false positive, 0 for abstention; K = 0 allowed."""
    if K == 0:
        return 0.0
    Pacc, _, _, D = meas(p, A2, 1.0, K)
    return (Pacc - D) + VFP * D


def two_type(Kmax=30):
    say('== Two-type population of Stroebl et al. (prior 0.58/0.42, p 0.87/0.13, alpha 0.25) ==')
    res = {}
    for VFP in (-0.7, -1.0, -2.0):
        Ks = range(0, Kmax + 1)
        Umix = [W2[0] * utility(P2[0], VFP, K) + W2[1] * utility(P2[1], VFP, K) for K in Ks]
        Ueasy = [utility(P2[0], VFP, K) for K in Ks]
        Uhard = [utility(P2[1], VFP, K) for K in Ks]
        Kopt = int(np.argmax(Umix))
        per_class = W2[0] * max(Ueasy) + W2[1] * max(Uhard)
        say(f'V_FP = {VFP:4}: pooled optimum K = {Kopt} (utility {max(Umix):.3f}); '
            f'easy class best K = {int(np.argmax(np.round(Ueasy, 12)))} (utility flat at large K), '
            f'hard class best K = {int(np.argmax(Uhard))}; per-class utility {per_class:.3f} '
            f'(+{100 * (per_class / max(Umix) - 1):.0f}%)')
        res[VFP] = (Umix, Ueasy, Uhard)
    return res


# ---------------------------------------------------------------------------
# 5.2  Calibration on published HumanEval / HumanEval+ results (EvalPlus)
# ---------------------------------------------------------------------------
EVALPLUS = [('GPT-4', 0.884, 0.762), ('ChatGPT', 0.732, 0.634), ('WizardCoder-CL 34B', 0.732, 0.646),
            ('CodeLlama 34B', 0.518, 0.427), ('StarCoder 15B', 0.341, 0.293), ('CodeGen 16B', 0.329, 0.268)]


def calibration():
    say('== 5.2 Calibration (greedy pass@1 on HumanEval b and HumanEval+ q) ==')
    out = []
    for name, b, q in EVALPLUS:
        a_hat = (b - q) / (1 - q)
        rho_hat = (b - q) / b
        out.append((name, q, a_hat, rho_hat))
        say(f'  {name:20s} p1 = {q:.3f}  alpha = {a_hat:.3f}  rho = {rho_hat:.3f}')
    return out


# ---------------------------------------------------------------------------
# 5.4  Cost evaluation of iteration-control policies
# ---------------------------------------------------------------------------
def cost_section(cal):
    say('== 5.4 Cost of iteration-control policies (c_G + c_V = 1, c_H = 5, c_E = 30) ==')
    cGV, cH, cE = 1.0, 5.0, 30.0

    def threshold(p, a):
        A = p + (1 - p) * a
        return ((cE - cH) * A - cGV) / ((1 - p) * a)

    for name, p, a, _ in cal:
        say(f'  threshold c_D* for {name:20s}: {threshold(p, a):.0f}')
    say(f'  p1 = 0.288: c_D* = {threshold(0.288, 0.20):.0f} (alpha 0.20), {threshold(0.288, 0.05):.0f} (alpha 0.05)')


# ---------------------------------------------------------------------------
# 5.3  Real programming tasks with a fault-injection generator
# ---------------------------------------------------------------------------
CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.FloorDiv: ast.Div, ast.Div: ast.FloorDiv,
       ast.Mod: ast.FloorDiv, ast.Pow: ast.Mult, ast.Mult: ast.Add}
SWAP = {'max': 'min', 'min': 'max'}


class Mutator(ast.NodeTransformer):
    """Enumerates mutation sites (relational, arithmetic, integer constant, Boolean,
    min/max replacement) and applies the mutations whose site ids are in `active`."""

    def __init__(self, active=()):
        self.active, self.n, self.kinds = set(active), 0, []

    def _site(self, kind):
        k = self.n
        self.n += 1
        self.kinds.append(kind)
        return k in self.active

    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1 and type(node.ops[0]) in CMP and self._site('relational'):
            node.ops = [CMP[type(node.ops[0])]()]
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if type(node.op) in BIN and self._site('arithmetic'):
            node.op = BIN[type(node.op)]()
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            if self._site('Boolean'):
                return ast.copy_location(ast.Constant(not node.value), node)
        elif isinstance(node.value, int) and self._site('constant'):
            return ast.copy_location(ast.Constant(node.value + 1), node)
        return node

    def visit_Name(self, node):
        if node.id in SWAP and isinstance(node.ctx, ast.Load) and self._site('min/max'):
            return ast.copy_location(ast.Name(SWAP[node.id], ast.Load()), node)
        return node


class Task:
    def __init__(self, name, spec, rng):
        self.name, self.spec = name, spec
        self.tree = ast.parse(spec['SRC'])
        m = Mutator()
        m.visit(copy.deepcopy(self.tree))
        self.nsites, self.kinds = m.n, m.kinds
        ref = self.compile(())
        self.oracle = [(x, ref(*copy.deepcopy(x))) for x in spec['oracle_inputs'](rng)]
        self.suites = {'weak': spec['WEAK'], 'medium': spec['WEAK'] + spec['EXTRA']}
        self.cache = {}

    def compile(self, faults):
        t = Mutator(faults).visit(copy.deepcopy(self.tree))
        ast.fix_missing_locations(t)
        ns = {}
        exec(compile(t, '<mutant>', 'exec'), ns)
        return ns[self.spec['NAME']]

    @staticmethod
    def _ok(f, cases):
        for x, y in cases:
            try:
                if f(*copy.deepcopy(x)) != y:
                    return False
            except Exception:
                return False
        return True

    def evaluate(self, faults):
        """(passes weak suite, passes medium suite, correct w.r.t. the oracle)."""
        key = tuple(sorted(faults))
        if key not in self.cache:
            f = self.compile(key)
            self.cache[key] = (self._ok(f, self.suites['weak']), self._ok(f, self.suites['medium']),
                               self._ok(f, self.oracle))
        return self.cache[key]

    def alpha_mut(self, suite):
        """First-order mutation analysis: share of non-equivalent single mutants passing the suite."""
        si = 0 if suite == 'weak' else 1
        res = [self.evaluate((s,)) for s in range(self.nsites)]
        bad = [r for r in res if not r[2]]
        return sum(r[si] for r in bad) / len(bad) if bad else 0.0


def initial_faults(task, rng):
    if rng.random() < 0.3:
        return []
    k = min(int(rng.integers(1, 4)), task.nsites)
    return list(rng.choice(task.nsites, k, replace=False))


def run_sessions(task, suite, eta, n, K, rng):
    """Runs n sessions of Algorithm 1; returns a list of per-session attempt logs
    [(correct, accepted), ...]."""
    si = 0 if suite == 'weak' else 1
    logs = []
    for _ in range(n):
        faults, log = initial_faults(task, rng), []
        for _j in range(K):
            r = task.evaluate(faults)
            passed, correct = r[si], r[2]
            log.append((correct, passed))
            if passed:
                break
            if faults and rng.random() < eta:
                faults = list(faults)
                faults.pop(int(rng.integers(0, len(faults))))
            else:
                faults = initial_faults(task, rng)
        logs.append(log)
    return logs


def observed(logs):
    acc = [l for l in logs if l[-1][1]]
    bad = sum(1 for l in acc if not l[-1][0])
    Pacc = len(acc) / len(logs)
    EN = float(np.mean([len(l) for l in logs]))
    rho = bad / len(acc) if acc else 0.0
    return Pacc, EN, rho


def estimate(logs, K):
    """Pilot estimates p1, alpha and gamma (maximum likelihood on a grid)."""
    first = [l[0][0] for l in logs]
    p1 = float(np.mean(first))
    inc = [att for l in logs for att in l if not att[0]]
    alpha = sum(1 for att in inc if att[1]) / len(inc) if inc else 0.0
    later = [(j, att[0]) for l in logs for j, att in enumerate(l) if j > 0]
    gamma = 1.0
    if later and p1 < 1:
        grid = np.linspace(0.01, 1.0, 100)
        ll = []
        for g in grid:
            s = 0.0
            for j, c in later:
                pj = min(max(1 - (1 - p1) * g ** j, 1e-9), 1 - 1e-9)
                s += np.log(pj if c else 1 - pj)
            ll.append(s)
        gamma = float(grid[int(np.argmax(ll))])
    return p1, alpha, gamma


def real_tasks(rng, K=5, n_pilot=500, n_eval=20000):
    say('== 5.3 Real programming tasks (fault-injection generator, K = 5) ==')
    tasks = [Task(name, spec, rng) for name, spec in TASKS.items()]
    rows, errs = [], {'rho': [], 'Pacc': [], 'EN': []}
    pooled = {}
    for suite in ('weak', 'medium'):
        for eta in (0.0, 0.7):
            pilot_all, eval_all, pred = [], [], []
            for t in tasks:
                pilot = run_sessions(t, suite, eta, n_pilot, K, rng)
                ev = run_sessions(t, suite, eta, n_eval, K, rng)
                p1, a, g = estimate(pilot, K)
                g_fit = g
                Pp, Ep, Rp, _ = meas(p1, a, g, K)
                Po, Eo, Ro = observed(ev)
                errs['rho'].append(abs(Rp - Ro))
                errs['Pacc'].append(abs(Pp - Po))
                errs['EN'].append(abs(Ep - Eo))
                rows.append(dict(task=t.name, suite=suite, eta=eta, sites=t.nsites,
                                 alpha_mut=t.alpha_mut(suite), p1=p1, alpha=a, gamma_fit=g_fit,
                                 rho_obs=Ro, rho_pred=Rp, Pacc_obs=Po, Pacc_pred=Pp, EN_obs=Eo, EN_pred=Ep))
                pilot_all += pilot
                eval_all += ev
                pred.append((Pp, Rp))
            # pooled population: one class vs. class-wise mixture (Prop. 4)
            p1, a, g = estimate(pilot_all, K)
            rho_one = meas(p1, a, g, K)[2]
            rho_mix = sum(P * R for P, R in pred) / sum(P for P, _ in pred)
            rho_obs = observed(eval_all)[2]
            pooled[(suite, eta)] = (rho_obs, rho_one, rho_mix)
            say(f'pooled {suite:6s} eta={eta}: observed rho {rho_obs:.3f}, '
                f'one-class prediction {rho_one:.3f}, mixture prediction {rho_mix:.3f}')
    say(f'mean absolute error over {len(rows)} configurations: rho {np.mean(errs["rho"]):.3f} '
        f'(max {np.max(errs["rho"]):.3f}), P_acc {np.mean(errs["Pacc"]):.3f}, E[N] {np.mean(errs["EN"]):.3f}')
    g0 = [r['gamma_fit'] for r in rows if r['eta'] == 0.0]
    say(f'fitted gamma without feedback: {min(g0):.2f}-{max(g0):.2f}')
    d0 = [abs(r['rho_obs'] - (1 - r['p1']) * r['alpha'] / (r['p1'] + (1 - r['p1']) * r['alpha']))
          for r in rows if r['eta'] == 0.0]
    say(f'largest |rho_obs - (7)| without feedback: {max(d0):.3f}')
    over = [r for r in rows if r['alpha_mut'] > 0]
    say(f'alpha_mut > pilot alpha in {sum(r["alpha_mut"] > r["alpha"] for r in over)} of {len(over)} '
        f'configurations with surviving mutants')
    with open(f'{OUT}/real_tasks_all.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.3f}' if isinstance(v, float) else v) for k, v in r.items()})
    say('Table 2 (weak suite): task, sites, alpha_mut, alpha_hat, gamma_hat(eta=0.7), rho obs/pred eta=0, eta=0.7')
    with open(f'{OUT}/table2_real_tasks.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['task', 'sites', 'alpha_mut', 'alpha_hat', 'gamma_hat_eta0.7',
                    'rho_obs/pred_eta0', 'rho_obs/pred_eta0.7'])
        for t in tasks:
            r0 = next(r for r in rows if r['task'] == t.name and r['suite'] == 'weak' and r['eta'] == 0.0)
            r7 = next(r for r in rows if r['task'] == t.name and r['suite'] == 'weak' and r['eta'] == 0.7)
            line = [t.name, t.nsites, f"{r0['alpha_mut']:.3f}", f"{r0['alpha']:.3f}", f"{r7['gamma_fit']:.3f}",
                    f"{r0['rho_obs']:.3f} / {r0['rho_pred']:.3f}", f"{r7['rho_obs']:.3f} / {r7['rho_pred']:.3f}"]
            w.writerow(line)
            say('  ' + ' | '.join(str(v) for v in line))
    say('mutation sites per task: ' + ', '.join(f'{t.name} {t.nsites}' for t in tasks))
    return rows, pooled


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------
def figure2(cal, tt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.55))
    al = np.linspace(0, 0.55, 56)
    for p1, mk in ((0.288, 'o'), (0.5, 's'), (0.8, '^')):
        for g, ls in ((1.0, '-'), (0.7, '--')):
            ax[0].plot(al, [meas(p1, a, g, 5)[2] for a in al], ls, color='k', lw=0.9,
                       marker=mk, markevery=11, ms=3, label=f'$p_1$={p1}, $\\gamma$={g}')
    ax[0].plot([c[2] for c in cal], [c[3] for c in cal], 'x', color='k', ms=6, mew=1.2, label='LLMs (Sect. 5.2)')
    ax[0].set_xlabel(r'false-acceptance rate $\alpha$')
    ax[0].set_ylabel(r'residual defect rate $\rho$')
    ax[0].set_title(r'(a) homogeneous class, $K$ = 5')
    ax[0].legend(fontsize=6, frameon=False)
    Umix, Ueasy, Uhard = tt[-1.0]
    Ks = np.arange(len(Umix))
    ax[1].plot(Ks, Umix, '-', color='k', lw=1.4, label='mixture (optimum $K$=%d)' % int(np.argmax(Umix)))
    ax[1].plot(Ks, Ueasy, '--', color='k', lw=0.9, label='easy class')
    ax[1].plot(Ks, Uhard, ':', color='k', lw=0.9, label='hard class')
    ax[1].axvline(int(np.argmax(Umix)), color='0.6', lw=0.6)
    ax[1].set_xlabel('budget $K$')
    ax[1].set_ylabel(r'expected utility $-C(K)$')
    ax[1].set_title(r'(b) two-type population, $V_{FP} = -1$')
    ax[1].legend(fontsize=6, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig2.png', dpi=300)
    fig.savefig(f'{OUT}/fig2.pdf')


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    exactness(rng)
    randomised_checks(rng)
    tt = two_type()
    cal = calibration()
    cost_section(cal)
    real_tasks(rng)
    figure2(cal, tt)
    say(f'total run time: {time.time() - t0:.0f} s')
    with open(f'{OUT}/summary.txt', 'w') as f:
        f.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
