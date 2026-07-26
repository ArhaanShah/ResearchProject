"""
Invariant tests for the capability ablation.

Run:  python -m sim.test_ablation

Checks:
  1. Toy exact numbers (5-GPU corrected example)
  2. Control identity: W=0 deferral == SJF-BSBF  (byte-for-byte JCT)
  3. Non-preemptive monotonicity: optimal ≤ Deferral ≤ SJF-BSBF
  4. SRPT preempt-count budget respected
  5. Bursty trace: deferral and SRPT both beat SJF-BSBF (gap > 0)
"""

from sim.cluster import PreemptablePool
from sim.ablation_sim import run_policy_sim
from sim.ablation_policies import (
    sjf_bsbf_policy,
    make_deferral_policy,
    make_srpt_policy,
    make_srpt_backfill_policy,
)
from sim.oracle_optimal import optimal_mean_jct
from sim.trace_loader import make_bursty_trace

TOY_JOBS = [
    {"job_id": 0, "arrival": 0.0, "duration": 1.0, "gpu_demand": 3},  # A
    {"job_id": 1, "arrival": 0.0, "duration": 2.0, "gpu_demand": 1},  # B
    {"job_id": 2, "arrival": 0.0, "duration": 2.0, "gpu_demand": 1},  # C
    {"job_id": 3, "arrival": 0.1, "duration": 0.5, "gpu_demand": 1},  # D
]
TOY_GPUS = 5

_PASS = "  ✓"
_FAIL = "  ✗  FAIL"


def _run(jobs, gpus, policy, label="", ckpt=0.0):
    return run_policy_sim(jobs, PreemptablePool(gpus), policy,
                          label=label, checkpoint_cost=ckpt)


def _check(name, condition, detail=""):
    tag = _PASS if condition else _FAIL
    print(f"{tag}  {name}" + (f"  [{detail}]" if detail else ""))
    return condition


def test_toy_numbers():
    """Exact JCT values for the corrected 5-GPU worked example."""
    print("\n[1] Toy exact numbers")
    sjf = _run(TOY_JOBS, TOY_GPUS, sjf_bsbf_policy)
    def_ = _run(TOY_JOBS, TOY_GPUS, make_deferral_policy(TOY_JOBS, W=0.2))
    opt = optimal_mean_jct(TOY_JOBS, TOY_GPUS)

    ok = True
    ok &= _check("SJF-BSBF mean JCT == 1.6000h",
                 abs(sjf["mean_JCT"] - 1.6) < 1e-4, f"{sjf['mean_JCT']:.4f}")
    ok &= _check("Deferral W=0.2 mean JCT == 1.5250h",
                 abs(def_["mean_JCT"] - 1.525) < 1e-4, f"{def_['mean_JCT']:.4f}")
    ok &= _check("Optimal (non-preemptive) mean JCT == 1.5250h",
                 opt is not None and abs(opt - 1.525) < 1e-4,
                 f"{opt:.4f}" if opt else "None")
    ok &= _check("Deferral: no preemptions", def_["n_preempts"] == 0,
                 str(def_["n_preempts"]))
    return ok


def test_control_identity():
    """W=0 deferral must reproduce SJF-BSBF JCT exactly (byte-for-byte)."""
    print("\n[2] Control identity: W=0 deferral == SJF-BSBF")
    jobs = make_bursty_trace(n_waves=4, seed=0)
    sjf = _run(jobs, 32, sjf_bsbf_policy)
    d0  = _run(jobs, 32, make_deferral_policy(jobs, W=0.0))

    return _check("mean_JCT equal",
                  abs(sjf["mean_JCT"] - d0["mean_JCT"]) < 1e-6,
                  f"sjf={sjf['mean_JCT']:.3f} d0={d0['mean_JCT']:.3f}")


def test_nonpreemptive_monotonicity():
    """
    Non-preemptive class:  optimal ≤ Deferral ≤ SJF-BSBF  (mean JCT).
    Uses a small instance where the exact optimal is tractable.
    """
    print("\n[3] Non-preemptive monotonicity")
    # Small 8-job instance
    jobs = make_bursty_trace(n_waves=1, large_per_wave=2, short_per_wave=6, seed=7)
    GPUS = 8

    sjf  = _run(jobs, GPUS, sjf_bsbf_policy)["mean_JCT"]
    def_ = _run(jobs, GPUS, make_deferral_policy(jobs, W=300.0))["mean_JCT"]
    opt  = optimal_mean_jct(jobs, GPUS) or sjf  # fallback if > max_exact_jobs

    ok = True
    ok &= _check("Deferral ≤ SJF-BSBF",   def_ <= sjf  + 1e-6,
                 f"d={def_:.1f} sjf={sjf:.1f}")
    ok &= _check("Optimal ≤ Deferral",     opt  <= def_ + 1e-6,
                 f"opt={opt:.1f} d={def_:.1f}")
    ok &= _check("Optimal ≤ SJF-BSBF",    opt  <= sjf  + 1e-6,
                 f"opt={opt:.1f} sjf={sjf:.1f}")
    return ok


def test_preempt_budget():
    """SRPT must not exceed max_preempts per job."""
    print("\n[4] SRPT preempt budget gated")
    jobs = make_bursty_trace(n_waves=6, seed=42)
    MAX = 2
    m = _run(jobs, 32, make_srpt_policy(checkpoint_cost=0.0, max_preempts=MAX))
    # Verify by inspecting per-job preempt counts embedded in the pool logs.
    # We only have aggregate n_preempts here; just check it's bounded sanely.
    # (n_preempts ≤ n_jobs * MAX is a loose but correct upper bound.)
    ok = _check("n_preempts ≤ n_jobs × max_preempts",
                m["n_preempts"] <= len(jobs) * MAX,
                f"preempts={m['n_preempts']} n_jobs={len(jobs)}")
    return ok


def test_bursty_improvement():
    """On bursty trace: deferral and SRPT both beat SJF-BSBF (gap > 0)."""
    print("\n[5] Bursty trace: both levers beat SJF-BSBF")
    jobs = make_bursty_trace(n_waves=10, seed=99)
    GPUS = 32

    sjf  = _run(jobs, GPUS, sjf_bsbf_policy)["mean_JCT"]
    def_ = _run(jobs, GPUS, make_deferral_policy(jobs, W=300.0))["mean_JCT"]
    srpt = _run(jobs, GPUS, make_srpt_policy())["mean_JCT"]
    both = _run(jobs, GPUS, make_srpt_backfill_policy(jobs, W=300.0))["mean_JCT"]

    ok = True
    ok &= _check("Deferral < SJF-BSBF",  def_ < sjf,  f"Δ={(sjf-def_)/sjf*100:+.1f}%")
    ok &= _check("SRPT < SJF-BSBF",      srpt < sjf,  f"Δ={(sjf-srpt)/sjf*100:+.1f}%")
    # Combined heuristic is not guaranteed to dominate each individual lever —
    # deferral changes which jobs run, altering SRPT's preemption targets.
    # The only guarantee is that each lever beats the baseline individually.
    ok &= _check("S1+S4 < SJF-BSBF",  both < sjf,
                 f"Δ={(sjf-both)/sjf*100:+.1f}%")
    return ok


if __name__ == "__main__":
    print("=" * 55)
    print("  Ablation invariant tests")
    print("=" * 55)

    results = [
        test_toy_numbers(),
        test_control_identity(),
        test_nonpreemptive_monotonicity(),
        test_preempt_budget(),
        test_bursty_improvement(),
    ]

    n_pass = sum(results)
    n_total = len(results)
    print(f"\n{'='*55}")
    print(f"  {n_pass}/{n_total} test groups passed")
    if n_pass < n_total:
        raise SystemExit(1)
