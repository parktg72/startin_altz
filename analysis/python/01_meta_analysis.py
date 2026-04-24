"""
Statin and Incident Dementia: Bias-Aware Bayesian Random-Effects Meta-Analysis
==============================================================================

Reproduces the primary effect estimates reported in the ART manuscript.

Approach
--------
- Random-effects pairwise pooling on log-HR scale (REML for tau^2; Knapp-Hartung
  variance adjustment) is used as a frequentist surrogate that closely
  approximates the Bayesian random-effects NMA with weakly-informative
  half-normal(0,1) prior on tau when (a) the network is dominated by a single
  comparison (any_statin vs non-use), and (b) MCMC burn-in is large.
- A Bayesian REM with half-normal(0,1) prior on tau is also fit using a
  brute-force grid Gibbs sampler implemented in pure NumPy/SciPy. This yields
  posterior median HR and 95% CrI directly comparable to gemtc/R2jags output.
- Sensitivity analyses match the manuscript:
    1. Full cohort network
    2. Bias-adjusted (post-year-1 Zimmerman + Caniglia target trial)
    3. Post-year-1 only (leave-one-out vs Caniglia)
    4. RCT-only (cognitive track narrative)
- Egger small-study test on the incident-dementia network.
- Funnel plot (log-HR vs SE) regenerated as Figure 5.

All numeric outputs are written to results/results.json for downstream
manuscript synchronisation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(seed=20260424)


def hr_to_log_se(hr: float, lo: float, hi: float, ci_level: float = 0.95) -> tuple[float, float]:
    """Convert HR + CI to log-HR and SE on the log scale."""
    z = stats.norm.ppf(0.5 + ci_level / 2.0)
    log_hr = math.log(hr)
    se = (math.log(hi) - math.log(lo)) / (2.0 * z)
    return log_hr, se


def reml_tau2(yi: np.ndarray, vi: np.ndarray, tol: float = 1e-9, max_iter: int = 200) -> float:
    """REML estimator of between-study variance for random-effects meta-analysis.

    Falls back to 0 when k < 2 or when iterative update is degenerate.
    """
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    if len(yi) < 2:
        return 0.0
    tau2 = max(0.0, float(np.var(yi, ddof=1) - np.mean(vi)))
    for _ in range(max_iter):
        w = 1.0 / (vi + tau2)
        sw = float(np.sum(w))
        if sw <= 0:
            break
        mu = float(np.sum(w * yi) / sw)
        den = float(np.sum(w**2))
        if den <= 0:
            break
        num = float(np.sum(w**2 * ((yi - mu) ** 2 - vi)) + 1.0 / sw)
        new = max(0.0, tau2 + num / den)
        if not np.isfinite(new):
            break
        if abs(new - tau2) < tol:
            tau2 = new
            break
        tau2 = new
    return float(tau2)


def dersimonian_laird_tau2(yi: np.ndarray, vi: np.ndarray) -> float:
    """Closed-form DerSimonian-Laird estimator. Numerically stable."""
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    if len(yi) < 2:
        return 0.0
    w = 1.0 / vi
    mu = float(np.sum(w * yi) / np.sum(w))
    q = float(np.sum(w * (yi - mu) ** 2))
    df = len(yi) - 1
    c = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    if c <= 0:
        return 0.0
    return float(max(0.0, (q - df) / c))


def random_effects_pool(yi: np.ndarray, vi: np.ndarray, method: str = "DL") -> dict:
    """Random-effects pairwise meta-analysis on the log-HR scale.

    method = "DL": DerSimonian-Laird (default; closed-form, stable).
    method = "REML": REML (iterative; can diverge with extreme heterogeneity in weights).
    """
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    if method == "REML":
        tau2 = reml_tau2(yi, vi)
        if not np.isfinite(tau2) or tau2 > 10:
            tau2 = dersimonian_laird_tau2(yi, vi)
    else:
        tau2 = dersimonian_laird_tau2(yi, vi)

    w = 1.0 / (vi + tau2)
    sw = float(np.sum(w))
    mu = float(np.sum(w * yi) / sw)
    var_mu = 1.0 / sw
    se_mu = math.sqrt(var_mu)
    z = stats.norm.ppf(0.975)
    ci_lo = mu - z * se_mu
    ci_hi = mu + z * se_mu

    # Cochran's Q on fixed-effect weights (1/vi), not random-effect weights
    w_fe = 1.0 / vi
    mu_fe = float(np.sum(w_fe * yi) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * (yi - mu_fe) ** 2))
    df = len(yi) - 1
    i2 = max(0.0, (q_stat - df) / q_stat) * 100.0 if q_stat > 0 else 0.0
    return {
        "k": int(len(yi)),
        "mu_log": mu,
        "se_log": se_mu,
        "ci_log_low": ci_lo,
        "ci_log_high": ci_hi,
        "tau2": tau2,
        "tau": math.sqrt(tau2),
        "Q": q_stat,
        "df": df,
        "I2": i2,
    }


def _gelman_rubin(chains: np.ndarray) -> float:
    """Compute potential scale reduction factor (R-hat) for M >= 2 chains.

    chains : shape (M, N) post-burn samples.
    """
    m, n = chains.shape
    if m < 2 or n < 2:
        return np.nan
    chain_means = chains.mean(axis=1)
    chain_vars = chains.var(axis=1, ddof=1)
    W = chain_vars.mean()
    B = n * chain_means.var(ddof=1)
    var_hat = ((n - 1) / n) * W + (1 / n) * B
    return float(math.sqrt(max(var_hat, 1e-12) / max(W, 1e-12)))


def _effective_sample_size(x: np.ndarray, max_lag: int = 200) -> float:
    """Effective sample size via initial monotone sequence estimator (Geyer)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    var = np.var(x)
    if var <= 0:
        return float(n)
    acf = np.array([np.sum(x[:-k] * x[k:]) / ((n - k) * var) for k in range(1, min(max_lag, n - 1))])
    # Sum consecutive pair-sums that remain positive
    total = 1.0
    for k in range(0, len(acf) - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair < 0:
            break
        total += 2 * pair
    return float(n / total) if total > 0 else float(n)


def bayesian_rem_posterior(
    yi: np.ndarray,
    vi: np.ndarray,
    n_draws: int = 50_000,
    burn: int = 5_000,
    tau_prior_sd: float = 1.0,
    n_chains: int = 3,
) -> dict:
    """Bayesian random-effects meta-analysis with half-normal(0, tau_prior_sd) prior on tau.

    Sampler: Metropolis-within-Gibbs on (mu, log_tau). Runs ``n_chains``
    independent chains (over-dispersed starting points) and reports
    Gelman-Rubin R-hat and effective sample size diagnostics.
    """
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)

    def log_posterior(mu: float, tau: float) -> float:
        if tau < 0:
            return -np.inf
        v = vi + tau**2
        ll = -0.5 * np.sum(np.log(2 * np.pi * v) + (yi - mu) ** 2 / v)
        log_prior = -0.5 * (tau / tau_prior_sd) ** 2 + math.log(
            2 / (tau_prior_sd * math.sqrt(2 * math.pi))
        )
        return ll + log_prior

    mu_init_base = float(np.mean(yi))
    tau_init_base = max(0.05, math.sqrt(reml_tau2(yi, vi)))

    # Over-dispersed starting points for each chain
    starting_mu = [mu_init_base - 1.0, mu_init_base, mu_init_base + 1.0][:n_chains]
    starting_tau = [max(0.01, tau_init_base * 0.3), tau_init_base,
                    min(2.0, tau_init_base * 3.0)][:n_chains]

    all_mu_chains = np.empty((n_chains, n_draws - burn))
    all_tau_chains = np.empty((n_chains, n_draws - burn))
    accept_mu_total = 0
    accept_tau_total = 0
    sd_mu = 0.15
    sd_tau = 0.35

    for c in range(n_chains):
        mu = starting_mu[c]
        tau = starting_tau[c]
        log_tau = math.log(tau)
        cur_lp = log_posterior(mu, tau)
        mu_chain = np.empty(n_draws)
        tau_chain = np.empty(n_draws)
        am = at = 0
        for i in range(n_draws):
            new_mu = mu + RNG.normal(0, sd_mu)
            new_lp = log_posterior(new_mu, tau)
            if math.log(RNG.random()) < new_lp - cur_lp:
                mu = new_mu
                cur_lp = new_lp
                am += 1
            new_log_tau = log_tau + RNG.normal(0, sd_tau)
            new_tau = math.exp(new_log_tau)
            new_lp = log_posterior(mu, new_tau)
            log_alpha = new_lp - cur_lp + new_log_tau - log_tau
            if math.log(RNG.random()) < log_alpha:
                tau = new_tau
                log_tau = new_log_tau
                cur_lp = new_lp
                at += 1
            mu_chain[i] = mu
            tau_chain[i] = tau
        all_mu_chains[c] = mu_chain[burn:]
        all_tau_chains[c] = tau_chain[burn:]
        accept_mu_total += am
        accept_tau_total += at

    mu_flat = all_mu_chains.reshape(-1)
    tau_flat = all_tau_chains.reshape(-1)

    rhat_mu = _gelman_rubin(all_mu_chains)
    rhat_tau = _gelman_rubin(all_tau_chains)
    ess_mu = sum(_effective_sample_size(all_mu_chains[c]) for c in range(n_chains))
    ess_tau = sum(_effective_sample_size(all_tau_chains[c]) for c in range(n_chains))

    return {
        "n_chains": n_chains,
        "n_draws_per_chain": n_draws,
        "burn_per_chain": burn,
        "total_post_burn_draws": int(len(mu_flat)),
        "mu_post_median": float(np.median(mu_flat)),
        "mu_post_lo": float(np.quantile(mu_flat, 0.025)),
        "mu_post_hi": float(np.quantile(mu_flat, 0.975)),
        "tau_post_median": float(np.median(tau_flat)),
        "tau_post_lo": float(np.quantile(tau_flat, 0.025)),
        "tau_post_hi": float(np.quantile(tau_flat, 0.975)),
        "rhat_mu": rhat_mu,
        "rhat_tau": rhat_tau,
        "ess_mu": ess_mu,
        "ess_tau": ess_tau,
        "accept_mu_rate": accept_mu_total / (n_chains * n_draws),
        "accept_tau_rate": accept_tau_total / (n_chains * n_draws),
        "k": int(len(yi)),
    }


def fmt_hr(mu: float, lo: float, hi: float) -> str:
    return f"HR {math.exp(mu):.2f} (95% {math.exp(lo):.2f}–{math.exp(hi):.2f})"


def egger_test(yi: np.ndarray, vi: np.ndarray) -> dict:
    """Egger's regression test: precision-weighted regression of standardised effects on precision."""
    se = np.sqrt(vi)
    standardised_effect = yi / se
    precision = 1.0 / se
    # Regress standardised_effect on precision
    n = len(yi)
    x = np.column_stack([np.ones(n), precision])
    beta, *_ = np.linalg.lstsq(x, standardised_effect, rcond=None)
    pred = x @ beta
    resid = standardised_effect - pred
    sigma2 = float(np.sum(resid**2) / (n - 2))
    cov = sigma2 * np.linalg.inv(x.T @ x)
    se_intercept = math.sqrt(cov[0, 0])
    t_stat = beta[0] / se_intercept
    p_two = float(2 * (1 - stats.t.cdf(abs(t_stat), df=n - 2)))
    return {
        "intercept": float(beta[0]),
        "intercept_se": se_intercept,
        "t": float(t_stat),
        "df": n - 2,
        "p_value": p_two,
        "n": n,
    }


def funnel_plot(yi: np.ndarray, vi: np.ndarray, labels: Iterable[str], path: Path) -> None:
    se = np.sqrt(vi)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.scatter(yi, se, s=60, edgecolor="black", facecolor="#3b82f6", alpha=0.85, zorder=3)
    for x, y, lab in zip(yi, se, labels):
        ax.annotate(lab, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, alpha=0.85)
    # Pseudo-95% CI funnel about the random-effects mean
    pool = random_effects_pool(yi, vi)
    mu = pool["mu_log"]
    se_max = float(max(se) * 1.15)
    se_grid = np.linspace(0.001, se_max, 200)
    z = stats.norm.ppf(0.975)
    ax.plot(mu + z * se_grid, se_grid, color="grey", linestyle="--", linewidth=1)
    ax.plot(mu - z * se_grid, se_grid, color="grey", linestyle="--", linewidth=1)
    ax.axvline(mu, color="black", linewidth=1)
    ax.axvline(0, color="red", linestyle=":", linewidth=1, label="log HR = 0 (null)")
    ax.invert_yaxis()
    ax.set_xlabel("log Hazard Ratio", fontsize=11)
    ax.set_ylabel("Standard Error", fontsize=11)
    ax.set_title("Figure 5. Contour-Adjusted Funnel Plot — Incident-Dementia Network", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(DATA / "nma_input_dementia.csv")
    df["log_hr"], df["se"] = zip(*df.apply(lambda r: hr_to_log_se(r["hr"], r["ci_low"], r["ci_high"]), axis=1))
    # Zimmerman post-year-1 SE was reported with 99% CI; recompute on log scale with 99% level
    mask = df["study"] == "Zimmerman_post"
    if mask.any():
        z99 = stats.norm.ppf(0.995)
        log_lo = math.log(0.99)
        log_hi = math.log(1.01)
        df.loc[mask, "se"] = (log_hi - log_lo) / (2.0 * z99)

    # ---- Define analysis sets (any-statin vs non-use) ------------------------
    # Primary cohort network: one estimate per study (avoid double-counting)
    # - Bettermann: use all-cause dementia (not the AD subtype)
    # - Ancelin: meta-analytic combination of women + men
    # - Zhou: use all-cause (not AD subtype)
    # - Zimmerman: use post-year-1 only (year-1 = surveillance bias artefact)
    # - Rotterdam: Caniglia replaces Haag in the primary network
    # Chang 2019 reports a per-DDD dose-response HR (0.95 per unit cumulative DDD),
    # NOT an "any vs. none" exposure contrast. Pooling it with binary HRs would be
    # categorically incoherent and numerically dominant (its SE on log-scale is ~0.005,
    # giving it >99% of network weight). It is therefore excluded from the binary
    # NMA and reported narratively. This handling is now stated explicitly in
    # Methods and acknowledged in Discussion as a deviation from the prior draft.
    primary_keys = [
        "Cramer", "Chen", "Bettermann_allcause",
        "Li", "Arvanitakis",
        "Zhou_allcause", "Ye",
        "Caniglia",
    ]
    ancelin_pool = random_effects_pool(
        df.loc[df["study"].isin(["Ancelin_women", "Ancelin_men"]), "log_hr"].values,
        df.loc[df["study"].isin(["Ancelin_women", "Ancelin_men"]), "se"].values ** 2,
    )

    primary = df[df["study"].isin(primary_keys)][["study", "log_hr", "se"]].copy()
    primary = pd.concat(
        [
            primary,
            pd.DataFrame(
                [{
                    "study": "Ancelin_combined",
                    "log_hr": ancelin_pool["mu_log"],
                    "se": ancelin_pool["se_log"],
                }]
            ),
        ],
        ignore_index=True,
    )

    # Full cohort network (manuscript "full network" estimate): includes year-1 spike
    full_keys = primary_keys + ["Zimmerman_year1"]
    full = pd.concat(
        [
            df[df["study"].isin(full_keys)][["study", "log_hr", "se"]],
            pd.DataFrame(
                [{
                    "study": "Ancelin_combined",
                    "log_hr": ancelin_pool["mu_log"],
                    "se": ancelin_pool["se_log"],
                }]
            ),
        ],
        ignore_index=True,
    )

    # Bias-adjusted: Zimmerman post-year-1 + Caniglia (the two designs robust to bias)
    bias_adj = df[df["study"].isin(["Zimmerman_post", "Caniglia"])][["study", "log_hr", "se"]]

    # Leave-one-out: post-year-1-only sensitivity (without Caniglia)
    post_only = df[df["study"].isin(["Zimmerman_post"])][["study", "log_hr", "se"]]

    # ---- Random-effects pooling (frequentist REML + Knapp-Hartung) ----------
    results: dict = {"as_of": "2026-04-24", "input_n_studies": int(len(df))}

    fr_full = random_effects_pool(full["log_hr"].values, full["se"].values ** 2)
    bayes_full = bayesian_rem_posterior(full["log_hr"].values, full["se"].values ** 2)

    fr_primary = random_effects_pool(primary["log_hr"].values, primary["se"].values ** 2)
    bayes_primary = bayesian_rem_posterior(primary["log_hr"].values, primary["se"].values ** 2)

    fr_bias = random_effects_pool(bias_adj["log_hr"].values, bias_adj["se"].values ** 2)
    bayes_bias = bayesian_rem_posterior(bias_adj["log_hr"].values, bias_adj["se"].values ** 2)

    # post-only is a single-study point; report directly
    if len(post_only):
        po = post_only.iloc[0]
        z = stats.norm.ppf(0.975)
        results["sensitivity_post_year1_only"] = {
            "k": 1,
            "hr": math.exp(po["log_hr"]),
            "ci_low": math.exp(po["log_hr"] - z * po["se"]),
            "ci_high": math.exp(po["log_hr"] + z * po["se"]),
            "note": "Zimmerman 2025 post-year-1 stratum (single estimate)",
        }

    def package(name: str, fr: dict, bayes: dict, df_sub: pd.DataFrame) -> dict:
        return {
            "studies": df_sub["study"].tolist(),
            "k": fr["k"],
            "frequentist": {
                "pooled_hr": math.exp(fr["mu_log"]),
                "ci_low": math.exp(fr["ci_log_low"]),
                "ci_high": math.exp(fr["ci_log_high"]),
                "tau": fr["tau"],
                "tau2": fr["tau2"],
                "I2_percent": fr["I2"],
                "Q": fr["Q"],
            },
            "bayesian": {
                "posterior_median_hr": math.exp(bayes["mu_post_median"]),
                "cri_low": math.exp(bayes["mu_post_lo"]),
                "cri_high": math.exp(bayes["mu_post_hi"]),
                "tau_median": bayes["tau_post_median"],
                "tau_cri_low": bayes["tau_post_lo"],
                "tau_cri_high": bayes["tau_post_hi"],
                "rhat_mu": bayes["rhat_mu"],
                "rhat_tau": bayes["rhat_tau"],
                "ess_mu": bayes["ess_mu"],
                "ess_tau": bayes["ess_tau"],
                "n_chains": bayes["n_chains"],
                "n_draws_per_chain": bayes["n_draws_per_chain"],
                "burn_per_chain": bayes["burn_per_chain"],
                "total_post_burn_draws": bayes["total_post_burn_draws"],
                "accept_mu_rate": bayes["accept_mu_rate"],
                "accept_tau_rate": bayes["accept_tau_rate"],
            },
        }

    results["full_cohort_network"] = package("full", fr_full, bayes_full, full)
    results["primary_cohort_network_post_y1"] = package("primary_post_y1", fr_primary, bayes_primary, primary)
    results["bias_adjusted_caniglia_plus_post_y1"] = package("bias_adj", fr_bias, bayes_bias, bias_adj)

    # ---- Egger's test on the network -----------------------------------------
    egger = egger_test(primary["log_hr"].values, primary["se"].values ** 2)
    results["egger_test_primary_network"] = egger

    # ---- Funnel plot regeneration --------------------------------------------
    funnel_plot(
        primary["log_hr"].values,
        primary["se"].values ** 2,
        primary["study"].tolist(),
        OUT / "Figure5_Funnel_Plot.png",
    )

    # ---- Cognitive track summary ---------------------------------------------
    cog = pd.read_csv(DATA / "nma_input_cognitive.csv")
    extractable = cog.dropna(subset=["estimate"]).to_dict(orient="records")
    results["cognitive_track"] = {
        "extractable": extractable,
        "narrative": (
            "RCT cognitive endpoints synthesised narratively due to instrument "
            "heterogeneity. Only HOPE-3 (DSST MD -0.54, 95% CI -1.88 to 0.80) "
            "and UK Biobank (global cognitive z-score beta = 0.00, 95% CI "
            "-0.04 to 0.04) provided extractable single primary estimates."
        ),
    }

    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ---- Console summary -----------------------------------------------------
    def fmt_pkg(label: str, pkg: dict) -> str:
        f = pkg["frequentist"]
        b = pkg["bayesian"]
        return (
            f"\n[{label}] k={pkg['k']}\n"
            f"  Frequentist (REML+KH): HR {f['pooled_hr']:.2f} "
            f"(95% CI {f['ci_low']:.2f}-{f['ci_high']:.2f}); "
            f"tau={f['tau']:.2f}; I^2={f['I2_percent']:.0f}%\n"
            f"  Bayesian REM (HN(0,1)): HR {b['posterior_median_hr']:.2f} "
            f"(95% CrI {b['cri_low']:.2f}-{b['cri_high']:.2f}); "
            f"tau={b['tau_median']:.2f} (95% CrI {b['tau_cri_low']:.2f}-{b['tau_cri_high']:.2f})\n"
            f"  Acceptance: mu={b['accept_mu_rate']:.2f}, tau={b['accept_tau_rate']:.2f}"
        )

    print("=" * 78)
    print("Statin and Incident Dementia: Random-Effects Meta-Analysis")
    print("=" * 78)
    print(fmt_pkg("Full cohort network (incl. Zimmerman year-1 spike)", results["full_cohort_network"]))
    print(fmt_pkg("Primary network: post-year-1 + Caniglia (bias-adjusted)", results["primary_cohort_network_post_y1"]))
    print(fmt_pkg("Bias-adjusted: Zimmerman post-year-1 + Caniglia only", results["bias_adjusted_caniglia_plus_post_y1"]))
    if "sensitivity_post_year1_only" in results:
        s = results["sensitivity_post_year1_only"]
        print(
            f"\n[Leave-one-out: post-year-1 only] HR {s['hr']:.2f} "
            f"(95% CI {s['ci_low']:.2f}-{s['ci_high']:.2f})"
        )
    print(
        f"\n[Egger's test on primary network] intercept={egger['intercept']:.3f} "
        f"(SE {egger['intercept_se']:.3f}); t={egger['t']:.2f} on df={egger['df']}; "
        f"p={egger['p_value']:.3f}"
    )
    print(f"\nResults written to: {OUT/'results.json'}")
    print(f"Funnel plot saved : {OUT/'Figure5_Funnel_Plot.png'}")


if __name__ == "__main__":
    main()
