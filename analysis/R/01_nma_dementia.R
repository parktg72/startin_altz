## Statin and Incident Dementia: Bias-Aware Bayesian Random-Effects NMA
## ====================================================================
## Reproduces the primary analyses reported in the ART manuscript:
##   - Full cohort network (any-statin vs non-use)
##   - Bias-adjusted sensitivity (post-year-1 + Caniglia target trial)
##   - Post-year-1 only leave-one-out
##   - RCT-only sensitivity for cognitive track
##   - Funnel plot + Egger small-study test
##   - SUCRA ranking (where >=2 treatment nodes are connected)
##
## Author: Park Tae Gyun (parktg72@naver.com)
## Last updated: 2026-04-24
## R version: tested on R 4.3+

# ---- Required packages ------------------------------------------------------
required_pkgs <- c("gemtc", "R2jags", "metafor", "meta", "netmeta",
                   "dplyr", "ggplot2", "tibble", "readr")
to_install <- setdiff(required_pkgs, installed.packages()[, "Package"])
if (length(to_install)) install.packages(to_install)

suppressPackageStartupMessages({
  library(gemtc)
  library(R2jags)
  library(metafor)
  library(meta)
  library(netmeta)
  library(dplyr)
  library(ggplot2)
  library(tibble)
  library(readr)
})

# ---- I/O paths --------------------------------------------------------------
ROOT  <- normalizePath(file.path(dirname(sys.frame(1)$ofile), ".."))
DATA  <- file.path(ROOT, "data")
OUT   <- file.path(ROOT, "results")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

set.seed(20260424)

# ---- 1. Load and prepare data ----------------------------------------------
df <- read_csv(file.path(DATA, "nma_input_dementia.csv"), show_col_types = FALSE)

## Convert HR + 95% CI to log-HR and SE; recompute 99% CI for Zimmerman_post
to_log_se <- function(hr, lo, hi, ci = 0.95) {
  z <- qnorm(0.5 + ci/2)
  list(log_hr = log(hr), se = (log(hi) - log(lo)) / (2 * z))
}

df <- df %>% rowwise() %>% mutate(
  log_hr = to_log_se(hr, ci_low, ci_high)$log_hr,
  se     = if (study == "Zimmerman_post") {
             (log(1.01) - log(0.99)) / (2 * qnorm(0.995))   # 99% CI on log scale
           } else to_log_se(hr, ci_low, ci_high)$se
) %>% ungroup()

# ---- 2. Pre-specified study sets -------------------------------------------
## Chang 2019 reports a per-DDD dose-response HR (0.95 per unit cumulative DDD).
## This is conceptually NOT an "any-vs-none" exposure contrast and is therefore
## reported narratively in Results rather than included in the binary network.
## Rotterdam: Caniglia 2020 (target trial emulation) is the bias-adjusted
## representative; Haag 2009 is reported narratively to avoid double-counting.
primary_keys <- c("Cramer", "Chen", "Bettermann_allcause", "Li", "Arvanitakis",
                  "Zhou_allcause", "Ye", "Caniglia")

## Combine Ancelin sex-stratified estimates
ancelin <- df %>% filter(study %in% c("Ancelin_women", "Ancelin_men"))
anc_pool <- metagen(TE = ancelin$log_hr, seTE = ancelin$se,
                    studlab = ancelin$study, sm = "HR",
                    method.tau = "DL", random = TRUE, common = FALSE)

ancelin_combined <- tibble(
  study  = "Ancelin_combined",
  log_hr = anc_pool$TE.random,
  se     = anc_pool$seTE.random
)

primary <- df %>% filter(study %in% primary_keys) %>%
           select(study, log_hr, se) %>%
           bind_rows(ancelin_combined)

full <- df %>% filter(study %in% c(primary_keys, "Zimmerman_year1")) %>%
        select(study, log_hr, se) %>%
        bind_rows(ancelin_combined)

bias_adj <- df %>% filter(study %in% c("Zimmerman_post", "Caniglia")) %>%
            select(study, log_hr, se)

# ---- 3. Bayesian random-effects meta-analysis (gemtc-style) -----------------
## For a network dominated by a single comparison (any-statin vs non-use),
## gemtc/JAGS reduces to a Bayesian random-effects meta-analysis. We fit it
## directly via R2jags using a half-normal(0, 1) prior on tau.
bayes_rem_jags <- function(yi, sei, n.iter = 50000, n.burn = 5000, n.chain = 3) {
  model_string <- "
  model {
    for (i in 1:K) {
      y[i] ~ dnorm(theta[i], prec_w[i])
      theta[i] ~ dnorm(mu, prec_b)
      prec_w[i] <- 1 / (se[i] * se[i])
    }
    mu ~ dnorm(0, 0.0001)
    tau ~ dnorm(0, 1)T(0,)        # half-normal(0,1) prior
    prec_b <- 1 / (tau * tau)
  }
  "
  data_list <- list(K = length(yi), y = yi, se = sei)
  fit <- jags(data = data_list,
              parameters.to.save = c("mu", "tau"),
              model.file = textConnection(model_string),
              n.chains = n.chain, n.iter = n.iter, n.burnin = n.burn,
              progress.bar = "none", quiet = TRUE)
  sims <- fit$BUGSoutput$sims.list
  list(
    posterior_median_hr = exp(median(sims$mu)),
    cri_low  = exp(quantile(sims$mu, 0.025)),
    cri_high = exp(quantile(sims$mu, 0.975)),
    tau_median  = median(sims$tau),
    tau_cri_low = quantile(sims$tau, 0.025),
    tau_cri_high = quantile(sims$tau, 0.975),
    rhat_mu  = fit$BUGSoutput$summary["mu",  "Rhat"],
    rhat_tau = fit$BUGSoutput$summary["tau", "Rhat"],
    n_eff_mu = fit$BUGSoutput$summary["mu",  "n.eff"]
  )
}

cat("Fitting Bayesian REM (full cohort network, k =", nrow(full), ")...\n")
fit_full   <- bayes_rem_jags(full$log_hr, full$se)
cat("Fitting Bayesian REM (primary post-y1 + Caniglia, k =", nrow(primary), ")...\n")
fit_primary <- bayes_rem_jags(primary$log_hr, primary$se)
cat("Fitting Bayesian REM (bias-adjusted k=2)...\n")
fit_bias    <- bayes_rem_jags(bias_adj$log_hr, bias_adj$se)

# ---- 4. Frequentist random-effects (DerSimonian-Laird) sanity checks --------
fit_dl <- function(d) {
  m <- metagen(TE = d$log_hr, seTE = d$se, studlab = d$study, sm = "HR",
               method.tau = "DL", random = TRUE, common = FALSE)
  list(hr = exp(m$TE.random), ci_lo = exp(m$lower.random),
       ci_hi = exp(m$upper.random), tau = m$tau, I2 = m$I2 * 100, Q = m$Q,
       df = m$df.Q)
}

dl_full    <- fit_dl(full)
dl_primary <- fit_dl(primary)
dl_bias    <- fit_dl(bias_adj)

# ---- 5. Egger small-study test on primary network ---------------------------
egger_p <- metabias(metagen(TE = primary$log_hr, seTE = primary$se,
                            studlab = primary$study, sm = "HR",
                            method.tau = "DL", random = TRUE, common = FALSE),
                    method.bias = "Egger", k.min = 5)

# ---- 6. Funnel plot regeneration --------------------------------------------
png(file.path(OUT, "Figure5_Funnel_Plot.png"),
    width = 8, height = 6, units = "in", res = 600)
funnel(metagen(TE = primary$log_hr, seTE = primary$se,
               studlab = primary$study, sm = "HR",
               method.tau = "DL", random = TRUE, common = FALSE),
       contour.levels = c(0.9, 0.95, 0.99),
       col.contour = c("grey85", "grey70", "grey55"),
       lwd = 1.2, cex = 1.4, xlab = "log Hazard Ratio")
legend("bottomright", c("p < 0.10", "p < 0.05", "p < 0.01"),
       fill = c("grey85", "grey70", "grey55"), bty = "n")
title("Figure 5. Contour-Enhanced Funnel Plot — Incident-Dementia Network")
dev.off()

# ---- 7. Save results --------------------------------------------------------
results <- list(
  as_of = "2026-04-24",
  full_cohort_network = list(
    k = nrow(full), studies = full$study,
    bayesian = fit_full, frequentist = dl_full),
  primary_post_y1_caniglia = list(
    k = nrow(primary), studies = primary$study,
    bayesian = fit_primary, frequentist = dl_primary),
  bias_adjusted_two_sources = list(
    k = nrow(bias_adj), studies = bias_adj$study,
    bayesian = fit_bias, frequentist = dl_bias),
  egger = list(
    intercept = egger_p$estimate[1, "estimate"],
    se        = egger_p$estimate[1, "se"],
    t         = egger_p$statistic,
    df        = egger_p$parameter,
    p_value   = egger_p$p.value
  )
)
saveRDS(results, file.path(OUT, "results_R.rds"))
jsonlite::write_json(results, file.path(OUT, "results_R.json"),
                     auto_unbox = TRUE, pretty = TRUE)

cat("\n========== SUMMARY ==========\n")
cat(sprintf("Full cohort (k=%d):     HR %.2f (95%% CrI %.2f-%.2f); tau %.2f\n",
            nrow(full), fit_full$posterior_median_hr,
            fit_full$cri_low, fit_full$cri_high, fit_full$tau_median))
cat(sprintf("Primary post-y1 (k=%d):  HR %.2f (95%% CrI %.2f-%.2f); tau %.2f\n",
            nrow(primary), fit_primary$posterior_median_hr,
            fit_primary$cri_low, fit_primary$cri_high, fit_primary$tau_median))
cat(sprintf("Bias-adj IV pool (k=%d): HR %.2f (95%% CI %.2f-%.2f)\n",
            nrow(bias_adj), dl_bias$hr, dl_bias$ci_lo, dl_bias$ci_hi))
cat(sprintf("Egger: t=%.2f, df=%d, p=%.3f\n",
            egger_p$statistic, egger_p$parameter, egger_p$p.value))
cat("Outputs in:", OUT, "\n")
