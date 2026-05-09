from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from lifelines import (
    KaplanMeierFitter,
    WeibullAFTFitter,
    LogNormalAFTFitter,
    LogLogisticAFTFitter,
    GeneralizedGammaRegressionFitter,
)
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
OUT_DIR = HERE / "outputs"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


# data
def load_data(path: Path | str = HERE / "telco.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # convert Yes/No to 1/0, one-hot encode multi-level categoricals
    df = df.copy()

    yes_no_cols = ["retire", "voice", "internet", "forward", "churn"]
    for c in yes_no_cols:
        df[c] = (df[c].astype(str).str.strip().str.lower() == "yes").astype(int)

    df["gender"] = (df["gender"].astype(str).str.strip().str.lower() == "male").astype(int)
    df["marital"] = (df["marital"].astype(str).str.strip().str.lower() == "married").astype(int)

    # one-hot for region, ed, custcat (drop_first to avoid collinearity)
    df = pd.get_dummies(
        df,
        columns=["region", "ed", "custcat"],
        drop_first=True,
        dtype=int,
    )

    # drop ID, its not a feature
    df = df.drop(columns=["ID"])

    # lifelines wants tenure > 0
    df = df[df["tenure"] > 0].copy()

    return df


# AFT models
def fit_all_aft(df: pd.DataFrame, duration_col: str = "tenure", event_col: str = "churn"):
    fitters = {
        "Weibull": WeibullAFTFitter(),
        "LogNormal": LogNormalAFTFitter(),
        "LogLogistic": LogLogisticAFTFitter(),
        "GeneralizedGamma": GeneralizedGammaRegressionFitter(penalizer=0.01),
    }
    fitted = {}
    for name, model in fitters.items():
        try:
            model.fit(df, duration_col=duration_col, event_col=event_col)
            fitted[name] = model
        except Exception as e:
            # retry GenGamma with a stronger penalty if needed; numerical issues are common
            if name == "GeneralizedGamma":
                # GenGamma is notoriously hard to fit, bump the penalty to coax convergence
                for pen in (0.1, 0.5, 1.0):
                    try:
                        fb = GeneralizedGammaRegressionFitter(penalizer=pen)
                        fb.fit(df, duration_col=duration_col, event_col=event_col)
                        fitted[name] = fb
                        print(f"[info] GeneralizedGamma fit with penalizer={pen} (heavy regularization)")
                        break
                    except Exception:
                        continue
                if name in fitted:
                    continue
            print(f"[warn] {name} failed: {str(e).splitlines()[0]}")
    return fitted


def compare_models(fitted: dict, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, m in fitted.items():
        # concordance computed on the median predicted survival time (higher = better fit)
        try:
            pred_median = m.predict_median(df)
            ci = concordance_index(df["tenure"], pred_median, df["churn"])
        except Exception:
            ci = np.nan
        rows.append({
            "model": name,
            "log_likelihood": m.log_likelihood_,
            "AIC": m.AIC_,
            "concordance": ci,
            "n_params": m.params_.shape[0] if hasattr(m, "params_") else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    return out


def plot_all_aft_survival(fitted: dict, df: pd.DataFrame, out_path: Path):
    # population-average survival: average individual S_i(t) at every t
    times = np.linspace(1, df["tenure"].max(), 200)
    plt.figure(figsize=(10, 6))

    # Kaplan-Meier as a non-parametric reference
    kmf = KaplanMeierFitter()
    kmf.fit(df["tenure"], df["churn"], label="Kaplan-Meier")
    kmf.plot_survival_function(ci_show=False, color="black", linestyle="--")

    for name, m in fitted.items():
        sf = m.predict_survival_function(df, times=times)
        mean_sf = sf.mean(axis=1)
        plt.plot(times, mean_sf.values, label=name, linewidth=2)

    plt.xlabel("Tenure (months)")
    plt.ylabel("Survival probability S(t)")
    plt.title("AFT models - average predicted survival vs Kaplan-Meier")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# significant-feature pruning
def get_significant_covariates(model, alpha: float = 0.05) -> list[str]:
    # returns covariate names whose p-value is below alpha for the primary parameter
    summary = model.summary
    primary = summary.index.get_level_values(0).unique()[0]
    sig = summary.loc[primary]
    # drop the intercept row (named "Intercept") from the kept feature list
    sig = sig[sig["p"] < alpha]
    return [name for name in sig.index if name != "Intercept"]


def refit_with_features(model_cls, df: pd.DataFrame, feats: list[str]):
    cols = list(set(feats + ["tenure", "churn"]))
    sub = df[cols].copy()
    m = model_cls()
    m.fit(sub, duration_col="tenure", event_col="churn")
    return m, sub


# CLV
def compute_clv(
    model,
    df: pd.DataFrame,
    horizon_months: int = 72,
    monthly_margin: float = 100.0,
    annual_discount: float = 0.10,
) -> pd.Series:
    # CLV_i = sum_{t=1}^{H} S_i(t) * MM / (1 + r_m)^t
    # r_m is the monthly equivalent of the annual discount rate
    r_m = (1 + annual_discount) ** (1 / 12) - 1
    times = np.arange(1, horizon_months + 1)
    sf = model.predict_survival_function(df, times=times)  # rows=times, cols=customers
    discount = 1 / (1 + r_m) ** times
    discounted = sf.values * discount[:, None]
    clv = discounted.sum(axis=0) * monthly_margin
    return pd.Series(clv, index=df.index, name="CLV")


def at_risk_within_year(model, df: pd.DataFrame) -> pd.Series:
    # P(churn within 12 months | survived to current tenure) for every customer
    # conditional on having survived their current tenure t0, probability of churning by t0+12:
    #   1 - S(t0 + 12) / S(t0)
    t0 = df["tenure"].values
    horizon = t0 + 12
    times_unique = np.unique(np.concatenate([t0, horizon]))
    sf = model.predict_survival_function(df, times=times_unique)
    s_now = np.array([sf.loc[t, idx] for t, idx in zip(t0, df.index)])
    s_future = np.array([sf.loc[t, idx] for t, idx in zip(horizon, df.index)])
    cond_churn_prob = 1 - (s_future / np.clip(s_now, 1e-9, None))
    return pd.Series(cond_churn_prob, index=df.index, name="P_churn_1y")


# reporting helpers
def save_summary(model, name: str, out_dir: Path = OUT_DIR):
    txt = model.print_summary  # method
    # capture text version
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model.print_summary()
    (out_dir / f"summary_{name}.txt").write_text(buf.getvalue())


# Main
def main():
    raw = load_data()
    print("Loaded:", raw.shape)
    df = preprocess(raw)
    print("Preprocessed:", df.shape)

    # 1. fit all AFT distributions
    fitted = fit_all_aft(df)
    cmp = compare_models(fitted, df)
    cmp.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison (sorted by AIC):")
    print(cmp.to_string(index=False))

    # 2. [lot all survival curves
    plot_all_aft_survival(fitted, df, FIG_DIR / "aft_all_models.png")

    # save full summaries for transparency
    for name, m in fitted.items():
        save_summary(m, name)

    # 3. pick best by AIC, also keep Weibull as a robust runner-up
    best_name = cmp.iloc[0]["model"]
    print(f"\nBest by AIC: {best_name}")

    # use Weibull for the final / interpretable model unless something else clearly beats it
    # we will select the AIC winner among the well-behaved AFTs (excluding GenGamma if it produces
    # nan p-values, as it occasionally does on this dataset)
    candidate_order = [best_name, "Weibull", "LogNormal", "LogLogistic"]
    final_cls = None
    final_full = None
    for cand in candidate_order:
        if cand in fitted and not fitted[cand].summary["p"].isna().all():
            final_full = fitted[cand]
            final_cls = type(final_full)
            final_name = cand
            break
    print(f"Selected final family: {final_name}")

    # 4. keep significant features
    sig_feats = get_significant_covariates(final_full, alpha=0.05)
    print(f"Significant features (p<0.05): {sig_feats}")
    if not sig_feats:
        # fall back to p<0.1
        sig_feats = get_significant_covariates(final_full, alpha=0.10)
    final_model, final_df = refit_with_features(final_cls, df, sig_feats)
    save_summary(final_model, f"{final_name}_final")
    print("\nFinal model summary:")
    final_model.print_summary()

    # 5. CLV
    clv = compute_clv(final_model, final_df, horizon_months=72, monthly_margin=100.0,
                      annual_discount=0.10)
    df_with = raw.loc[final_df.index].copy()
    df_with["CLV"] = clv.values
    df_with["P_churn_1y"] = at_risk_within_year(final_model, final_df).values
    df_with.to_csv(OUT_DIR / "customers_with_clv.csv", index=False)

    # 6. segment analysis
    seg_cols = ["custcat", "region", "ed", "marital", "gender", "internet"]
    segments = {}
    for c in seg_cols:
        seg = df_with.groupby(c).agg(
            n=("CLV", "size"),
            CLV_mean=("CLV", "mean"),
            CLV_median=("CLV", "median"),
            CLV_total=("CLV", "sum"),
            churn_risk_1y_mean=("P_churn_1y", "mean"),
        ).round(2).sort_values("CLV_mean", ascending=False)
        segments[c] = seg
        seg.to_csv(OUT_DIR / f"segment_{c}.csv")
        print(f"\nCLV by {c}:\n{seg}")

    # income / age buckets
    df_with["age_band"] = pd.cut(df_with["age"], bins=[0, 30, 45, 60, 100],
                                  labels=["<=30", "31-45", "46-60", "60+"])
    df_with["income_band"] = pd.qcut(df_with["income"], q=4,
                                      labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    for c in ["age_band", "income_band"]:
        seg = df_with.groupby(c, observed=True).agg(
            n=("CLV", "size"),
            CLV_mean=("CLV", "mean"),
            CLV_total=("CLV", "sum"),
            churn_risk_1y_mean=("P_churn_1y", "mean"),
        ).round(2)
        seg.to_csv(OUT_DIR / f"segment_{c}.csv")
        print(f"\nCLV by {c}:\n{seg}")

    # 7. retention budget
    high_risk_thr = 0.10  # >10% chance of churn within 12 months
    high_risk = df_with[df_with["P_churn_1y"] >= high_risk_thr]
    expected_clv_loss = (df_with["P_churn_1y"] * df_with["CLV"]).sum()

    summary = {
        "n_customers": int(len(df_with)),
        "horizon_months": 72,
        "monthly_margin_assumption": 100.0,
        "annual_discount_rate": 0.10,
        "mean_CLV": float(df_with["CLV"].mean()),
        "median_CLV": float(df_with["CLV"].median()),
        "total_CLV": float(df_with["CLV"].sum()),
        "n_high_risk_(>=10pct_churn_1y)": int(len(high_risk)),
        "high_risk_mean_CLV": float(high_risk["CLV"].mean()) if len(high_risk) else 0.0,
        "expected_CLV_loss_next_year": float(expected_clv_loss),
        "suggested_retention_budget_(50pct_of_loss)": float(0.5 * expected_clv_loss),
    }
    pd.Series(summary).to_csv(OUT_DIR / "budget_summary.csv")
    print("\nRetention budget summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # 8. visualize CLV by custcat
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_with, x="custcat", y="CLV",
                order=df_with.groupby("custcat")["CLV"].median().sort_values().index)
    plt.title("CLV distribution by customer category")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "clv_by_custcat.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_with, x="P_churn_1y", y="CLV", hue="custcat", alpha=0.7)
    plt.title("CLV vs 1-year churn risk")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "clv_vs_risk.png", dpi=150)
    plt.close()

    print("\nDone. Figures in ./figures, tables in ./outputs.")


if __name__ == "__main__":
    main()
