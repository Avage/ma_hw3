# Marketing Analytics - HW3 (Survival Analysis & CLV)

Survival-analysis homework on `telco.csv` (1000 subscribers): fit AFT models with every available distribution, pick a final one, then compute CLV per customer and explore it across segments.

## Contents

```
.
├── telco.csv               # raw dataset
├── hw.txt                  # assignment brief
├── analysis.py             # reusable end-to-end pipeline (helpers + main())
├── report.ipynb            # notebook with code, plots and the written report
├── requirements.txt        # Python deps
├── figures/                # generated plots
└── outputs/                # CSVs: model comparison, segment tables, budget, summaries
```

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run the pipeline (writes to figures/ and outputs/)
python analysis.py

# Or open the notebook with embedded report
jupyter lab report.ipynb
```

> macOS sandbox note: if Matplotlib complains about `~/.matplotlib`, prefix the run with `MPLCONFIGDIR="$PWD/.mpl_cache"`.

## Method (short)

1. **Pre-process**: encode binary Yes/No to 0/1, one-hot encode `region`, `ed`, `custcat`. Duration = `tenure`, event = `churn`.
2. **Fit AFT** with all four distributions available in `lifelines`: Weibull, Log-Normal, Log-Logistic, Generalized Gamma. Exponential is the special case of Weibull (shape = 1).
3. **Compare** by AIC, log-likelihood and concordance index.
4. **Plot** the population-average survival curve from each AFT against the Kaplan-Meier baseline.
5. **Final model**: Log-Normal AFT (lowest AIC, highest concordance, stable fit, interpretable as a multiplicative effect on expected lifetime). Refit using only features with p<0.05.
6. **CLV**: `CLV_i = sum_{t=1..72} S_i(t) * MM / (1+r_m)^t` with monthly margin MM = $100, annual discount 10%.
7. **Segments**: CLV summarised by `custcat`, `region`, `ed`, `marital`, `internet`, age and income bands.
8. **Retention budget**: 1-year conditional churn risk per customer × CLV → expected loss → ~50% rule of thumb.

## Headline results

- Best AFT family by AIC: **Log-Normal** (AIC ≈ 2954, concordance ≈ 0.79).
- Significant drivers (Log-Normal, p<0.05): `address`, `age`, `marital`, `voice`, `internet`, and the three non-Basic `custcat` levels.
- Mean CLV ≈ **$4,130**, total book ≈ **$4.13M**.
- Expected CLV loss next 12 months ≈ **$0.40M**; ~470 customers carry ≥10% 1-year churn risk.
- Suggested annual retention budget ≈ **$200K** (about $425 per high-risk customer).

The full interpretation, segment analysis and recommendations are in [`report.ipynb`](report.ipynb), section 10.
