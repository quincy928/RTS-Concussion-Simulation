import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent.parent / "output"

SPORTS = ["Baseball", "Basketball", "Flag Football", "Hockey", "Lacrosse", "Rugby", "Soccer", "Softball"]
SPORT_PALETTE = dict(zip(SPORTS, sns.color_palette("tab10", len(SPORTS))))
SEX_PALETTE = {"M": "#4C72B0", "F": "#DD8452"}

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DISPLAY_NAMES = {
    "scat5_initial": "SCAT5 Initial Score",
    "n_previous_concussions": "Prior Concussions",
    "sex_binary": "Sex (M vs F)",
}

CONTINUOUS_FEATURES = ["scat5_initial", "n_previous_concussions"]


def load_data():
    athletes = pd.read_csv(DATA_DIR / "athlete_data.csv")
    conc = pd.read_csv(DATA_DIR / "simulated_concussion_data.csv")
    return athletes, conc


def build_modeling_dataset(athletes, conc):
    base = athletes[["athlete_id", "sex", "sport", "city", "state", "elite_year", "games_played"]].copy()
    base["total_exposures"] = base["games_played"] + (base["games_played"] * 3.5).round().astype(int)

    # Per-season concussion aggregates
    season_conc = (conc.groupby(["athlete_id", "elite_year"])
                   .agg(had_concussion=("scat5_initial", "count"),
                        max_scat5_initial=("scat5_initial", "max"),
                        mean_scat5_initial=("scat5_initial", "mean"),
                        max_days_out=("days_out", "max"),
                        total_days_out=("days_out", "sum"))
                   .reset_index())
    season_conc["had_concussion"] = 1

    base = base.merge(season_conc, on=["athlete_id", "elite_year"], how="left")
    base["had_concussion"] = base["had_concussion"].fillna(0).astype(int)

    # Cumulative concussions entering each season (shift-by-1 cumsum per athlete)
    conc_per_year = (conc.groupby(["athlete_id", "elite_year"])
                     .size().reset_index(name="n_conc_this_year"))
    conc_per_year = conc_per_year.sort_values(["athlete_id", "elite_year"])
    conc_per_year["n_previous_concussions"] = (
        conc_per_year.groupby("athlete_id")["n_conc_this_year"]
        .transform(lambda s: s.cumsum().shift(1).fillna(0))
        .astype(int)
    )
    base = base.merge(conc_per_year[["athlete_id", "elite_year", "n_previous_concussions"]],
                      on=["athlete_id", "elite_year"], how="left")
    base["n_previous_concussions"] = base["n_previous_concussions"].fillna(0).astype(int)

    col_order = ["athlete_id", "sex", "sport", "city", "state", "elite_year",
                 "games_played", "total_exposures", "n_previous_concussions",
                 "had_concussion", "max_scat5_initial", "mean_scat5_initial",
                 "max_days_out", "total_days_out"]
    base = base[col_order]
    base.to_csv(DATA_DIR / "modeling_dataset.csv", index=False)
    print(f"modeling_dataset.csv: {base.shape[0]} rows, {base.shape[1]} cols")
    print(base.head().to_string())
    return base


def fit_regression_model(modeling_df):
    df = modeling_df[modeling_df["had_concussion"] == 1].copy()
    print(f"\nRegression sample: {len(df)} athlete-seasons with a concussion")

    df["scat5_initial"] = df["max_scat5_initial"]
    df["sex_binary"] = (df["sex"] == "M").astype(int)

    sport_dummies = pd.get_dummies(df["sport"], dtype=int)
    # Drop Baseball as reference category
    if "Baseball" in sport_dummies.columns:
        sport_dummies = sport_dummies.drop(columns=["Baseball"])

    feature_df = pd.concat([
        df[["scat5_initial", "n_previous_concussions", "sex_binary"]].reset_index(drop=True),
        sport_dummies.reset_index(drop=True),
    ], axis=1)

    y = df["max_days_out"].reset_index(drop=True)
    X = sm.add_constant(feature_df)
    model = sm.OLS(y, X).fit()
    print("\n" + str(model.summary()))
    print("\nNote: small sample (~40-50 obs, ~10 predictors) limits statistical power.")
    return model, X, y


def plot_coefficients(model):
    params = model.params.drop("const")
    ci = model.conf_int().drop("const")

    display = [DISPLAY_NAMES.get(n, n) for n in params.index]
    order = params.argsort()
    params_sorted = params.iloc[order]
    ci_sorted = ci.iloc[order]
    display_sorted = [display[i] for i in order]

    colors = ["#4C72B0" if v >= 0 else "#C44E52" for v in params_sorted]
    xerr = np.array([
        params_sorted.values - ci_sorted.iloc[:, 0].values,
        ci_sorted.iloc[:, 1].values - params_sorted.values,
    ])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(display_sorted, params_sorted, color=colors, alpha=0.85, edgecolor="white")
    ax.errorbar(params_sorted, display_sorted, xerr=xerr, fmt="none",
                color="#333333", linewidth=1.2, capsize=3)
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
    ax.set_xlabel("Coefficient (Days Out)")
    ax.set_title("OLS Regression Coefficients with 95% CI\n(Outcome: Max Days Out per Season)")
    fig.tight_layout()
    path = OUTPUT_DIR / "model_coefficients.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved: {path}")


def plot_feature_importance(model, X):
    params = model.params.drop("const")
    feature_cols = [c for c in X.columns if c != "const"]

    # Standardize: continuous features divided by their std; binary/dummies left as-is
    stds = X[feature_cols].std()
    std_coeffs = {}
    for feat in params.index:
        s = stds.get(feat, 1.0)
        std_coeffs[feat] = abs(params[feat] * (s if feat in CONTINUOUS_FEATURES else 1.0))

    importance = pd.Series(std_coeffs).sort_values(ascending=True)
    display = [DISPLAY_NAMES.get(n, n) for n in importance.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(display, importance.values, color="#4C72B0", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Standardized Coefficient Magnitude")
    ax.set_title("Feature Importance (Standardized Coefficient Magnitude)")
    fig.tight_layout()
    path = OUTPUT_DIR / "feature_importance.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")


def print_clinical_interpretation(model):
    params = model.params
    ci = model.conf_int()
    pvals = model.pvalues

    print("\n--- Clinical Interpretation ---")

    def _sig(p):
        return "statistically significant" if p < 0.05 else "not statistically significant at p<0.05"

    def _line(name, coeff, lo, hi, p, prefix, suffix="days of recovery"):
        direction = "more" if coeff >= 0 else "fewer"
        print(f"  {prefix} is associated with {abs(coeff):.1f} {direction} {suffix} "
              f"(95% CI: {lo:.1f} to {hi:.1f}, p={p:.3f}) [{_sig(p)}].")

    if "scat5_initial" in params:
        c, lo, hi, p = (params["scat5_initial"], ci.loc["scat5_initial", 0],
                        ci.loc["scat5_initial", 1], pvals["scat5_initial"])
        _line("scat5_initial", c, lo, hi, p,
              "Each 1-point increase in initial SCAT5 severity score")

    if "n_previous_concussions" in params:
        c, lo, hi, p = (params["n_previous_concussions"], ci.loc["n_previous_concussions", 0],
                        ci.loc["n_previous_concussions", 1], pvals["n_previous_concussions"])
        _line("n_previous_concussions", c, lo, hi, p, "Each additional prior concussion")

    if "sex_binary" in params:
        c, lo, hi, p = (params["sex_binary"], ci.loc["sex_binary", 0],
                        ci.loc["sex_binary", 1], pvals["sex_binary"])
        _line("sex_binary", c, lo, hi, p, "Male athletes, compared to female athletes,")

    sport_dummies = [s for s in SPORTS if s != "Baseball" and s in params.index]
    for sport in sport_dummies:
        c, lo, hi, p = params[sport], ci.loc[sport, 0], ci.loc[sport, 1], pvals[sport]
        _line(sport, c, lo, hi, p,
              f"Athletes in {sport}, compared to Baseball athletes,")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    athletes, conc = load_data()
    modeling_df = build_modeling_dataset(athletes, conc)
    model, X, y = fit_regression_model(modeling_df)
    plot_coefficients(model)
    plot_feature_importance(model, X)
    print_clinical_interpretation(model)
