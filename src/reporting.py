import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from scipy.stats import lognorm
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




def load_data():
    conc = pd.read_csv(DATA_DIR / "simulated_concussion_data.csv")
    ath = pd.read_csv(DATA_DIR / "athlete_data.csv")
    return conc, ath




def _fit_lognormal(data, label):
    shape, loc, scale = lognorm.fit(data, floc=0)
    mu = np.log(scale)
    sigma = shape
    print(f"  {label} log-normal fit - mu: {mu:.3f}, sigma: {sigma:.3f}  "
          f"(median ~{np.exp(mu):.1f})")
    return shape, loc, scale




def concussions_by_sex_and_sport(conc, ath):
    counts = (conc.groupby(["sport", "sex"])
              .size().reset_index(name="n_concussions"))
    # Ensure all sport/sex combos present (fill missing with 0)
    idx = pd.MultiIndex.from_product([SPORTS, ["M", "F"]], names=["sport", "sex"])
    counts = counts.set_index(["sport", "sex"]).reindex(idx, fill_value=0).reset_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(SPORTS))
    width = 0.35
    for i, sex in enumerate(["M", "F"]):
        vals = counts[counts["sex"] == sex].set_index("sport").reindex(SPORTS)["n_concussions"]
        ax.bar(x + (i - 0.5) * width, vals, width, label=sex,
               color=SEX_PALETTE[sex], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(SPORTS, rotation=30, ha="right")
    ax.set_xlabel("Sport")
    ax.set_ylabel("Number of Concussions")
    ax.set_title("Concussion Counts by Sport and Sex")
    ax.legend(title="Sex")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    fig.tight_layout()
    path = OUTPUT_DIR / "concussions_by_sex_and_sport.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")




def concussion_rate_by_sport(conc, ath):
    n_athletes = ath.groupby("sport")["athlete_id"].nunique()
    n_conc = conc.groupby("sport").size()
    rate = (n_conc / n_athletes).reindex(SPORTS).fillna(0)

    colors = [SPORT_PALETTE[s] for s in SPORTS]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(SPORTS, rate, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Sport")
    ax.set_ylabel("Concussions per Unique Athlete")
    ax.set_title("Concussion Rate per Athlete by Sport")
    ax.set_xticklabels(SPORTS, rotation=30, ha="right")
    fig.tight_layout()
    path = OUTPUT_DIR / "concussion_rate_by_sport.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")



def days_out_distribution(conc):
    data = conc["days_out"].values.astype(float)
    print("\ndays_out distribution fit:")
    shape, loc, scale = _fit_lognormal(data, "days_out")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(data, bins=20, density=True, color="#4C72B0", edgecolor="white",
            linewidth=0.5, alpha=0.75, label="Observed")

    xs = np.linspace(data.min(), data.max(), 300)
    ax.plot(xs, lognorm.pdf(xs, shape, loc, scale), color="#C44E52",
            linewidth=2, label="Log-normal fit")

    median = np.median(data)
    ax.axvline(median, color="#2CA02C", linestyle="--", linewidth=1.5,
               label=f"Median = {median:.0f} days")

    ax.set_xlabel("Days Out")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Days Out (Recovery Duration)")
    ax.legend()
    fig.tight_layout()
    path = OUTPUT_DIR / "days_out_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")



def scat5_initial_distribution(conc):
    data = conc["scat5_initial"].values.astype(float)
    print("\nscat5_initial distribution fit:")
    shape, loc, scale = _fit_lognormal(data, "scat5_initial")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(data, bins=20, density=True, color="#DD8452", edgecolor="white",
            linewidth=0.5, alpha=0.75, label="Observed")

    xs = np.linspace(max(data.min(), 0.1), data.max(), 300)
    ax.plot(xs, lognorm.pdf(xs, shape, loc, scale), color="#C44E52",
            linewidth=2, label="Log-normal fit")

    median = np.median(data)
    ax.axvline(median, color="#2CA02C", linestyle="--", linewidth=1.5,
               label=f"Median = {median:.0f}")

    ax.set_xlabel("SCAT5 Initial Score")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of SCAT5 Initial Scores")
    ax.legend()
    fig.tight_layout()
    path = OUTPUT_DIR / "scat5_initial_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")




def scat5_vs_days_out_scatter(conc):
    conc = conc.copy()
    conc["concussion_type"] = np.where(conc["n_previous_concussions"] == 0,
                                       "First Concussion", "Repeat Concussion")
    palette = {"First Concussion": "#4C72B0", "Repeat Concussion": "#C44E52"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, grp in conc.groupby("concussion_type"):
        ax.scatter(grp["scat5_initial"], grp["days_out"],
                   color=palette[label], alpha=0.7, edgecolors="white",
                   linewidth=0.4, s=60, label=label, zorder=3)

    # LOWESS smoother on full dataset
    from statsmodels.nonparametric.smoothers_lowess import lowess
    smoothed = lowess(conc["days_out"], conc["scat5_initial"], frac=0.5)
    ax.plot(smoothed[:, 0], smoothed[:, 1], color="#2CA02C",
            linewidth=2, label="LOWESS smoother", zorder=4)

    ax.set_xlabel("SCAT5 Initial Score")
    ax.set_ylabel("Days Out")
    ax.set_title("SCAT5 Initial Score vs Recovery Duration")
    ax.legend()
    fig.tight_layout()
    path = OUTPUT_DIR / "scat5_vs_days_out_scatter.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")




def _grouped_median_bar(data, y, title, ylabel, fname):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(SPORTS))
    width = 0.35

    for i, sex in enumerate(["M", "F"]):
        medians, q1s, q3s, positions = [], [], [], []
        for xi, sport in enumerate(SPORTS):
            vals = data[(data["sport"] == sport) & (data["sex"] == sex)][y].dropna()
            if len(vals) == 0:
                continue
            med = np.median(vals)
            q1 = np.percentile(vals, 25) if len(vals) > 1 else med
            q3 = np.percentile(vals, 75) if len(vals) > 1 else med
            medians.append(med)
            q1s.append(q1)
            q3s.append(q3)
            positions.append(xi)

        if not positions:
            continue

        bar_x = [x[p] + (i - 0.5) * width for p in positions]
        bars = ax.bar(bar_x, medians, width, label=sex,
                      color=SEX_PALETTE[sex], edgecolor="white", linewidth=0.5)

        # IQR error bars (asymmetric: lower=med-Q1, upper=Q3-med)
        yerr_low = [m - q for m, q in zip(medians, q1s)]
        yerr_high = [q - m for m, q in zip(medians, q3s)]
        ax.errorbar(bar_x, medians,
                    yerr=[yerr_low, yerr_high],
                    fmt="none", color="#333333", linewidth=1.2, capsize=4)

        # Data labels (median value) above each bar
        for bx, med, yh in zip(bar_x, medians, yerr_high):
            ax.text(bx, med + yh + ax.get_ylim()[1] * 0.01, f"{med:.0f}",
                    ha="center", va="bottom", fontsize=8, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(SPORTS, rotation=30, ha="right")
    ax.set_xlabel("Sport")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Sex")
    fig.tight_layout()
    path = OUTPUT_DIR / fname
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}")


def severity_by_sport(conc):
    _grouped_median_bar(conc, "scat5_initial",
                        "SCAT5 Initial Severity by Sport and Sex", "Median SCAT5 Initial Score",
                        "severity_by_sport.png")


def days_out_by_sport(conc):
    _grouped_median_bar(conc, "days_out",
                        "Recovery Duration by Sport and Sex", "Median Days Out",
                        "days_out_by_sport.png")




def repeat_concussion_summary(conc, ath):
    total_athletes = ath["athlete_id"].nunique()
    conc_per_athlete = conc.groupby("athlete_id").size()

    # Athletes with 0 concussions
    concussed_ids = set(conc["athlete_id"])
    all_ids = set(ath["athlete_id"])
    n_zero = total_athletes - len(concussed_ids)

    dist_rows = []
    for bucket, label in [(0, "0"), (1, "1"), (2, "2"), (3, "3+")]:
        if bucket == 0:
            n = n_zero
        elif bucket == 3:
            n = (conc_per_athlete >= 3).sum()
        else:
            n = (conc_per_athlete == bucket).sum()
        dist_rows.append({"n_concussions": label, "n_athletes": n,
                           "pct_athletes": f"{100 * n / total_athletes:.1f}%"})
    dist_df = pd.DataFrame(dist_rows)

    # scat5/days_out by concussion number (1st, 2nd, 3rd+)
    conc2 = conc.copy()
    conc2["conc_num_bucket"] = conc2["concussion_number"].clip(upper=3).map(
        {1: "1st", 2: "2nd", 3: "3rd+"})
    escalation = (conc2.groupby("conc_num_bucket")
                  .agg(n=("athlete_id", "count"),
                       mean_scat5=("scat5_initial", "mean"),
                       mean_days_out=("days_out", "mean"))
                  .reindex(["1st", "2nd", "3rd+"])
                  .round(1)
                  .reset_index()
                  .rename(columns={"conc_num_bucket": "concussion_number"}))

    path = OUTPUT_DIR / "repeat_concussion_summary.csv"
    with open(path, "w", newline="") as f:
        f.write("Athletes by concussion count\n")
        dist_df.to_csv(f, index=False)
        f.write("\nSeverity escalation by concussion number\n")
        escalation.to_csv(f, index=False)

    print("\nRepeat concussion summary:")
    print(dist_df.to_string(index=False))
    print("\nSeverity escalation by concussion number:")
    print(escalation.to_string(index=False))
    print(f"Saved: {path}")



def summary_table(conc, ath):
    # Unique athletes per sport-sex
    ath_unique = ath.groupby(["sport", "sex"])["athlete_id"].nunique().reset_index(name="n_athletes")

    # Concussion stats per sport-sex
    def agg_conc(df):
        return pd.Series({
            "n_concussions": len(df),
            "mean_scat5_initial": df["scat5_initial"].mean(),
            "median_scat5_initial": df["scat5_initial"].median(),
            "mean_days_out": df["days_out"].mean(),
            "median_days_out": df["days_out"].median(),
        })

    conc_stats = conc.groupby(["sport", "sex"]).apply(agg_conc).reset_index()
    df = ath_unique.merge(conc_stats, on=["sport", "sex"], how="left")
    df["n_concussions"] = df["n_concussions"].fillna(0).astype(int)
    df["concussion_rate_per_athlete"] = (df["n_concussions"] / df["n_athletes"]).round(3)
    for col in ["mean_scat5_initial", "median_scat5_initial", "mean_days_out", "median_days_out"]:
        df[col] = df[col].round(1)

    # Grouped by sex only
    def _totals(group_df, keys):
        n_ath = ath.groupby(keys)["athlete_id"].nunique().reset_index(name="n_athletes")
        n_con = conc.groupby(keys).apply(agg_conc).reset_index()
        t = n_ath.merge(n_con, on=keys, how="left")
        t["n_concussions"] = t["n_concussions"].fillna(0).astype(int)
        t["concussion_rate_per_athlete"] = (t["n_concussions"] / t["n_athletes"]).round(3)
        for col in ["mean_scat5_initial", "median_scat5_initial", "mean_days_out", "median_days_out"]:
            t[col] = t[col].round(1)
        return t

    by_sex = _totals(None, ["sex"])
    by_sex.insert(0, "sport", "ALL")
    by_sport = _totals(None, ["sport"])
    by_sport.insert(1, "sex", "ALL")

    # Overall totals row
    overall = pd.DataFrame([{
        "sport": "ALL", "sex": "ALL",
        "n_athletes": ath["athlete_id"].nunique(),
        "n_concussions": len(conc),
        "concussion_rate_per_athlete": round(len(conc) / ath["athlete_id"].nunique(), 3),
        "mean_scat5_initial": round(conc["scat5_initial"].mean(), 1),
        "median_scat5_initial": round(conc["scat5_initial"].median(), 1),
        "mean_days_out": round(conc["days_out"].mean(), 1),
        "median_days_out": round(conc["days_out"].median(), 1),
    }])

    summary = pd.concat([df, by_sex, by_sport, overall], ignore_index=True)
    col_order = ["sport", "sex", "n_athletes", "n_concussions",
                 "concussion_rate_per_athlete", "mean_scat5_initial",
                 "median_scat5_initial", "mean_days_out", "median_days_out"]
    summary = summary[col_order]

    path = OUTPUT_DIR / "summary_table.csv"
    summary.to_csv(path, index=False)
    print(f"\nSummary table saved: {path}")
    print(summary.to_string(index=False))



def training_center_sport_mapping(ath):
    # One row per unique city with all sports played there
    city_sports = (ath.groupby("city")
                   .agg(state=("state", "first"),
                        sports=("sport", lambda s: s.unique().tolist()))
                   .reset_index()
                   .sort_values("city"))

    is_one_to_one = all(len(sp) == 1 for sp in city_sports["sports"])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axis("off")

    if is_one_to_one:
        print("Confirmed: 1:1 mapping between training center and sport.")
        rows = [[f"{r['city']}, {r['state']}", r["sports"][0]]
                for _, r in city_sports.iterrows()]
        col_labels = ["Training Center", "Sport"]
        tbl = ax.table(
            cellText=rows,
            colLabels=col_labels,
            loc="center",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1.6, 1.8)

        # Style header row
        for col in range(len(col_labels)):
            tbl[0, col].set_facecolor("#2C3E50")
            tbl[0, col].set_text_props(color="white", fontweight="bold")

        # Alternating row shading
        for row in range(1, len(rows) + 1):
            fc = "#F2F4F7" if row % 2 == 0 else "white"
            for col in range(len(col_labels)):
                tbl[row, col].set_facecolor(fc)
                tbl[row, col].set_edgecolor("#CCCCCC")

        ax.set_title("Training Center to Sport Mapping (1:1)",
                     fontsize=13, fontweight="bold", pad=14)
    else:
        print("Mapping is NOT 1:1 - generating cross-tabulation heatmap.")
        city_sports_exploded = ath.groupby(["city", "sport"])["athlete_id"].nunique().unstack(fill_value=0)
        sns.heatmap(city_sports_exploded, annot=True, fmt="d", cmap="Blues",
                    linewidths=0.5, ax=ax, cbar_kws={"label": "N Athletes"})
        ax.set_title("Athletes per Training Center and Sport", fontsize=13, fontweight="bold")
        ax.set_xlabel("Sport")
        ax.set_ylabel("City")

    fig.tight_layout()
    path = OUTPUT_DIR / "training_center_sport_mapping.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")



def generate_all_reports():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conc, ath = load_data()

    print("Generating plots...")
    concussions_by_sex_and_sport(conc, ath)
    concussion_rate_by_sport(conc, ath)
    days_out_distribution(conc)
    scat5_initial_distribution(conc)
    scat5_vs_days_out_scatter(conc)
    severity_by_sport(conc)
    days_out_by_sport(conc)
    repeat_concussion_summary(conc, ath)
    summary_table(conc, ath)
    training_center_sport_mapping(ath)
    print("\nDone. All outputs saved to output/")


if __name__ == "__main__":
    generate_all_reports()
