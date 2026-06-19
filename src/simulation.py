import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path


# Tunable constants

# Recurrence multipliers
PRIOR_0_MULTIPLIER = 1.0
PRIOR_1_MULTIPLIER = 2.0
PRIOR_2_PLUS_MULTIPLIER = 3.0

# SCAT5 initial score distribution (lognormal)
SCAT5_MU = 2.996         
SCAT5_SIGMA = 0.5
SCAT5_MAX = 132
SCAT5_SEVERITY_MULTIPLIER = 1.3   # applied per prior concussion

# days_out parameters
DAYS_MIN = 6
DAYS_MAX = 365
DAYS_SCALE = 8             
SCAT5_REF = 20
DAYS_SCAT5_POWER = 1.2     
DAYS_MU = 0.0              
DAYS_SIGMA = 0.45

# SCAT5 return params
SCAT5_RETURN_NORMAL_PROB = 0.90
SCAT5_RETURN_MAX = 3

# Season schedule
SEASON_START_YEAR = 2015
SEASON_START_MONTH = 9
SEASON_START_DAY = 1
SEASON_DAYS = 273          # 9mos
ELITE_YEAR_OFFSET_DAYS = 365
DEFAULT_PRACTICES_PER_GAME = 3.5

DATA_DIR = Path(__file__).parent.parent / "data"




def load_data():
    athletes_df = pd.read_csv(DATA_DIR / "processed" / "athlete_data.csv")
    rates_df = pd.read_csv(DATA_DIR / "processed" / "concussion_rates_by_sport_sex.csv")
    athletes_df["games_played"] = athletes_df["games_played"].fillna(0).astype(int)
    return athletes_df, rates_df



def generate_season_schedule(games_played, elite_year, practices_per_game=DEFAULT_PRACTICES_PER_GAME):
    if games_played == 0:
        return []

    season_start = date(SEASON_START_YEAR, SEASON_START_MONTH, SEASON_START_DAY) + \
                   timedelta(days=(elite_year - 1) * ELITE_YEAR_OFFSET_DAYS)

    # Place games evenly across the season window
    if games_played == 1:
        game_offsets = [SEASON_DAYS // 2]
    else:
        game_offsets = [round(i * SEASON_DAYS / (games_played - 1)) for i in range(games_played)]

    game_dates = {season_start + timedelta(days=d) for d in game_offsets}
    schedule = [{"date": season_start + timedelta(days=d), "exposure_type": "game"}
                for d in game_offsets]

    # Place practices evenly, shifting by +1 day on collision with a game date
    total_practices = round(games_played * practices_per_game)
    if total_practices > 0:
        practice_offsets = [round(1 + j * (SEASON_DAYS - 2) / (total_practices - 1))
                            if total_practices > 1 else SEASON_DAYS // 2
                            for j in range(total_practices)]
        for offset in practice_offsets:
            d = season_start + timedelta(days=offset)
            if d in game_dates:
                d = d + timedelta(days=1)
            schedule.append({"date": d, "exposure_type": "practice"})

    schedule.sort(key=lambda x: x["date"])
    return schedule




def get_concussion_probability(base_rate, n_previous_concussions):
    if n_previous_concussions == 0:
        multiplier = PRIOR_0_MULTIPLIER
    elif n_previous_concussions == 1:
        multiplier = PRIOR_1_MULTIPLIER
    else:
        multiplier = PRIOR_2_PLUS_MULTIPLIER
    return (base_rate / 1000.0) * multiplier




def simulate_concussion_details(n_previous_concussions):
    # days_out formula:
    #   noise ~ lognormal(DAYS_MU, DAYS_SIGMA)  — median = exp(DAYS_MU) = 1.0
    #   severity_ratio = scat5_initial / SCAT5_REF
    #   raw = DAYS_SCALE * severity_ratio^DAYS_SCAT5_POWER * noise
    #   days_out = max(DAYS_MIN, min(DAYS_MAX, round(raw)))
    #
    #   At scat5_initial = SCAT5_REF = 20, noise median = 1.0:
    #     raw = 8 * 1.0 * 1.0 = 8, but DAYS_MIN = 6 applies for low-scat5 cases.
    #     The DAYS_MIN floor pulls the population median slightly above 8 → ~9.
    #   DAYS_SCAT5_POWER = 1.2 makes high-scat5 injuries recover disproportionately slower.

    # scat5_initial
    raw_scat5 = np.random.lognormal(SCAT5_MU, SCAT5_SIGMA)
    scaled_scat5 = raw_scat5 * (SCAT5_SEVERITY_MULTIPLIER ** n_previous_concussions)
    scat5_initial = int(round(min(SCAT5_MAX, max(0, scaled_scat5))))

    # days_out
    noise = np.random.lognormal(DAYS_MU, DAYS_SIGMA)
    severity_ratio = scat5_initial / SCAT5_REF
    raw_days = DAYS_SCALE * (severity_ratio ** DAYS_SCAT5_POWER) * noise
    days_out = max(DAYS_MIN, min(DAYS_MAX, int(round(raw_days))))

    # scat5_return
    if np.random.random() < SCAT5_RETURN_NORMAL_PROB:
        scat5_return = 0
    else:
        scat5_return = int(np.random.randint(1, SCAT5_RETURN_MAX + 1))

    return {"scat5_initial": scat5_initial, "days_out": days_out, "scat5_return": scat5_return}



def run_simulation(athletes_df, rates_df, seed=42, global_scale_factor=1.0):
    np.random.seed(seed)

    # Build O(1) rates lookup: (sport, sex, exposure_type) -> rate per 1000 AE
    rates_lookup = {}
    for _, row in rates_df.iterrows():
        rates_lookup[(row["sport"], row["sex"], "game")] = row["game_rate_per_1000_AE"]
        rates_lookup[(row["sport"], row["sex"], "practice")] = row["practice_rate_per_1000_AE"]

    # Validate all athlete sport/sex combos exist in rates
    missing = set()
    for _, row in athletes_df[["sport", "sex"]].drop_duplicates().iterrows():
        if (row["sport"], row["sex"], "game") not in rates_lookup:
            missing.add((row["sport"], row["sex"]))
    if missing:
        raise KeyError(f"Missing rates for sport/sex combos: {missing}")

    all_exposures_list = []
    concussion_events_list = []

    for athlete_id, athlete_rows in athletes_df.groupby("athlete_id"):
        athlete_rows = athlete_rows.sort_values("elite_year")
        first = athlete_rows.iloc[0]
        sex, sport, city, state = first["sex"], first["sport"], first["city"], first["state"]

        n_previous_concussions = 0
        concussion_number = 0

        for _, year_row in athlete_rows.iterrows():
            elite_year = int(year_row["elite_year"])
            games_played = int(year_row["games_played"])
            schedule = generate_season_schedule(games_played, elite_year)
            recovery_end_date = None  # reset at start of each season

            for exposure in schedule:
                exp_date = exposure["date"]
                exp_type = exposure["exposure_type"]

                is_concussed = 1 if (recovery_end_date is not None and exp_date <= recovery_end_date) else 0

                all_exposures_list.append({
                    "athlete_id": athlete_id,
                    "sex": sex,
                    "sport": sport,
                    "city": city,
                    "state": state,
                    "elite_year": elite_year,
                    "exposure_date": exp_date,
                    "exposure_type": exp_type,
                    "concussion": 0,
                    "n_previous_concussions": n_previous_concussions,
                    "is_concussed": is_concussed,
                })

                if is_concussed:
                    continue

                base_rate = rates_lookup[(sport, sex, exp_type)]
                p = min(1.0, get_concussion_probability(base_rate, n_previous_concussions) * global_scale_factor)

                if np.random.random() < p:
                    all_exposures_list[-1]["concussion"] = 1
                    details = simulate_concussion_details(n_previous_concussions)
                    days_out = details["days_out"]
                    return_to_play_date = exp_date + timedelta(days=days_out)
                    recovery_end_date = return_to_play_date
                    concussion_number += 1
                    n_previous_concussions += 1

                    concussion_events_list.append({
                        "athlete_id": athlete_id,
                        "sex": sex,
                        "sport": sport,
                        "city": city,
                        "state": state,
                        "elite_year": elite_year,
                        "concussion_number": concussion_number,
                        "n_previous_concussions": n_previous_concussions - 1,  # count before this event
                        "exposure_type": exp_type,
                        "concussion_date": exp_date,
                        "return_to_play_date": return_to_play_date,
                        "days_out": days_out,
                        "scat5_initial": details["scat5_initial"],
                        "scat5_return": details["scat5_return"],
                    })

    all_exposures_df = pd.DataFrame(all_exposures_list)
    int_cols_exp = ["concussion", "n_previous_concussions", "is_concussed", "elite_year"]
    all_exposures_df[int_cols_exp] = all_exposures_df[int_cols_exp].astype(int)

    if concussion_events_list:
        concussions_df = pd.DataFrame(concussion_events_list)
        int_cols_con = ["concussion_number", "n_previous_concussions", "days_out", "scat5_initial", "scat5_return"]
        concussions_df[int_cols_con] = concussions_df[int_cols_con].astype(int)
    else:
        concussions_df = pd.DataFrame(columns=[
            "athlete_id", "sex", "sport", "city", "state", "elite_year",
            "concussion_number", "n_previous_concussions", "exposure_type",
            "concussion_date", "return_to_play_date", "days_out", "scat5_initial", "scat5_return",
        ])

    return all_exposures_df, concussions_df




def calibrate_and_validate(concussions_df, athletes_df, all_exposures_df):
    print("\n" + "=" * 60)
    print("CALIBRATION & VALIDATION")
    print("=" * 60)

    print(f"\nTotal exposures: {len(all_exposures_df)}")
    print(all_exposures_df["exposure_type"].value_counts().to_string())

    n_athletes = athletes_df["athlete_id"].nunique()
    n_concussions = len(concussions_df)
    print(f"\nTotal concussions: {n_concussions}")
    print(f"Total athletes:    {n_athletes}")

    mean_per_athlete = n_concussions / n_athletes if n_athletes else 0
    print(f"Mean concussions per athlete: {mean_per_athlete:.3f}  (target: ~0.28)")

    if n_concussions > 0:
        median_days = concussions_df["days_out"].median()
        print(f"Median days_out: {median_days}  (target: ~9)")

        print("\nConcussions by sport and sex:")
        print(pd.crosstab(concussions_df["sport"], concussions_df["sex"]).to_string())

        s = concussions_df["scat5_initial"]
        print(f"\nscat5_initial — min: {s.min()}  max: {s.max()}  mean: {s.mean():.1f}  median: {s.median():.1f}")

        d = concussions_df["days_out"]
        print(f"days_out      — min: {d.min()}  max: {d.max()}  mean: {d.mean():.1f}  median: {d.median():.1f}")

        print("\nSample concussion records (5):")
        sample = concussions_df.sample(min(5, n_concussions), random_state=0)
        print(sample.to_string(index=False))
    else:
        print("No concussions generated.")




if __name__ == "__main__":
    athletes_df, rates_df = load_data()
    all_exposures_df, concussions_df = run_simulation(athletes_df, rates_df, seed=42, global_scale_factor=1.7)

    all_exposures_df.to_csv(DATA_DIR / "processed" / "all_exposures.csv", index=False)
    concussions_df.to_csv(DATA_DIR / "processed" / "simulated_concussion_data.csv", index=False)
    print("Saved all_exposures.csv and simulated_concussion_data.csv")

    calibrate_and_validate(concussions_df, athletes_df, all_exposures_df)
