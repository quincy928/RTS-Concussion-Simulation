import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
ATHLETE_DATA = DATA_DIR / "processed" / "athlete_data.csv"
CONCUSSION_RATES = DATA_DIR / "raw" / "concussion_rates_by_sport_sex.csv"


def merge_athlete_concussion_rates(athlete_df, rates_df):
    return athlete_df.merge(rates_df, on=["sport", "sex"], how="left")


def main():
    athlete_df = pd.read_csv(ATHLETE_DATA)
    rates_df = pd.read_csv(CONCUSSION_RATES)

    df = merge_athlete_concussion_rates(athlete_df, rates_df)
    print(df.head().to_string())

    print("\nConcussion rate per sport/sex combo:")
    print(df.groupby(["sport", "sex"])["concussion_rate_per_1000_AE"].first().reset_index().to_string(index=False))
    print(f"\nNull concussion rates: {df['concussion_rate_per_1000_AE'].isna().sum()}")


if __name__ == "__main__":
    main()