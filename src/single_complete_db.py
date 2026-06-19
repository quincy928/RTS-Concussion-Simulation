import pandas as pd
import os

def create_final_table(athlete_file, concussion_file, output_file="final_table.csv"):
    athlete_df = pd.read_csv(athlete_file)
    concussion_df = pd.read_csv(concussion_file)

    merged_df = pd.merge(
        concussion_df,
        athlete_df,
        on=["athlete_id", "sex", "elite_year"],
        how="left"  # keeps all concussion rows
    )

    # reorder columns for readability
    cols = [
        "athlete_id", "sex", "sport", "elite_year",
        "concussion_number", "n_previous_concussions",
        "exposure_type", "concussion_date", "return_to_play_date", "days_out",
        "scat5_initial", "scat5_return",
        "games_played", "height_cm", "birthdate",
        "city", "state"
    ]

    cols = [col for col in cols if col in merged_df.columns]
    merged_df = merged_df[cols]

    merged_df.to_csv(output_file, index=False)

    print(f"Final table saved to {output_file}")
    return merged_df

def main():
    base_path = "data/processed"

    athlete_file = os.path.join(base_path, "athlete_data.csv")
    concussion_file = os.path.join(base_path, "simulated_concussion_data.csv")
    output_file = os.path.join(base_path, "final_table.csv")

    create_final_table(athlete_file, concussion_file, output_file)


if __name__ == "__main__":
    main()