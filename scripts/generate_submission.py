"""
generate_submission.py — Leaderboard Submission File Generator
Course-provided script for generating the ILIAS submission file.

Usage:
    python scripts/generate_submission.py <features.pkl> <prediction.pkl> \
        <Student_ID> <FirstName> <LastName> <Nickname>

Example:
    python scripts/generate_submission.py data/test1/features.pkl prediction.pkl \
        st123456 Jane Doe "MyNickname"

Notes:
    - Student_ID   : Your "st" number (e.g., st123456).
    - Nickname     : Name displayed on the public leaderboard.
    - Do NOT rename the output file — it is used for automated processing.
"""

import sys
import pickle
import pandas as pd


def load_pkl(path: str):
    with open(path, "rb") as f:
        return pd.read_pickle(f)


def main():
    if len(sys.argv) != 7:
        print(
            "Usage: python scripts/generate_submission.py "
            "<features.pkl> <prediction.pkl> "
            "<Student_ID> <FirstName> <LastName> <Nickname>"
        )
        sys.exit(1)

    features_path = sys.argv[1]
    prediction_path = sys.argv[2]
    student_id = sys.argv[3]
    first_name = sys.argv[4]
    last_name = sys.argv[5]
    nickname = sys.argv[6]

    print(f"Loading features from    : {features_path}")
    print(f"Loading predictions from : {prediction_path}")

    features_df = load_pkl(features_path)
    pred_df = load_pkl(prediction_path)

    # Validate that all test uttids have predictions
    test_ids = set(features_df["uttid"].values)
    pred_ids = set(pred_df["uttid"].values)

    missing = test_ids - pred_ids
    if missing:
        print(f"Warning: {len(missing)} uttids in features are missing from predictions.")

    # Align predictions to the test feature order
    merged = pd.merge(features_df[["uttid"]], pred_df, on="uttid", how="left")

    submission_content = {
        "student_id": student_id,
        "first_name": first_name,
        "last_name": last_name,
        "nickname": nickname,
        "predictions": merged[["uttid", "predictions"]],
    }

    output_filename = f"{student_id}-{first_name}-{last_name}-{nickname}.pkl"

    with open(output_filename, "wb") as f:
        pickle.dump(submission_content, f)

    print("\n" + "=" * 50)
    print("  ✓ Submission file generated successfully!")
    print(f"  Output file : {output_filename}")
    print(f"  Samples     : {len(merged)}")
    print("=" * 50)
    print("  Upload this file to ILIAS. Do NOT rename it.")


if __name__ == "__main__":
    main()
