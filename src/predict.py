"""Load the saved pipeline and predict a student's writing score."""
from pathlib import Path
import argparse
import pandas as pd
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "student_performance_model.joblib"

def main():
    parser = argparse.ArgumentParser(description="Predict a student's writing score.")
    parser.add_argument("--gender")
    parser.add_argument("--race")
    parser.add_argument("--parental")
    parser.add_argument("--lunch")
    parser.add_argument("--prep")
    parser.add_argument("--math", type=float)
    parser.add_argument("--reading", type=float)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run 'python src/train.py' first.")

    model = load(MODEL_PATH)
    values = [args.gender, args.race, args.parental, args.lunch,
              args.prep, args.math, args.reading]

    if any(value is None for value in values):
        print("Enter the student's details.")
        values = [
            input("Gender (female/male): ").strip(),
            input("Race/ethnicity (e.g. group B): ").strip(),
            input("Parental education (e.g. bachelor's degree): ").strip(),
            input("Lunch (standard/free or reduced): ").strip(),
            input("Test preparation (completed/none): ").strip(),
            float(input("Math score: ")),
            float(input("Reading score: ")),
        ]

    columns = [
        "gender", "race/ethnicity", "parental level of education",
        "lunch", "test preparation course", "math score", "reading score"
    ]
    sample = pd.DataFrame([values], columns=columns)
    prediction = float(model.predict(sample)[0])
    print(f"\nPredicted writing score: {prediction:.2f} / 100")

if __name__ == "__main__":
    main()
