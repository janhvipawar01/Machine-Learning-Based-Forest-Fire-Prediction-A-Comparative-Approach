"""Predict forest fire occurrence for a single observation.

Usage:
    python src/predict.py --oxygen 40 --temperature 45 --humidity 20
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "forest_fire.pkl"


def main():
    p = argparse.ArgumentParser(description="EmberCast: predict forest fire occurrence")
    p.add_argument("--oxygen", type=float, required=True, help="Oxygen level")
    p.add_argument("--temperature", type=float, required=True, help="Temperature (deg F)")
    p.add_argument("--humidity", type=float, required=True, help="Relative humidity (%%)")
    args = p.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run `python src/train.py` first.")

    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame(
        [[args.oxygen, args.temperature, args.humidity]],
        columns=["Oxygen", "Temperature", "Humidity"],
    )
    label = int(model.predict(row)[0])
    print("Prediction :", "FIRE LIKELY" if label == 1 else "No fire expected")
    if hasattr(model, "predict_proba"):
        print(f"Fire probability: {model.predict_proba(row)[0][1]:.1%}")


if __name__ == "__main__":
    main()
