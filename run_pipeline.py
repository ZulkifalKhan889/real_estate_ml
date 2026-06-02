"""
run_pipeline.py
===============
Master script — runs the full ML pipeline in order.
Run this ONCE before launching the app.

Usage:
    python run_pipeline.py
"""

import subprocess
import sys
import os

STEPS = [
    ("1_scraper.py",       "Step 1/4 — Data Scraping"),
    ("2_eda.py",           "Step 2/4 — EDA"),
    ("3_preprocessing.py", "Step 3/4 — Preprocessing & Feature Engineering"),
    ("4_modeling.py",      "Step 4/4 — Model Training & Evaluation"),
]

def run(script, label):
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"\n❌ {script} failed. Check errors above.")
        sys.exit(1)
    print(f"✅ {script} complete.")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

for script, label in STEPS:
    run(script, label)

print("\n" + "="*55)
print("  ✅ FULL PIPELINE COMPLETE")
print("  Model saved → models/final_model.pkl")
print("  Plots saved → outputs/")
print("  Data  saved → data/")
print("\n  To launch the app:")
print("  streamlit run app/app.py")
print("="*55)
