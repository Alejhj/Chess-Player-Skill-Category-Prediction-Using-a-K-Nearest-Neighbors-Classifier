Project files
Keep these files in the same folder:
  chess_skill_knn_analysis.py
  chess_skill_final_dataset_125.csv
  README_Chess_Skill_KNN_Updated.md

The CSV must contain these exact columns:
  Username
  Elo Category
  Total Rapid Games Played (Last 90 Days)
  Win Percentage
  Draw Percentage
  Accuracy Percentage

Required Python libraries
The project uses:
  `pandas` for loading, validating, summarizing, and exporting data
  `matplotlib` for graphs and the confusion matrix
  `scikit-learn` for splitting, scaling, tuning, training, and evaluation
  `joblib` for saving the trained pipeline

Install them with:
  python -m pip install pandas matplotlib scikit-learn joblib


Recommended virtual environment
  python -m venv .venv
  .venv\Scripts\activate
  python -m pip install --upgrade pip
  python -m pip install pandas matplotlib scikit-learn joblib

Exit the environment later with:
  deactivate


Running the program

Open a terminal in the project folder and run:
  python chess_skill_knn_analysis.py

The default input file is:
  chess_skill_final_dataset_125.csv

The default output folder is:
  chess_knn_outputs_125