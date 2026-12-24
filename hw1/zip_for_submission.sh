#!/bin/bash

# Zip the files for submission
# Usage: ./zip_for_submission.sh
#
# Gradescope expects a zip named hw1_submission.zip containing:
#   model.py            architecture, get_best_model(), and predict()
#   train.py            training loop
#   vectorizer.joblib   fitted CountVectorizer (original or modified)
#   best_model.pt       weights that get_best_model() must be able to load
#   requirements.txt    or pyproject.toml, listing Python dependencies
#   hw1_report.pdf      short written report
#
# If you change preprocessing or add helper modules that eval.py / the
# autograder will import, add those files to the zip command below.

# If you have additional files, you need to add them to this script
if [ -f pyproject.toml ]; then
  # Prefer pyproject.toml when the project is managed with uv.
  zip -r hw1_submission.zip model.py train.py vectorizer.joblib best_model.pt pyproject.toml requirements.txt hw1_report.pdf
elif [ -f requirements.txt ]; then
  # Default pip workflow used by this homework.
  zip -r hw1_submission.zip model.py train.py vectorizer.joblib best_model.pt requirements.txt hw1_report.pdf
else
  echo "Error: No dependencies file found. Please provide either \`pyproject.toml\` or \`requirements.txt\`." >&2
  exit 1
fi

echo "Zipped files for submission: hw1_submission.zip"
