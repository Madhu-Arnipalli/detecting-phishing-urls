# Phishing URL Detector

This repository contains a Streamlit web application to detect phishing URLs using a Random Forest classifier.

## What is included

- `extract_features.py` — URL feature extraction.
- `train_model.py` — train a Random Forest model, save `model.pkl`, and export performance metrics.
- `app.py` — Streamlit application with a two-page flow: URL check and result/history.
- `requirements.txt` — Python dependencies.

## Usage

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Add your dataset in `phishing_dataset.csv` with two columns: `url` and `label`.
   - `label` should be `1` for phishing and `0` for safe.

3. Train the model:

```bash
python train_model.py --dataset phishing_dataset.csv
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

## App Flow

- **Page 1**: Enter a URL and click **Check URL**.
- **Page 2**: View the prediction and the history of checked URLs.

## Notes

If `phishing_dataset.csv` is missing, the training script will use a small sample dataset so the app can still run.
