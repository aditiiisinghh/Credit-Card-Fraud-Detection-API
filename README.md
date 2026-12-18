# Credit Card Fraud Detection API

A local transaction classification demonstration using a reproducible synthetic dataset and logistic regression.

## Getting started

Prerequisites include Python 3.12 or newer. Run the following from the repository root.

```sh
python -m pip install -r requirements.txt
uvicorn app:app --reload
```

## Usage

Open /docs for interactive API documentation. POST /predict with amount, hour, transactions_24h and distance_km. GET /metrics reports held-out average precision, precision and recall. Synthetic labels do not establish real-world fraud detection performance. This demo is not intended for financial decisions.

## Architecture

model.py generates data, trains a scikit-learn pipeline and evaluates held-out predictions. app.py exposes health, metrics and prediction endpoints. tests/ exercises the API.

## Verification

```sh
python -m pytest
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local checks and issue guidance.

## License and attribution

Code is available under the [MIT License](LICENSE). Dependencies retain their respective licenses. This is an independent educational implementation by Aditi Singh.
