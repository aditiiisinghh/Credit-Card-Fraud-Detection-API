from fastapi.testclient import TestClient
from app import app
from model import sample_data

def test_dataset_reproducible():
    a, labels = sample_data()
    b, other = sample_data()
    assert a.equals(b)
    assert (labels == other).all()
    assert 0 < labels.sum() < len(labels)

def test_prediction_and_validation():
    with TestClient(app) as client:
        assert client.get('/health').json()['status'] == 'ready'
        payload = {'amount': 100, 'hour': 12, 'transactions_24h': 3, 'distance_km': 10}
        response = client.post('/predict', json=payload)
        assert response.status_code == 200
        assert 0 <= response.json()['probability'] <= 1
        assert client.get('/metrics').json()['average_precision'] > 0
        assert client.post('/predict', json={**payload, 'hour': 24}).status_code == 422
        assert client.post('/predict', json={}).status_code == 422
