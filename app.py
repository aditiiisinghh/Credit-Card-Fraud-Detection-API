from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
from model import FEATURES, train

@asynccontextmanager
async def lifespan(app):
    app.state.model, app.state.metrics = train()
    yield

app = FastAPI(title='Transaction Fraud Classification', version='1.0.0', lifespan=lifespan)

class Transaction(BaseModel):
    amount: float = Field(ge=0, le=1000000)
    hour: int = Field(ge=0, le=23)
    transactions_24h: int = Field(ge=0, le=10000)
    distance_km: float = Field(ge=0, le=100000)

class Prediction(BaseModel):
    probability: float
    flagged: bool

@app.get('/health')
def health():
    return {'status': 'ready'}

@app.get('/metrics')
def metrics():
    return app.state.metrics

@app.post('/predict', response_model=Prediction)
def predict(transaction: Transaction):
    frame = pd.DataFrame([transaction.model_dump()], columns=FEATURES)
    probability = float(app.state.model.predict_proba(frame)[0, 1])
    return Prediction(probability=probability, flagged=probability >= 0.5)
