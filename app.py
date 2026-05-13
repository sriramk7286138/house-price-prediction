from fastapi import FastAPI
from pydantic import BaseModel
from joblib import load
import numpy as np

scaler=load('scaler.pkl')
model=load('house_price_model.pkl')

class HouseData(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    age: int
    income_level_low: int

app = FastAPI()

@app.post("/predict")
def predict_price(data: HouseData):
    features = np.array([[data.area, data.bedrooms, data.bathrooms, data.age, data.income_level_low]])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)
    return {"predicted_price": float(prediction[0])}
