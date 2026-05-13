from fastapi import FastAPI
from pydantic import BaseModel, Field
from joblib import load
import numpy as np

scaler=load('scaler.pkl')
model=load('house_price_model.pkl')

class HouseData(BaseModel):
    area: int = Field(..., ge=1000, description="Area must be at least 1000")
    bedrooms: int = Field(..., ge=1, description="Bedrooms must be at least 1")
    bathrooms: int = Field(..., ge=1, description="Bathrooms must be at least 1")
    age: int = Field(..., ge=5, description="Age must be at least 5")
    income_level_low: int = Field(..., ge=0, le=1, description="Income level must be 0 or 1")

app = FastAPI()

@app.post("/predict")
def predict_price(data: HouseData):
    features = np.array([[data.area, data.bedrooms, data.bathrooms, data.age, data.income_level_low]])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)
    return {f"predicted_price": f"Rs {np.round(float(prediction[0]), 2)}"}
