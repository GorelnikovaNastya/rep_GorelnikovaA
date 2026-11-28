from pathlib import Path
import pickle

import pandas as pd
import uvicorn
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field


app = FastAPI(
title="Прогноз стоимости недвижимости",
description="Учебный API",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "realty_model.pkl"

with open(MODEL_PATH, "rb") as file:
    saved = pickle.load(file)

model = saved["model"]
features = saved["features"]


class ModelRequestData(BaseModel):
    total_square: float = Field(
    ...,
    gt=0,
    description="Общая площадь квартиры в м²",
    )
    rooms: int = Field(
    ...,
    ge=0,
    description="Количество комнат",
    )


class Result(BaseModel):
    result: float


def predict_price(total_square: float, rooms: int) -> float:
    input_df = pd.DataFrame(
    {
    "total_square": [total_square],
    "rooms": [rooms],
    }
    )

    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    return float(prediction)


@app.get("/health")
def health():
    return {"message": "It's good!"}


@app.get("/predict_get", response_model=Result)
def predict_get(
total_square: float = Query(..., gt=0),
rooms: int = Query(..., ge=0),
):
    prediction = predict_price(total_square, rooms)

    return Result(result=prediction)


@app.post("/predict_post", response_model=Result)
def predict_post(data: ModelRequestData):
    prediction = predict_price(
    total_square=data.total_square,
    rooms=data.rooms,
    )

    return Result(result=prediction)


if __name__ == "__main__":
    uvicorn.run(
    app,
    host="127.0.0.1",
    port=8000,
    )