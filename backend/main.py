import os
from io import StringIO
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="QuakeShield",
)

origins = ["http://localhost:5500", "http://127.0.0.1:5500"]
if os.getenv("FRONTEND_URL"):
    origins.append(os.environ["FRONTEND_URL"].rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)

file = Path(__file__).with_name("model.joblib")
bundle = joblib.load(file)
model = bundle["model"]
choices = bundle["choices"]
limits = bundle["limits"]
example = bundle["example"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/fields")
def fields():
    return {"choices": choices, "limits": limits, "example": example}


def check_building(row, number):
    if row.keys() != example.keys():
        raise HTTPException(422, f"Row {number} needs exactly the fields shown in /fields.")

    for name, options in choices.items():
        value = row[name]
        if type(value) != type(options[0]) or value not in options:
            raise HTTPException(422, f"Row {number} has an invalid value for {name}.")

    for name, bounds in limits.items():
        low, high = bounds
        value = row[name]
        if type(value) != int or not low <= value <= high:
            raise HTTPException(422, f"Row {number} needs an integer from {low} to {high} for {name}.")


def get_predictions(rows):
    for number, row in enumerate(rows, start=1):
        check_building(row, number)

    data = pd.DataFrame(rows, columns=list(example))
    scores = model.predict_proba(data)[:, 1]

    results = []
    for score in scores:
        if score > 0.5:
            group = "Grades 4–5"
        else:
            group = "Grades 1–3"
        results.append({"group": group, "severe_score": float(score)})

    return results


@app.post("/predict")
def predict(row: dict = Body(openapi_examples={"building": {"value": example}})):
    return get_predictions([row])[0]


@app.post("/compare")
def compare(first: dict, second: dict):
    results = get_predictions([first, second])
    return {"first": results[0], "second": results[1]}


@app.post("/bulk-predict")
def bulk_predict(csv_text: str = Body(media_type="text/csv", max_length=1000000)):
    try:
        data = pd.read_csv(StringIO(csv_text), nrows=1001, index_col=False)
    except ValueError:
        raise HTTPException(422, "Could not read the CSV.")

    if len(data) < 1 or len(data) > 1000:
        raise HTTPException(422, "Send between 1 and 1,000 buildings.")

    rows = data.to_dict(orient="records")
    return get_predictions(rows)
