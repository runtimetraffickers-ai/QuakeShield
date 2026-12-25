# QuakeShield

**Building damage classification for the 2015 Gorkha earthquake in Nepal**

QuakeShield uses 23 building characteristics to estimate whether a surveyed building experienced **Grade 4 or 5 damage**. The dashboard lets you explore the original damage grades, compare two building profiles, or score a CSV of up to 1,000 buildings.

[Run locally](#run-locally) · [Model results](#model-results) · [API](#api) · [Retrain the model](#retrain-the-model) · [Deployment](#deployment)

> [!IMPORTANT]
> This is a classroom project based on one historical earthquake. It cannot predict when an earthquake will occur, simulate a different magnitude, or determine whether a building is safe to occupy.

## Try the dashboard

| View | What you can do |
|---|---|
| **Overview** | Switch between counts and percentages for the five damage grades. Explore damage by foundation type and review model performance. |
| **Predict** | Edit a building's age, dimensions, district, construction details and materials to get a damage group and model score. |
| **Compare** | Copy building A into building B, change one feature, and compare the scores side by side. |
| **Batch CSV** | Download a two-row template, upload your own records and export predictions in the original row order. |

For a quick demonstration, open **Compare**, select **Copy A**, and change only the age of building B. The difference shows how the model responds to that input. It cannot establish that age caused a change in damage.

## Run locally

Use Python 3.12 and PowerShell. The saved model is included in the project, so you can run predictions without downloading the training dataset.

### 1. Start FastAPI

If you already have the repository open, skip the first two commands.

```powershell
git clone https://github.com/runtimetraffickers-ai/QuakeShield.git
cd QuakeShield
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Open [the health check](http://localhost:8000/health). A working API returns `{"status":"ok"}`.

### 2. Start the frontend

Leave the first terminal running. Open a second terminal in the project root and run

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory public
```

Open [QuakeShield](http://localhost:5500) and check for **API online**. If the page shows **Demo mode**, open connection settings and enter `http://localhost:8000`. Demo mode supports two saved examples. Custom inputs and batch uploads require the API.

## Model results

The selected Random Forest correctly classified **7,730 of 10,000** held-out buildings. It detected **5,009 of 6,031** severe cases and missed **1,022**.

| Metric | Result |
|---|---:|
| Majority-class baseline, five-fold macro F1 | 37.62% |
| Random Forest, five-fold macro F1 | 75.38% |
| Test macro F1 | 76.05% |
| Test accuracy | 77.30% |
| Severe damage precision | 80.05% |
| Severe damage recall | 83.05% |

### Confusion matrix

Rows show the recorded damage group. Columns show the prediction.

| Recorded group | Predicted Grades 1–3 | Predicted Grades 4–5 |
|---|---:|---:|
| Grades 1–3 | 2,721 | 1,248 |
| Grades 4–5 | 1,022 | 5,009 |

The test macro F1 was 0.67 percentage points above the cross-validation average. Both samples came from the same survey. These scores do not measure performance in another region or earthquake.

## Data and training

The [Earthquake Magnitude, Damage and Impact dataset](https://www.kaggle.com/datasets/arashnic/earthquake-magnitude-damage-and-impact) contains several survey files. QuakeShield uses only `csv_building_structure.csv`. It contains 762,106 buildings across 11 districts. Removing 12 records without a damage grade leaves 762,094 labeled buildings.

| Class | Survey grades | Buildings | Share |
|---|---|---:|---:|
| 0 | Grades 1–3 | 302,484 | 39.69% |
| 1 | Grades 4–5 | 459,610 | 60.31% |

The project groups Grades 4 and 5 as severe. Grade 3 can still represent substantial damage.

1. **Split the data.** A stratified sample of 50,000 records supplied 40,000 training rows and 10,000 pilot validation rows. The final test set uses 10,000 separate records from outside that sample. The splits use the original five grades and seed `42`.
2. **Prevent leakage.** The model excludes post-earthquake height, remaining floors, observed condition and proposed repairs. It also excludes building, municipality and ward identifiers. District is retained as a category.
3. **Fit one pipeline.** A `ColumnTransformer` preprocesses the 23 inputs inside each training fold. A Random Forest learns from the transformed features.
4. **Select the model.** `GridSearchCV` compares four settings across five stratified folds. Macro F1 gives equal weight to the two classes. The search runs 20 fits, then refits the winner on the full training set. The baseline has five separate fits.
5. **Evaluate and save.** The training script evaluates the selected pipeline on the held-out set, saves it with the form metadata, then reloads it for a sample prediction.

| Input group | Count | Preprocessing |
|---|---:|---|
| Numeric | 4 | Treat age 999 as missing, fill with training medians and standardize |
| Categorical | 8 | Fill with the most frequent value and apply one-hot encoding |
| Binary material flags | 11 | Fill with the most frequent value |

Treating age 999 as missing is a project assumption. The survey convention has not been verified.

| Parameter | Values tested | Selected |
|---|---|---|
| `model__max_depth` | 12, 18 | 18 |
| `model__class_weight` | `None`, `balanced` | `balanced` |

Every candidate uses 40 trees and `random_state=42`. The `model__` prefix directs each parameter to the classifier step inside the pipeline.

## API

Explore the [interactive FastAPI documentation](http://localhost:8000/docs) while the backend is running.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check service availability |
| GET | `/fields` | Get accepted categories, numeric limits and a valid example |
| POST | `/predict` | Score one building submitted as JSON |
| POST | `/compare` | Score two JSON objects named `first` and `second` |
| POST | `/bulk-predict` | Score 1–1,000 rows sent as raw `text/csv` |

### Send a sample prediction from PowerShell

```powershell
$api = "http://localhost:8000"
$fields = Invoke-RestMethod "$api/fields"
$body = $fields.example | ConvertTo-Json
Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body $body
```

The response contains `group` and `severe_score`. A score above 0.5 maps to Grades 4–5. The score is uncalibrated and should not be interpreted as a verified probability of damage.

For CSV uploads, keep all 23 headers from the template and omit IDs and damage labels. The frontend accepts files up to 1 MB. A validation error identifies the row or field to check.

## Retrain the model

Place the original CSV or its single-file ZIP in the local `data/` directory. The loader accepts `data/csv_building_structure.csv` or `data/csv_building_structure.zip`.

```powershell
.\.venv\Scripts\python.exe ML/train.py
```

Training replaces `backend/model.joblib`. Restart FastAPI to load the new model. The dashboard's historical charts and evaluation metrics are embedded in `public/index.html`, so update them separately if the dataset or results change.

To run the exploratory notebook in VS Code, install the optional notebook tools and select the project's virtual environment as the kernel.

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib ipykernel
```

## Project files

| Path | Responsibility |
|---|---|
| `ML/eda.ipynb` | Explore survey records and visualize training data |
| `ML/data.py` | Load the data, create the target and reproduce the split |
| `ML/preprocessing.py` | Define the unfitted preprocessing steps |
| `ML/train.py` | Train, tune, evaluate and save the pipeline |
| `backend/main.py` | Validate requests and serve predictions |
| `backend/model.joblib` | Store the fitted pipeline, input choices, limits and example |
| `public/index.html` | Render the dashboard and call the API |
| `main.py` | Expose the FastAPI app from the repository root |
| `requirements.txt` | List Python runtime dependencies |
| `vercel.json` | Exclude training and development files from the function bundle |

## Deployment

The repository is configured for a single Vercel project. Import the repository using its root directory, keep the model in `backend/`, and serve the frontend from `public/`. The deployed frontend should call the API on the same origin.

After deployment, check `/health`, open `/index.html`, and submit a sample prediction. If the dashboard points to localhost, clear the saved API address in connection settings and enter the deployed origin.

[FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi) · [Python runtime](https://vercel.com/docs/functions/runtimes/python)
