# DATA3800 Pollen Prediction

Machine learning project for predicting daily birch and grass pollen concentrations in Zurich using historical pollen and weather data.

The project compares Baseline, Linear Regression, CatBoost and XGBoost models and includes a small GenAI-based pollen assistant.

## 1. Install the project

The project requires Python 3.13 and Poetry.

From the project root, install the dependencies:

```bash
poetry install --no-root
```

The main dataset should be located at:

```text
data/full_pollen_and_weather_data_Zurich.csv
```

## 2. Run the modelling notebooks

The complete modelling pipelines are located in:

```text
notebooks/birch_full_pipeline.ipynb
notebooks/grass_full_pipeline.ipynb
```

The notebooks include preprocessing, model training, evaluation, model comparison and visualisations.

In VS Code, select the Python kernel/interpreter associated with the project's Poetry environment before running the notebook.

If `ipykernel` is missing:

```bash
poetry run pip install ipykernel
```

Birch pollen is evaluated during the March–May season.

Grass pollen is evaluated during the April–September season.

## 3. Individual model files

The original model implementations are available in the `models/` directory.

Example:

```bash
poetry run python models/LinearRegression_bjork.py
```

```bash
poetry run python models/Catboost_gress.py
```

The project contains:

```text
Baseline
Linear Regression
CatBoost
XGBoost
```

for both birch and grass pollen.

## 4. Prediction files

The pollen assistant reads pre-generated model predictions from:

```text
models/predikert_bjork.csv
models/predikert_gress.csv
```

The selected final machine learning models are:

```text
Birch: Linear Regression
Grass: CatBoost
```

## 5. Start the FastAPI server

Open a terminal in the project root and run:

```bash
poetry run python -m uvicorn genAi.server:app --reload
```

The API will normally run at:

```text
http://127.0.0.1:8000
```

## 6. Start the pollen assistant

Open a second terminal.

Set the Gemini API key.

### macOS / Linux

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
poetry run python genAi/gui.py
```

### Windows PowerShell

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
poetry run python genAi/gui.py
```

NiceGUI will display a local address in the terminal. Open this address in a browser.

Example questions:

```text
Bjørk 12.04.2025
Gress 12.05.2026
```