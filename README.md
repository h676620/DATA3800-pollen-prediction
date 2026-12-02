# DATA3800 Pollen Prediction

Machine learning project for predicting daily birch and grass pollen concentrations in Zurich using historical pollen and weather data.

The project compares Baseline, Linear Regression, CatBoost and XGBoost models and includes a GenAI-based pollen assistant.

## 1. Install the project


The project requires:
- Python 3.13
- Poetry

Check that they are installed:

```bash
python3 --version
poetry --version
```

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

In VS Code, open the notebook and select the Python kernel/interpreter associated with the project's Poetry environment before running it.

Birch pollen is evaluated during the March–May season.

Grass pollen is evaluated during the April–September season.

## 3. Individual model files

The original model implementations are available in the `models/` directory.

Examples:

```bash
poetry run python models/LinearRegression_bjork.py
```

```bash
poetry run python models/Catboost_gress.py
```

The project contains the following models for both birch and grass pollen:

```text
Baseline
Linear Regression
CatBoost
XGBoost
```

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

# How to run the Pollen Assistant

# API_KEY:
You can find the API_KEY under referances in the Rapport

## 5. Start the FastAPI server

Open a terminal in the project root and run:

```bash
poetry run python -m uvicorn genAi.server:app --reload
```

The API will normally run at:

```text
http://127.0.0.1:8000
```

Keep this terminal running while using the pollen assistant.

## 6. Start the pollen assistant with NiceGUI

Open a second terminal in the project root.

Set the Gemini API key and start the GUI.

### macOS / Linux

replace API_KEY with the actual key (in the rapport)

```bash
export GEMINI_API_KEY="API_KEY"
poetry run python genAi/gui.py
```

### Windows PowerShell

```powershell
$env:GEMINI_API_KEY="API_KEY"
poetry run python genAi/gui.py
```

NiceGUI will display a local address in the terminal. Open this address in a browser.

Example questions:

```text
Bjørk 12.04.2025
Gress 12.05.2026
```

## Alternative: Run the GenAI assistant in the terminal

The assistant can also be used without NiceGUI.

Make sure the FastAPI server from step 5 is running, then open another terminal.

### macOS / Linux

```bash
export GEMINI_API_KEY="API_KEY"
poetry run python genAi/bir_genai.py
```

### Windows PowerShell

```powershell
$env:GEMINI_API_KEY="API_KEY"
poetry run python genAi/bir_genai.py
```

You can then interact with the pollen assistant directly in the terminal.

# Troubleshooting

### Dependencies are missing

Make sure all project dependencies are installed:

```bash
poetry install --no-root
```

Then try running the application again.

### NiceGUI installation problems on macOS

If installation fails because of system dependencies, install `pkgconf` and OpenSSL using Homebrew:

```bash
brew install pkgconf openssl
```

Then install the project dependencies again:

```bash
poetry install --no-root
```

If NiceGUI still does not work, the GenAI assistant can be run directly in the terminal using the alternative method described above.

### Notebook kernel is not available

Open the notebook in VS Code and select the Python interpreter associated with the project's Poetry environment.

`ipykernel` is included as a development dependency and should be installed automatically with:

```bash
poetry install --no-root
```

### NiceGUI does not start

The pollen assistant can still be run directly in the terminal:

```bash
export GEMINI_API_KEY="API_KEY"
poetry run python genAi/bir_genai.py
```

Make sure the FastAPI server is also running in another terminal.