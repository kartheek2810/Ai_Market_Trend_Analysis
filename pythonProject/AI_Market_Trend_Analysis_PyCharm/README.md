# AI Market Trend Analysis (PyCharm-ready)
This project analyzes Amazon product & review data (`amazon.csv`) to produce trend insights, basic sentiment analysis, product clustering, and a Streamlit dashboard. Designed to be opened and run in **PyCharm**.

## Structure
- `data/` - raw and processed data
- `src/` - Python modules (data loading, EDA, models, sentiment)
- `dashboard/` - Streamlit app
- `main.py` - orchestrator to run preprocessing, EDA, modeling
- `requirements.txt` - Python dependencies

## How to run (in PyCharm)
1. Create a new project in PyCharm and set the project root to this folder (or open it).
2. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your `amazon.csv` in `data/raw/amazon.csv` (a copy is already provided if uploaded).
4. Run preprocessing & pipeline:
   ```bash
   python main.py
   ```
5. Run the dashboard locally:
   ```bash
   streamlit run dashboard/app.py
   ```
