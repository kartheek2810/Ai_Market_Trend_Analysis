from src.data_loader import load_and_preprocess
from src.eda import run_eda
from src.sentiment import add_sentiment_scores
from src.models import run_clustering
import pathlib
import shutil

DATA_DIR = pathlib.Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Assumes amazon.csv is present at data/raw/amazon.csv
    df = load_and_preprocess(RAW_DIR / "amazon.csv", save_path=PROCESSED_DIR / "cleaned_amazon.csv")
    df = add_sentiment_scores(df, save_path=PROCESSED_DIR / "with_sentiment.csv")
    run_eda(df, out_dir=pathlib.Path("reports") / "figures")
    run_clustering(df, save_model_path=pathlib.Path("models") / "kmeans_products.joblib")

if __name__ == '__main__':
    main()
