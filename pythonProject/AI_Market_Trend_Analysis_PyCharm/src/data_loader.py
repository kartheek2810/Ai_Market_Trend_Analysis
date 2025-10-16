import pandas as pd
import numpy as np

def _to_numeric(x):
    try:
        return float(str(x).replace(',', '').replace('₹','').strip())
    except:
        return np.nan

def load_and_preprocess(path='data/raw/amazon.csv', save_path=None):
    """Load CSV, basic cleaning, and return DataFrame."""
    df = pd.read_csv(path)
    # Basic cleaning: strip column names
    df.columns = [c.strip() for c in df.columns]
    # Normalize price columns
    if 'discounted_price' in df.columns:
        df['discounted_price'] = df['discounted_price'].apply(_to_numeric)
    if 'actual_price' in df.columns:
        df['actual_price'] = df['actual_price'].apply(_to_numeric)
    # Fill or compute discount percentage
    if 'discount_percentage' in df.columns:
        df['discount_percentage'] = pd.to_numeric(df['discount_percentage'], errors='coerce')
    else:
        df['discount_percentage'] = np.nan
    # Ratings
    if 'rating' in df.columns:
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

    # Drop duplicates and rows with no product id
    if 'product_id' in df.columns:
        df = df.dropna(subset=['product_id'])
        df = df.drop_duplicates(subset=['product_id', 'review_id'], keep='first')

    # Create derived features
    df['price_final'] = df['discounted_price'].fillna(df['actual_price'])
    df['has_review'] = df['review_content'].notna()

    if save_path is not None:
        df.to_csv(save_path, index=False)
    return df
