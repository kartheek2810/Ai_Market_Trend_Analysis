import streamlit as st
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(layout='wide', page_title='AI Market Trend Analysis')

DATA_PATH = Path('data/processed/with_sentiment.csv')

@st.cache_data
def load_data(path=DATA_PATH):
    if not path.exists():
        st.error(f"Processed data not found at {path}. Run main.py first.")
        return pd.DataFrame()
    return pd.read_csv(path)

df = load_data()

st.title('AI Market Trend Analysis — Dashboard (PyCharm)')

if df.empty:
    st.stop()

# ---- KPIs ----
col1, col2, col3 = st.columns(3)
col1.metric('Unique Products', int(df['product_id'].nunique()))
col2.metric('Total Reviews', int(len(df)))
col3.metric('Average Rating', round(df['rating'].mean(), 2) if 'rating' in df.columns else 'N/A')

# ---- Top Categories ----
st.header('Top Categories')
if 'category' in df.columns:
    top_cat = df['category'].value_counts().nlargest(10)
    st.bar_chart(top_cat)

# ---- Price vs Rating ----
st.header('Price vs Rating (sample scatter)')
sample = df.sample(min(1000, len(df)))
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(
    data=sample,
    x='price_final',
    y='rating',
    hue='category' if 'category' in df.columns else None,
    legend=False,
    ax=ax
)
st.pyplot(fig)

# ---- Sentiment Distribution ----
st.header('Sentiment Distribution (compound score)')
if 'compound' in df.columns:
    st.bar_chart(df['compound'].round(2).value_counts().sort_index())

# ---- Search Product ----
st.header('Search Product')
q = st.text_input('Search by product name or id')
if q:
    res = df[
        df['product_name'].str.contains(q, case=False, na=False) |
        df['product_id'].astype(str).str.contains(q)
    ]
    st.dataframe(res[['product_id', 'product_name', 'category', 'price_final', 'rating', 'compound']].head(50))

# ---- Cluster Explainability ----
st.header('Cluster Explainability')

def explain_clusters(kmeans, scaler, features):
    """Return cluster centers in original scale for explainability."""
    centers_scaled = kmeans.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)
    cluster_df = pd.DataFrame(centers, columns=features)
    cluster_df.index = [f"Cluster {i}" for i in range(len(cluster_df))]
    return cluster_df

# Load saved clustering model
model_path = Path("models/kmeans_products.joblib")
if model_path.exists():
    model_dict = joblib.load(model_path)
    kmeans = model_dict['kmeans']
    scaler = model_dict['scaler']
    features = model_dict['features']

    cluster_df = explain_clusters(kmeans, scaler, features)
    st.write("Average feature values per cluster (explains what defines each group):")
    st.dataframe(cluster_df)

    st.bar_chart(cluster_df)
else:
    st.warning("No clustering model found. Run main.py first.")
