import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def run_eda(df, out_dir='reports/figures'):
    os.makedirs(out_dir, exist_ok=True)
    # Top categories
    if 'category' in df.columns:
        top_cat = df['category'].value_counts().nlargest(10)
        plt.figure(figsize=(8,6))
        sns.barplot(x=top_cat.values, y=top_cat.index)
        plt.title('Top 10 Categories by Count')
        plt.xlabel('Count')
        plt.tight_layout()
        plt.savefig(f"{out_dir}/top_categories.png")
        plt.close()

    # Price distribution
    if 'price_final' in df.columns:
        plt.figure(figsize=(8,6))
        sns.histplot(df['price_final'].dropna(), bins=50, kde=True)
        plt.title('Price Distribution')
        plt.tight_layout()
        plt.savefig(f"{out_dir}/price_distribution.png")
        plt.close()

    # Rating distribution
    if 'rating' in df.columns:
        plt.figure(figsize=(8,6))
        sns.histplot(df['rating'].dropna(), bins=20)
        plt.title('Ratings Distribution')
        plt.tight_layout()
        plt.savefig(f"{out_dir}/ratings_distribution.png")
        plt.close()

    # Reviews length distribution
    if 'review_content' in df.columns:
        df['review_len'] = df['review_content'].fillna('').apply(len)
        plt.figure(figsize=(8,6))
        sns.histplot(df['review_len'].clip(0,1000), bins=50)
        plt.title('Review Length Distribution (clipped to 1000 chars)')
        plt.tight_layout()
        plt.savefig(f"{out_dir}/review_length_distribution.png")
        plt.close()

    # Save a short CSV summary
    summary = {
        'num_products': df['product_id'].nunique() if 'product_id' in df.columns else None,
        'num_reviews': len(df),
        'avg_price': df['price_final'].mean() if 'price_final' in df.columns else None,
        'avg_rating': df['rating'].mean() if 'rating' in df.columns else None
    }
    pd.Series(summary).to_csv(os.path.join(out_dir, 'summary_stats.csv'))
