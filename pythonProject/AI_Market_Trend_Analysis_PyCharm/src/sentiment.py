import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

def _score_text(text):
    if not isinstance(text, str) or text.strip() == '':
        return {'neg':0.0,'neu':1.0,'pos':0.0,'compound':0.0}
    return _analyzer.polarity_scores(text)

def add_sentiment_scores(df, text_col='review_content', save_path=None):
    df = df.copy()
    if text_col not in df.columns:
        print(f"Warning: {text_col} not in dataframe")
        return df
    scores = df[text_col].fillna('').apply(_score_text).tolist()
    scores_df = pd.DataFrame(scores)
    scores_df.index = df.index
    out = pd.concat([df, scores_df], axis=1)
    if save_path is not None:
        out.to_csv(save_path, index=False)
    return out
