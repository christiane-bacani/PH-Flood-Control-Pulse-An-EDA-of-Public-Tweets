# PH Flood Control Pulse: An EDA of Public Tweets

An Exploratory Data Analysis (EDA) of public Twitter discourse on flood control issues and government accountability in the Philippines, using two Kaggle datasets covering tweet-level engagement data and author-level metadata.

---

## Overview

> *"Analyzing Public Sentiments on Flood Control using Twitter Datasets"*

This project uncovers patterns in how Filipinos discuss flood control and DPWH (Department of Public Works and Highways) on Twitter — examining language usage, engagement behavior, verified vs. non-verified account dynamics, temporal activity patterns, and key influencers driving the conversation.

---

## Dataset

| | Details |
|---|---|
| **Source** | [Kaggle — Tweets on DPWH and Flood Control Projects (2025)](https://www.kaggle.com/datasets/bwandowando/tweets-on-dpwh-and-flood-control-projects-2025) |
| **Tweets Dataset** | Tweet-level data: content, engagement metrics (likes, retweets, replies, quotes, views, bookmarks), language, reply structure |
| **Authors Dataset** | Author-level metadata: followers/following, verification status, account creation date, location, bio |
| **Merge Key** | Obfuscated username shared across both datasets |

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data Manipulation | Python, Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Feature Scaling | Scikit-learn (MinMaxScaler) |
| Environment | Jupyter Notebook |

---

## Project Structure

```
PH-Flood-Control-Pulse-An-EDA-of-Public-Tweets/
│
├── data/
│   ├── for_export_dpwh_floodcontrol.csv         # Tweets dataset
│   └── well_known_authors_dpwh_floodcontrol.csv # Authors dataset
│
├── exploratory_data_analysis.ipynb              # Main EDA notebook
├── NOTES.md                                     # Working notes
├── .gitignore
└── README.md
```

---

## Analysis Sections

| # | Section | What It Covers |
|---|---|---|
| 1 | **Language Distribution** | Top 10 tweet languages — bilingual EN/TL dominance in PH discourse |
| 2 | **Verified vs. Non-Verified Users** | Engagement comparison between verified and non-verified accounts |
| 3 | **Tweet Volume Over Time** | Monthly and daily tweet volume trends |
| 4 | **Top Hashtags** | Most frequently used hashtags in flood control discussions |
| 5 | **Time Series of Engagement** | Monthly engagement score trends over time |
| 6 | **Hour-of-Day & Day-of-Week Patterns** | When do people tweet most — news cycles vs. personal venting |
| 7 | **Author Follower Distribution** | Who drives the conversation — mass reach vs. ordinary citizens |
| 8 | **Reply Structure** | Original vs. reply tweets and their engagement comparison |
| 9 | **Engagement Score by Language** | Whether language (EN vs. TL) affects engagement reach |
| 10 | **Account Age vs. Engagement** | Whether older accounts generate higher engagement |
| 11 | **Correlation Matrix** | Linear relationships between engagement metrics |
| 12 | **Top Authors by Engagement** | Key voices driving the flood control conversation |

---

## Feature Engineering

- **Temporal features** extracted from timestamps: tweet hour, day of week, month, date
- **Composite engagement score** — weighted sum of normalized likes, retweets, replies, quotes, and views using MinMaxScaler (retweets weighted 2.0x for virality)
- **Account age** in years at time of tweet as a proxy for user maturity
- **Dataset merge** on obfuscated username to combine tweet and author behavior

---

## Key Findings

1. **Language** — Majority of tweets are in English and Filipino/Tagalog, confirming bilingual discourse in Philippine social media.
2. **Verification and Reach** — Verified accounts generate significantly higher mean engagement, with institutional voices dominating viral moments.
3. **Highly Skewed Engagement** — Most tweets receive zero engagement while a small number generate outsized attention, consistent with power-law dynamics in social media.
4. **Temporal Spikes** — Volume and engagement peaks correlate with real-world events such as typhoons, Senate hearings, or viral news reports.
5. **Reply vs. Original Tweets** — A considerable portion are reply tweets, indicating active conversation threads rather than passive broadcasting.
6. **Key Authors** — A small number of high-follower accounts contribute disproportionately to total engagement.

---

## Next Steps

- Sentiment analysis on tweet content
- Keyword and hashtag network analysis
- Regression modeling of engagement drivers

---

## Open the Notebook

- [View on GitHub](exploratory_data_analysis.ipynb)
- [View on nbviewer](https://nbviewer.org/github/christiane-bacani/PH-Flood-Control-Pulse-An-EDA-of-Public-Tweets/blob/main/exploratory_data_analysis.ipynb)

---

## Author

**Christiane Rhely Joselle A. Bacani**  
Data Engineer | ETL & Analytics Pipeline Developer  
[GitHub](https://github.com/christiane-bacani) · [LinkedIn](https://www.linkedin.com/in/christianebacani)
