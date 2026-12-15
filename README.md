# 🌴 Tourism Experience Analytics

Exploratory Data Analysis (EDA) and an interactive Streamlit dashboard on tourist reviews.
**No machine learning is used**: only data cleaning, joins, aggregation, statistics and visualisation.

 [🔗 **Live app:**](https://tourism-experience-analytics-44wvwwufqurnkglnryma5s.streamlit.app/)

## 📌 Project Overview
Tourist reviews are spread across 10 Excel tables (transactions, users, attractions, locations, visit modes).
This project joins them into one dataset (52,930 reviews, 30 reviewed attractions in Indonesia),
explores it, and presents the results in a dashboard with a rule-based recommender.

## ✨ Features
- **Overview:** KPIs, rating distribution, sentiment, key insights, data-quality notes
- **Attractions:** most reviewed, best rated, popularity vs satisfaction, type and area analysis
- **Visitors & Geography:** continent, country and region analysis, world map, domestic vs international
- **Time Trends:** yearly, monthly and seasonal patterns, year × month heat-map (COVID drop in 2020-21)
- **Visit Mode:** Business / Couples / Family / Friends / Solo behaviour
- **Rating Deep-Dive:** sentiment mix, negative reviews, reviewer activity
- **Recommender (rule-based):** weighted (Bayesian) average rating and co-review counts, no ML
- **Data Explorer:** filtered table and CSV download

## 🗂️ Project Structure
```
├── app.py                      # Streamlit dashboard
├── data_prep.py                # Cleaning + merging of the 10 Excel files
├── Tourism_EDA.ipynb           # Full EDA notebook
├── requirements.txt            # Python dependencies
└── Data/
    ├── *.xlsx                  # Source tables (Transaction, User, City, Country, ...)
    └── tourism_master.csv.gz   # Pre-built merged dataset (fast loading)
```

## 🧹 Data Cleaning Notes
- `-` placeholders in location tables treated as missing values.
- `Updated_Item.AttractionTypeId` mixed numeric ids and text, merged into one `AttractionType` column.
- Only 30 attractions have reviews; the other catalogue rows have no visitor feedback.
- Attraction city ids 1/2/3 mean Bali / Malang / Yogyakarta and do not match `City.xlsx`.
- Some user cities belong to a different country, so analysis uses country, region and continent instead of city.

## 📊 Key Findings
- About 79% of reviews are positive (4-5 stars), so ratings are skewed.
- Visitors mainly come from Asia, Australia & Oceania and Europe.
- Reviews peaked around 2016 and collapsed in 2020-21 (COVID-19).
- Couples and Family travellers write about 70% of reviews.

## 🚀 Run Locally
```bash
git clone https://github.com/Akshat-Data-Analyst/Tourism-Experience-Analytics.git
cd Tourism-Experience-Analytics
pip install -r requirements.txt
streamlit run app.py
```
Optional: `python data_prep.py` rebuilds `Data/tourism_master.csv.gz` from the Excel files.

## ☁️ Deploy on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Open https://share.streamlit.io → **New app**.
3. Select the repo, branch `main`, main file `app.py` → **Deploy**.

## 🛠️ Tech Stack
Python · Pandas · NumPy · Plotly · Streamlit · Matplotlib · Seaborn · SciPy

## 👤 Author
**Akshat Jain** · [GitHub](https://github.com/Akshat-Data-Analyst)
                  [LinkedIn](linkedin.com/in/akshat-jain-a36a7b28b)   
