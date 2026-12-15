# Tourism Experience Analytics (EDA + Streamlit, no ML)

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (8 pages, global filters, rule-based recommender) |
| `data_prep.py` | Cleans and joins the 10 Excel files into one table |
| `Tourism_EDA.ipynb` | Full EDA notebook (needs `scipy`, `matplotlib`, `seaborn` too) |
| `data/` | The Excel source files + `tourism_master.csv.gz` (pre-built, makes the app load fast) |
| `requirements.txt` | Packages for Streamlit Cloud |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional: `python data_prep.py` rebuilds `data/tourism_master.csv.gz` from the Excel files.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repo and push **everything in this folder** (keep the `data/` folder).
2. Go to https://share.streamlit.io -> **New app** -> choose the repo, branch `main`, main file `app.py`.
3. Click **Deploy**.
