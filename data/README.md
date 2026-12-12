# Data (not included)

The data used in this project is not published, because it contains third-party text:

| Folder | Contents | How to get it |
| --- | --- | --- |
| `data/raw/resumes/Resume.csv` | LiveCareer resume examples | Kaggle Resume Dataset (snehaanbhawal), see the main README |
| `data/raw/headcount_jobs.jsonl` | Job postings with descriptions | `python 1_data_collection/fetch_headcount.py` with your own Headcount Labs API key |
| `data/raw/kalibrr_jobs.jsonl` | Kalibrr job postings | `python 1_data_collection/scrape_kalibrr.py` (check the site's terms first) |
| `data/interim/`, `data/processed/` | Cleaned requirements, CV sentences, candidate and labeled pairs, embeddings | Created by notebooks 02 to 05 |

The notebooks create these folders when they run. `.gitignore` keeps them out of the repository.
