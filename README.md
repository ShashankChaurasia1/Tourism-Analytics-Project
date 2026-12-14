# Tourism Experience Analytics

A Streamlit analytics app for the tourism transaction dataset from
`Tourism_Experience_Analytics.py`. It provides data exploration, Plotly
visualizations, attraction-level collaborative-filtering recommendations,
and an offline recommendation evaluation page.

## Project layout

```text
app.py
utils/
  data.py
  charts.py
  recommender.py
  build_dataset.py
data/
  README.md
.streamlit/
  config.toml
requirements.txt
```

## Prepare the dataset

The consolidated CSV is generated from the nine tourism Excel workbooks and is
expected at `data/Tourism_Consolidated.csv`. The current project dataset has
52,930 valid transactions and is approximately 6.8 MB, so it fits within
GitHub's 100 MB per-file limit.

The original workbooks are not required at runtime. Keep them out of the Git
repository unless you have permission to publish them. If the CSV is missing,
the app offers a CSV uploader for the current session.

### Build the CSV from the workbook sources

To rebuild the dataset, create `data/raw/` and copy these source files into it:

- `Transaction.xlsx`
- `User.xlsx`
- `City.xlsx`
- `Region.xlsx`
- `Continent.xlsx`
- `Country.xlsx`
- `Type.xlsx`
- `Mode.xlsx`
- `Updated_Item.xlsx`

Install the requirements and run the preparation pipeline from the project
root:

```bash
python -m pip install -r requirements.txt
python -m utils.build_dataset
```

The script validates ratings (1–5), months (1–12), removes duplicate rows,
resolves visit modes and attraction types, joins user and attraction geography,
and writes `data/Tourism_Consolidated.csv`. Custom paths are supported:

```bash
python -m utils.build_dataset --source-dir path/to/workbooks --output data/Tourism_Consolidated.csv
```

The consolidated CSV should be under GitHub's 100 MB file limit for a normal
push. Check its size before publishing. If it is too large, avoid committing
the raw workbooks; store the CSV in an authorized object store and download it
at runtime, or use Parquet in a compatible deployment setup. Do not silently
sample the data for production recommendations.

## Run locally

Use Python 3.11 or 3.12 for the broadest compatibility with Streamlit Community
Cloud:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Model choices and evaluation

The primary recommender aggregates a user's ratings by `AttractionId` and uses
cosine nearest-neighbor similarity between sparse user-attraction vectors.
This keeps attraction-level preference signals and generates individual
experience recommendations. The notebook's original user-by-visit-mode
approach is available as a fallback, but visit modes are broad categories,
not specific attractions, so its recommendations are less granular.

Recommendation scores are similarity-weighted neighbor ratings where
available. Remaining slots are filled by global item rating averages, excluding
items the selected user has already rated. Users without history receive
popularity-based suggestions and have no similar-user list.

The evaluation page uses a deterministic leave-one-out holdout, considers
ratings of 4–5 relevant, and samples at most 200 eligible users to keep Cloud
runtime bounded. Precision@5 and Recall@5 are macro-averaged over evaluated
users; F1@5 is their harmonic mean. Catalog coverage is the share of unique
catalog items recommended across the evaluation sample.

## Deploy on Streamlit Community Cloud

### 1. Create a GitHub repository and push the project

Create an empty repository on GitHub (for example,
`tourism-experience-analytics`). From the project root:

```bash
git init
git add app.py utils README.md requirements.txt .streamlit/config.toml .gitignore data/README.md data/Tourism_Consolidated.csv
git commit -m "Build Tourism Experience Analytics Streamlit app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/tourism-experience-analytics.git
git push -u origin main
```

Replace `YOUR-USERNAME` and the repository name. The consolidated CSV must
exist before the `git add` command. The source workbooks are excluded by
`.gitignore`. If you decide to serve the CSV from private storage instead, do
not place access credentials in the repository.

### 2. Deploy the app

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with
   GitHub.
2. Select **Create app** (or **Deploy an app**).
3. Choose the repository, the `main` branch, and `app.py` as the main file.
4. Select **Deploy** and wait for the build to finish.

### 3. Secrets and large files

This app does not require credentials by default. If you later add a private
data download or API, store credentials in **App settings → Secrets** in
Community Cloud and read them with `st.secrets`; never commit
`.streamlit/secrets.toml`.

Keep the CSV below 100 MB for GitHub. Do not commit the nine raw Excel
workbooks. For larger consolidated data, use an authorized object store or
database, add its credentials as Cloud secrets, and load the data from that
source. Parquet can reduce storage and load time but requires updating the
loader and deployment manifest; it is not a drop-in replacement for the CSV
loader in this project.

### 4. Common deployment errors

- **`ModuleNotFoundError`:** confirm the dependency is listed and pinned in
  `requirements.txt`, commit the change, then use **Manage app → Reboot app**.
- **File/path error:** check that the case-sensitive path is exactly
  `data/Tourism_Consolidated.csv`, that the CSV was committed, and that the
  app's main file is `app.py`.
- **Memory limit or slow build:** do not load the original Excel files at app
  startup. Build and publish only the consolidated dataset; reduce model
  evaluation sample size or use an external data store if the dataset is
  genuinely too large. Sparse recommendation matrices are used to limit
  memory use.
- **CSV parse/schema error:** regenerate it with `python -m utils.build_dataset`
  and verify it contains `UserId`, `AttractionId`, `Rating`, `VisitYear`,
  `VisitMonth`, and `VisitModeName`.

### 5. Update the live app

Commit and push changes to the deployed branch:

```bash
git add .
git commit -m "Update tourism analytics app"
git push
```

Community Cloud automatically rebuilds the app when it detects the push. If
the app does not update, open its settings and reboot it. Keep
`requirements.txt` changes committed so the deployment environment can be
recreated.
