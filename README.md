# Software Skills Job Recommender

A web app that recommends jobs based on the software skills a user picks.

The user picks skills from a dropdown and chooses a matching style. The backend compares the skills to each occupation's skill profile and returns the closest jobs.

## Project structure

```
├── frontend/              React (Vite) app
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       └── App.css
├── backend/               FastAPI API
│   ├── main.py            Endpoints: /skills and /recommend
│   ├── recommender.py     Recommender models
│   ├── requirements.txt
│   └── data/
│       └── occupation_skill_profiles.csv
├── scripts/
│   ├── build_dataset.py   Builds the 716 occupation skill profiles from O*NET
│   ├── evaluate.py        Evaluates the models and logs the metrics
│   └── smoke_test.py      Quick check that the backend endpoints work
└── data_preprocessing.ipynb   Cleans the raw data (runs in Google Colab)
```

## How it works

1. **Preprocessing** (`scripts/build_dataset.py`): cleans the O*NET Software Skills data, keeps occupations with at least 10 skills, drops skills used by fewer than 2 occupations, and builds one skill profile for each of the 716 remaining occupations. The output is `occupation_skill_profiles.csv`.
2. **Backend:** loads the profiles when it starts and builds the models.
3. **Frontend:** the user picks skills and a matching style, then clicks "Find jobs". The backend returns the closest jobs.

## Models

| Model | Method | Status |
|---|---|---|
| 1 | TF-IDF + cosine similarity | Done |
| 2 | TF-IDF + SVD + k-means | In progress |
| 3 | Transformer embeddings | In progress |

## API

| Endpoint | Method | Description |
|---|---|---|
| `/skills` | GET | Returns all skills, for the dropdown |
| `/recommend` | POST | Takes `{"skills": [...], "model": "one"}` (or `"two"`) and returns the top jobs |

## Running the app

You need Python 3 and Node.js. Run the backend and the frontend in two separate terminals.

**Backend** (from `backend/`):

```
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Test it at `http://localhost:8000/docs`.

**Frontend** (from `frontend/`):

```
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

**Smoke test** (from the repo root, with the backend running):

```
python scripts/smoke_test.py
```

## Troubleshooting

**The frontend page won't load**

1. Open `http://127.0.0.1:5173` instead of `localhost`.
2. Make sure `frontend/vite.config.js` has this line:
   ```javascript
   server: { host: "127.0.0.1", port: 5173, strictPort: true },
   ```
3. Check that no old servers are still running. If either command prints a process, stop it with `kill -9 <PID>`:
   ```
   lsof -i :8000
   lsof -i :5173
   ```
4. Reinstall the frontend packages from `frontend/`:
   ```
   rm -rf node_modules package-lock.json
   npm install
   npm run dev
   ```

**The skills dropdown is empty**

- Check that the backend is running and that `http://127.0.0.1:8000/skills` returns a list.
- Check that `API_URL` in `frontend/src/App.jsx` matches the backend address.

## Data

The data comes from the [O*NET](https://www.onetcenter.org/) Software Skills file. The raw file is kept in Google Drive because of its size. Only `occupation_skill_profiles.csv` is needed to run the app.

## AI usage

We used Anthropic's Claude as a coding assistant to write much of the code. We chose the data, the models and the evaluation, and we checked the results ourselves:

- **Evaluation against an answer key.** Every model is scored on O\*NET's list of related occupations, using precision@5 and Hit@5 (`scripts/evaluate.py`), plus AUC in the mode analysis (`scripts/analyze_modes.py`).
- **Significance testing.** Paired tests check whether differences between the three modes are real or noise (`scripts/paired_test.py`). The modes the app serves reproduce the logged metrics exactly.
- **Finding weaknesses.** The analysis in `docs/mode_analysis.md` found that plain averaging of MiniLM embeddings makes every job look alike, and that weighting skills by rarity (IDF) and combining that with exact-skill matching raises precision@5 from 0.207 to 0.243.
