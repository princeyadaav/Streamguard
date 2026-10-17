# StreamGuard

StreamGuard is a customer churn prediction application with a FastAPI backend
and a static frontend.

## Start the application

From the project root, create and activate a virtual environment, then install
the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn backend.main:app --reload
```

In a second terminal, from the project root, start the frontend:

```bash
python3 -m http.server 5500 --directory frontend
```

Open the frontend at <http://127.0.0.1:5500>. The API is available at
<http://127.0.0.1:8000>.
