End-to-End Fraud Detection System

Every second, thousands of credit card transactions happen across the world — and buried within them are fraudulent ones that need to be caught before any damage is done. This project is my attempt at building a system that does exactly that.
It's a full-stack ML application that takes a raw transaction, runs it through an XGBoost model trained on real fraud patterns, and surfaces a risk score along with a plain-English explanation of why the model flagged it — all visualised on a live React dashboard.

How It's Built?

graph TD;
    subgraph Frontend
        React[React Dashboard]
        Tailwind[Tailwind CSS]
        Recharts[Recharts (SHAP Visuals)]
    end

    subgraph Backend
        FastAPI[FastAPI Server]
        PostgreSQL[(PostgreSQL DB)]
        PredictEndpoint[/predict endpoint]
        ExplainEndpoint[/explain endpoint]
    end

    subgraph ML Pipeline
        DataScript(data_pipeline.py)
        TrainScript(train_model.py)
        XGBoost((XGBoost Model))
        SHAP((SHAP Explainer))
    end

    DataScript -->|Processes & Scales| TrainScript
    TrainScript -->|Exports .pkl| XGBoost
    TrainScript -->|Exports .pkl| SHAP
    
    React -->|HTTP POST| PredictEndpoint
    React -->|HTTP GET| ExplainEndpoint
    
    PredictEndpoint --> XGBoost
    ExplainEndpoint --> SHAP
    
    PredictEndpoint <--> PostgreSQL
    ExplainEndpoint <--> PostgreSQL
The system has three main layers — an ML pipeline that handles data and training, a FastAPI backend that serves predictions, and a React frontend that makes everything visible and interactive.

What's Inside?


Data Pipeline
The raw Kaggle Credit Card Fraud dataset gets pulled in, cleaned, and enriched with time-based features and rolling transaction aggregates — things like "how much has this card spent in the last hour?" — before being scaled and passed to training.

ML Model
Fraud data is brutally imbalanced (think 0.17% positive class). The model tackles this head-on using SMOTE to synthesise minority examples and scale_pos_weight to penalise missed fraud cases. The result is an XGBoost classifier evaluated on PR-AUC and F1 — metrics that actually matter for imbalanced problems, unlike plain accuracy.

FastAPI Backend
Two endpoints do the heavy lifting: /predict computes real-time rolling aggregates by querying PostgreSQL transaction history, then returns a fraud probability; /explain returns SHAP values that break down exactly which features drove the prediction.

React Dashboard
A dark-mode interface that streams a simulated live transaction feed, renders a dynamic risk gauge per transaction, and plots SHAP feature importance charts so you can see the model's reasoning — not just its verdict.

Docker
The entire stack — React, FastAPI, PostgreSQL — spins up with a single command. No manual environment setup.

We'll need Docker and Docker Compose installed. That's it.
bashdocker-compose up --build

Dashboard: http://localhost:3000
API docs (Swagger UI): http://localhost:8000/docs

Want to retrain the model?

You'll also need a Kaggle API key configured.
bashpip install -r backend/requirements.txt
python scripts/data_pipeline.py
python scripts/train_model.py

That's it — the whole system is self-contained and ready to run.
