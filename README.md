
# Customer Support Ticket Auto-Triage System

## Overview
This project automatically classifies customer support tickets into predefined categories using machine learning.

## Categories
- Bug Report
- Feature Request
- Technical Issue
- Billing Inquiry
- Account Management

## Setup
```bash
pip install pandas scikit-learn fastapi uvicorn joblib
python main.py
```

## API Usage
```bash
uvicorn api:app --reload
```

POST `/predict`
```json
{
  "subject": "Payment failed",
  "description": "Money debited but order not placed"
}
```

## Tech Stack
- Python 3.8+
- Scikit-learn
- FastAPI
