
# Vantage IQ – Customer Intelligence

Vantage IQ is an interactive business intelligence dashboard built with Python and Streamlit. It transforms customer and transaction data into actionable insights to support business decision-making.

## Features

- **Command Center** – Overview of business performance and customer value.
- **Revenue Pulse** – Transaction trends and performance analysis.
- **Customer Portfolio** – RFM customer segmentation and analysis.
- **Business Drivers** – Explore relationships between customer behavior and business outcomes.
- **Action Center** – Predictive customer prioritization using XGBoost.
- **Campaign Planner** – Simulate campaign costs and expected business value.

## Tech Stack

- Python
- Pandas & NumPy
- XGBoost
- Plotly
- Streamlit

## Project Structure

```text
Vantage-IQ/
├── app.py
├── requirements.txt
├── README.md
├── dashboard_data/
├── models/
└── notebooks/
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/NisaRahayu/vantage-iq.git
cd YOUR-REPOSITORY
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The dashboard will be available at:

`http://localhost:8501`

## Prediction

Vantage IQ uses an XGBoost classification model to estimate the probability of a customer belonging to the top 20% of customers by transaction value over the following 30 days.

Users can upload customer-level feature data through the Action Center to generate predictions and prioritize customer engagement strategies.

## Disclaimer

This project is developed for educational and portfolio purposes. Predictions and campaign simulations are estimates for business decision support and should not be interpreted as guaranteed outcomes or actual campaign ROI.
