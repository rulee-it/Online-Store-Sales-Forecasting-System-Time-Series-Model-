# SalesPulse - Online-Store-Sales-Forecasting-System-Time-Series-Model-

An Online Sales Forecasting System that predicts future sales trends using **ARIMA** and **Prophet** time-series forecasting models. The project provides an interactive web interface for visualizing historical sales data and future predictions, helping businesses make data-driven decisions.

### Features

* Upload and analyze historical sales data
* Sales forecasting using:

  * ARIMA (AutoRegressive Integrated Moving Average)
  * Prophet (Meta's forecasting model)
* Interactive sales trend visualization
* Compare forecasting results from both models
* User-friendly web dashboard
* Real-time prediction display

## Technologies Used
### Frontend

* React.js
* HTML
* CSS
* JavaScript

### Backend

* Python
* Flask/FastAPI

### Machine Learning & Data Analysis

* Pandas
* NumPy
* ARIMA (Statsmodels)
* Prophet
* Matplotlib / Plotly

## 📂 Project Structure

```bash
Online-Sales-Forecasting-System/
│
├── frontend/          # React frontend
├── backend/           # Flask/FastAPI backend
├── dataset/           # Sales datasets
├── models/            # ARIMA & Prophet models
├── static/            # Static assets
├── screenshots/       # Project screenshots
└── README.md
```

### Installation

1. Clone the repository

```bash
git clone https://github.com/your-username/online-sales-forecasting-system.git
cd online-sales-forecasting-system
```

2. Install backend dependencies

```bash
pip install -r requirements.txt
```

3. Install frontend dependencies

```bash
cd frontend
npm install
```

4. Run the backend

```bash
python app.py
```

5. Run the frontend

```bash
npm start
```

### Workflow

1. Upload historical sales data.
2. Preprocess and clean the dataset.
3. Train ARIMA and Prophet models.
4. Generate future sales forecasts.
5. Display results through interactive charts and dashboards.

### Objectives

* Forecast future sales accurately.
* Compare statistical and machine learning forecasting approaches.
* Assist businesses in inventory and demand planning.
* Provide an easy-to-use forecasting platform.

### Future Enhancements

* LSTM-based deep learning forecasting
* Multi-product forecasting
* Real-time data integration
* Cloud deployment
* Advanced analytics dashboard

### Authors
* Ashmit Naik
* Shivam Raj Shekhar

## 📜 License
This project is developed for academic and learning purposes.
