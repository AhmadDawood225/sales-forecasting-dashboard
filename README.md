# Sales Forecasting Dashboard

Interactive sales forecasting dashboard with time series analysis, ML predictions, and real-time visualization using Streamlit and Plotly.

## Overview

This project provides an end-to-end sales forecasting solution with an interactive web dashboard. It combines multiple forecasting algorithms, data visualization, and what-if scenario analysis for business decision-making.

## Features

- **Interactive Dashboard**: Built with Streamlit for easy deployment
- **Multiple Forecasting Models**: ARIMA, Prophet, LSTM, XGBoost
- **Time Series Decomposition**: Trend, seasonality, and residual analysis
- **Scenario Planning**: What-if analysis with adjustable parameters
- **Real-time Updates**: Automatic data refresh and model retraining
- **Export Functionality**: Download forecasts as CSV/Excel
- **Anomaly Detection**: Identify unusual sales patterns
- **Performance Metrics**: MAE, RMSE, MAPE for model comparison

## Tech Stack

- Streamlit
- Plotly
- Prophet
- statsmodels
- scikit-learn
- pandas, numpy
- XGBoost

## Project Structure

```
sales-forecasting-dashboard/
├── data/                    # Sales data
├── models/                  # Trained models
├── dashboard/
│   ├── app.py              # Main Streamlit app
│   ├── pages/
│   │   ├── forecast.py     # Forecasting page
│   │   ├── analysis.py     # Data analysis page
│   │   └── compare.py      # Model comparison page
│   └── utils.py            # Helper functions
├── src/
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── models.py           # Forecasting models
│   └── metrics.py          # Evaluation metrics
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Launch the dashboard
```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at `http://localhost:8501`

### Features Overview

#### 1. Data Upload & Preview
- Upload CSV files with sales data
- Automatic data validation and cleaning
- Summary statistics and visualizations

#### 2. Forecasting
- Select forecasting horizon (days, weeks, months)
- Choose from multiple algorithms
- Adjust model parameters
- View predictions with confidence intervals

#### 3. Model Comparison
- Compare multiple models side-by-side
- Performance metrics table
- Visual comparison charts

#### 4. Scenario Analysis
- Adjust growth rate, seasonality, trends
- Compare scenarios
- Export results

## Dashboard Screenshots

### Main Page
- Upload data and view historical sales
- Interactive time series plot
- Summary statistics cards

### Forecast Page
- Select forecast period
- Choose model
- View predictions with confidence intervals
- Download forecast results

### Analysis Page
- Time series decomposition
- Seasonality patterns
- Trend analysis
- Anomaly detection

### Comparison Page
- Compare multiple models
- Performance metrics table
- Residual plots

## Forecasting Models

### 1. Prophet
- Handles seasonality automatically
- Robust to missing data
- Works well with daily data

### 2. ARIMA
- Statistical approach
- Good for short-term forecasts
- Requires stationary data

### 3. LSTM
- Deep learning approach
- Captures complex patterns
- Requires more training data

### 4. XGBoost
- Tree-based ensemble
- Fast training
- Good with external features

## Data Format

Expected CSV format:
```csv
Date,Sales,Category,Region
2024-01-01,15000,Electronics,North
2024-01-02,18500,Electronics,North
...
```

Required columns:
- Date (datetime)
- Sales (numeric)
- Optional: Category, Region, etc.

## Key Metrics

### Accuracy Metrics
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **MAPE**: Mean Absolute Percentage Error

### Business Metrics
- Total forecasted sales
- Growth rate
- Peak sales periods
- Seasonal patterns

## Configuration

Create a `config.yaml`:
```yaml
forecast:
  default_horizon: 30
  confidence_level: 0.95

models:
  prophet:
    seasonality_mode: 'multiplicative'
  arima:
    order: [1, 1, 1]
  lstm:
    epochs: 100

data:
  date_column: 'Date'
  value_column: 'Sales'
```

## Advanced Features

### Anomaly Detection
- Statistical outlier detection
- Seasonal decomposition-based detection
- Visual highlighting of anomalies

### Multi-variate Forecasting
- Include external variables (promotions, holidays)
- Feature importance analysis
- Correlation heatmaps

### Export & Reporting
- Export forecasts to CSV/Excel
- Generate PDF reports
- Schedule automated reports

## Performance

- Handles datasets with 100K+ records
- Real-time dashboard updates
- Caching for fast reloads
- Optimized for web deployment

## Deployment

### Local
```bash
streamlit run dashboard/app.py
```

### Docker
```bash
docker build -t sales-dashboard .
docker run -p 8501:8501 sales-dashboard
```

### Cloud (Streamlit Cloud)
1. Push to GitHub
2. Connect to Streamlit Cloud
3. Deploy with one click

## Business Use Cases

- **Inventory Planning**: Optimize stock levels
- **Budget Planning**: Forecast revenue
- **Resource Allocation**: Plan staffing needs
- **Marketing**: Time campaigns for peak periods
- **Pricing Strategy**: Identify demand patterns

## Future Enhancements

- Real-time data integration (APIs, databases)
- Multi-location forecasting
- Automated email alerts
- Mobile responsive design
- Advanced ML models (Neural Prophet, N-BEATS)

## License

MIT License

## Author

Ahmad Dawood
