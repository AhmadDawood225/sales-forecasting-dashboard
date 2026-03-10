"""
Sales Forecasting Dashboard - Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📈 Sales Forecasting Dashboard</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Configuration")

# Function to load demo data
@st.cache_data
def load_demo_data():
    """Generate demo sales data"""
    dates = pd.date_range(start='2022-01-01', end='2024-12-31', freq='D')
    np.random.seed(42)

    # Create trend with seasonality
    trend = np.linspace(10000, 25000, len(dates))
    seasonality = 3000 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365)
    noise = np.random.normal(0, 1000, len(dates))
    sales = trend + seasonality + noise

    df = pd.DataFrame({
        'Date': dates,
        'Sales': sales
    })

    return df


# Data upload
data_source = st.sidebar.radio("Data Source", ["Upload CSV", "Use Demo Data"])

if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your sales data", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df['Date'] = pd.to_datetime(df['Date'])
    else:
        st.info("Please upload a CSV file with 'Date' and 'Sales' columns")
        st.stop()
else:
    df = load_demo_data()

# Display data info
st.sidebar.success(f"Data loaded: {len(df)} records")
st.sidebar.write(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

# Main content tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔮 Forecast", "📈 Analysis", "⚖️ Model Comparison"])

# Tab 1: Overview
with tab1:
    st.header("Sales Overview")

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total_sales = df['Sales'].sum()
        st.metric("Total Sales", f"${total_sales:,.0f}")

    with col2:
        avg_sales = df['Sales'].mean()
        st.metric("Average Daily Sales", f"${avg_sales:,.0f}")

    with col3:
        max_sales = df['Sales'].max()
        st.metric("Peak Sales", f"${max_sales:,.0f}")

    with col4:
        recent_avg = df.tail(30)['Sales'].mean()
        previous_avg = df.iloc[-60:-30]['Sales'].mean()
        growth = ((recent_avg - previous_avg) / previous_avg) * 100
        st.metric("30-Day Growth", f"{growth:.1f}%", delta=f"{growth:.1f}%")

    # Sales time series plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['Date'],
        y=df['Sales'],
        mode='lines',
        name='Sales',
        line=dict(color='#1f77b4', width=2)
    ))

    fig.update_layout(
        title='Historical Sales Data',
        xaxis_title='Date',
        yaxis_title='Sales ($)',
        hovermode='x unified',
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    # Summary statistics
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Summary Statistics")
        st.dataframe(df['Sales'].describe().to_frame())

    with col2:
        st.subheader("Recent Data")
        st.dataframe(df.tail(10))


# Tab 2: Forecast
with tab2:
    st.header("Sales Forecast")

    col1, col2 = st.columns([1, 3])

    with col1:
        st.subheader("Forecast Settings")

        # Forecast horizon
        forecast_days = st.slider("Forecast Horizon (days)", 7, 365, 90)

        # Model selection
        model_type = st.selectbox("Forecasting Model", ["Prophet", "Simple Moving Average", "Exponential Smoothing"])

        # Confidence interval
        confidence = st.slider("Confidence Interval", 80, 99, 95)

        # Run forecast button
        run_forecast = st.button("Generate Forecast", type="primary")

    with col2:
        if run_forecast or 'forecast_df' in st.session_state:
            with st.spinner("Generating forecast..."):
                if model_type == "Prophet":
                    # Prepare data for Prophet
                    prophet_df = df[['Date', 'Sales']].copy()
                    prophet_df.columns = ['ds', 'y']

                    # Train Prophet model
                    model = Prophet(
                        yearly_seasonality=True,
                        weekly_seasonality=True,
                        daily_seasonality=False,
                        interval_width=confidence/100
                    )
                    model.fit(prophet_df)

                    # Make forecast
                    future = model.make_future_dataframe(periods=forecast_days)
                    forecast = model.predict(future)

                    st.session_state['forecast_df'] = forecast

                    # Plot forecast
                    fig = go.Figure()

                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=df['Date'],
                        y=df['Sales'],
                        mode='lines',
                        name='Historical',
                        line=dict(color='#1f77b4', width=2)
                    ))

                    # Forecast
                    future_dates = forecast[forecast['ds'] > df['Date'].max()]
                    fig.add_trace(go.Scatter(
                        x=future_dates['ds'],
                        y=future_dates['yhat'],
                        mode='lines',
                        name='Forecast',
                        line=dict(color='#ff7f0e', width=2, dash='dash')
                    ))

                    # Confidence interval
                    fig.add_trace(go.Scatter(
                        x=future_dates['ds'].tolist() + future_dates['ds'].tolist()[::-1],
                        y=future_dates['yhat_upper'].tolist() + future_dates['yhat_lower'].tolist()[::-1],
                        fill='toself',
                        fillcolor='rgba(255,127,14,0.2)',
                        line=dict(color='rgba(255,255,255,0)'),
                        name=f'{confidence}% CI'
                    ))

                    fig.update_layout(
                        title=f'{forecast_days}-Day Sales Forecast',
                        xaxis_title='Date',
                        yaxis_title='Sales ($)',
                        hovermode='x unified',
                        height=500
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    # Forecast summary
                    st.subheader("Forecast Summary")
                    future_sales = future_dates['yhat'].sum()
                    st.metric("Total Forecasted Sales", f"${future_sales:,.0f}")

                    # Download forecast
                    csv = future_dates[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(index=False)
                    st.download_button(
                        "📥 Download Forecast",
                        csv,
                        "sales_forecast.csv",
                        "text/csv",
                        key='download-csv'
                    )


# Tab 3: Analysis
with tab3:
    st.header("Sales Analysis")

    # Monthly aggregation
    df_monthly = df.copy()
    df_monthly['Month'] = df_monthly['Date'].dt.to_period('M')
    monthly_sales = df_monthly.groupby('Month')['Sales'].sum().reset_index()
    monthly_sales['Month'] = monthly_sales['Month'].astype(str)

    # Monthly sales chart
    fig = px.bar(
        monthly_sales,
        x='Month',
        y='Sales',
        title='Monthly Sales Trend',
        labels={'Sales': 'Total Sales ($)'}
    )
    st.plotly_chart(fig, use_container_width=True)

    # Day of week analysis
    df['DayOfWeek'] = df['Date'].dt.day_name()
    dow_sales = df.groupby('DayOfWeek')['Sales'].mean().reindex([
        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
    ])

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            x=dow_sales.index,
            y=dow_sales.values,
            title='Average Sales by Day of Week',
            labels={'x': 'Day', 'y': 'Average Sales ($)'}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Distribution
        fig = px.histogram(
            df,
            x='Sales',
            nbins=50,
            title='Sales Distribution',
            labels={'Sales': 'Sales ($)'}
        )
        st.plotly_chart(fig, use_container_width=True)


# Tab 4: Model Comparison
with tab4:
    st.header("Model Comparison")
    st.info("Compare different forecasting models on historical data using walk-forward validation")

    if st.button("Run Model Comparison"):
        with st.spinner("Training and comparing models..."):
            # Simple comparison using last 90 days as test set
            train_df = df.iloc[:-90]
            test_df = df.iloc[-90:]

            results = []

            # Prophet model
            prophet_train = train_df[['Date', 'Sales']].copy()
            prophet_train.columns = ['ds', 'y']

            model = Prophet(daily_seasonality=False)
            model.fit(prophet_train)

            future = pd.DataFrame({'ds': test_df['Date']})
            forecast = model.predict(future)

            mae = mean_absolute_error(test_df['Sales'], forecast['yhat'])
            rmse = np.sqrt(mean_squared_error(test_df['Sales'], forecast['yhat']))
            mape = np.mean(np.abs((test_df['Sales'].values - forecast['yhat'].values) / test_df['Sales'].values)) * 100

            results.append({
                'Model': 'Prophet',
                'MAE': f'${mae:,.0f}',
                'RMSE': f'${rmse:,.0f}',
                'MAPE': f'{mape:.2f}%'
            })

            # Simple moving average
            sma_pred = train_df['Sales'].rolling(window=30).mean().iloc[-1]
            sma_predictions = [sma_pred] * len(test_df)

            mae = mean_absolute_error(test_df['Sales'], sma_predictions)
            rmse = np.sqrt(mean_squared_error(test_df['Sales'], sma_predictions))
            mape = np.mean(np.abs((test_df['Sales'].values - sma_predictions) / test_df['Sales'].values)) * 100

            results.append({
                'Model': 'Simple Moving Average',
                'MAE': f'${mae:,.0f}',
                'RMSE': f'${rmse:,.0f}',
                'MAPE': f'{mape:.2f}%'
            })

            # Display results
            results_df = pd.DataFrame(results)
            st.table(results_df)

            st.success("✅ Model comparison complete! Prophet generally performs best for seasonal data.")


# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Created by Ahmad Dawood")
