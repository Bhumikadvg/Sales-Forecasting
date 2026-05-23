"""
Sales Forecasting Application
Flask backend with XGBoost, Prophet, and ARIMA models
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import io, base64, warnings, os
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    from statsmodels.tsa.arima.model import ARIMA
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload


# ─── Utility Functions ────────────────────────────────────────────────────────

def load_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Parse and clean the uploaded dataframe."""
    df.columns = df.columns.str.strip().str.lower()

    if 'date' not in df.columns:
        raise ValueError("Dataset must have a 'date' column.")

    # Updated for Pandas 2.x
    df['date'] = pd.to_datetime(df['date'])

    df = df.sort_values('date').reset_index(drop=True)

    if 'sales' not in df.columns:
        raise ValueError("Dataset must have a 'sales' column.")

    df = df.dropna(subset=['date', 'sales'])

    df['sales'] = pd.to_numeric(df['sales'], errors='coerce').fillna(0)

    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-series features."""
    df = df.copy()
    df['day_of_week']   = df['date'].dt.dayofweek
    df['day_of_month']  = df['date'].dt.day
    df['week_of_year']  = df['date'].dt.isocalendar().week.astype(int)
    df['month']         = df['date'].dt.month
    df['quarter']       = df['date'].dt.quarter
    df['year']          = df['date'].dt.year
    df['is_weekend']    = df['day_of_week'].isin([5, 6]).astype(int)
    df['month_sin']     = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos']     = np.cos(2 * np.pi * df['month'] / 12)
    df['dow_sin']       = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos']       = np.cos(2 * np.pi * df['day_of_week'] / 7)
    # Rolling features on historical sales
    df = df.sort_values('date')
    df['lag_7']         = df['sales'].shift(7)
    df['lag_30']        = df['sales'].shift(30)
    df['rolling_7']     = df['sales'].shift(1).rolling(7).mean()
    df['rolling_30']    = df['sales'].shift(1).rolling(30).mean()
    # Encode categoricals if present
    for col in ['store_id', 'product_id', 'category']:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_enc'] = le.fit_transform(df[col].astype(str))
    df = df.dropna()
    return df


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='#0f1117', edgecolor='none')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded


def metrics_dict(y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1, None))) * 100
    r2   = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2),
            "MAPE": round(mape, 2), "R2": round(r2, 4)}


# ─── Plotting ─────────────────────────────────────────────────────────────────

DARK_BG   = '#0f1117'
CARD_BG   = '#1a1d27'
ACCENT    = '#6ee7b7'
ACCENT2   = '#f59e0b'
ACCENT3   = '#f87171'
TEXT_CLR  = '#e2e8f0'
GRID_CLR  = '#2d3748'

def styled_fig(figsize=(12, 5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.grid(True, color=GRID_CLR, linewidth=0.5, alpha=0.7)
    return fig, ax


def plot_forecast(dates_hist, sales_hist, dates_fut, sales_fut,
                  dates_test=None, sales_test=None, model_name='Model'):
    fig, ax = styled_fig(figsize=(13, 5))
    ax.plot(dates_hist, sales_hist, color=ACCENT, linewidth=1.5,
            label='Historical Sales', alpha=0.9)
    if dates_test is not None and sales_test is not None:
        ax.plot(dates_test, sales_test, color=ACCENT2, linewidth=1.5,
                linestyle='--', label='Test (Actual)', alpha=0.85)
    ax.plot(dates_fut, sales_fut, color=ACCENT3, linewidth=2,
            linestyle='-', label=f'Forecast ({model_name})', alpha=0.95)
    ax.fill_between(dates_fut,
                    np.array(sales_fut) * 0.88,
                    np.array(sales_fut) * 1.12,
                    color=ACCENT3, alpha=0.12, label='±12% CI')
    ax.set_title(f'Sales Forecast — {model_name}', color=TEXT_CLR, fontsize=13,
                 fontweight='bold', pad=12)
    ax.set_xlabel('Date', fontsize=10)
    ax.set_ylabel('Sales ($)', fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30)
    ax.legend(loc='upper left', facecolor=CARD_BG, edgecolor=GRID_CLR,
              labelcolor=TEXT_CLR, fontsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_feature_importance(model, feature_cols):
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.nlargest(12).sort_values()
    fig, ax = styled_fig(figsize=(9, 5))
    bars = ax.barh(importances.index, importances.values,
                   color=ACCENT, edgecolor=DARK_BG, height=0.6)
    for bar, val in zip(bars, importances.values):
        ax.text(val + importances.values.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', color=TEXT_CLR, fontsize=8)
    ax.set_title('XGBoost Feature Importance', color=TEXT_CLR, fontsize=12,
                 fontweight='bold', pad=10)
    ax.set_xlabel('Importance Score', fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_residuals(y_true, y_pred, model_name):
    residuals = np.array(y_true) - np.array(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=DARK_BG)
    for ax in axes:
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT_CLR, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.grid(True, color=GRID_CLR, linewidth=0.5, alpha=0.7)
    # Residual distribution
    axes[0].hist(residuals, bins=30, color=ACCENT, edgecolor=DARK_BG, alpha=0.85)
    axes[0].axvline(0, color=ACCENT3, linewidth=1.5, linestyle='--')
    axes[0].set_title('Residual Distribution', color=TEXT_CLR, fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Residual', color=TEXT_CLR)
    axes[0].set_ylabel('Count', color=TEXT_CLR)
    # Actual vs Predicted
    axes[1].scatter(y_pred, y_true, color=ACCENT, alpha=0.4, s=18, edgecolors='none')
    mn, mx = min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))
    axes[1].plot([mn, mx], [mn, mx], color=ACCENT3, linewidth=1.5, linestyle='--')
    axes[1].set_title('Actual vs Predicted', color=TEXT_CLR, fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Predicted', color=TEXT_CLR)
    axes[1].set_ylabel('Actual', color=TEXT_CLR)
    fig.suptitle(f'Residual Analysis — {model_name}', color=TEXT_CLR,
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_monthly_summary(df_hist):
    monthly = df_hist.resample('ME', on='date')['sales'].sum().reset_index()
    fig, ax = styled_fig(figsize=(12, 4))
    ax.bar(monthly['date'], monthly['sales'], color=ACCENT, alpha=0.75,
           width=20, edgecolor=DARK_BG)
    ax.plot(monthly['date'], monthly['sales'], color=ACCENT2,
            linewidth=1.5, marker='o', markersize=4)
    ax.set_title('Monthly Sales Summary', color=TEXT_CLR, fontsize=12,
                 fontweight='bold', pad=10)
    ax.set_xlabel('Month', fontsize=10)
    ax.set_ylabel('Total Sales ($)', fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30)
    fig.tight_layout()
    return fig_to_base64(fig)


# ─── Model: XGBoost ───────────────────────────────────────────────────────────

def run_xgboost(df: pd.DataFrame, horizon: int):
    df_feat = feature_engineer(df)

    base_features = [
        'day_of_week', 'day_of_month', 'week_of_year', 'month', 'quarter',
        'year', 'is_weekend', 'month_sin', 'month_cos', 'dow_sin', 'dow_cos',
        'lag_7', 'lag_30', 'rolling_7', 'rolling_30'
    ]
    extra = [c for c in ['store_id_enc', 'product_id_enc', 'category_enc',
                          'promotion', 'holiday', 'price', 'units_sold']
             if c in df_feat.columns]
    feature_cols = base_features + extra

    X = df_feat[feature_cols].values
    y = df_feat['sales'].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0,
        objective='reg:squarederror'
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    y_pred_test = model.predict(X_test)
    mets = metrics_dict(y_test, y_pred_test)

    # Future forecast
    last_date    = df_feat['date'].iloc[-1]
    last_sales   = df_feat['sales'].values.tolist()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq='D')
    future_preds = []

    rolling_window = last_sales.copy()
    for fd in future_dates:
        row = {
            'day_of_week':  fd.dayofweek,
            'day_of_month': fd.day,
            'week_of_year': fd.isocalendar()[1],
            'month':        fd.month,
            'quarter':      (fd.month - 1) // 3 + 1,
            'year':         fd.year,
            'is_weekend':   int(fd.dayofweek in [5, 6]),
            'month_sin':    np.sin(2 * np.pi * fd.month / 12),
            'month_cos':    np.cos(2 * np.pi * fd.month / 12),
            'dow_sin':      np.sin(2 * np.pi * fd.dayofweek / 7),
            'dow_cos':      np.cos(2 * np.pi * fd.dayofweek / 7),
            'lag_7':        rolling_window[-7]  if len(rolling_window) >= 7  else np.mean(rolling_window),
            'lag_30':       rolling_window[-30] if len(rolling_window) >= 30 else np.mean(rolling_window),
            'rolling_7':    np.mean(rolling_window[-7:])  if len(rolling_window) >= 7  else np.mean(rolling_window),
            'rolling_30':   np.mean(rolling_window[-30:]) if len(rolling_window) >= 30 else np.mean(rolling_window),
        }
        for col in extra:
            row[col] = df_feat[col].iloc[-1]

        x_future = np.array([[row[f] for f in feature_cols]])
        pred = float(model.predict(x_future)[0])
        pred = max(pred, 0)
        future_preds.append(pred)
        rolling_window.append(pred)

    # Plots
    hist_dates = df_feat['date'].values
    hist_sales = df_feat['sales'].values
    test_dates = df_feat['date'].iloc[split:].values
    forecast_img   = plot_forecast(hist_dates, hist_sales, future_dates, future_preds,
                                   test_dates, y_pred_test, 'XGBoost')
    importance_img = plot_feature_importance(model, feature_cols)
    residual_img   = plot_residuals(y_test, y_pred_test, 'XGBoost')

    return {
        "model": "XGBoost",
        "metrics": mets,
        "forecast_values": [round(v, 2) for v in future_preds],
        "forecast_dates":  [str(d.date()) for d in future_dates],
        "charts": {
            "forecast":    forecast_img,
            "importance":  importance_img,
            "residuals":   residual_img,
        }
    }


# ─── Model: Prophet ───────────────────────────────────────────────────────────

def run_prophet(df: pd.DataFrame, horizon: int):
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet is not installed. Run: pip install prophet")

    daily = df.groupby('date')['sales'].sum().reset_index()
    daily.columns = ['ds', 'y']

    split = int(len(daily) * 0.8)
    train = daily.iloc[:split]
    test  = daily.iloc[split:]

    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.15,
        seasonality_prior_scale=10,
        interval_width=0.80
    )
    # Add holidays
    m.add_country_holidays(country_name='US')
    m.fit(train)

    # Test prediction
    test_forecast = m.predict(test[['ds']])
    y_pred_test = test_forecast['yhat'].values
    y_test      = test['y'].values
    mets = metrics_dict(y_test, np.clip(y_pred_test, 0, None))

    # Future forecast
    future = m.make_future_dataframe(periods=horizon)
    forecast = m.predict(future)
    future_part = forecast.tail(horizon)
    future_preds = np.clip(future_part['yhat'].values, 0, None)
    future_dates = pd.to_datetime(future_part['ds'].values)

    # Plots
    forecast_img = plot_forecast(
        daily['ds'].values, daily['y'].values,
        future_dates, future_preds,
        pd.to_datetime(test['ds'].values), y_pred_test,
        'Prophet'
    )
    # Component chart
    fig2 = m.plot_components(forecast)
    fig2.patch.set_facecolor(DARK_BG)
    for ax in fig2.axes:
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT_CLR)
        ax.title.set_color(TEXT_CLR)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        for line in ax.lines:
            line.set_color(ACCENT)
        for coll in ax.collections:
            coll.set_facecolor(ACCENT)
            coll.set_alpha(0.2)
    component_img = fig_to_base64(fig2)

    residual_img = plot_residuals(y_test, np.clip(y_pred_test, 0, None), 'Prophet')

    return {
        "model": "Prophet",
        "metrics": mets,
        "forecast_values": [round(float(v), 2) for v in future_preds],
        "forecast_dates":  [str(d.date()) for d in future_dates],
        "charts": {
            "forecast":   forecast_img,
            "components": component_img,
            "residuals":  residual_img,
        }
    }


# ─── Model: ARIMA ─────────────────────────────────────────────────────────────

def run_arima(df: pd.DataFrame, horizon: int):
    if not ARIMA_AVAILABLE:
        raise ImportError("statsmodels is not installed. Run: pip install statsmodels")

    daily = df.groupby('date')['sales'].sum().reset_index()
    daily = daily.set_index('date').asfreq('D').fillna(method='ffill')
    series = daily['sales']

    split = int(len(series) * 0.8)
    train = series.iloc[:split]
    test  = series.iloc[split:]

    model = ARIMA(train, order=(5, 1, 2))
    result = model.fit()

    # Test forecast
    test_forecast = result.forecast(steps=len(test))
    mets = metrics_dict(test.values, np.clip(test_forecast.values, 0, None))

    # Future forecast from full series
    model_full = ARIMA(series, order=(5, 1, 2))
    result_full = model_full.fit()
    forecast_obj = result_full.get_forecast(steps=horizon)
    future_preds = np.clip(forecast_obj.predicted_mean.values, 0, None)
    last_date    = series.index[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq='D')

    forecast_img = plot_forecast(
        series.index.values, series.values,
        future_dates, future_preds,
        test.index.values, np.clip(test_forecast.values, 0, None),
        'ARIMA(5,1,2)'
    )
    residual_img = plot_residuals(
        test.values, np.clip(test_forecast.values, 0, None), 'ARIMA'
    )

    return {
        "model": "ARIMA",
        "metrics": mets,
        "forecast_values": [round(float(v), 2) for v in future_preds],
        "forecast_dates":  [str(d.date()) for d in future_dates],
        "charts": {
            "forecast":  forecast_img,
            "residuals": residual_img,
        }
    }


# ─── Flask Routes ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/forecast', methods=['POST'])
def forecast():
    try:
        # ── Read input ──
        file    = request.files.get('file')
        model   = request.form.get('model', 'xgboost').lower()
        horizon = int(request.form.get('horizon', 30))
        horizon = max(7, min(horizon, 365))

        if file:
            df = pd.read_csv(file)
        else:
            # Use bundled sample dataset
            sample_path = os.path.join(os.path.dirname(__file__), 'data', 'sales_data.csv')
            df = pd.read_csv(sample_path)

        df = load_and_clean(df)

        if len(df) < 50:
            return jsonify({"error": "Dataset too small. Need at least 50 rows."}), 400

        # Monthly summary chart (always)
        monthly_img = plot_monthly_summary(df)

        # ── Run selected model ──
        if model == 'prophet':
            result = run_prophet(df, horizon)
        elif model == 'arima':
            result = run_arima(df, horizon)
        else:
            result = run_xgboost(df, horizon)

        result['charts']['monthly'] = monthly_img

        # Summary stats
        result['data_summary'] = {
            "total_rows":    int(len(df)),
            "date_range":    f"{df['date'].min().date()} → {df['date'].max().date()}",
            "total_sales":   f"${df['sales'].sum():,.0f}",
            "avg_daily":     f"${df.groupby('date')['sales'].sum().mean():,.0f}",
            "max_daily":     f"${df.groupby('date')['sales'].sum().max():,.0f}",
        }
        result['forecast_table'] = [
            {"date": d, "sales": v}
            for d, v in zip(result['forecast_dates'], result['forecast_values'])
        ][:30]  # cap table at 30 rows for display

        return jsonify(result)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route('/api/columns', methods=['POST'])
def get_columns():
    """Return column names of uploaded file."""
    try:
        file = request.files.get('file')
        if not file:
            return jsonify({"columns": []})
        df = pd.read_csv(file, nrows=5)
        return jsonify({"columns": df.columns.tolist(),
                        "preview": df.head(3).to_dict(orient='records')})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)