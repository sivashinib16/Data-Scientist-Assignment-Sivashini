# ============================================================
# PlantNxt Data Scientist Assignment — Full Solution
# ============================================================
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import holidays

sns.set_theme(style='darkgrid', palette='muted')
FIGDIR = 'figures'; os.makedirs(FIGDIR, exist_ok=True)

def save(fig, name):
    fig.savefig(f'{FIGDIR}/{name}.png', dpi=120, bbox_inches='tight')
    plt.close(fig); print(f'  saved {name}.png')

def make_daily(raw_df):
    d = raw_df.groupby('Inv Date')['Revenue'].sum()
    full = pd.date_range(d.index.min(), d.index.max(), freq='D')
    d = d.reindex(full, fill_value=0.0).rename_axis('ds')
    return d.reset_index(name='y')

def build_features(ts_df):
    IN_HOL = holidays.India(years=range(2022, 2027))
    df2 = ts_df.copy().sort_values('ds').reset_index(drop=True)
    df2['dow']        = df2['ds'].dt.dayofweek
    df2['month']      = df2['ds'].dt.month
    df2['quarter']    = df2['ds'].dt.quarter
    df2['week_no']    = df2['ds'].dt.isocalendar().week.astype(int)
    df2['is_weekend'] = (df2['dow'] >= 5).astype(int)
    df2['is_month_end']   = df2['ds'].dt.is_month_end.astype(int)
    df2['is_quarter_end'] = df2['ds'].dt.is_quarter_end.astype(int)
    df2['year']       = df2['ds'].dt.year
    df2['doy']        = df2['ds'].dt.dayofyear
    df2['is_holiday'] = df2['ds'].isin(IN_HOL).astype(int)
    for k in [1,2]:
        df2[f'sin_w{k}'] = np.sin(2*np.pi*k*df2['dow']/7)
        df2[f'cos_w{k}'] = np.cos(2*np.pi*k*df2['dow']/7)
    for k in [1,2,3]:
        df2[f'sin_y{k}'] = np.sin(2*np.pi*k*df2['doy']/365.25)
        df2[f'cos_y{k}'] = np.cos(2*np.pi*k*df2['doy']/365.25)
    for lag in [1,2,3,7,14,21,28]:
        df2[f'lag_{lag}'] = df2['y'].shift(lag)
    for w in [7,14,28]:
        s = df2['y'].shift(1)
        df2[f'rmean_{w}'] = s.rolling(w).mean()
        df2[f'rstd_{w}']  = s.rolling(w).std()
        df2[f'rmax_{w}']  = s.rolling(w).max()
    df2['t'] = (df2['ds'] - df2['ds'].min()).dt.days
    return df2

# ── LOAD DATA ─────────────────────────────────────────────────
print("=== LOAD & CLEAN ===")
df = pd.read_csv('revenue_ledger.csv', thousands=',')
df.columns = df.columns.str.strip()
df['Inv Date'] = pd.to_datetime(df['Inv Date'])
for col in ['Quantity','Price','Tax','Others']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df[['Tax','Others']] = df[['Tax','Others']].fillna(0)
before = len(df)
df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
print(f"  Cleaned {before-len(df)} bad rows -> {len(df)} rows remain")
df['Revenue'] = df['Quantity'] * df['Price']
print(f"  Date range: {df['Inv Date'].min().date()} → {df['Inv Date'].max().date()}")
print(f"  Accounts: {list(df['Account'].unique())}")

# ── TASK 1: EDA ────────────────────────────────────────────────
print("\n=== TASK 1: EDA ===")
daily_all = make_daily(df)
monthly = daily_all.set_index('ds')['y'].resample('MS').sum().reset_index()

# Plot 1: Overall revenue
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(14,8))
ax1.plot(daily_all['ds'], daily_all['y']/1e6, alpha=0.4, lw=0.7, color='steelblue', label='Daily')
ax1.plot(daily_all['ds'], daily_all['y'].rolling(30).mean()/1e6, lw=2, color='crimson', label='30d MA')
ax1.set_title('Overall Daily Revenue + 30-Day Moving Average', fontsize=13)
ax1.set_ylabel('Revenue (INR M)'); ax1.legend()
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax2.bar(monthly['ds'], monthly['y']/1e6, color='steelblue', width=25, alpha=0.8)
ax2.set_title('Monthly Revenue', fontsize=13); ax2.set_ylabel('INR M')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.xticks(rotation=30); plt.tight_layout(); save(fig, '01_overall_revenue')

# Plot 2: Day-of-week effect
active = daily_all[daily_all['y']>0].copy()
active['dow'] = active['ds'].dt.day_name()
dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
dow_rev = active.groupby('dow')['y'].mean().reindex(dow_order)
fig, ax = plt.subplots(figsize=(9,4))
ax.bar(dow_rev.index, dow_rev.values/1e6, color='teal', alpha=0.8)
ax.set_title('Average Revenue by Day of Week'); ax.set_ylabel('INR M')
plt.tight_layout(); save(fig, '02_dow_effect')

# Plot 3: Per-account
for acct in df['Account'].unique():
    sub = make_daily(df[df['Account']==acct])
    fig, ax = plt.subplots(figsize=(13,4))
    ax.plot(sub['ds'], sub['y']/1e6, lw=0.8, alpha=0.5, color='steelblue')
    ax.plot(sub['ds'], sub['y'].rolling(30).mean()/1e6, lw=2, color='crimson')
    ax.set_title(f'{acct} — Daily Revenue'); ax.set_ylabel('INR M')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=30); plt.tight_layout()
    save(fig, f'03_{acct.replace(" ","_")}')

# STL Decomposition on Account A
acctA_raw = make_daily(df[df['Account']=='Account A'])
acctA_ts  = acctA_raw.set_index('ds')['y']
acctA_ts.index.freq = 'D'
stl = STL(acctA_ts, period=7, robust=True).fit()
fig, axes = plt.subplots(4,1, figsize=(13,10))
for ax, data, lbl in zip(axes, [acctA_ts, stl.trend, stl.seasonal, stl.resid],
                          ['Observed','Trend','Seasonal','Residual']):
    ax.plot(data/1e6, lw=0.8); ax.set_ylabel(f'{lbl} (INR M)')
axes[0].set_title('STL Decomposition — Account A (period=7)', fontsize=13)
plt.tight_layout(); save(fig, '04_stl')

# Top parts
top = df.groupby(['Account','Part Code'])['Revenue'].sum().nlargest(15).reset_index()
fig, ax = plt.subplots(figsize=(11,5))
colors = ['steelblue' if a=='Account A' else 'coral' for a in top['Account']]
ax.barh(top['Part Code']+' ('+top['Account']+')', top['Revenue']/1e6, color=colors)
ax.set_xlabel('Total Revenue INR M'); ax.set_title('Top 15 Parts by Revenue')
plt.tight_layout(); save(fig, '05_top_parts')
print("  EDA done.")

# ── TASK 3: FEATURE ENGINEERING ───────────────────────────────
print("\n=== TASK 3: FEATURE ENGINEERING ===")
acctA_fe = build_features(acctA_raw)
feat_cols = [c for c in acctA_fe.columns if c not in ['ds','y']]
print(f"  Features built: {len(feat_cols)} features on {len(acctA_fe)} rows")

# ── TASK 2: MODEL ──────────────────────────────────────────────
print("\n=== TASK 2: FORECASTING MODEL ===")
mdf = acctA_fe.dropna(subset=feat_cols).copy()
cutoff = mdf['ds'].max() - pd.Timedelta(days=90)
train, test = mdf[mdf['ds']<=cutoff], mdf[mdf['ds']>cutoff]
print(f"  Train {train['ds'].min().date()}→{train['ds'].max().date()} ({len(train)}d)")
print(f"  Test  {test['ds'].min().date()}→{test['ds'].max().date()} ({len(test)}d)")

model = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=5,
                     subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                     early_stopping_rounds=50, eval_metric='rmse', random_state=42)
model.fit(train[feat_cols], train['y'], eval_set=[(test[feat_cols], test['y'])], verbose=False)

y_pred = model.predict(test[feat_cols]).clip(0)
y_true = test['y'].values
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
mask = y_true > 0
mape = np.mean(np.abs((y_true[mask]-y_pred[mask])/y_true[mask]))*100
print(f"\n  📊 Metrics | RMSE: {rmse/1e6:.2f}M  MAE: {mae/1e6:.2f}M  MAPE: {mape:.1f}%")

# Actual vs predicted
fig, ax = plt.subplots(figsize=(14,5))
ax.plot(test['ds'].values, y_true/1e6, lw=1.5, label='Actual', color='steelblue')
ax.plot(test['ds'].values, y_pred/1e6, lw=1.5, linestyle='--', label='Predicted', color='crimson')
ax.set_title(f'Account A — Test Set: Actual vs Predicted\nRMSE={rmse/1e6:.2f}M  MAE={mae/1e6:.2f}M  MAPE={mape:.1f}%', fontsize=12)
ax.set_ylabel('INR M'); ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
plt.xticks(rotation=30); plt.tight_layout(); save(fig, '06_actual_vs_predicted')

# Feature importance
fi = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10,6))
fi.head(20).plot(kind='barh', ax=ax, color='steelblue'); ax.invert_yaxis()
ax.set_title('Top 20 Feature Importances (XGBoost)'); plt.tight_layout()
save(fig, '07_feature_importance')

# 30-day iterative forecast
print("\n  Generating 30-day forecast...")
hist = acctA_raw.copy()
resid_std = np.std(y_true - y_pred)
forecasts = []
for fd in pd.date_range(acctA_raw['ds'].max()+pd.Timedelta(1), periods=30, freq='D'):
    tmp = build_features(pd.concat([hist, pd.DataFrame({'ds':[fd],'y':[0]})], ignore_index=True))
    row = tmp[tmp['ds']==fd][feat_cols].fillna(0)
    pred = float(model.predict(row)[0])
    pred = max(pred, 0)
    hist = pd.concat([hist, pd.DataFrame({'ds':[fd],'y':[pred]})], ignore_index=True)
    forecasts.append({'ds':fd, 'yhat':pred,
                      'lower':max(0, pred-1.96*resid_std),
                      'upper':pred+1.96*resid_std})
fdf = pd.DataFrame(forecasts)
print(f"  30-day total forecast: INR {fdf['yhat'].sum()/1e6:.1f}M")

# Forecast plot
recent = acctA_raw.tail(60)
fig, ax = plt.subplots(figsize=(14,5))
ax.plot(recent['ds'], recent['y']/1e6, lw=1.5, color='steelblue', label='Historical (last 60d)')
ax.plot(fdf['ds'], fdf['yhat']/1e6, lw=2, linestyle='--', color='crimson', label='30-day Forecast')
ax.fill_between(fdf['ds'], fdf['lower']/1e6, fdf['upper']/1e6, alpha=0.25, color='crimson', label='95% CI')
ax.axvline(fdf['ds'].iloc[0], color='grey', lw=1.5, linestyle=':')
ax.set_title('Account A — 30-Day Revenue Forecast', fontsize=13)
ax.set_ylabel('INR M'); ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.xticks(rotation=30); plt.tight_layout(); save(fig, '08_30day_forecast')

# ── TASK 4: BUSINESS INTERPRETATION ───────────────────────────
print("\n=== TASK 4: BUSINESS INTERPRETATION ===")
fdf['week'] = fdf['ds'].dt.isocalendar().week
wdf = fdf.groupby('week').agg(start=('ds','min'), yhat=('yhat','sum'),
                               lower=('lower','sum'), upper=('upper','sum')).reset_index()
wdf['downside'] = wdf['yhat'] - wdf['lower']
print("  Q1 – Weeks with highest revenue risk (downside from 95% CI):")
for _, r in wdf.sort_values('downside', ascending=False).head(3).iterrows():
    print(f"    {r['start'].strftime('%d %b')} week: forecast {r['yhat']/1e6:.1f}M, downside {r['downside']/1e6:.1f}M")

top10 = df[df['Account']=='Account A'].groupby('Part Code')['Revenue'].sum().nlargest(10)
print("\n  Q2 – INR exposure at 15% revenue miss (top parts):")
for p, v in (top10*0.15).items():
    print(f"    {p}: {v/1e6:.2f}M at risk")

# Business recs plot
fig, axes = plt.subplots(1,2, figsize=(14,5))
wdf.plot(x='start', y='yhat', kind='bar', ax=axes[0], color='steelblue', legend=False)
axes[0].set_title('Weekly Forecast (next 30d)'); axes[0].set_ylabel('INR M')
axes[0].set_xticklabels([d.strftime('%d %b') for d in wdf['start']], rotation=30)
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'{x/1e6:.0f}M'))
(top10/1e6).plot(kind='barh', ax=axes[1], color='coral')
axes[1].set_title('Top Parts: 15% Miss Exposure (×0.15 of revenue)')
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f'{x*0.15:.1f}M'))
plt.tight_layout(); save(fig, '09_business_interpretation')

# ── TASK 5: ROOT CAUSE ─────────────────────────────────────────
print("\n=== TASK 5: ROOT CAUSE & WHAT-IF ===")
ts = acctA_raw.set_index('ds')['y'].astype(float)
roll_mu = ts.rolling(30, min_periods=7, center=True).mean()
roll_sd = ts.rolling(30, min_periods=7, center=True).std()
zscore  = (ts - roll_mu) / roll_sd.replace(0, np.nan)
dip_center = zscore.rolling(7).min().idxmin()
dip_start = dip_center - pd.Timedelta(15)
dip_end   = dip_center + pd.Timedelta(15)
lost_actual   = ts.loc[dip_start:dip_end].sum()
lost_expected = roll_mu.loc[dip_start:dip_end].sum()
lost = max(0, lost_expected - lost_actual)
print(f"  Anomaly: {dip_center.date()} | Lost revenue: INR {lost/1e6:.1f}M")

# Context window
ctx_s = dip_center - pd.Timedelta(45); ctx_e = dip_center + pd.Timedelta(45)
ctx   = ts[ctx_s:ctx_e]; ctx_cf = roll_mu[ctx_s:ctx_e]

fig, (ax1, ax2) = plt.subplots(2,1, figsize=(13,8))
ax1.plot(ctx.index, ctx/1e6, lw=1.5, color='steelblue', label='Actual')
ax1.plot(ctx_cf.index, ctx_cf/1e6, lw=1.5, linestyle='--', color='orange', label='Expected')
dip_idx = ts.loc[dip_start:dip_end].index
ax1.fill_between(dip_idx,
    ts.loc[dip_start:dip_end]/1e6,
    roll_mu.loc[dip_start:dip_end]/1e6,
    alpha=0.3, color='red', label=f'Lost ≈ INR {lost/1e6:.1f}M')
ax1.axvspan(dip_start, dip_end, alpha=0.08, color='red')
ax1.set_title(f'Revenue Anomaly — Dip around {dip_center.strftime("%b %Y")}', fontsize=13)
ax1.set_ylabel('INR M'); ax1.legend()

# What-if
whatif = ts.copy()
replacement = roll_mu.loc[dip_start:dip_end].reindex(whatif.loc[dip_start:dip_end].index, fill_value=ts.median())
whatif.loc[dip_start:dip_end] = replacement.values
ax2.plot(ts.index, ts/1e6, lw=0.8, alpha=0.6, color='steelblue', label='Actual')
ax2.plot(whatif.index, whatif/1e6, lw=0.8, alpha=0.6, linestyle='--', color='green', label='What-if (no dip)')
ax2.set_title('What-If: Revenue Trajectory Without the Anomaly', fontsize=13)
ax2.set_ylabel('INR M'); ax2.legend()
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.tight_layout(); save(fig, '10_root_cause_whatif')

# Z-score chart
fig, (ax1, ax2) = plt.subplots(2,1, figsize=(13,6), sharex=True)
ax1.plot(ts.index, ts/1e6, lw=0.8, alpha=0.7, color='steelblue')
ax1.set_title('Account A — Daily Revenue', fontsize=12); ax1.set_ylabel('INR M')
ax2.plot(zscore.index, zscore, lw=0.8, color='darkred')
ax2.axhline(-2, linestyle='--', color='orange', lw=1, label='±2σ')
ax2.axhline( 2, linestyle='--', color='orange', lw=1)
ax2.axhline( 0, linestyle='-', color='grey', lw=0.5)
ax2.fill_between(zscore.index, zscore, 0, where=(zscore<-2), alpha=0.4, color='red',   label='Dip anomaly')
ax2.fill_between(zscore.index, zscore, 0, where=(zscore>2),  alpha=0.4, color='green', label='Spike anomaly')
ax2.set_title('Z-Score Anomaly Detection (30-day rolling)'); ax2.legend()
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.tight_layout(); save(fig, '11_zscore_anomalies')

# ── Account B ───────────────────────────────────────────
print("\n=== Account B ===")
acctB_raw = make_daily(df[df['Account']=='Account B'])
acctB_fe  = build_features(acctB_raw)
feat_b = [c for c in acctB_fe.columns if c not in ['ds','y']]
mdf_b  = acctB_fe.dropna(subset=feat_b).copy()
cut_b  = mdf_b['ds'].max() - pd.Timedelta(days=60)
tr_b, te_b = mdf_b[mdf_b['ds']<=cut_b], mdf_b[mdf_b['ds']>cut_b]
mb = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42, verbosity=0)
mb.fit(tr_b[feat_b], tr_b['y'])
yp_b = mb.predict(te_b[feat_b]).clip(0)
yt_b = te_b['y'].values
rmse_b = np.sqrt(mean_squared_error(yt_b, yp_b))
mae_b  = mean_absolute_error(yt_b, yp_b)
mask_b = yt_b > 0
mape_b = np.mean(np.abs((yt_b[mask_b]-yp_b[mask_b])/yt_b[mask_b]))*100
print(f"  Account B | RMSE: {rmse_b/1e6:.2f}M  MAE: {mae_b/1e6:.2f}M  MAPE: {mape_b:.1f}%")
fig, ax = plt.subplots(figsize=(13,4))
ax.plot(te_b['ds'].values, yt_b/1e6, lw=1.5, label='Actual', color='steelblue')
ax.plot(te_b['ds'].values, yp_b/1e6, lw=1.5, linestyle='--', label='Predicted', color='coral')
ax.set_title(f'Account B — Actual vs Predicted | MAPE={mape_b:.1f}%')
ax.set_ylabel('INR M'); ax.legend(); plt.tight_layout()
save(fig, '12_accountB_forecast')

print("\n✅ ALL TASKS COMPLETE")
print(f"  Figures: {sorted(os.listdir(FIGDIR))}")
