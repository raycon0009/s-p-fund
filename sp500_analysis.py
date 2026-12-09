import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

print("Loading S&P 500 (SPY) data from spy.csv...")

raw = pd.read_csv('spy.csv', parse_dates=['Date'])
raw = raw.sort_values('Date').set_index('Date')

df = raw['Close'].resample('YE').last().reset_index()
df.columns = ['Date', 'Close']
df['Year'] = df['Date'].dt.year
df = df[['Year', 'Close']].copy()

print(f"Data loaded: {raw.index[0].date()} to {raw.index[-1].date()} ({len(raw)} trading days, {len(df)} years)\n")

df['Annual_Return_Pct'] = df['Close'].pct_change() * 100
df['Cumulative_Return'] = (df['Close'] / df['Close'].iloc[0] - 1) * 100
df['Rolling_3yr_Avg'] = df['Close'].rolling(3).mean()
df['Rolling_5yr_Avg'] = df['Close'].rolling(5).mean()
df['Rolling_Max'] = df['Close'].cummax()
df['Drawdown_Pct'] = (df['Close'] - df['Rolling_Max']) / df['Rolling_Max'] * 100
df['Decade'] = pd.cut(df['Year'], bins=[1989, 1999, 2009, 2019, 2030],
                      labels=['1990s', '2000s', '2010s', '2020s'])

ret_df = df.dropna(subset=['Annual_Return_Pct'])
ret_vals = ret_df['Annual_Return_Pct'].values

BLUE = '#1f4e79'
ACCENT = '#2e86de'
RED = '#e74c3c'
GREEN = '#27ae60'
GOLD = '#f39c12'

fig = plt.figure(figsize=(18, 13))
fig.suptitle(f'S&P 500 (SPY) - Graphical Analysis ({df["Year"].iloc[0]}-{df["Year"].iloc[-1]})',
             fontsize=16, fontweight='bold', color=BLUE, y=0.98)

gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

ax1 = fig.add_subplot(gs[0, :2])
ax1.fill_between(df['Year'], df['Close'], alpha=0.12, color=ACCENT)
ax1.plot(df['Year'], df['Close'], color=ACCENT, lw=2.2, label='SPY Close')
ax1.plot(df['Year'], df['Rolling_3yr_Avg'], color=GOLD, lw=1.5, ls='--', label='3-Year MA')
ax1.plot(df['Year'], df['Rolling_5yr_Avg'], color=RED, lw=1.5, ls=':', label='5-Year MA')
ax1.set_title('Price History with Moving Averages', fontweight='bold', color=BLUE)
ax1.set_ylabel('Price ($)')
ax1.legend(fontsize=8)
ax1.grid(alpha=0.4)

ax2 = fig.add_subplot(gs[1, :2])
bar_colors = [GREEN if v >= 0 else RED for v in ret_vals]
ax2.bar(ret_df['Year'], ret_vals, color=bar_colors, edgecolor='white', lw=0.4)
mean_ret = np.mean(ret_vals)
ax2.axhline(mean_ret, color=GOLD, lw=1.8, ls='--')
ax2.axhline(0, color='black', lw=0.8)
ax2.set_title('Annual Returns (%)', fontweight='bold', color=BLUE)
ax2.set_ylabel('Return (%)')
g_patch = mpatches.Patch(color=GREEN, label='Positive')
r_patch = mpatches.Patch(color=RED, label='Negative')
ax2.legend(handles=[g_patch, r_patch,
           plt.Line2D([], [], color=GOLD, ls='--', label=f'Mean: {mean_ret:.1f}%')], fontsize=8)
ax2.grid(axis='y', alpha=0.4)

ax3 = fig.add_subplot(gs[2, :2])
ax3.fill_between(df['Year'], df['Cumulative_Return'], alpha=0.18, color=GREEN)
ax3.plot(df['Year'], df['Cumulative_Return'], color=GREEN, lw=2.2, label='Cumulative Return')
ax3.fill_between(df['Year'], df['Drawdown_Pct'], 0, alpha=0.3, color=RED, label='Drawdown')
ax3.plot(df['Year'], df['Drawdown_Pct'], color=RED, lw=1.2)
ax3.axhline(0, color='grey', lw=0.8)
ax3.set_title('Cumulative Return & Drawdown (%)', fontweight='bold', color=BLUE)
ax3.set_ylabel('%')
ax3.legend(fontsize=8)
ax3.grid(alpha=0.4)

ax4 = fig.add_subplot(gs[0, 2])
ax4.hist(ret_vals, bins=10, color=ACCENT, edgecolor='white', alpha=0.7, density=True)
kde = gaussian_kde(ret_vals)
x_range = np.linspace(ret_vals.min() - 5, ret_vals.max() + 5, 200)
ax4.plot(x_range, kde(x_range), color=BLUE, lw=2, label='KDE')
ax4.axvline(np.mean(ret_vals), color=GOLD, lw=1.8, ls='--', label=f'Mean: {np.mean(ret_vals):.1f}%')
ax4.axvline(np.median(ret_vals), color=GREEN, lw=1.8, ls=':', label=f'Median: {np.median(ret_vals):.1f}%')
ax4.set_title('Return Distribution', fontweight='bold', color=BLUE)
ax4.set_xlabel('Annual Return (%)')
ax4.set_ylabel('Density')
ax4.legend(fontsize=7.5)

decades = ['1990s', '2000s', '2010s', '2020s']
ax5 = fig.add_subplot(gs[1, 2])
decade_data = [ret_df[ret_df['Decade'] == d]['Annual_Return_Pct'].values for d in decades]
bp = ax5.boxplot(decade_data, tick_labels=decades, patch_artist=True,
                 medianprops=dict(color='white', lw=2))
for patch, c in zip(bp['boxes'], [GOLD, RED, GREEN, ACCENT]):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)
ax5.set_title('Returns by Decade', fontweight='bold', color=BLUE)
ax5.set_ylabel('Annual Return (%)')
ax5.grid(axis='y', alpha=0.4)

ax6 = fig.add_subplot(gs[2, 2])
ax6.axis('off')

n_years = len(ret_vals)
cagr = ((df['Close'].iloc[-1] / df['Close'].iloc[0]) ** (1 / (len(df) - 1)) - 1) * 100
best_idx = ret_df['Annual_Return_Pct'].idxmax()
worst_idx = ret_df['Annual_Return_Pct'].idxmin()

stats = [
    ['Metric', 'Value'],
    ['Mean Return', f'{np.mean(ret_vals):.2f}%'],
    ['Median Return', f'{np.median(ret_vals):.2f}%'],
    ['Std Deviation', f'{np.std(ret_vals):.2f}%'],
    ['Best Year', f'{ret_vals.max():.1f}% ({int(ret_df.loc[best_idx, "Year"])})'],
    ['Worst Year', f'{ret_vals.min():.1f}% ({int(ret_df.loc[worst_idx, "Year"])})'],
    ['Positive Years', f'{int((ret_vals > 0).sum())} / {n_years}'],
    ['Max Drawdown', f'{df["Drawdown_Pct"].min():.1f}%'],
    ['CAGR', f'{cagr:.2f}%'],
    ['Sharpe (rf=0)', f'{np.mean(ret_vals) / np.std(ret_vals):.2f}'],
    ['Total Return', f'{df["Cumulative_Return"].iloc[-1]:.0f}%'],
]

tbl = ax6.table(cellText=stats[1:], colLabels=stats[0], loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 1.3)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor(BLUE)
        cell.set_text_props(color='white', fontweight='bold')
    elif r % 2 == 0:
        cell.set_facecolor('#eaf1fb')
    cell.set_edgecolor('#cccccc')
ax6.set_title('Summary Statistics', fontweight='bold', color=BLUE, pad=12)

print("Building features for the next-day up/down model...")

daily = raw[['Close', 'Volume']].copy()
daily['Return'] = daily['Close'].pct_change()

for lag in range(1, 6):
    daily[f'Return_Lag{lag}'] = daily['Return'].shift(lag - 1)

daily['MA5_Ratio'] = daily['Close'] / daily['Close'].rolling(5).mean()
daily['MA20_Ratio'] = daily['Close'] / daily['Close'].rolling(20).mean()
daily['MA50_Ratio'] = daily['Close'] / daily['Close'].rolling(50).mean()
daily['Volatility_10'] = daily['Return'].rolling(10).std()
daily['Volume_Change'] = daily['Volume'].pct_change()

daily['Next_Return'] = daily['Return'].shift(-1)
daily['Next_Close'] = daily['Close'].shift(-1)
daily['Target'] = (daily['Next_Return'] > 0).astype(int)
daily = daily.replace([np.inf, -np.inf], np.nan).dropna()

features = ['Return_Lag1', 'Return_Lag2', 'Return_Lag3', 'Return_Lag4', 'Return_Lag5',
            'MA5_Ratio', 'MA20_Ratio', 'MA50_Ratio', 'Volatility_10', 'Volume_Change']

X = daily[features]
y = daily['Target']

split = int(len(daily) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print(f"Train: {X_train.index[0].date()} to {X_train.index[-1].date()} ({len(X_train)} days)")
print(f"Test:  {X_test.index[0].date()} to {X_test.index[-1].date()} ({len(X_test)} days)\n")

majority_class = int(y_train.mode()[0])
baseline_pred = np.full(len(y_test), majority_class)
baseline_acc = accuracy_score(y_test, baseline_pred)

log_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
log_acc = accuracy_score(y_test, log_pred)

rf_model = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20,
                                  random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print(f"Baseline (always predict '{'Up' if majority_class else 'Down'}'): {baseline_acc:.3f}")
print(f"Logistic Regression accuracy: {log_acc:.3f}")
print(f"Random Forest accuracy:       {rf_acc:.3f}\n")
print("Random Forest classification report:")
print(classification_report(y_test, rf_pred, target_names=['Down', 'Up'], zero_division=0))

test_returns = daily['Next_Return'].iloc[split:]
buy_hold = (1 + test_returns).cumprod()
rf_strategy = (1 + test_returns * rf_pred).cumprod()
log_strategy = (1 + test_returns * log_pred).cumprod()

fig2 = plt.figure(figsize=(16, 10))
fig2.suptitle('Predicting Next-Day Direction of the S&P 500 (SPY)',
              fontsize=16, fontweight='bold', color=BLUE, y=0.98)
gs2 = fig2.add_gridspec(2, 3, hspace=0.4, wspace=0.35)

bx1 = fig2.add_subplot(gs2[0, 0])
names = ['Baseline', 'Logistic\nRegression', 'Random\nForest']
accs = [baseline_acc, log_acc, rf_acc]
bars = bx1.bar(names, accs, color=['grey', ACCENT, GREEN], edgecolor='white')
for b, a in zip(bars, accs):
    bx1.text(b.get_x() + b.get_width() / 2, a + 0.005, f'{a:.3f}', ha='center', fontsize=9)
bx1.axhline(0.5, color=RED, ls='--', lw=1, label='Coin flip')
bx1.set_ylim(0.4, max(accs) + 0.05)
bx1.set_title('Test Accuracy', fontweight='bold', color=BLUE)
bx1.legend(fontsize=8)
bx1.grid(axis='y', alpha=0.4)

for i, (title, pred) in enumerate([('Logistic Regression', log_pred), ('Random Forest', rf_pred)]):
    ax = fig2.add_subplot(gs2[0, i + 1])
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    ax.imshow(cm, cmap='Blues')
    for r in range(2):
        for c in range(2):
            ax.text(c, r, cm[r, c], ha='center', va='center',
                    color='white' if cm[r, c] > cm.max() / 2 else 'black', fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Down', 'Up'])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Down', 'Up'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix - {title}', fontweight='bold', color=BLUE, fontsize=10)

bx4 = fig2.add_subplot(gs2[1, 0])
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values()
bx4.barh(importances.index, importances.values, color=ACCENT)
bx4.set_title('Random Forest Feature Importance', fontweight='bold', color=BLUE)
bx4.grid(axis='x', alpha=0.4)

bx5 = fig2.add_subplot(gs2[1, 1:])
bx5.plot(buy_hold.index, buy_hold, color='grey', lw=1.8, label='Buy & Hold')
bx5.plot(log_strategy.index, log_strategy, color=ACCENT, lw=1.5, label='Logistic Regression signal')
bx5.plot(rf_strategy.index, rf_strategy, color=GREEN, lw=1.5, label='Random Forest signal')
bx5.set_title('Test Period: $1 Invested Only on Predicted "Up" Days (no fees)',
              fontweight='bold', color=BLUE)
bx5.set_ylabel('Growth of $1')
bx5.legend(fontsize=8)
bx5.grid(alpha=0.4)

print("Training next-day closing price regression model...")

reg_features = features + ['Close']
Xr = daily[reg_features]
yr = daily['Next_Close']

Xr_train, Xr_test = Xr.iloc[:split], Xr.iloc[split:]
yr_train, yr_test = yr.iloc[:split], yr.iloc[split:]

reg_model = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                  random_state=42, n_jobs=-1)
reg_model.fit(Xr_train, yr_train)
reg_pred = reg_model.predict(Xr_test)

reg_mse = mean_squared_error(yr_test, reg_pred)
reg_rmse = np.sqrt(reg_mse)
reg_mae = mean_absolute_error(yr_test, reg_pred)
reg_r2 = r2_score(yr_test, reg_pred)

naive_pred = Xr_test['Close'].values
naive_mse = mean_squared_error(yr_test, naive_pred)
naive_rmse = np.sqrt(naive_mse)

print(f"Random Forest Regressor  -> MSE: {reg_mse:.2f}  RMSE: {reg_rmse:.2f}  MAE: {reg_mae:.2f}  R2: {reg_r2:.4f}")
print(f"Naive (tomorrow = today) -> MSE: {naive_mse:.2f}  RMSE: {naive_rmse:.2f}\n")

residuals = reg_pred - yr_test.values

fig3 = plt.figure(figsize=(16, 6))
fig3.suptitle('Next-Day Closing Price Regression (Random Forest)',
              fontsize=16, fontweight='bold', color=BLUE, y=1.0)
gs3 = fig3.add_gridspec(1, 3, wspace=0.3)

cx1 = fig3.add_subplot(gs3[0, :2])
cx1.plot(yr_test.index, yr_test.values, color=ACCENT, lw=1.8, label='Actual next-day close')
cx1.plot(yr_test.index, reg_pred, color=RED, lw=1.2, ls='--', label='Predicted')
cx1.set_title('Actual vs Predicted Price (Test Period)', fontweight='bold', color=BLUE)
cx1.set_ylabel('Price ($)')
cx1.legend(fontsize=8)
cx1.grid(alpha=0.4)

cx2 = fig3.add_subplot(gs3[0, 2])
cx2.hist(residuals, bins=40, color=ACCENT, edgecolor='white', alpha=0.8)
cx2.axvline(0, color=RED, lw=1.5, ls='--')
cx2.set_title('Prediction Errors (Residuals)', fontweight='bold', color=BLUE)
cx2.set_xlabel('Predicted - Actual ($)')
cx2.set_ylabel('Frequency')
txt = f'MSE: {reg_mse:.1f}\nRMSE: {reg_rmse:.2f}\nMAE: {reg_mae:.2f}\nR2: {reg_r2:.3f}'
cx2.text(0.03, 0.97, txt, transform=cx2.transAxes, va='top', fontsize=9,
         bbox=dict(boxstyle='round', facecolor='#eaf1fb', edgecolor='#cccccc'))
cx2.grid(axis='y', alpha=0.4)

plt.show()
