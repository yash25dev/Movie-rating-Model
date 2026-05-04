"""
╔══════════════════════════════════════════════════════════════════╗
║         IMDb India Movie Rating Prediction                       ║
║         Full Machine Learning Pipeline                           ║
║         Linear Regression  |  Ridge  |  RF  |  Gradient Boost   ║
╚══════════════════════════════════════════════════════════════════╝

HOW TO RUN:
    pip install pandas numpy scikit-learn matplotlib seaborn pillow
    python imdb_movie_rating_prediction.py

INPUT  : IMDb Movies India.csv  (edit DATA_PATH below if needed)
OUTPUT : imdb_rating_prediction_report.png
"""

import warnings, os
warnings.filterwarnings('ignore')

# ── EDIT THIS PATH ──────────────────────────────────────────────
DATA_PATH = r'C:\Users\DELL\Downloads\Codsoft Intership\IMDb Movies India.csv'
# ── OUTPUT FOLDER: saves report next to this script ─────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# ────────────────────────────────────────────────────────────────

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot  as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image

from sklearn.model_selection   import train_test_split, cross_val_score, KFold
from sklearn.preprocessing     import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model      import LinearRegression, Ridge, Lasso
from sklearn.ensemble          import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics           import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline          import Pipeline
from sklearn.inspection        import permutation_importance

# ══════════════════════════════════════════════════════════════════
# 0. GLOBAL STYLE
# ══════════════════════════════════════════════════════════════════
BG      = '#0D1117'   # dark canvas
CARD    = '#161B22'   # panel bg
BORDER  = '#30363D'   # subtle borders
TEXT    = '#E6EDF3'   # primary text
DIM     = '#8B949E'   # muted text
GOLD    = '#F0B429'   # accent / best model highlight
BLUE    = '#58A6FF'
GREEN   = '#3FB950'
ORANGE  = '#D29922'
RED     = '#F85149'
PURPLE  = '#BC8CFF'
PALETTE = [BLUE, GREEN, ORANGE, RED]

plt.rcParams.update({
    'figure.facecolor'  : BG,
    'axes.facecolor'    : CARD,
    'axes.edgecolor'    : BORDER,
    'axes.labelcolor'   : DIM,
    'axes.titlecolor'   : TEXT,
    'xtick.color'       : DIM,
    'ytick.color'       : DIM,
    'text.color'        : TEXT,
    'grid.color'        : BORDER,
    'grid.linewidth'    : 0.5,
    'axes.grid'         : True,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'font.family'       : 'DejaVu Sans',
    'axes.titlesize'    : 11,
    'axes.titleweight'  : 'bold',
    'axes.titlepad'     : 10,
})

def styled_title(fig, text, y=0.98):
    fig.text(0.5, y, text, ha='center', va='top',
             fontsize=16, fontweight='bold', color=TEXT,
             fontfamily='DejaVu Sans')

def badge(ax, text, color, x=0.97, y=0.96):
    ax.text(x, y, text, transform=ax.transAxes, ha='right', va='top',
            fontsize=7.5, color=BG, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=color,
                      edgecolor='none', alpha=0.95))

def hbar(ax, labels, values, color, xlabel='', title='', fmt='.3f'):
    colors = [GOLD if v == max(values) else color for v in values]
    bars = ax.barh(labels, values, color=colors, height=0.55,
                   edgecolor=BG, linewidth=0.8)
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + max(values)*0.01,
                bar.get_y() + bar.get_height()/2,
                f'{v:{fmt}}', va='center', fontsize=8.5, color=TEXT)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title)
    ax.set_xlim(0, max(values) * 1.18)

# ══════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  IMDb India Movie Rating Prediction  |  ML Pipeline")
print("═"*60)

# Support both local Windows path and server path
if not os.path.exists(DATA_PATH):
    DATA_PATH = '/mnt/user-data/uploads/IMDb_Movies_India.csv'

df_raw = pd.read_csv(DATA_PATH, encoding='latin1')
print(f"\n  ✔  Loaded  →  {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

# ══════════════════════════════════════════════════════════════════
# 2. PREPROCESSING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════
print("\n  [1/4] Preprocessing & Feature Engineering...")

df = df_raw.copy()

# ── Year: "(2019)" → 2019
df['Year'] = df['Year'].astype(str).str.extract(r'(\d{4})').astype(float)

# ── Duration: "109 min" → 109
df['Duration'] = df['Duration'].astype(str).str.extract(r'(\d+)').astype(float)

# ── Votes: "1,234" → 1234.0
def safe_votes(v):
    try:    return float(str(v).replace(',', '').strip())
    except: return np.nan

df['Votes'] = df['Votes'].apply(safe_votes)

# ── Drop rows with missing target
df.dropna(subset=['Rating'], inplace=True)

# ── Fill numerics
df['Year'].fillna(df['Year'].median(), inplace=True)
df['Duration'].fillna(df['Duration'].median(), inplace=True)
df['Votes'].fillna(0, inplace=True)

# ── Fill categoricals
for c in ['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']:
    df[c].fillna('Unknown', inplace=True)

# ── Feature: primary genre only
df['Primary_Genre'] = df['Genre'].str.split(',').str[0].str.strip()

# ── Feature: multi-genre flag
df['Is_Multi_Genre'] = df['Genre'].str.contains(',').astype(int)

# ── Feature: log votes (handles heavy skew)
df['Log_Votes'] = np.log1p(df['Votes'])

# ── Feature: movie age
current_year = 2024
df['Movie_Age'] = current_year - df['Year']

# ── Feature: decade
df['Decade'] = (df['Year'] // 10 * 10).astype(int)

# ── Frequency-based popularity proxies
df['Director_freq'] = df['Director'].map(df['Director'].value_counts())
df['Actor1_freq']   = df['Actor 1'].map(df['Actor 1'].value_counts())
df['Actor2_freq']   = df['Actor 2'].map(df['Actor 2'].value_counts())

# ── Label encode high-cardinality categoricals
le = LabelEncoder()
for col in ['Primary_Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']:
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))

FEATURES = [
    'Year', 'Movie_Age', 'Duration', 'Log_Votes',
    'Is_Multi_Genre',
    'Primary_Genre_enc',
    'Director_enc', 'Actor 1_enc', 'Actor 2_enc', 'Actor 3_enc',
    'Director_freq', 'Actor1_freq', 'Actor2_freq',
]
FEAT_LABELS = [
    'Year', 'Movie Age', 'Duration', 'Log(Votes)',
    'Multi-Genre',
    'Genre',
    'Director', 'Actor 1', 'Actor 2', 'Actor 3',
    'Director Popularity', 'Actor1 Popularity', 'Actor2 Popularity',
]

X = df[FEATURES].fillna(0)
y = df['Rating']

print(f"  ✔  Clean dataset  →  {X.shape[0]:,} rows × {X.shape[1]} features")
print(f"  ✔  Rating range   →  {y.min():.1f}  –  {y.max():.1f}  (mean {y.mean():.2f})")

# ══════════════════════════════════════════════════════════════════
# 3. TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)

print(f"\n  ✔  Train / Test split  →  {len(X_train):,} / {len(X_test):,}")

# ══════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING
# ══════════════════════════════════════════════════════════════════
print("\n  [2/4] Training Models...")

# ── 4a Linear Regression with Polynomial Features (degree=2)
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_train_poly = poly.fit_transform(X_train_sc)
X_test_poly  = poly.transform(X_test_sc)

lr_poly = LinearRegression()
lr_poly.fit(X_train_poly, y_train)
lr_poly_preds = lr_poly.predict(X_test_poly)

# ── 4b Plain Linear Regression
lr = LinearRegression()
lr.fit(X_train_sc, y_train)
lr_preds = lr.predict(X_test_sc)

# ── 4c Ridge Regression (with CV to tune alpha)
best_ridge, best_ridge_alpha = None, None
best_ridge_rmse = np.inf
for alpha in [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]:
    m = Ridge(alpha=alpha)
    cv = -cross_val_score(m, X_train_sc, y_train, cv=5,
                          scoring='neg_root_mean_squared_error').mean()
    if cv < best_ridge_rmse:
        best_ridge_rmse = cv
        best_ridge_alpha = alpha
        best_ridge = m

best_ridge.fit(X_train_sc, y_train)
ridge_preds = best_ridge.predict(X_test_sc)
print(f"       Ridge best alpha  →  {best_ridge_alpha}")

# ── 4d Random Forest
rf = RandomForestRegressor(
    n_estimators=300, max_depth=12, min_samples_leaf=3,
    max_features='sqrt', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# ── 4e Gradient Boosting
gb = GradientBoostingRegressor(
    n_estimators=400, learning_rate=0.04,
    max_depth=5, subsample=0.8,
    min_samples_leaf=5, random_state=42)
gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)

# ── Collect results
def metrics(name, preds, X_tr, y_tr, model, scaled=False):
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    if scaled:
        cv = -cross_val_score(model, X_tr, y_tr, cv=5,
                              scoring='neg_root_mean_squared_error').mean()
    else:
        cv = -cross_val_score(model, X_tr, y_tr, cv=5,
                              scoring='neg_root_mean_squared_error').mean()
    return dict(name=name, RMSE=rmse, MAE=mae, R2=r2,
                CV_RMSE=cv, preds=preds, model=model)

results = [
    metrics('Linear Regression',    lr_preds,      X_train_sc,   y_train, lr,       scaled=True),
    metrics('Linear + Poly(2)',     lr_poly_preds, X_train_poly, y_train, lr_poly,  scaled=True),
    metrics(f'Ridge (α={best_ridge_alpha})', ridge_preds, X_train_sc, y_train, best_ridge, scaled=True),
    metrics('Random Forest',        rf_preds,      X_train,      y_train, rf),
    metrics('Gradient Boosting',    gb_preds,      X_train,      y_train, gb),
]

best = min(results, key=lambda r: r['RMSE'])

print("\n  ┌─────────────────────────────────────────────────────┐")
print("  │  Model Results                                      │")
print("  ├──────────────────────────┬────────┬───────┬────────┤")
print("  │ Model                    │  RMSE  │  MAE  │   R²   │")
print("  ├──────────────────────────┼────────┼───────┼────────┤")
for r in results:
    star = ' ★' if r['name'] == best['name'] else '  '
    print(f"  │ {r['name']:<24s}{star}│ {r['RMSE']:.4f} │{r['MAE']:.4f}│ {r['R2']:.4f} │")
print("  └──────────────────────────┴────────┴───────┴────────┘")
print(f"\n  🏆  Best Model: {best['name']}  (RMSE = {best['RMSE']:.4f})")

# ── Linear Regression coefficient analysis
lr_coefs = pd.Series(lr.coef_, index=FEAT_LABELS).sort_values()

# ══════════════════════════════════════════════════════════════════
# 5. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════
print("\n  [3/4] Generating visualisations...")

def save_page(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=BG, edgecolor='none')
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────
# PAGE 1 — EDA  (2×3 grid)
# ─────────────────────────────────────────────────────────────────
fig1 = plt.figure(figsize=(20, 12), facecolor=BG)
fig1.subplots_adjust(hspace=0.42, wspace=0.32,
                     top=0.91, bottom=0.07, left=0.06, right=0.97)
styled_title(fig1, '①  Exploratory Data Analysis  —  IMDb India Movies')
axes1 = fig1.subplots(2, 3)

# 1-a Rating distribution
ax = axes1[0, 0]
n, bins, patches = ax.hist(y, bins=45, edgecolor=BG, linewidth=0.3)
for patch, left in zip(patches, bins[:-1]):
    patch.set_facecolor(
        BLUE if left < y.mean() - y.std() or left > y.mean() + y.std()
        else GREEN)
ax.axvline(y.mean(),   color=GOLD,   lw=2,   ls='--', label=f'Mean={y.mean():.2f}')
ax.axvline(y.median(), color=PURPLE, lw=1.5, ls=':',  label=f'Median={y.median():.2f}')
ax.set_title('Rating Distribution')
ax.set_xlabel('IMDb Rating'); ax.set_ylabel('Count')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
badge(ax, f'n = {len(y):,}', BLUE)

# 1-b Top genres
ax = axes1[0, 1]
gc = df['Primary_Genre'].value_counts().head(12)
colors = [BLUE if i < 3 else DIM for i in range(len(gc))]
bars = ax.barh(gc.index[::-1], gc.values[::-1],
               color=colors[::-1], height=0.6, edgecolor=BG)
for bar, v in zip(bars, gc.values[::-1]):
    ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
            str(v), va='center', fontsize=8, color=DIM)
ax.set_title('Top 12 Genres by Movie Count')
ax.set_xlabel('Movies')

# 1-c Avg rating per genre (violin-style using scatter + stat)
ax = axes1[0, 2]
top_g = df['Primary_Genre'].value_counts().head(10).index.tolist()
gdata = [df[df['Primary_Genre'] == g]['Rating'].values for g in top_g]
vp = ax.violinplot(gdata, vert=False, showmedians=True,
                   showextrema=False)
for body, c in zip(vp['bodies'], [BLUE, GREEN, ORANGE, RED,
                                   PURPLE, GOLD, BLUE, GREEN, ORANGE, RED]):
    body.set_facecolor(c); body.set_alpha(0.4)
vp['cmedians'].set_color(GOLD); vp['cmedians'].set_linewidth(1.5)
ax.set_yticks(range(1, len(top_g) + 1))
ax.set_yticklabels(top_g, fontsize=8)
ax.set_title('Rating Distribution per Genre (Violin)')
ax.set_xlabel('IMDb Rating')
ax.axvline(y.mean(), color=GOLD, lw=1, ls='--', alpha=0.6)

# 1-d Log Votes vs Rating with regression line
ax = axes1[1, 0]
sc = ax.scatter(df['Log_Votes'], df['Rating'],
                alpha=0.12, s=8, c=BLUE)
m, b = np.polyfit(df['Log_Votes'], df['Rating'], 1)
xs = np.linspace(df['Log_Votes'].min(), df['Log_Votes'].max(), 200)
ax.plot(xs, m*xs + b, color=GOLD, lw=2.5, label=f'y = {m:.3f}x + {b:.2f}')
corr = df[['Log_Votes', 'Rating']].corr().iloc[0, 1]
ax.set_title('Log(Votes) vs Rating')
ax.set_xlabel('Log(Votes)'); ax.set_ylabel('IMDb Rating')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
badge(ax, f'r = {corr:.3f}', GREEN if corr > 0 else RED)

# 1-e Year trend (rolling average)
ax = axes1[1, 1]
yr = (df.groupby('Year')['Rating']
       .agg(['mean', 'count'])
       .query('count >= 8')
       .reset_index())
ax.fill_between(yr['Year'], yr['mean'], alpha=0.15, color=ORANGE)
ax.plot(yr['Year'], yr['mean'], color=ORANGE, lw=2.5)
# rolling 5yr average
rolled = yr.set_index('Year')['mean'].rolling(5, center=True).mean()
ax.plot(rolled.index, rolled.values, color=GOLD, lw=2, ls='--',
        label='5-yr rolling avg')
ax.set_title('Avg Rating Over Years')
ax.set_xlabel('Year'); ax.set_ylabel('Avg Rating')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

# 1-f Correlation heatmap
ax = axes1[1, 2]
num_cols = ['Year', 'Duration', 'Log_Votes', 'Director_freq',
            'Actor1_freq', 'Rating']
corr_mat = df[num_cols].corr()
labels   = ['Year', 'Duration', 'Log\nVotes', 'Dir\nPopul.', 'Act1\nPopul.', 'Rating']
mask     = np.zeros_like(corr_mat)
sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='RdBu_r',
            ax=ax, linewidths=0.5, square=True,
            vmin=-1, vmax=1, center=0,
            annot_kws={'size': 9, 'color': TEXT},
            xticklabels=labels, yticklabels=labels,
            cbar_kws={'shrink': 0.75})
ax.set_title('Feature Correlation Heatmap')
ax.tick_params(axis='both', labelsize=8, colors=DIM)

save_page(fig1, os.path.join(OUT_DIR, 'pg1_eda.png'))
print("      ✔  Page 1 — EDA")

# ─────────────────────────────────────────────────────────────────
# PAGE 2 — LINEAR REGRESSION DEEP DIVE  (2×3)
# ─────────────────────────────────────────────────────────────────
fig2 = plt.figure(figsize=(20, 12), facecolor=BG)
fig2.subplots_adjust(hspace=0.42, wspace=0.32,
                     top=0.91, bottom=0.07, left=0.07, right=0.97)
styled_title(fig2, '②  Linear Regression — Deep Dive Analysis')
axes2 = fig2.subplots(2, 3)

# 2-a Actual vs Predicted — Linear Regression
ax = axes2[0, 0]
ax.scatter(y_test, lr_preds, alpha=0.2, s=12, color=BLUE)
mn, mx = y_test.min(), y_test.max()
ax.plot([mn, mx], [mn, mx], color=GOLD, lw=2, ls='--', label='Perfect fit')
# Regression on predictions
m2, b2 = np.polyfit(y_test, lr_preds, 1)
xs2 = np.linspace(mn, mx, 200)
ax.plot(xs2, m2*xs2+b2, color=GREEN, lw=1.5, ls='-', label=f'Fit line (slope={m2:.2f})')
ax.set_title('Linear Regression — Actual vs Predicted')
ax.set_xlabel('Actual Rating'); ax.set_ylabel('Predicted Rating')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
badge(ax, f'R² = {r2_score(y_test, lr_preds):.3f}', BLUE)

# 2-b Residuals plot
ax = axes2[0, 1]
res_lr = y_test.values - lr_preds
ax.scatter(lr_preds, res_lr, alpha=0.2, s=12, color=ORANGE)
ax.axhline(0,  color=GOLD, lw=2, ls='--')
ax.axhline( 1, color=DIM, lw=1, ls=':', alpha=0.5)
ax.axhline(-1, color=DIM, lw=1, ls=':', alpha=0.5)
ax.set_title('Linear Regression — Residuals Plot')
ax.set_xlabel('Predicted Rating'); ax.set_ylabel('Residual')
ax.text(0.03, 0.95, f'Std = {res_lr.std():.3f}',
        transform=ax.transAxes, fontsize=9, color=DIM, va='top')

# 2-c Residuals distribution
ax = axes2[0, 2]
ax.hist(res_lr, bins=50, color=PURPLE, edgecolor=BG, linewidth=0.3, density=True)
mu, sigma = res_lr.mean(), res_lr.std()
xn = np.linspace(mu - 4*sigma, mu + 4*sigma, 200)
yn = (1/(sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((xn-mu)/sigma)**2)
ax.plot(xn, yn, color=GOLD, lw=2.5, label='Normal fit')
ax.axvline(0, color=RED, lw=1.5, ls='--')
ax.set_title('Residuals — Distribution')
ax.set_xlabel('Residual'); ax.set_ylabel('Density')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
badge(ax, f'μ={mu:.3f}  σ={sigma:.3f}', PURPLE)

# 2-d Coefficients (horizontal bar)
ax = axes2[1, 0]
sorted_coef = lr_coefs.copy()
colors_coef = [GREEN if v > 0 else RED for v in sorted_coef.values]
bars = ax.barh(sorted_coef.index, sorted_coef.values,
               color=colors_coef, height=0.55, edgecolor=BG)
ax.axvline(0, color=BORDER, lw=1)
ax.set_title('Linear Regression — Feature Coefficients')
ax.set_xlabel('Coefficient Value')
for bar, v in zip(bars, sorted_coef.values):
    x = bar.get_width() + (max(sorted_coef)*0.02 if v >= 0
                            else min(sorted_coef)*0.02)
    ax.text(x, bar.get_y() + bar.get_height()/2,
            f'{v:.4f}', va='center', fontsize=7.5, color=TEXT)

# 2-e Polynomial vs Plain LR comparison (Actual vs Pred)
ax = axes2[1, 1]
ax.scatter(y_test, lr_poly_preds, alpha=0.2, s=12, color=PURPLE,
           label=f'Poly(2)  R²={r2_score(y_test, lr_poly_preds):.3f}')
ax.scatter(y_test, lr_preds,      alpha=0.2, s=12, color=BLUE,
           label=f'Plain LR  R²={r2_score(y_test, lr_preds):.3f}')
ax.plot([mn, mx], [mn, mx], color=GOLD, lw=2, ls='--')
ax.set_title('Plain LR vs Polynomial LR (deg=2)')
ax.set_xlabel('Actual Rating'); ax.set_ylabel('Predicted Rating')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

# 2-f Prediction error bins
ax = axes2[1, 2]
bins_e = [-np.inf, -2, -1, -0.5, 0, 0.5, 1, 2, np.inf]
labels_e = ['< -2', '-2–-1', '-1–-0.5', '-0.5–0',
            '0–0.5', '0.5–1', '1–2', '> 2']
counts = pd.cut(res_lr, bins=bins_e, labels=labels_e).value_counts().loc[labels_e]
bar_colors = [RED if '<' in l or l == '< -2'
              else (GREEN if abs(float(l.split('–')[0].replace('<','').replace('>','').strip()
                                        if '–' not in l else l.split('–')[0])) <= 0.5
                   else ORANGE)
              for l in labels_e]
bars = ax.bar(labels_e, counts.values, color=bar_colors,
              edgecolor=BG, linewidth=0.5)
ax.bar_label(bars, padding=3, fontsize=8, color=TEXT)
ax.set_title('Linear Regression — Prediction Error Bins')
ax.set_xlabel('Error Range'); ax.set_ylabel('Count')
ax.tick_params(axis='x', rotation=35)
within_half = counts[['−0.5–0', '0–0.5']].sum() if '−0.5–0' in counts else \
              counts[[l for l in labels_e if '0.5' in l]].sum()
badge(ax, f'{within_half/len(res_lr)*100:.0f}% within ±0.5', GREEN)

save_page(fig2, os.path.join(OUT_DIR, 'pg2_lr.png'))
print("      ✔  Page 2 — Linear Regression Deep Dive")

# ─────────────────────────────────────────────────────────────────
# PAGE 3 — ALL MODELS COMPARISON  (2×3)
# ─────────────────────────────────────────────────────────────────
fig3 = plt.figure(figsize=(20, 12), facecolor=BG)
fig3.subplots_adjust(hspace=0.42, wspace=0.34,
                     top=0.91, bottom=0.08, left=0.07, right=0.97)
styled_title(fig3, '③  All Models — Performance Comparison')
axes3 = fig3.subplots(2, 3)

mnames = [r['name'] for r in results]
snames = ['LR', 'LR+Poly', f'Ridge', 'RF', 'GB']
rmse_v = [r['RMSE']    for r in results]
mae_v  = [r['MAE']     for r in results]
r2_v   = [r['R2']      for r in results]
cv_v   = [r['CV_RMSE'] for r in results]

def metric_bar(ax, vals, labels, title, xlabel, higher_better=False):
    best_idx = (vals.index(max(vals)) if higher_better
                else vals.index(min(vals)))
    colors = [GOLD if i == best_idx else PALETTE[i % len(PALETTE)]
              for i in range(len(vals))]
    bars = ax.bar(labels, vals, color=colors, edgecolor=BG, linewidth=0.5)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8.5,
                 fontweight='bold', color=TEXT)
    ax.set_title(title); ax.set_xlabel(xlabel)
    ax.tick_params(axis='x', rotation=15)

metric_bar(axes3[0, 0], rmse_v, snames, 'RMSE  (↓ lower = better)', 'RMSE')
metric_bar(axes3[0, 1], mae_v,  snames, 'MAE   (↓ lower = better)', 'MAE')
metric_bar(axes3[0, 2], r2_v,   snames, 'R²    (↑ higher = better)', 'R²',
           higher_better=True)

# 5-fold CV comparison
ax = axes3[1, 0]
metric_bar(ax, cv_v, snames, '5-Fold Cross-Validation RMSE', 'CV-RMSE')

# Best model: Actual vs Predicted
ax = axes3[1, 1]
bp = best['preds']
ax.scatter(y_test, bp, alpha=0.2, s=12, color=GOLD)
ax.plot([y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color=RED, lw=2, ls='--', label='Perfect fit')
ax.set_title(f'Best Model: {best["name"]}\nActual vs Predicted')
ax.set_xlabel('Actual Rating'); ax.set_ylabel('Predicted Rating')
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
badge(ax, f'R²={best["R2"]:.3f}  RMSE={best["RMSE"]:.3f}', GOLD)

# Residuals for all models (box plot)
ax = axes3[1, 2]
all_res = [y_test.values - r['preds'] for r in results]
bp_plot = ax.boxplot(all_res, labels=snames, patch_artist=True,
                     medianprops=dict(color=GOLD, lw=2),
                     whiskerprops=dict(color=DIM),
                     capprops=dict(color=DIM),
                     flierprops=dict(marker='o', markersize=2,
                                     alpha=0.3, color=DIM))
for patch, color in zip(bp_plot['boxes'], PALETTE + [GOLD]):
    patch.set_facecolor(color); patch.set_alpha(0.4)
ax.axhline(0, color=BORDER, lw=1, ls='--')
ax.set_title('Residuals Distribution — All Models')
ax.set_ylabel('Residual'); ax.tick_params(axis='x', rotation=15)

save_page(fig3, os.path.join(OUT_DIR, 'pg3_compare.png'))
print("      ✔  Page 3 — Model Comparison")

# ─────────────────────────────────────────────────────────────────
# PAGE 4 — FEATURE IMPORTANCE & INSIGHTS  (2×2)
# ─────────────────────────────────────────────────────────────────
fig4 = plt.figure(figsize=(20, 12), facecolor=BG)
fig4.subplots_adjust(hspace=0.42, wspace=0.34,
                     top=0.91, bottom=0.07, left=0.08, right=0.97)
styled_title(fig4, '④  Feature Importance & Key Insights')
axes4 = fig4.subplots(2, 2)

# RF importance
ax = axes4[0, 0]
rf_imp = pd.Series(rf.feature_importances_, index=FEAT_LABELS).sort_values()
hbar(ax, rf_imp.index, rf_imp.values, GREEN,
     'Importance Score', 'Random Forest — Feature Importance')

# GB importance
ax = axes4[0, 1]
gb_imp = pd.Series(gb.feature_importances_, index=FEAT_LABELS).sort_values()
hbar(ax, gb_imp.index, gb_imp.values, ORANGE,
     'Importance Score', 'Gradient Boosting — Feature Importance')

# Top directors by avg rating
ax = axes4[1, 0]
dir_st = (df.groupby('Director')['Rating']
            .agg(['mean', 'count'])
            .query('count >= 6')
            .sort_values('mean', ascending=False)
            .head(12))
colors_d = [GOLD if i == 0 else BLUE for i in range(len(dir_st))]
bars = ax.barh(dir_st.index[::-1], dir_st['mean'][::-1],
               color=colors_d[::-1], height=0.55, edgecolor=BG)
for bar, (_, row) in zip(bars, dir_st.iloc[::-1].iterrows()):
    ax.text(bar.get_width() + 0.02,
            bar.get_y() + bar.get_height()/2,
            f'{row["mean"]:.2f}  ({int(row["count"])} films)',
            va='center', fontsize=8, color=DIM)
ax.axvline(y.mean(), color=RED, lw=1.2, ls='--', alpha=0.6,
           label=f'Dataset mean ({y.mean():.2f})')
ax.set_title('Top 12 Directors by Avg Rating  (≥ 6 films)')
ax.set_xlabel('Avg IMDb Rating')
ax.set_xlim(0, dir_st['mean'].max() * 1.22)
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

# Top actors by avg rating
ax = axes4[1, 1]
act_st = (df.groupby('Actor 1')['Rating']
            .agg(['mean', 'count'])
            .query('count >= 5')
            .sort_values('mean', ascending=False)
            .head(12))
colors_a = [GOLD if i == 0 else PURPLE for i in range(len(act_st))]
bars = ax.barh(act_st.index[::-1], act_st['mean'][::-1],
               color=colors_a[::-1], height=0.55, edgecolor=BG)
for bar, (_, row) in zip(bars, act_st.iloc[::-1].iterrows()):
    ax.text(bar.get_width() + 0.02,
            bar.get_y() + bar.get_height()/2,
            f'{row["mean"]:.2f}  ({int(row["count"])} films)',
            va='center', fontsize=8, color=DIM)
ax.axvline(y.mean(), color=RED, lw=1.2, ls='--', alpha=0.6,
           label=f'Dataset mean ({y.mean():.2f})')
ax.set_title('Top 12 Lead Actors by Avg Rating  (≥ 5 films)')
ax.set_xlabel('Avg IMDb Rating')
ax.set_xlim(0, act_st['mean'].max() * 1.22)
ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

save_page(fig4, os.path.join(OUT_DIR, 'pg4_insights.png'))
print("      ✔  Page 4 — Feature Importance & Insights")

# ─────────────────────────────────────────────────────────────────
# COMBINE ALL 4 PAGES → single report PNG
# ─────────────────────────────────────────────────────────────────
print("\n  [4/4] Assembling final report...")
pages = [Image.open(p) for p in [
    os.path.join(OUT_DIR, 'pg1_eda.png'),
    os.path.join(OUT_DIR, 'pg2_lr.png'),
    os.path.join(OUT_DIR, 'pg3_compare.png'),
    os.path.join(OUT_DIR, 'pg4_insights.png'),
]]
W      = max(p.width  for p in pages)
H_tot  = sum(p.height for p in pages)
canvas = Image.new('RGB', (W, H_tot), (13, 17, 23))
off = 0
for p in pages:
    canvas.paste(p, (0, off)); off += p.height

out = os.path.join(OUT_DIR, 'imdb_rating_prediction_report.png')
canvas.save(out)
print(f"  ✔  Report saved  →  {out}")

# ══════════════════════════════════════════════════════════════════
# 6. FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  FINAL SUMMARY")
print("═"*60)
print(f"  Dataset         :  {df.shape[0]:,} movies  ×  {len(FEATURES)} features")
print(f"  Train / Test    :  {len(X_train):,} / {len(X_test):,}  (80/20 split)")
print()
for r in results:
    star = '  ★  Best' if r['name'] == best['name'] else ''
    print(f"  {r['name']:<28s}  "
          f"RMSE={r['RMSE']:.4f}  MAE={r['MAE']:.4f}  "
          f"R²={r['R2']:.4f}{star}")
print()
print(f"  🏆  Winner  :  {best['name']}")
print(f"      RMSE    :  {best['RMSE']:.4f}  (avg prediction error ≈ {best['RMSE']:.1f} rating points)")
print(f"      MAE     :  {best['MAE']:.4f}")
print(f"      R²      :  {best['R2']:.4f}")
print()
print(f"  Linear Regression Insights:")
print(f"    Top +ve feature : {lr_coefs.idxmax()} ({lr_coefs.max():.4f})")
print(f"    Top -ve feature : {lr_coefs.idxmin()} ({lr_coefs.min():.4f})")
print("═"*60)
print("  ✔  All done!  Open  imdb_rating_prediction_report.png")
print("═"*60)