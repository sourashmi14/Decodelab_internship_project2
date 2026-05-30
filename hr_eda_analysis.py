"""
╔══════════════════════════════════════════════════════════════════╗
║     DecodeLabs | Data Analytics Internship — Project 2           ║
║     EXPLORATORY DATA ANALYSIS — HR Employee Attrition Dataset    ║
║     Analyst   : [Your Name]                                      ║
║     Batch     : 2026                                             ║
╚══════════════════════════════════════════════════════════════════╝

PROBLEM STATEMENT:
    The HR department suspects high employee attrition is costing the
    company ₹2–5 Lakhs per lost employee in rehiring costs.
    This EDA investigates: WHO is leaving, WHY they leave, and
    WHAT patterns predict attrition — before any ML model is built.

METHODOLOGY (IPO Framework):
    INPUT  → hr_employee_data.csv (500 records, 16 features)
    PROCESS→ Data cleaning → Univariate → Bivariate → Outlier → Correlation
    OUTPUT → Verified business insights + recommendations
"""

# ─────────────────────────────────────────────
#  SECTION 0 ─ IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import warnings
import os

warnings.filterwarnings('ignore')

# ── Color Palette (Corporate-clean) ──────────
PRIMARY    = '#1a1a2e'   # Deep navy
ACCENT     = '#e94560'   # Signal red
TEAL       = '#0f9b8e'   # Teal
AMBER      = '#f5a623'   # Amber
LIGHT_BG   = '#f8f9fa'
GRID_COLOR = '#e0e0e0'
TEXT_DARK  = '#1a1a2e'

PALETTE_CAT = [TEAL, ACCENT, AMBER, '#6c5ce7', '#00b894', '#fd79a8', '#636e72']

plt.rcParams.update({
    'font.family'       : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'axes.grid'         : True,
    'grid.color'        : GRID_COLOR,
    'grid.linewidth'    : 0.6,
    'axes.titlesize'    : 13,
    'axes.titleweight'  : 'bold',
    'axes.titlecolor'   : TEXT_DARK,
    'axes.labelcolor'   : TEXT_DARK,
    'xtick.color'       : '#555555',
    'ytick.color'       : '#555555',
    'figure.facecolor'  : 'white',
    'axes.facecolor'    : LIGHT_BG,
})

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def section_banner(title, subtitle=""):
    """Prints a formatted section banner to console."""
    width = 65
    print("\n" + "═" * width)
    print(f"  {title}")
    if subtitle:
        print(f"  {subtitle}")
    print("═" * width)


def save_fig(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [SAVED] {filename}")


# ─────────────────────────────────────────────
#  SECTION 1 ─ DATA LOADING & FIRST LOOK
# ─────────────────────────────────────────────
section_banner("SECTION 1 — DATA LOADING & FIRST LOOK")

df = pd.read_csv(os.path.join(OUTPUT_DIR, 'hr_employee_data.csv'))

print(f"\n  Dataset Shape     : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Memory Usage      : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
print("\n  ── Column Types ─────────────────────────────")
for col in df.columns:
    dtype = str(df[col].dtype)
    nulls = df[col].isna().sum()
    null_pct = f"({nulls/len(df)*100:.1f}% missing)" if nulls > 0 else ""
    print(f"  {col:<25} {dtype:<12} {null_pct}")

print("\n  ── First 5 Rows ─────────────────────────────")
print(df.head().to_string(index=False))


# ─────────────────────────────────────────────
#  SECTION 2 ─ DATA QUALITY AUDIT (Forensics)
# ─────────────────────────────────────────────
section_banner("SECTION 2 — DATA QUALITY AUDIT",
               "Identifying missing values, duplicates, and anomalies")

total_cells  = df.shape[0] * df.shape[1]
missing_vals = df.isna().sum()
missing_pct  = (missing_vals / len(df) * 100).round(2)
duplicates   = df.duplicated().sum()

print(f"\n  Total Cells      : {total_cells:,}")
print(f"  Missing Values   : {missing_vals.sum()} ({missing_vals.sum()/total_cells*100:.2f}%)")
print(f"  Duplicate Rows   : {duplicates}")
print(f"\n  ── Missing Values Per Column ─────────────────")
for col in missing_vals[missing_vals > 0].index:
    bar = "█" * int(missing_pct[col] * 2)
    print(f"  {col:<20} {missing_vals[col]:>3} missing  {missing_pct[col]:>5.1f}%  {bar}")

# ── DATA CLEANING ─────────────────────────────
print("\n  ── Applying Fixes ────────────────────────────")

# Fill missing salary with department-level median
df['AnnualSalary'] = df.groupby('Department')['AnnualSalary'].transform(
    lambda x: x.fillna(x.median())
)
print("  [FIX] AnnualSalary → filled with Department median")

# Fill missing satisfaction with overall median
df['SatisfactionScore'] = df['SatisfactionScore'].fillna(df['SatisfactionScore'].median())
print("  [FIX] SatisfactionScore → filled with overall median")

# Encode Attrition as binary for correlation analysis
df['AttritionBinary'] = (df['Attrition'] == 'Yes').astype(int)

print(f"\n  ✅ After cleaning — Missing values: {df.isna().sum().sum()}")
print(f"  ✅ Dataset ready for analysis.\n")


# ─────────────────────────────────────────────
#  SECTION 3 ─ DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
section_banner("SECTION 3 — DESCRIPTIVE STATISTICS",
               "Five-Number Summary + Distribution Shape")

numeric_cols = ['Age', 'YearsExperience', 'TenureYears',
                'AnnualSalary', 'TrainingHours', 'YearsSincePromotion', 'SatisfactionScore']

stats = df[numeric_cols].describe().T
stats['range']    = stats['max'] - stats['min']
stats['IQR']      = stats['75%'] - stats['25%']
stats['skewness'] = df[numeric_cols].skew().values

print("\n  ── Descriptive Statistics ─────────────────────────────────────────────")
print(f"  {'Column':<22} {'Mean':>10} {'Median':>10} {'Std':>10} {'Min':>8} {'Max':>10} {'Skew':>8}")
print("  " + "─" * 78)
for col in numeric_cols:
    mean   = stats.loc[col, 'mean']
    median = stats.loc[col, '50%']
    std    = stats.loc[col, 'std']
    mn     = stats.loc[col, 'min']
    mx     = stats.loc[col, 'max']
    skew   = stats.loc[col, 'skewness']
    flag   = " ⚠ RIGHT-SKEWED" if skew > 1 else (" ⚠ LEFT-SKEWED" if skew < -1 else "")
    print(f"  {col:<22} {mean:>10,.1f} {median:>10,.1f} {std:>10,.1f} {mn:>8,.1f} {mx:>10,.1f} {skew:>8.2f}{flag}")

print(f"\n  INSIGHT: Annual Salary is right-skewed (skew={df['AnnualSalary'].skew():.2f}).")
print(f"  → Median salary ₹{df['AnnualSalary'].median():,.0f} is a better central measure than Mean ₹{df['AnnualSalary'].mean():,.0f}")


# ─────────────────────────────────────────────
#  SECTION 4 ─ OUTLIER DETECTION
# ─────────────────────────────────────────────
section_banner("SECTION 4 — OUTLIER DETECTION",
               "IQR Method (robust for skewed HR data)")

print(f"\n  {'Column':<22} {'Q1':>10} {'Q3':>10} {'IQR':>10} {'Lower Fence':>13} {'Upper Fence':>13} {'Outliers':>9}")
print("  " + "─" * 90)

outlier_summary = {}
for col in ['AnnualSalary', 'Age', 'TenureYears', 'YearsExperience', 'TrainingHours']:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_summary[col] = {'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
                             'lower': lower, 'upper': upper, 'count': n_out}
    flag = "  ← INVESTIGATE" if n_out > 10 else ""
    print(f"  {col:<22} {Q1:>10,.1f} {Q3:>10,.1f} {IQR:>10,.1f} {lower:>13,.1f} {upper:>13,.1f} {n_out:>9}{flag}")

total_outliers = sum(v['count'] for v in outlier_summary.values())
print(f"\n  Total flagged outlier data points: {total_outliers}")
print(f"  → These could be senior directors, interns, or data entry errors.")
print(f"  → Action: Validate with HR before removing.")


# ─────────────────────────────────────────────
#  SECTION 5 ─ ATTRITION ANALYSIS (Key Focus)
# ─────────────────────────────────────────────
section_banner("SECTION 5 — ATTRITION ANALYSIS",
               "Who is leaving and why?")

attrition_rate = df['Attrition'].value_counts(normalize=True)
total_left     = (df['Attrition'] == 'Yes').sum()
total_stayed   = (df['Attrition'] == 'No').sum()

print(f"\n  Overall Attrition Rate : {attrition_rate['Yes']:.1%}")
print(f"  Employees Left         : {total_left}")
print(f"  Employees Stayed       : {total_stayed}")
print(f"  Estimated Cost         : ₹{total_left * 350000:,.0f} (@ ₹3.5L avg rehiring cost)")

print("\n  ── Attrition by Department ──────────────────")
dept_attr = df.groupby('Department')['AttritionBinary'].agg(['mean', 'sum', 'count'])
dept_attr.columns = ['Rate', 'Left', 'Total']
dept_attr = dept_attr.sort_values('Rate', ascending=False)
for dept, row in dept_attr.iterrows():
    bar = "█" * int(row['Rate'] * 40)
    print(f"  {dept:<14} {row['Rate']:>6.1%}  {bar}  ({int(row['Left'])}/{int(row['Total'])})")

print("\n  ── Attrition by Job Level ───────────────────")
level_attr = df.groupby('JobLevel')['AttritionBinary'].mean().sort_values(ascending=False)
for lvl, rate in level_attr.items():
    bar = "█" * int(rate * 40)
    print(f"  {lvl:<12} {rate:>6.1%}  {bar}")

print("\n  ── Attrition by Satisfaction Score ──────────")
sat_attr = df.groupby('SatisfactionScore')['AttritionBinary'].mean().sort_index()
for score, rate in sat_attr.items():
    bar = "█" * int(rate * 40)
    label = "← CRITICAL" if rate > 0.50 else ""
    print(f"  Score {int(score):<6} {rate:>6.1%}  {bar} {label}")

print("\n  ── Gender Pay Gap ───────────────────────────")
pay_by_gender = df.groupby('Gender')['AnnualSalary'].agg(['mean', 'median'])
for gender, row in pay_by_gender.iterrows():
    print(f"  {gender:<12} Mean: ₹{row['mean']:>10,.0f}  Median: ₹{row['median']:>10,.0f}")

male_median   = pay_by_gender.loc['Male', 'median']
female_median = pay_by_gender.loc['Female', 'median']
gap = (male_median - female_median) / male_median * 100
print(f"\n  Gender Pay Gap (Median): {gap:.1f}% — Female employees earn less.")


# ─────────────────────────────────────────────
#  SECTION 6 ─ CORRELATION ANALYSIS
# ─────────────────────────────────────────────
section_banner("SECTION 6 — CORRELATION ANALYSIS",
               "Pearson Correlation — Correlation ≠ Causation")

corr_cols = ['Age', 'YearsExperience', 'TenureYears', 'AnnualSalary',
             'TrainingHours', 'YearsSincePromotion', 'SatisfactionScore', 'AttritionBinary']
corr_matrix = df[corr_cols].corr()

print("\n  ── Correlation with Attrition (AttritionBinary) ────────────────")
attrition_corr = corr_matrix['AttritionBinary'].drop('AttritionBinary').sort_values()
for col, val in attrition_corr.items():
    direction = "↑ Higher → More Attrition" if val > 0 else "↓ Higher → Less Attrition"
    bar = "█" * int(abs(val) * 30)
    print(f"  {col:<25} r={val:>+.3f}  {bar}  {direction}")

print(f"\n  KEY FINDING: SatisfactionScore has r={attrition_corr['SatisfactionScore']:.3f}")
print(f"  → Strongest inverse predictor: low satisfaction drives attrition.")
print(f"  NOTE: These are CLUEs, not VERDICTS. Confounders may exist.")


# ─────────────────────────────────────────────
#  SECTION 7 ─ VISUALIZATION SUITE (4 Figures)
# ─────────────────────────────────────────────
section_banner("SECTION 7 — GENERATING VISUALIZATIONS")

# ── FIGURE 1: Distribution Overview ──────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.suptitle('HR Employee Data — Distribution Overview', fontsize=16,
             fontweight='bold', color=TEXT_DARK, y=1.01)
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

plot_pairs = [
    ('Age', 'Age Distribution', gs[0, 0]),
    ('AnnualSalary', 'Annual Salary (₹)', gs[0, 1]),
    ('TenureYears', 'Tenure (Years)', gs[0, 2]),
    ('YearsExperience', 'Experience (Years)', gs[0, 3]),
    ('SatisfactionScore', 'Satisfaction Score', gs[1, 0]),
    ('TrainingHours', 'Training Hours', gs[1, 1]),
    ('YearsSincePromotion', 'Years Since Promotion', gs[1, 2]),
]

for col, title, pos in plot_pairs:
    ax = fig.add_subplot(pos)
    data = df[col].dropna()
    n_bins = 15
    ax.hist(data, bins=n_bins, color=TEAL, edgecolor='white', linewidth=0.5, alpha=0.9)
    ax.axvline(data.mean(),   color=ACCENT, linewidth=2, linestyle='--', label=f'Mean: {data.mean():.1f}')
    ax.axvline(data.median(), color=AMBER,  linewidth=2, linestyle='-',  label=f'Median: {data.median():.1f}')
    ax.set_title(title, pad=8)
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel('')

# Attrition pie
ax_pie = fig.add_subplot(gs[1, 3])
sizes  = df['Attrition'].value_counts()
colors = [ACCENT, TEAL]
wedges, texts, autotexts = ax_pie.pie(
    sizes, labels=sizes.index, autopct='%1.1f%%',
    colors=colors, startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=2)
)
for at in autotexts:
    at.set_fontsize(9); at.set_fontweight('bold'); at.set_color('white')
ax_pie.set_title('Attrition Rate', pad=8)

save_fig(fig, 'fig1_distributions.png')

# ── FIGURE 2: Attrition Deep-Dive ────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('HR Attrition Deep-Dive Analysis', fontsize=16,
             fontweight='bold', color=TEXT_DARK)
plt.subplots_adjust(hspace=0.45, wspace=0.35)

# 2a — Attrition by Department
ax = axes[0, 0]
dept_a = df.groupby('Department')['AttritionBinary'].mean().sort_values(ascending=True)
bars = ax.barh(dept_a.index, dept_a.values * 100, color=PALETTE_CAT[:len(dept_a)], edgecolor='white')
ax.set_xlabel('Attrition Rate (%)')
ax.set_title('Attrition Rate by Department')
for bar, val in zip(bars, dept_a.values):
    ax.text(val * 100 + 0.3, bar.get_y() + bar.get_height() / 2,
            f'{val:.0%}', va='center', fontsize=8, color=TEXT_DARK)

# 2b — Attrition by Job Level
ax = axes[0, 1]
level_order = ['Junior', 'Mid', 'Senior', 'Lead', 'Manager', 'Director']
level_a_vals = [df[df['JobLevel'] == l]['AttritionBinary'].mean() * 100 for l in level_order]
colors_bar = [ACCENT if v > 35 else TEAL for v in level_a_vals]
bars = ax.bar(level_order, level_a_vals, color=colors_bar, edgecolor='white')
ax.set_xlabel('Job Level')
ax.set_ylabel('Attrition Rate (%)')
ax.set_title('Attrition by Job Level')
ax.tick_params(axis='x', rotation=30)
for bar, val in zip(bars, level_a_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'{val:.0f}%', ha='center', fontsize=8)

# 2c — Salary vs Attrition (Box)
ax = axes[0, 2]
yes_sal = df[df['Attrition'] == 'Yes']['AnnualSalary'] / 1e5
no_sal  = df[df['Attrition'] == 'No']['AnnualSalary'] / 1e5
bp = ax.boxplot([yes_sal, no_sal], labels=['Left', 'Stayed'],
                patch_artist=True, widths=0.5,
                medianprops=dict(color='white', linewidth=2))
for patch, color in zip(bp['boxes'], [ACCENT, TEAL]):
    patch.set_facecolor(color)
    patch.set_alpha(0.85)
ax.set_ylabel('Annual Salary (₹ Lakhs)')
ax.set_title('Salary Distribution: Left vs Stayed')
ax.text(0.05, 0.95,
        f"Left Median: ₹{yes_sal.median():.1f}L\nStayed Median: ₹{no_sal.median():.1f}L",
        transform=ax.transAxes, fontsize=8, va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

# 2d — Satisfaction vs Attrition Rate
ax = axes[1, 0]
sat_a = df.groupby(df['SatisfactionScore'].astype(int))['AttritionBinary'].mean() * 100
ax.bar(sat_a.index, sat_a.values,
       color=[ACCENT if v > 50 else AMBER if v > 30 else TEAL for v in sat_a.values],
       edgecolor='white')
ax.set_xlabel('Satisfaction Score (1=Low, 5=High)')
ax.set_ylabel('Attrition Rate (%)')
ax.set_title('Satisfaction Score → Attrition Rate')
for i, val in zip(sat_a.index, sat_a.values):
    ax.text(i, val + 0.5, f'{val:.0f}%', ha='center', fontsize=9, fontweight='bold')
ax.axhline(df['AttritionBinary'].mean() * 100, color=PRIMARY,
           linestyle='--', linewidth=1.2, label=f'Overall avg: {df["AttritionBinary"].mean():.0%}')
ax.legend(fontsize=8, frameon=False)

# 2e — Gender Pay Gap
ax = axes[1, 1]
genders_order = ['Male', 'Female', 'Non-binary']
gender_data   = [df[df['Gender'] == g]['AnnualSalary'].median() / 1e5 for g in genders_order]
colors_g      = [TEAL, ACCENT, AMBER]
bars = ax.bar(genders_order, gender_data, color=colors_g, edgecolor='white', width=0.5)
ax.set_ylabel('Median Annual Salary (₹ Lakhs)')
ax.set_title('Gender Pay Gap Analysis')
for bar, val in zip(bars, gender_data):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f'₹{val:.1f}L', ha='center', fontsize=9, fontweight='bold')
gap_pct = (gender_data[0] - gender_data[1]) / gender_data[0] * 100
ax.text(0.5, 0.92, f'Pay gap: {gap_pct:.1f}%', transform=ax.transAxes,
        ha='center', fontsize=10, color=ACCENT, fontweight='bold')

# 2f — Overtime vs Attrition
ax = axes[1, 2]
ot_attr = df.groupby('Overtime')['AttritionBinary'].mean() * 100
colors_ot = [TEAL, ACCENT]
bars = ax.bar(ot_attr.index, ot_attr.values, color=colors_ot, edgecolor='white', width=0.4)
ax.set_xlabel('Overtime')
ax.set_ylabel('Attrition Rate (%)')
ax.set_title('Overtime → Attrition Rate')
for bar, val in zip(bars, ot_attr.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'{val:.0f}%', ha='center', fontsize=11, fontweight='bold')

save_fig(fig, 'fig2_attrition_analysis.png')

# ── FIGURE 3: Outlier Boxplots ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle('Outlier Detection — Boxplot Fingerprints (IQR Method)',
             fontsize=14, fontweight='bold', color=TEXT_DARK)

outlier_vars = ['AnnualSalary', 'TenureYears', 'YearsExperience', 'TrainingHours']
labels       = ['Annual Salary (₹)', 'Tenure (Yrs)', 'Experience (Yrs)', 'Training (Hrs)']
colors_box   = [TEAL, AMBER, '#6c5ce7', ACCENT]

for ax, col, label, color in zip(axes, outlier_vars, labels, colors_box):
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr     = q3 - q1
    n_out   = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    bp = ax.boxplot(df[col].dropna(), patch_artist=True, widths=0.5,
                    medianprops=dict(color='white', linewidth=2.5),
                    flierprops=dict(marker='o', color=ACCENT, markersize=4, alpha=0.6))
    bp['boxes'][0].set_facecolor(color)
    bp['boxes'][0].set_alpha(0.8)
    ax.set_title(label, pad=8)
    ax.set_xticks([])
    ax.text(0.5, 0.02, f'{n_out} outliers flagged',
            transform=ax.transAxes, ha='center', fontsize=8,
            color=ACCENT if n_out > 5 else TEAL, fontweight='bold')

plt.tight_layout()
save_fig(fig, 'fig3_outliers.png')

# ── FIGURE 4: Correlation Heatmap ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle('Correlation Heatmap — Numeric Features',
             fontsize=14, fontweight='bold', color=TEXT_DARK)

corr = corr_matrix
n    = len(corr.columns)
im   = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(corr.columns, fontsize=9)

for i in range(n):
    for j in range(n):
        val = corr.values[i, j]
        color = 'white' if abs(val) > 0.5 else TEXT_DARK
        ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                fontsize=8, color=color, fontweight='bold' if abs(val) > 0.4 else 'normal')

plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Pearson r')
plt.tight_layout()
save_fig(fig, 'fig4_correlation_heatmap.png')


# ─────────────────────────────────────────────
#  SECTION 8 ─ EXECUTIVE SUMMARY
# ─────────────────────────────────────────────
section_banner("SECTION 8 — EXECUTIVE SUMMARY & RECOMMENDATIONS",
               "The 'So What?' Test — Translating Data to Business Impact")

total_left   = (df['Attrition'] == 'Yes').sum()
cost_per_emp = 350000
total_cost   = total_left * cost_per_emp

print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │              DECODELABS HR EDA — EXECUTIVE SUMMARY              │
  ├─────────────────────────────────────────────────────────────────┤
  │                                                                  │
  │  DATASET   : 500 employees | 16 features | 2 cleaned columns    │
  │  ANALYSIS  : Univariate + Bivariate + Outlier + Correlation     │
  │                                                                  │
  │  ── KEY FINDINGS ──────────────────────────────────────────────  │
  │                                                                  │
  │  1. ATTRITION CRISIS                                            │
  │     • Overall attrition rate: {attrition_rate['Yes']:.1%}                         │
  │     • {total_left} employees left → Estimated cost ₹{total_cost/1e7:.2f} Cr         │
  │     • Highest risk dept: {dept_attr.index[0]:<15} ({dept_attr['Rate'].iloc[0]:.0%} attrition)  │
  │                                                                  │
  │  2. SATISFACTION IS THE STRONGEST PREDICTOR                     │
  │     • Satisfaction Score 1 → {sat_attr.iloc[0]:.0%} attrition rate         │
  │     • Satisfaction Score 5 → {sat_attr.iloc[-1]:.0%} attrition rate         │
  │     • Correlation with attrition: r = {attrition_corr['SatisfactionScore']:.3f}              │
  │                                                                  │
  │  3. OVERTIME DOUBLES ATTRITION RISK                             │
  │     • Employees on overtime leave at {df[df["Overtime"]=="Yes"]["AttritionBinary"].mean():.0%} vs {df[df["Overtime"]=="No"]["AttritionBinary"].mean():.0%}  │
  │                                                                  │
  │  4. GENDER PAY GAP DETECTED                                     │
  │     • Female employees earn {gap:.1f}% less than male peers         │
  │     • Requires HR policy review                                  │
  │                                                                  │
  │  5. SALARY SKEW → USE MEDIAN FOR REPORTING                      │
  │     • Mean: ₹{df["AnnualSalary"].mean():>8,.0f}  Median: ₹{df["AnnualSalary"].median():>8,.0f}       │
  │     • Distribution is right-skewed (skew = {df["AnnualSalary"].skew():.2f})          │
  │                                                                  │
  │  ── RECOMMENDATIONS ───────────────────────────────────────────  │
  │                                                                  │
  │  ✅ R1: Launch quarterly satisfaction surveys                    │
  │  ✅ R2: Review overtime policy — cap mandatory OT hours         │
  │  ✅ R3: Audit salary bands for gender equity                    │
  │  ✅ R4: Fast-track promotions for Juniors (high attrition)      │
  │  ✅ R5: Build ML attrition prediction model (Project 3)         │
  │                                                                  │
  │  NOTE: All correlations are CLUES, not verdicts.                │
  │  Hidden confounders (age, city, role type) may exist.           │
  │                                                                  │
  └─────────────────────────────────────────────────────────────────┘
""")

print("  ── Output Files Generated ──────────────────────")
files = ['fig1_distributions.png', 'fig2_attrition_analysis.png',
         'fig3_outliers.png', 'fig4_correlation_heatmap.png']
for f in files:
    print(f"  ✅  {f}")

print("\n  ══ EDA COMPLETE — DecodeLabs Project 2 ══\n")
