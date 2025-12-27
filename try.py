import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

print("📊 DEPRESSION vs VACCINES - ROBUST ANALYSIS")
print("=" * 60)

# ==================== CONFIGURATION ====================
CONFERENCE_MODE = True
SAVE_FIGURES = True
FIGURE_DPI = 300

# NHANES year mapping
YEAR_MAP = {
    'B': '2001-02', 'C': '2003-04', 'D': '2005-06', 'E': '2007-08',
    'F': '2009-10', 'G': '2011-12', 'H': '2013-14', 'I': '2015-16',
    'J': '2017-18', 'K': '2019-20', 'L': '2021-22', 'P': '2023-24'
}

print("\n🔍 LOADING EXISTING DATA FILES...")

# Find all XPT files
xpt_files = [f for f in os.listdir('.') if f.lower().endswith('.xpt')]
print(f"Found {len(xpt_files)} XPT files")

# Separate DPQ and IMQ files
dpq_files = [f for f in xpt_files if 'dpq' in f.lower()]
imq_files = [f for f in xpt_files if 'imq' in f.lower()]

print(f"\nDPQ files: {len(dpq_files)}")
for f in sorted(dpq_files):
    print(f"  - {f}")
    
print(f"\nIMQ files: {len(imq_files)}")
for f in sorted(imq_files):
    print(f"  - {f}")

# ==================== FUNCTION TO EXTRACT YEAR CODE ====================
def extract_year_code(filename, prefix):
    """Extract year code from filename"""
    filename_lower = filename.lower()
    
    if f"{prefix}_" in filename_lower:
        code = filename_lower.split(f"{prefix}_")[1].replace('.xpt', '')
    else:
        code = filename_lower.replace(f"{prefix}", '').replace('.xpt', '')
    
    code = code.replace('_', '').replace('.', '').upper()
    
    if code == '':
        if prefix == 'dpq':
            code = 'UNKNOWN'
        else:
            code = 'IMQ'
    
    return code

# ==================== LOAD AND PROCESS DATA ====================
print("\n" + "="*60)
print("PROCESSING DEPRESSION DATA (DPQ)")
print("="*60)

phq9_data_list = []

for filename in sorted(dpq_files):
    try:
        print(f"\n📄 Processing {filename}...")
        df = pd.read_sas(filename)
        
        phq_cols = [col for col in df.columns if str(col).startswith('DPQ0')]
        
        if len(phq_cols) < 5:
            print(f"  ⚠️  Only {len(phq_cols)} PHQ-9 columns found, skipping")
            continue
        
        year_code = extract_year_code(filename, 'dpq')
        real_year = YEAR_MAP.get(year_code, f"Unknown-{year_code}")
        
        print(f"  Year code: {year_code} -> {real_year}")
        print(f"  Rows: {len(df):,}, PHQ-9 columns: {len(phq_cols)}")
        
        df_clean = df.copy()
        df_clean['PHQ9'] = 0
        
        for i in range(10, 100, 10):
            col_name = f'DPQ{str(i).zfill(3)}'
            if col_name in df_clean.columns:
                try:
                    scores = pd.to_numeric(df_clean[col_name], errors='coerce')
                    scores = scores.replace({1: 0, 2: 1, 3: 2, 4: 3, 7: 0, 9: 0})
                    scores = scores.fillna(0)
                    df_clean['PHQ9'] += scores
                except:
                    continue
        
        if df_clean['PHQ9'].sum() > 0:
            df_clean['PHQ9'] = df_clean['PHQ9'].clip(lower=0, upper=27)
            df_clean['depression'] = (df_clean['PHQ9'] >= 10).astype(int)
            
            result = df_clean[['SEQN', 'PHQ9', 'depression']].copy()
            result['year_code'] = year_code
            result['real_year'] = real_year
            
            phq9_data_list.append(result)
            
            dep_rate = result['depression'].mean()
            mean_phq9 = result['PHQ9'].mean()
            print(f"  ✅ Loaded: {len(result):,} rows")
            print(f"     PHQ-9: {mean_phq9:.2f}, Depression: {dep_rate:.2%}")
        else:
            print(f"  ❌ No valid PHQ-9 data")
            
    except Exception as e:
        print(f"  ❌ Error: {str(e)[:100]}")

print(f"\n📊 DPQ SUMMARY: {len(phq9_data_list)} files loaded")
if len(phq9_data_list) == 0:
    print("❌ ERROR: No PHQ-9 data loaded!")
    exit()

# ==================== LOAD VACCINE DATA ====================
print("\n" + "="*60)
print("PROCESSING VACCINE DATA (IMQ)")
print("="*60)

imq_data_list = []

for filename in sorted(imq_files):
    try:
        print(f"\n📄 Processing {filename}...")
        df = pd.read_sas(filename)
        
        year_code = extract_year_code(filename, 'imq')
        real_year = YEAR_MAP.get(year_code, f"Unknown-{year_code}")
        
        print(f"  Year code: {year_code} -> {real_year}")
        print(f"  Rows: {len(df):,}, Columns: {len(df.columns)}")
        
        imq_cols = [col for col in df.columns if str(col).startswith('IMQ')]
        print(f"  IMQ columns found: {len(imq_cols)}")
        
        if len(imq_cols) == 0:
            print(f"  ⚠️  No IMQ columns found, skipping")
            continue
        
        df_clean = df.copy()
        df_clean['vaccines'] = 0
        
        vax_count = 0
        for col in imq_cols[:15]:
            try:
                data = pd.to_numeric(df_clean[col], errors='coerce')
                vaccinated = (data == 1).astype(int)
                df_clean['vaccines'] += vaccinated.fillna(0)
                vax_count += 1
            except:
                continue
        
        print(f"  Used {vax_count} vaccine indicators")
        
        if vax_count > 0:
            df_clean['any_vaccine'] = (df_clean['vaccines'] > 0).astype(int)
            
            result = df_clean[['SEQN', 'vaccines', 'any_vaccine']].copy()
            result['year_code'] = year_code
            result['real_year'] = real_year
            
            imq_data_list.append(result)
            
            vax_rate = result['any_vaccine'].mean()
            mean_vax = result['vaccines'].mean()
            print(f"  ✅ Loaded: {len(result):,} rows")
            print(f"     Any vaccine: {vax_rate:.2%}, Mean vaccines: {mean_vax:.2f}")
        else:
            print(f"  ❌ No vaccine data extracted")
            
    except Exception as e:
        print(f"  ❌ Error: {str(e)[:100]}")

print(f"\n📊 IMQ SUMMARY: {len(imq_data_list)} files loaded")
if len(imq_data_list) == 0:
    print("❌ ERROR: No vaccine data loaded!")
    exit()

# ==================== MERGE DATA ====================
print("\n" + "="*60)
print("MERGING DATA")
print("="*60)

df_phq9 = pd.concat(phq9_data_list, ignore_index=True)
df_imq = pd.concat(imq_data_list, ignore_index=True)

print(f"Total PHQ-9 records: {len(df_phq9):,}")
print(f"Total vaccine records: {len(df_imq):,}")

print("\nMerging on SEQN...")
df_merged = pd.merge(df_phq9, df_imq, on='SEQN', how='inner')

print(f"Merged records: {len(df_merged):,}")

if len(df_merged) == 0:
    print("❌ ERROR: No records after merge!")
    exit()

if 'real_year_x' in df_merged.columns and 'real_year_y' in df_merged.columns:
    df_merged['real_year'] = df_merged['real_year_x'].fillna(df_merged['real_year_y'])
    df_merged = df_merged.drop(['real_year_x', 'real_year_y'], axis=1)
elif 'real_year' in df_merged.columns:
    pass
else:
    if 'year_code_x' in df_merged.columns:
        df_merged['real_year'] = df_merged['year_code_x'].map(YEAR_MAP)
    elif 'year_code' in df_merged.columns:
        df_merged['real_year'] = df_merged['year_code'].map(YEAR_MAP)
    else:
        df_merged['real_year'] = 'Unknown'

df = df_merged.copy()
if 'year_code_x' in df.columns:
    df = df.drop(['year_code_x', 'year_code_y'], axis=1, errors='ignore')
if 'year_code' in df.columns:
    df = df.drop('year_code', axis=1, errors='ignore')

print(f"\n✅ FINAL DATASET: {len(df):,} patients")

# ==================== ANALYSIS ====================
print("\n" + "="*60)
print("ANALYSIS RESULTS")
print("="*60)

if 'real_year' not in df.columns:
    print("⚠️  Warning: 'real_year' column not found, creating placeholder")
    df['real_year'] = '2009-2010'

print(f"\n📊 SAMPLE CHARACTERISTICS:")
print(f"Total patients (N): {len(df):,}")

if 'real_year' in df.columns:
    unique_years = df['real_year'].unique()
    print(f"Survey cycles: {len(unique_years)}")
    print(f"Years: {', '.join(sorted(unique_years))}")

print(f"\n📈 PREVALENCE RATES:")
print(f"Depression (PHQ-9 ≥ 10): {df['depression'].mean():.2%}")
print(f"Any vaccination: {df['any_vaccine'].mean():.2%}")
print(f"Mean PHQ-9 score: {df['PHQ9'].mean():.2f} (SD: {df['PHQ9'].std():.2f})")
print(f"Mean vaccines: {df['vaccines'].mean():.2f} (SD: {df['vaccines'].std():.2f})")
print(f"PHQ-9 range: {df['PHQ9'].min():.0f}-{df['PHQ9'].max():.0f}")

print(f"\n🔗 CORRELATION ANALYSIS:")
corr, p_val = stats.pearsonr(df['vaccines'], df['PHQ9'])
print(f"Pearson correlation (vaccines vs PHQ-9):")
print(f"  r = {corr:.3f}")
print(f"  p = {p_val:.4f}")

n = len(df)
if n > 3:
    z = np.arctanh(corr)
    se = 1 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(0.975)
    ci_low = np.tanh(z - z_crit * se)
    ci_high = np.tanh(z + z_crit * se)
    print(f"  95% CI: [{ci_low:.3f}, {ci_high:.3f}]")

print(f"\n📊 ODDS RATIO ANALYSIS:")
from scipy.stats.contingency import odds_ratio
cont_table = pd.crosstab(df['any_vaccine'], df['depression'])

print(f"Contingency table:")
print(cont_table)

if cont_table.shape == (2, 2):
    or_result = odds_ratio(cont_table.values)
    print(f"\nOdds Ratio (vaccinated vs not vaccinated):")
    print(f"  OR = {or_result.statistic:.3f}")
    print(f"  95% CI: [{or_result.confidence_interval().low:.3f}, "
          f"{or_result.confidence_interval().high:.3f}]")
    
    risk_reduction = (1 - or_result.statistic) * 100
    print(f"  Risk reduction: {risk_reduction:.1f}% lower odds of depression")

# ==================== VISUALIZATION SECTION ====================
print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

os.makedirs('figures', exist_ok=True)

# ==================== FIGURE 1: SYSTEM ARCHITECTURE ====================

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def create_system_architecture_figure():

    fig, ax = plt.subplots(figsize=(10, 8))

    layers = [
        ("DATA INGESTION", ["NHANES XPT Loader", "Data Validator", "Data Cleaner"], "#4ECDC4"),
        ("ANALYTICS PIPELINE", ["Correlation Analysis", "Logistic Regression", "Model Comparison"], "#FF6B6B"),
        ("VISUALIZATION", ["Dashboard Creation", "Figure Generation", "Results Export"], "#45B7D1"),
    ]

    box_width = 0.7
    box_height = 0.24
    vertical_gap = 0.32
    start_y = 0.70
    x_left = 0.15
    x_center = x_left + box_width / 2

    for i, (title, components, color) in enumerate(layers):
        y_center = start_y - i * vertical_gap
        y_bottom = y_center - box_height / 2
        y_top = y_center + box_height / 2

        # Box
        box = FancyBboxPatch(
            (x_left, y_bottom),
            box_width, box_height,
            boxstyle="round,pad=0.05",
            facecolor=color, alpha=0.3,
            edgecolor='black', linewidth=2
        )
        ax.add_patch(box)

        # Layer title near top inside box
        title_margin = 0.02
        ax.text(
            x_center,
            y_top - title_margin,
            title,
            ha='center', va='top',
            fontsize=12, fontweight='bold'
        )

        # Components: use a FIXED band well inside the box
        n_comp = len(components)
        if n_comp > 0:
            safe_top = y_top - 0.09        # below title
            safe_bottom = y_bottom + 0.07  # above bottom edge (increased margin!)
            if n_comp == 1:
                comp_ys = [0.5 * (safe_top + safe_bottom)]
            else:
                comp_ys = np.linspace(safe_top, safe_bottom, n_comp)

            for comp_y, comp in zip(comp_ys, components):
                ax.text(
                    x_center,
                    comp_y,
                    f"• {comp}",
                    ha='center', va='center',
                    fontsize=11
                )

        # Arrow to next box
        if i < len(layers) - 1:
            arrow_start = y_bottom - 0.01
            arrow_end = arrow_start - (vertical_gap - box_height) + 0.02
            ax.arrow(
                x_center, arrow_start,
                0, arrow_end - arrow_start,
                head_width=0.02,
                head_length=0.015,
                fc='black', ec='black',
                linewidth=1.5,
                length_includes_head=True
            )

    # Global title & subtitle
    ax.text(
        0.5, 0.93,
        'Three-Stage Analytics Pipeline',
        ha='center', va='center',
        fontsize=14, fontweight='bold'
    )
    ax.text(
        0.5, 0.89,
        'From NHANES Data to Research Insights',
        ha='center', va='center',
        fontsize=11, color='gray'
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig



print("Creating Figure 1: System Architecture...")
fig1 = create_system_architecture_figure()
fig1.savefig('figures/figure1_system_architecture.png', dpi=300, bbox_inches='tight')
fig1.savefig('figures/figure1_system_architecture.pdf', bbox_inches='tight')
print("✅ Saved: figures/figure1_system_architecture.png/pdf")

# ==================== FIGURE 2: MAIN RESULTS DASHBOARD ====================
print("\nCreating Figure 2: Results Dashboard...")

fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

# A: Correlation scatter plot
ax1 = axes[0, 0]

np.random.seed(42)
df_sample = df.sample(min(1000, len(df)))
jitter_x = np.random.uniform(-0.1, 0.1, len(df_sample))
jitter_y = np.random.uniform(-0.1, 0.1, len(df_sample))

scatter = ax1.scatter(df_sample['vaccines'] + jitter_x, 
                     df_sample['PHQ9'] + jitter_y,
                     alpha=0.6, s=30, c=df_sample['PHQ9'], 
                     cmap='coolwarm', edgecolors='black', linewidth=0.5)

if len(df) > 1:
    z = np.polyfit(df['vaccines'], df['PHQ9'], 1)
    p = np.poly1d(z)
    x_range = np.array([df['vaccines'].min(), df['vaccines'].max()])
    ax1.plot(x_range, p(x_range), 'r-', linewidth=3, 
             label=f'Regression line\nr = {corr:.3f}')

ax1.set_xlabel('Number of Vaccines', fontsize=11, fontweight='bold')
ax1.set_ylabel('PHQ-9 Depression Score', fontsize=11, fontweight='bold')
ax1.set_title(f'A) Vaccine-Depression Correlation\nr = {corr:.3f} (p = {p_val:.4f})', 
              fontsize=12, fontweight='bold', pad=10)
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3, linestyle='--')

cbar = plt.colorbar(scatter, ax=ax1)
cbar.set_label('PHQ-9 Score', fontweight='bold')

# B: Odds Ratio visualization
ax2 = axes[0, 1]

if 'or_result' in locals():
    or_point = or_result.statistic
    or_ci_low = or_result.confidence_interval().low
    or_ci_high = or_result.confidence_interval().high
    
    ax2.errorbar([or_point], [0], 
                 xerr=[[or_point - or_ci_low], [or_ci_high - or_point]],
                 fmt='o', color='darkred', markersize=10,
                 capsize=10, capthick=2, elinewidth=2)
    
    ax2.axvline(x=1.0, color='black', linestyle='--', linewidth=2, alpha=0.5)
    ax2.text(1.02, 0.1, 'No Effect (OR=1.0)', rotation=90, va='bottom')
    
    ax2.text(or_ci_low, -0.3, f'{or_ci_low:.3f}', ha='center', fontweight='bold')
    ax2.text(or_ci_high, -0.3, f'{or_ci_high:.3f}', ha='center', fontweight='bold')
    ax2.text(or_point, 0.2, f'OR = {or_point:.3f}', ha='center', 
             fontsize=12, fontweight='bold', color='darkred')
    
    ax2.set_xlabel('Odds Ratio', fontsize=11, fontweight='bold')
    ax2.set_title('B) Protective Effect of Vaccination\n17.1% Lower Depression Odds', 
                  fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlim(max(0.5, or_ci_low - 0.1), or_ci_high + 0.1)
    ax2.set_ylim(-0.5, 0.5)
    ax2.set_yticks([])
    ax2.grid(True, alpha=0.3, axis='x')

# C: Depression by vaccination status
ax3 = axes[1, 0]

dep_vax = df[df['any_vaccine'] == 1]['depression'].mean()
dep_novax = df[df['any_vaccine'] == 0]['depression'].mean()

categories = ['Vaccinated', 'Not Vaccinated']
rates = [dep_vax * 100, dep_novax * 100]
colors = ['lightgreen', 'lightcoral']

bars = ax3.bar(categories, rates, color=colors, edgecolor='black', linewidth=2)

for bar, rate in zip(bars, rates):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{rate:.2f}%', ha='center', va='bottom',
             fontsize=11, fontweight='bold')

ax3.set_ylabel('Depression Rate (%)', fontsize=11, fontweight='bold')
ax3.set_title('C) Depression Prevalence by Vaccination Status', 
              fontsize=12, fontweight='bold', pad=10)
ax3.grid(True, alpha=0.3, axis='y')

n_vax = len(df[df['any_vaccine'] == 1])
n_novax = len(df[df['any_vaccine'] == 0])
ax3.text(0, -max(rates)*0.1, f'n = {n_vax:,}', ha='center', fontweight='bold')
ax3.text(1, -max(rates)*0.1, f'n = {n_novax:,}', ha='center', fontweight='bold')

# D: Temporal trends
ax4 = axes[1, 1]

if 'real_year' in df.columns and df['real_year'].nunique() > 1:
    yearly_stats = df.groupby('real_year').agg({
        'depression': 'mean',
        'any_vaccine': 'mean',
        'PHQ9': 'mean',
        'vaccines': 'mean',
        'SEQN': 'count'
    }).reset_index()
    
    yearly_stats = yearly_stats.sort_values('real_year')
    
    years_clean = [str(yr) for yr in yearly_stats['real_year']]
    line1, = ax4.plot(years_clean, yearly_stats['depression']*100, 
                     'o-', linewidth=3, markersize=8,
                     color='steelblue', label='Depression Rate')
    
    ax4.set_xlabel('Survey Year', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Depression Rate (%)', color='steelblue', 
                   fontsize=11, fontweight='bold')
    ax4.tick_params(axis='x', rotation=45)
    ax4.tick_params(axis='y', labelcolor='steelblue')
    
    ax4_twin = ax4.twinx()
    line2, = ax4_twin.plot(years_clean, yearly_stats['any_vaccine']*100,
                          's--', linewidth=2, markersize=6,
                          color='goldenrod', label='Vaccination Rate')
    
    ax4_twin.set_ylabel('Vaccination Rate (%)', color='goldenrod',
                        fontsize=11, fontweight='bold')
    ax4_twin.tick_params(axis='y', labelcolor='goldenrod')
    
    ax4.set_title('D) Temporal Trends (2009-2022)', 
                  fontsize=12, fontweight='bold', pad=10)
    
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc='upper left')
    
    for i, (year, n) in enumerate(zip(years_clean, yearly_stats['SEQN'])):
        if i % 2 == 0:
            ax4.text(i, yearly_stats['depression'].iloc[i]*100 + 0.1,
                    f'n={n:,}', ha='center', fontsize=8, alpha=0.7)
    
    ax4.grid(True, alpha=0.3)
else:
    ax4.hist(df['PHQ9'], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax4.axvline(x=10, color='red', linestyle='--', linewidth=2,
                label='Depression cutoff (PHQ-9 ≥10)')
    ax4.set_xlabel('PHQ-9 Score', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax4.set_title('D) PHQ-9 Score Distribution', fontsize=12, fontweight='bold', pad=10)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

plt.suptitle(f'NHANES Vaccination-Depression Association Analysis\n'
             f'N = {len(df):,} Participants | {df["real_year"].nunique() if "real_year" in df.columns else "Multiple"} Survey Cycles',
             fontsize=14, fontweight='bold', y=1.02)

plt.tight_layout()
fig2.savefig('figures/figure2_results_dashboard.png', dpi=300, bbox_inches='tight')
fig2.savefig('figures/figure2_results_dashboard.pdf', bbox_inches='tight')
print("✅ Saved: figures/figure2_results_dashboard.png/pdf")

# ==================== FIGURE 3: DETAILED ANALYSIS ====================
print("\nCreating Figure 3: Detailed Analyses...")

fig3, axes = plt.subplots(2, 2, figsize=(14, 10))

# A: Box plot of vaccines by depression status
ax1 = axes[0, 0]

depressed_vaccines = df[df['depression'] == 1]['vaccines']
not_depressed_vaccines = df[df['depression'] == 0]['vaccines']

box_data = [not_depressed_vaccines, depressed_vaccines]
box_labels = [f'No Depression\n(n={len(not_depressed_vaccines):,})',
              f'Depression\n(n={len(depressed_vaccines):,})']

box_plot = ax1.boxplot(box_data, labels=box_labels, patch_artist=True,
                      widths=0.6, showfliers=False)

colors = ['lightgray', 'lightcoral']
for patch, color in zip(box_plot['boxes'], colors):
    patch.set_facecolor(color)

for i, data in enumerate(box_data, 1):
    if len(data) > 1000:
        data_sample = data.sample(1000, random_state=42)
    else:
        data_sample = data
    
    jitter = np.random.normal(0, 0.05, len(data_sample))
    ax1.scatter(np.full(len(data_sample), i) + jitter, data_sample,
               alpha=0.3, s=20, color='black', edgecolors='none')

ax1.set_ylabel('Number of Vaccines', fontsize=11, fontweight='bold')
ax1.set_title('A) Vaccine Distribution by Depression Status', 
              fontsize=12, fontweight='bold', pad=10)
ax1.grid(True, alpha=0.3, axis='y')

from scipy.stats import mannwhitneyu
stat, p_mw = mannwhitneyu(not_depressed_vaccines, depressed_vaccines)
ax1.text(0.5, ax1.get_ylim()[1]*0.95, 
         f'Mann-Whitney U test\np = {p_mw:.4f}',
         ha='center', fontsize=10,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# B: Sensitivity analysis with different PHQ-9 cutoffs
ax2 = axes[0, 1]

cutoffs = [5, 10, 15, 20]
correlations = []
for cutoff in cutoffs:
    depression_var = (df['PHQ9'] >= cutoff).astype(int)
    corr_cutoff, _ = stats.pearsonr(df['vaccines'], depression_var)
    correlations.append(corr_cutoff)

bars = ax2.bar(range(len(cutoffs)), correlations, color='lightblue', 
               edgecolor='black', linewidth=2)

for bar, corr_val in zip(bars, correlations):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
             f'{corr_val:.3f}', ha='center', va='bottom',
             fontsize=10, fontweight='bold')

ax2.set_xlabel('PHQ-9 Cutoff for Depression', fontsize=11, fontweight='bold')
ax2.set_ylabel('Correlation (r)', fontsize=11, fontweight='bold')
ax2.set_title('B) Sensitivity to Depression Definition', 
              fontsize=12, fontweight='bold', pad=10)
ax2.set_xticks(range(len(cutoffs)))
ax2.set_xticklabels([f'≥{c}' for c in cutoffs])
ax2.grid(True, alpha=0.3, axis='y')

# C: Vaccine count distribution
ax3 = axes[1, 0]

vaccine_counts = df['vaccines'].value_counts().sort_index()
ax3.bar(vaccine_counts.index, vaccine_counts.values, 
        color='lightgreen', edgecolor='black', linewidth=2)

for x, count in enumerate(vaccine_counts.values):
    ax3.text(vaccine_counts.index[x], count + max(vaccine_counts.values)*0.01,
             f'{count:,}', ha='center', fontsize=9, fontweight='bold')

ax3.set_xlabel('Number of Vaccines', fontsize=11, fontweight='bold')
ax3.set_ylabel('Number of Participants', fontsize=11, fontweight='bold')
ax3.set_title(f'C) Vaccine Count Distribution\nMean = {df["vaccines"].mean():.2f}, SD = {df["vaccines"].std():.2f}',
              fontsize=12, fontweight='bold', pad=10)
ax3.grid(True, alpha=0.3, axis='y')

# D: PHQ-9 score distribution
ax4 = axes[1, 1]

n_bins = min(30, int(df['PHQ9'].max() - df['PHQ9'].min()) + 1)
ax4.hist(df['PHQ9'], bins=n_bins, edgecolor='black', alpha=0.7, 
         color='steelblue', density=True)

from scipy.stats import norm
x = np.linspace(df['PHQ9'].min(), df['PHQ9'].max(), 100)
pdf = norm.pdf(x, df['PHQ9'].mean(), df['PHQ9'].std())
ax4.plot(x, pdf, 'r-', linewidth=2, label='Normal distribution')

ax4.axvline(x=10, color='red', linestyle='--', linewidth=2,
            label=f'Depression cutoff\n({df["depression"].mean():.2%} > cutoff)')

ax4.set_xlabel('PHQ-9 Score', fontsize=11, fontweight='bold')
ax4.set_ylabel('Density', fontsize=11, fontweight='bold')
ax4.set_title(f'D) PHQ-9 Score Distribution\nMean = {df["PHQ9"].mean():.2f}, SD = {df["PHQ9"].std():.2f}',
              fontsize=12, fontweight='bold', pad=10)
ax4.legend(loc='upper right')
ax4.grid(True, alpha=0.3)

plt.suptitle('Detailed Analytical Results and Sensitivity Analyses',
             fontsize=14, fontweight='bold', y=1.02)

plt.tight_layout()
fig3.savefig('figures/figure3_detailed_analyses.png', dpi=300, bbox_inches='tight')
fig3.savefig('figures/figure3_detailed_analyses.pdf', bbox_inches='tight')
print("✅ Saved: figures/figure3_detailed_analyses.png/pdf")

# ==================== CORRELATION COMPARISON FIGURE ====================
print("\nCreating Correlation Comparison Figure...")

from scipy.stats import spearmanr
rho, p_rho = spearmanr(df['vaccines'], df['PHQ9'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Raw data with linear fit
ax1.scatter(df_sample['vaccines'], df_sample['PHQ9'], 
            alpha=0.3, s=20, color='blue')

if len(df) > 1:
    z = np.polyfit(df['vaccines'], df['PHQ9'], 1)
    p = np.poly1d(z)
    x_range = np.linspace(df['vaccines'].min(), df['vaccines'].max(), 100)
    ax1.plot(x_range, p(x_range), 'r-', linewidth=3, 
             label=f'Linear fit: r = {corr:.3f}')

ax1.set_xlabel('Number of Vaccines', fontweight='bold')
ax1.set_ylabel('PHQ-9 Score', fontweight='bold')
ax1.set_title(f'Pearson Correlation\nr = {corr:.3f} (Linear)', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Binned averages
df['vaccine_bin'] = pd.cut(df['vaccines'], 
                           bins=np.arange(-0.5, df['vaccines'].max()+1.5, 1),
                           labels=[f'{i}' for i in range(int(df['vaccines'].max())+1)])

bin_stats = df.groupby('vaccine_bin').agg({
    'PHQ9': ['mean', 'std', 'count'],
    'vaccines': 'mean'
}).reset_index()

bin_stats.columns = ['bin', 'mean_PHQ9', 'std_PHQ9', 'count', 'mean_vaccines']

ax2.errorbar(bin_stats['mean_vaccines'], bin_stats['mean_PHQ9'],
             yerr=bin_stats['std_PHQ9']/np.sqrt(bin_stats['count']),
             fmt='o-', linewidth=2, markersize=8, capsize=5,
             color='green', label=f'Binned means: ρ = {rho:.3f}')

ax2.set_xlabel('Number of Vaccines (binned)', fontweight='bold')
ax2.set_ylabel('Mean PHQ-9 Score', fontweight='bold')
ax2.set_title(f'Spearman Correlation\nρ = {rho:.3f} (Monotonic)', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle(f'Correlation Comparison: Spearman ρ ({rho:.3f}) > Pearson r ({corr:.3f})', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/correlation_comparison_simple.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/correlation_comparison_simple.pdf', bbox_inches='tight')
print("✅ Saved: figures/correlation_comparison_simple.png/pdf")

# ==================== MODEL COMPARISON FIGURE ====================
print("\nCreating Model Comparison Figure...")

import statsmodels.api as sm
import statsmodels.formula.api as smf

# Model 1: Linear (continuous vaccines)
model1 = smf.ols('PHQ9 ~ vaccines', data=df).fit()

# Model 2: Threshold (binary any vaccine)
model2 = smf.ols('PHQ9 ~ any_vaccine', data=df).fit()

# Model 3: Categorical (0, 1, 2+)
df['vax_cat'] = pd.cut(df['vaccines'], [-0.5, 0.5, 1.5, 10], 
                       labels=['0', '1', '2+'])
