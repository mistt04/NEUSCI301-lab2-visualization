import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from scipy.stats import linregress, ttest_rel

# 1. Load the data
column_names = ['Max_mV', 'Min_mV', 'Max_nA', 'Min_nA', 'Page Number']
df = pd.read_csv('lab_2_day_1.csv', skiprows=3, names=column_names, usecols=[0,1,2,3,4])

# 2. Define the function to get the actual step value (Max vs Min magnitude)
def get_step_value(row, max_col, min_col):
    if abs(row[min_col]) > abs(row[max_col]):
        return row[min_col]
    else:
        return row[max_col]

# 3. Calculate the Raw values 
df['Raw Current (nA)'] = df.apply(lambda row: get_step_value(row, 'Max_nA', 'Min_nA'), axis=1)
df['Raw Voltage (mV)'] = df.apply(lambda row: get_step_value(row, 'Max_mV', 'Min_mV'), axis=1)

# 4. Split the data into three setups based on Page Number
df_10M_10nF = df[(df['Page Number'] >= 2) & (df['Page Number'] <= 8)].copy()
df_5M_10nF  = df[(df['Page Number'] >= 9) & (df['Page Number'] <= 15)].copy()
df_10M_1nF  = df[(df['Page Number'] >= 16) & (df['Page Number'] <= 22)].copy()

# 5. Define a function to correct the baselines
def apply_baseline_correction(subset_df, zero_page_num):
    zero_row = subset_df[subset_df['Page Number'] == zero_page_num].iloc[0]
    base_I = zero_row['Raw Current (nA)']
    base_V = zero_row['Raw Voltage (mV)']
    
    subset_df['Corrected Current (nA)'] = subset_df['Raw Current (nA)'] - base_I
    subset_df['Corrected Voltage (mV)'] = subset_df['Raw Voltage (mV)'] - base_V
    return subset_df

# Apply the correction using the middle page of each block (the 0 nA step)
df_10M_10nF = apply_baseline_correction(df_10M_10nF, zero_page_num=5)
df_5M_10nF  = apply_baseline_correction(df_5M_10nF, zero_page_num=12)
df_10M_1nF  = apply_baseline_correction(df_10M_1nF, zero_page_num=19)

# ---------------------------------------------------------
# FIGURE 1A: Plot the Summarized Data (I-V Curves)
plt.figure(figsize=(9, 6))

def plot_iv_curve(subset_df, label_name, color_choice):
    x = subset_df['Corrected Current (nA)']
    y = subset_df['Corrected Voltage (mV)']
    
    # Plot the scatter points 
    plt.scatter(x, y, color=color_choice, s=60, zorder=5, edgecolor='black', linewidth=0.5, alpha=0.9)
    
    # Calculate Linear Regression with scipy to get R^2 and p-value
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    r_squared = r_value**2
    
    # Update legend label to include stats
    stat_label = f'{label_name} (Slope={slope:.2f} MΩ, $R^2$={r_squared:.3f}, p={p_value:.1e})'
    
    plt.plot(x, slope*x + intercept, color=color_choice, linestyle='--', 
             label=stat_label, linewidth=2, alpha=0.9)

# Plot all three setups hex codes
plot_iv_curve(df_10M_10nF, '10 MΩ, 10 nF', '#aec7e8')  
plot_iv_curve(df_5M_10nF,  '5 MΩ, 10 nF',  '#ff9896')  
plot_iv_curve(df_10M_1nF,  '10 MΩ, 1 nF',  '#98df8a')  

# Formatting the graph 
plt.axhline(0, color='black', linewidth=1, zorder=1)
plt.axvline(0, color='black', linewidth=1, zorder=1)
plt.title('Current vs. Voltage (I-V) Relationship', fontsize=16, pad=15)
plt.xlabel('Injected Current (nA)', fontsize=14)
plt.ylabel('Voltage Deflection (mV)', fontsize=14)
plt.legend(fontsize=13, frameon=True, edgecolor='black', framealpha=1.0, loc='lower right')
plt.grid(False)

ax1 = plt.gca()
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_color('black')
ax1.spines['bottom'].set_color('black')

plt.tight_layout()
plt.savefig('lab2_day1_line_stats.png', dpi=300, bbox_inches='tight')
plt.show()

# ---------------------------------------------------------
# FIGURE 1B/1C: Plotting tau graphs with T-TEST
observed_tau = np.array([111.0, 58.0, 17.0])
expected_tau = np.array([100.0, 50.0, 10.0]) 

# Run Paired t-test
t_stat, p_val_tau = ttest_rel(observed_tau, expected_tau)

conditions = ['10 MΩ\n10 nF', '5 MΩ\n10 nF', '10 MΩ\n1 nF']
colors = ['#aec7e8', '#ff9896', '#98df8a']

x = np.arange(len(conditions)) 
width = 0.35                    
fig, ax2 = plt.subplots(figsize=(9, 6))

bars_exp = ax2.bar(x - width/2, expected_tau, width, color='#e0e0e0', edgecolor='black', alpha=0.9)
bars_obs = ax2.bar(x + width/2, observed_tau, width, color=colors, edgecolor='black', alpha=0.9)

def add_labels(bars):
    for bar in bars:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 2, f'{yval} ms', 
                ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333333')

add_labels(bars_exp)
add_labels(bars_obs)

ax2.set_title('Expected vs. Observed Time Constant ($\\tau$)', fontsize=16, pad=15)
ax2.set_ylabel('Time Constant (ms)', fontsize=14)
ax2.set_xlabel('Circuit Parameters', fontsize=14)
ax2.set_xticks(x)
ax2.set_xticklabels(conditions, fontsize=12)

exp_patch = Patch(facecolor='#e0e0e0', edgecolor='black', alpha=0.9)
obs_patches = tuple(Patch(facecolor=c, edgecolor='black', alpha=0.9) for c in colors)

ax2.legend([exp_patch, obs_patches], ['Expected (Theoretical)', 'Observed (Experimental)'],
    handler_map={tuple: HandlerTuple(ndivide=None)},
    fontsize=12, loc='upper right', frameon=True, edgecolor='black', framealpha=1.0)

# T-test stats box 
stats_text = f"Paired t-test Results:\n$t$-statistic: {t_stat:.2f}\n$p$-value: {p_val_tau:.3f}"
ax2.text(0.98, 0.84, stats_text, transform=ax2.transAxes, fontsize=12,
         verticalalignment='top', horizontalalignment='right', 
         bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', alpha=0.9))

ax2.set_ylim(0, np.max(observed_tau) * 1.25)
ax2.grid(False)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_color('black')
ax2.spines['bottom'].set_color('black')

plt.tight_layout()
plt.savefig('lab2_day1_taubars_stats.png', dpi=300, bbox_inches='tight')
plt.show()