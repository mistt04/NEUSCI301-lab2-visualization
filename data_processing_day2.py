import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. DATA INPUT
x_data = np.array([0, 1, 2, 3]) 
vm_data = np.array([27.96, 14.80, 8.43, 5.92])
step_labels = ['Step 1', 'Step 2', 'Step 3', 'Step 4']

rm_resistor = 22  
ra_resistor = 5   
color_main = '#aec7e8' 

# 2. CALCULATIONS
lambda_theory = np.sqrt(rm_resistor / ra_resistor)

def decay_func(x, v_max, l_const):
    return v_max * np.exp(-x / l_const)

params, _ = curve_fit(decay_func, x_data, vm_data, p0=[27.96, lambda_theory])
v_max_fit, lambda_fit = params

# CALCULATE RMSE AND R^2 FOR THE CURVE FIT
y_fit_points = decay_func(x_data, v_max_fit, lambda_fit)
rmse = np.sqrt(np.mean((vm_data - y_fit_points)**2))

ss_res = np.sum((vm_data - y_fit_points)**2)  
ss_tot = np.sum((vm_data - np.mean(vm_data))**2)  
r_squared = 1 - (ss_res / ss_tot)

x_smooth = np.linspace(0, 3, 100)
y_theory = decay_func(x_smooth, v_max_fit, lambda_theory)
y_smooth = decay_func(x_smooth, v_max_fit, lambda_fit)

# ---------------------------------------------------------
# FIGURE 2A: Bar Chart
plt.figure(figsize=(9, 6))
bars = plt.bar(step_labels, vm_data, color=color_main, edgecolor='black', alpha=0.9, width=0.6)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.2f} mV', 
             ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.title('Voltage Attenuation Across Experimental Steps', fontsize=16, pad=15)
plt.ylabel('Voltage Deflection ($V_m$) (mV)', fontsize=14)
plt.xlabel('Recording Location', fontsize=14)
plt.ylim(0, 35)

ax1 = plt.gca()
ax1.grid(False)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_color('black')
ax1.spines['bottom'].set_color('black')

plt.tight_layout()
plt.savefig('lab2_day2_steptax.png', dpi=300, bbox_inches='tight')
plt.show()

# ---------------------------------------------------------
# FIGURE 2B: Dot Plot 
plt.figure(figsize=(9, 6))

plt.scatter(x_data, vm_data, color=color_main, s=100, label='Measured $V_m$', 
            edgecolor='black', zorder=5, alpha=0.9)

plt.plot(x_smooth, y_theory, color='lightgray', linestyle=':', linewidth=2.5,
         label=f'Theoretical ($\lambda$ = {lambda_theory:.2f} nodes)', zorder=2)

# Formatted legend label including R^2 and RMSE
fit_label = f'Experimental Fit ($\lambda$ = {lambda_fit:.2f})\n$R^2$ = {r_squared:.3f}, RMSE = {rmse:.2f}'

plt.plot(x_smooth, y_smooth, color=color_main, linestyle='--', linewidth=2,
         label=fit_label, alpha=0.9, zorder=3)

plt.title('Spatial Voltage Attenuation (Length Constant $\lambda$)', fontsize=16, pad=15)
plt.xlabel('Distance (Nodes)', fontsize=14)
plt.ylabel('Voltage Deflection ($V_m$) (mV)', fontsize=14)
plt.legend(fontsize=13, frameon=True, edgecolor='black', framealpha=1.0)

ax2 = plt.gca()
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_color('black')
ax2.spines['bottom'].set_color('black')

plt.tight_layout()
plt.savefig('lab2_day2_lambda_stats.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Theoretical Lambda: {lambda_theory:.2f} nodes")
print(f"Your calculated Experimental Lambda is: {lambda_fit:.2f} nodes")
print(f"Curve Fit R-squared: {r_squared:.4f}")
print(f"Curve Fit RMSE: {rmse:.4f}")