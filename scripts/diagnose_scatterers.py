"""
診斷程式：分析為什麼看不到3000顆散射體
"""

import cupy as cp
import numpy as np
import matplotlib.pyplot as plt

num_scatterers = 3000
y_size = 5
sigma_y = 0.3
fx = 10e6
c = 1540
fractional_bandwidth = 0.2

np.random.seed(42)
y_scatter_cpu = y_size * np.random.rand(num_scatterers) - y_size/2
y_scatter = cp.asarray(y_scatter_cpu)

print("=" * 60)
print("診斷報告：3000顆散射體可見性分析")
print("=" * 60)

print(f"\n1. Elevation過濾效果 (sigma_y = {sigma_y} mm)")
print("-" * 60)
elev_weight = cp.exp(-(y_scatter**2) / (2 * sigma_y**2))
elev_weight_cpu = cp.asnumpy(elev_weight)

thresholds = [0.01, 0.05, 0.1, 0.2, 0.5]
print(f"y範圍: [{y_scatter_cpu.min():.2f}, {y_scatter_cpu.max():.2f}] mm\n")

for thresh in thresholds:
    count = np.sum(elev_weight_cpu > thresh)
    percentage = (count / num_scatterers) * 100
    print(f"權重 > {thresh:4.2f}: {count:4d} 顆 ({percentage:5.1f}%)")

effective_range = 3 * sigma_y
theoretical_visible = (2 * effective_range / y_size) * 100
print(f"\n理論有效範圍 (±3σ): ±{effective_range:.2f} mm")
print(f"理論可見比例: {theoretical_visible:.1f}%")
print(f"理論可見數量: {int(num_scatterers * theoretical_visible / 100)} 顆")

print(f"\n\n2. 時間包絡效果")
print("-" * 60)
bandwidth = fx * fractional_bandwidth
sigma_t = 1 / (2 * np.pi * bandwidth)
print(f"頻寬: {bandwidth/1e6:.2f} MHz")
print(f"時間sigma (σ_t): {sigma_t*1e9:.1f} ns")
print(f"3σ時間窗: ±{3*sigma_t*1e6:.3f} μs")

x_size = 20
typical_time_spread = x_size * 1e-3 / c * 1e6
print(f"\n橫向20mm的時間延遲: {typical_time_spread:.2f} μs")
print(f"時間窗/延遲比: {3*sigma_t*1e6 / typical_time_spread * 100:.2f}%")
print(f"WARNING: 時間窗遠小於散射體時間分布")

print(f"\n\n3. 動態範圍分析")
print("-" * 60)

scatterer_real = np.random.randn(num_scatterers)
scatterer_imag = np.random.randn(num_scatterers)
rayleigh_amplitude = np.sqrt(scatterer_real**2 + scatterer_imag**2)
scale_factor = 1.15
amplitudes = rayleigh_amplitude * scale_factor

weighted_amplitudes = amplitudes * elev_weight_cpu

amp_db = 20 * np.log10(weighted_amplitudes + 1e-10)
amp_db_normalized = amp_db - amp_db.max()

visible_after_30db = np.sum(amp_db_normalized > -30)
print(f"最大振幅: {weighted_amplitudes.max():.3f}")
print(f"最小振幅: {weighted_amplitudes.min():.3f}")
print(f"振幅範圍: {20*np.log10(weighted_amplitudes.max()/weighted_amplitudes.min()):.1f} dB")
print(f"\n-30dB截斷後可見散射體: {visible_after_30db} 顆 ({visible_after_30db/num_scatterers*100:.1f}%)")

print(f"\n\n4. 綜合效應估計")
print("-" * 60)
combined_visible = np.sum((elev_weight_cpu > 0.05) & (amp_db_normalized > -30))
print(f"同時滿足條件的散射體數量:")
print(f"  - elevation權重 > 0.05")
print(f"  - 振幅 > -30dB")
print(f"結果: {combined_visible} 顆 ({combined_visible/num_scatterers*100:.1f}%)")

print(f"\n\n5. 解決方案建議")
print("=" * 60)
print(f"\n方案A：增加 sigma_y")
print("-" * 40)
for new_sigma_y in [0.5, 1.0, 1.5, 2.0]:
    new_elev_weight = np.exp(-(y_scatter_cpu**2) / (2 * new_sigma_y**2))
    visible = np.sum(new_elev_weight > 0.05)
    print(f"sigma_y = {new_sigma_y:.1f} mm → {visible} 顆可見 ({visible/num_scatterers*100:.1f}%)")

print(f"\n方案B：調整動態範圍截斷")
print("-" * 40)
for db_thresh in [-40, -50, -60]:
    visible = np.sum(amp_db_normalized > db_thresh)
    print(f"截斷閾值 = {db_thresh} dB → {visible} 顆可見 ({visible/num_scatterers*100:.1f}%)")

print(f"\n方案C：移除時間高斯包絡")
print("-" * 40)
print("將第244行的 gaussian_envelope 移除或設為1")
print("這會讓所有散射體都有相同的時間響應")

print(f"\n\n建議優先方案：")
print("1. 增加 sigma_y 至 1.5-2.0 mm")
print("2. 將 -30dB 截斷改為 -50dB")
print("3. 移除或放寬時間高斯包絡")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].hist(y_scatter_cpu, bins=50, alpha=0.7, edgecolor='black')
axes[0, 0].axvline(-effective_range, color='r', linestyle='--', label=f'±3σ = ±{effective_range:.2f}mm')
axes[0, 0].axvline(effective_range, color='r', linestyle='--')
axes[0, 0].set_xlabel('y position (mm)')
axes[0, 0].set_ylabel('Count')
axes[0, 0].set_title('Elevation分布')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].hist(elev_weight_cpu, bins=50, alpha=0.7, edgecolor='black')
axes[0, 1].axvline(0.05, color='r', linestyle='--', label='閾值 = 0.05')
axes[0, 1].set_xlabel('Elevation weight')
axes[0, 1].set_ylabel('Count')
axes[0, 1].set_title('Elevation權重分布')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].hist(weighted_amplitudes, bins=50, alpha=0.7, edgecolor='black')
axes[1, 0].set_xlabel('Weighted amplitude')
axes[1, 0].set_ylabel('Count')
axes[1, 0].set_title('加權振幅分布')
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].hist(amp_db_normalized, bins=50, alpha=0.7, edgecolor='black')
axes[1, 1].axvline(-30, color='r', linestyle='--', label='-30dB截斷')
axes[1, 1].set_xlabel('Amplitude (dB)')
axes[1, 1].set_ylabel('Count')
axes[1, 1].set_title('振幅dB分布')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/r13k47025/hcy_research/speckle_tracking/scripts/scatterer_diagnostic.png', dpi=150, bbox_inches='tight')
print(f"\n診斷圖已保存至: scatterer_diagnostic.png")

plt.close()

print("\n影響分析完成！")
