#!/usr/bin/env python3
"""
Vibration Analysis + ISO10816-3 + Random Forest + Linear Regression
"""

import re
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

G_TO_MS2 = 9.80665


def categorize_equipment(filename):
    """แยกประเภทอุปกรณ์จากชื่อไฟล์"""
    if 'A_CH' in filename:
        return 'A_CH'
    elif 'Cooling Pump' in filename:
        return 'Cooling Pump'
    elif 'Jockey pump' in filename:
        return 'Jockey Pump'
    else:
        return 'Other'


# -----------------------------
# Parse TXT
# -----------------------------
def parse_floats_from_text(text):
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    return [float(x) for x in nums]


def parse_txt_file(path: Path):
    text = path.read_text(encoding='utf-8', errors='ignore')

    date_match = re.search(
        r"Date/Time:\s*([0-9]{1,2}-[A-Za-z]{3}-[0-9]{2,4}\s+[0-9:]{8})", text
    )
    date = None
    if date_match:
        s = date_match.group(1)
        for fmt in ["%d-%b-%y %H:%M:%S", "%d-%b-%Y %H:%M:%S"]:
            try:
                date = datetime.strptime(s, fmt)
                break
            except:
                pass

    times_list, amps_list = [], []

    for line in text.splitlines():
        if re.match(r"^\s*[-+]?\d", line):
            nums = parse_floats_from_text(line)
            for i in range(0, len(nums) - 1, 2):
                times_list.append(nums[i])
                amps_list.append(nums[i + 1])

    if not times_list:
        return None

    times = np.array(times_list) / 1000.0
    amps = np.array(amps_list)

    order = np.argsort(times)

    return {
        'path': str(path),
        'date': date,
        'time_s': times[order],
        'accel_g': amps[order]
    }


# -----------------------------
# Compute Velocity
# -----------------------------
def compute_velocity_and_metrics(parsed):
    t = parsed['time_s']
    a = parsed['accel_g'] * G_TO_MS2
    a = a - np.mean(a)

    if len(t) < 2:
        v = np.zeros_like(t)
    else:
        dt = np.diff(t)
        areas = (a[:-1] + a[1:]) / 2 * dt
        v = np.concatenate(([0.0], np.cumsum(areas)))

    return {
        'v_time': v,
        'v_rms_m_s': np.sqrt(np.mean(v**2)),
        'v_peak_m_s': np.max(np.abs(v))
    }


# -----------------------------
# ISO Classification
# -----------------------------
def iso_classify(rms):
    if rms <= 1.8:
        return 'Good'
    elif rms <= 4.5:
        return 'Satisfactory'
    elif rms <= 7.1:
        return 'Unsatisfactory'
    else:
        return 'Unacceptable'


# -----------------------------
# Plots
# -----------------------------
def plot_time_series(parsed, metrics, outpath):
    t = parsed['time_s']
    a = parsed['accel_g']
    v = metrics['v_time'] * 1000

    fig, ax1 = plt.subplots(figsize=(10, 4))

    ax1.plot(t, a)
    ax1.set_ylabel("Acceleration (g)")
    ax1.set_xlabel("Time (s)")

    ax2 = ax1.twinx()
    ax2.plot(t, v, alpha=0.7)
    ax2.set_ylabel("Velocity (mm/s)")

    plt.title(Path(parsed['path']).name)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def trend_plot(df, outpath):
    df = df.sort_values('date')

    plt.figure(figsize=(8, 4))
    plt.plot(df['date'], df['v_rms_mm_s'], marker='o')
    plt.xlabel("Date")
    plt.ylabel("RMS Velocity (mm/s)")
    plt.title("Trend")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def bar_plot(df, outpath):
    x = df['file']
    y = df['v_rms_mm_s']

    plt.figure(figsize=(10, 5))
    plt.bar(x, y)

    for i, v in enumerate(y):
        plt.text(i, v + 0.1, f"{v:.2f}", ha='center')

    plt.xticks(rotation=45)
    plt.ylabel("RMS Velocity (mm/s)")
    plt.title("ISO Bar Chart")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


# -----------------------------
# Random Forest
# -----------------------------
def train_random_forest(df, outdir):
    df = df.dropna()

    X = df[['v_rms_mm_s', 'v_peak_mm_s']]
    le = LabelEncoder()
    y = le.fit_transform(df['classification'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== Random Forest ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return model


# -----------------------------
# Linear Regression (NEW)
# -----------------------------
def train_linear_regression(df, outdir):
    df = df.dropna()

    # ใช้ peak → ทำนาย RMS
    X = df[['v_peak_mm_s']]
    y = df['v_rms_mm_s']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== Linear Regression ===")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"R²: {r2_score(y_test, y_pred):.4f}")
    print(f"Coefficient: {model.coef_[0]:.4f}")
    print(f"Intercept: {model.intercept_:.4f}")

    # Predict ทั้ง dataset
    df['rms_predicted'] = model.predict(X.values)

    # classify จากค่าที่พยากรณ์
    df['predicted_class'] = df['rms_predicted'].apply(iso_classify)

    df.to_csv(outdir / "linear_regression_predictions.csv", index=False)

    # Plot scatter plot with regression line
    plot_linear_regression_scatter(df, model, outdir / "linear_regression_scatter.png")

    return model


def plot_linear_regression_scatter(df, model, outpath):
    plt.figure(figsize=(10, 6))

    # Scatter plot of actual vs predicted
    plt.scatter(df['v_peak_mm_s'], df['v_rms_mm_s'], alpha=0.7, color='blue', label='Actual Data')

    # Regression line
    x_range = np.linspace(df['v_peak_mm_s'].min(), df['v_peak_mm_s'].max(), 100).reshape(-1, 1)
    y_pred_line = model.predict(x_range)
    plt.plot(x_range, y_pred_line, color='red', linewidth=2, label=f'Regression Line\nRMS = {model.coef_[0]:.4f}×Peak + {model.intercept_:.2f}')

    # Predicted points
    plt.scatter(df['v_peak_mm_s'], df['rms_predicted'], alpha=0.7, color='orange', marker='x', label='Predictions')

    plt.xlabel('Peak Velocity (mm/s)')
    plt.ylabel('RMS Velocity (mm/s)')
    plt.title('Linear Regression: Peak Velocity → RMS Velocity\n' +
             f'R² = {r2_score(df["v_rms_mm_s"], df["rms_predicted"]):.4f}, ' +
             f'MAE = {mean_absolute_error(df["v_rms_mm_s"], df["rms_predicted"]):.2f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_equipment_trends(df, outdir):
    """สร้างกราฟ trend แยกตามอุปกรณ์"""
    equipment_types = df['equipment'].unique()

    fig, axes = plt.subplots(len(equipment_types), 1, figsize=(12, 4*len(equipment_types)))
    if len(equipment_types) == 1:
        axes = [axes]

    for i, equipment in enumerate(equipment_types):
        equip_df = df[df['equipment'] == equipment].copy()
        equip_df = equip_df.sort_values('date')

        axes[i].plot(equip_df['date'], equip_df['v_rms_mm_s'], marker='o', linewidth=2, label='RMS Velocity')
        axes[i].axhline(y=1.8, color='g', linestyle='--', alpha=0.7, label='Good (1.8)')
        axes[i].axhline(y=4.5, color='y', linestyle='--', alpha=0.7, label='Satisfactory (4.5)')
        axes[i].axhline(y=7.1, color='r', linestyle='--', alpha=0.7, label='Unsatisfactory (7.1)')

        axes[i].set_title(f'{equipment} - RMS Velocity Trend')
        axes[i].set_xlabel('Date')
        axes[i].set_ylabel('RMS Velocity (mm/s)')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        axes[i].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(outdir / "equipment_trends.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_equipment_scatter(df, outdir):
    """สร้าง scatter plot แยกตามอุปกรณ์"""
    equipment_types = df['equipment'].unique()

    fig, axes = plt.subplots(1, len(equipment_types), figsize=(6*len(equipment_types), 5))

    if len(equipment_types) == 1:
        axes = [axes]

    colors = ['blue', 'red', 'green', 'orange']

    for i, equipment in enumerate(equipment_types):
        equip_df = df[df['equipment'] == equipment]

        axes[i].scatter(equip_df['v_peak_mm_s'], equip_df['v_rms_mm_s'],
                       alpha=0.7, color=colors[i % len(colors)], s=50, label=equipment)

        # Fit linear regression for this equipment (if enough data)
        if len(equip_df) > 1:
            try:
                X_equip = equip_df[['v_peak_mm_s']].values
                y_equip = equip_df['v_rms_mm_s'].values
                model_temp = LinearRegression().fit(X_equip, y_equip)

                x_range = np.linspace(equip_df['v_peak_mm_s'].min(), equip_df['v_peak_mm_s'].max(), 50).reshape(-1, 1)
                y_pred = model_temp.predict(x_range)
                axes[i].plot(x_range.flatten(), y_pred, color=colors[i % len(colors)], linewidth=2,
                           label=f'R² = {r2_score(y_equip, model_temp.predict(X_equip)):.4f}')
            except:
                pass  # Skip if regression fails

        axes[i].set_xlabel('Peak Velocity (mm/s)')
        axes[i].set_ylabel('RMS Velocity (mm/s)')
        axes[i].set_title(f'{equipment} Scatter Plot')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outdir / "equipment_scatter.png", dpi=300, bbox_inches='tight')
    plt.close()


def train_linear_regression_equipment(df, equipment_name, outdir):
    """Train linear regression สำหรับอุปกรณ์แต่ละประเภท"""
    df = df.dropna()

    if len(df) < 2:
        print(f"ข้อมูลของ {equipment_name} ไม่เพียงพอสำหรับการ train")
        return None

    X = df[['v_peak_mm_s']]
    y = df['v_rms_mm_s']

    # ถ้าข้อมูลน้อย ให้ train ด้วยข้อมูลทั้งหมดและใช้ cross-validation
    if len(df) <= 3:
        # ใช้ leave-one-out cross validation
        from sklearn.model_selection import LeaveOneOut
        loo = LeaveOneOut()

        mae_scores = []
        r2_scores = []

        for train_idx, test_idx in loo.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model_temp = LinearRegression()
            model_temp.fit(X_train, y_train)
            y_pred = model_temp.predict(X_test)

            mae_scores.append(mean_absolute_error(y_test, y_pred))
            r2_scores.append(r2_score(y_test, y_pred))

        # Train final model with all data
        model = LinearRegression()
        model.fit(X, y)

        print(f"Linear Regression for {equipment_name} (LOOCV):")
        print(f"  MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
        print(f"  R²: {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
        print(f"  Coefficient: {model.coef_[0]:.4f}")
        print(f"  Intercept: {model.intercept_:.4f}")

    else:
        # ใช้ train/test split ปกติ
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        print(f"Linear Regression for {equipment_name}:")
        print(f"  MAE: {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"  R²: {r2_score(y_test, y_pred):.4f}")
        print(f"  Coefficient: {model.coef_[0]:.4f}")
        print(f"  Intercept: {model.intercept_:.4f}")

    # Predict all data
    df['rms_predicted'] = model.predict(X.values)
    df['predicted_class'] = df['rms_predicted'].apply(iso_classify)

    df.to_csv(outdir / f"{equipment_name.replace(' ', '_')}_linear_regression.csv", index=False)

    return model


# -----------------------------
# MAIN
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', default='.')
    parser.add_argument('--output_dir', default='./output')
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(exist_ok=True)

    records = []

    for f in Path(args.input_dir).glob('*.txt'):
        parsed = parse_txt_file(f)
        if not parsed:
            continue

        metrics = compute_velocity_and_metrics(parsed)

        v_rms = metrics['v_rms_m_s'] * 1000
        v_peak = metrics['v_peak_m_s'] * 1000

        cls = iso_classify(v_rms)

        plot_time_series(parsed, metrics, outdir / f"{f.stem}_ts.png")

        records.append({
            'file': f.name,
            'equipment': categorize_equipment(f.name),
            'date': parsed['date'],
            'v_rms_mm_s': v_rms,
            'v_peak_mm_s': v_peak,
            'classification': cls
        })

    df = pd.DataFrame(records)

    if 'date' in df:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    df.to_csv(outdir / "summary.csv", index=False)

    # สร้างกราฟรวม
    trend_plot(df, outdir / "trend.png")
    bar_plot(df, outdir / "bar_chart.png")

    # สร้างกราฟแยกตามอุปกรณ์
    plot_equipment_trends(df, outdir)
    plot_equipment_scatter(df, outdir)

    # ML แยกตามอุปกรณ์
    for equipment in df['equipment'].unique():
        if equipment != 'Other':
            equip_df = df[df['equipment'] == equipment].copy()
            if len(equip_df) > 1:  # ต้องมีข้อมูลอย่างน้อย 2 จุด
                print(f"\n=== {equipment} ===")
                train_linear_regression_equipment(equip_df, equipment, outdir)

    # ML รวม
    train_random_forest(df, outdir)
    train_linear_regression(df, outdir)

    print("✅ Done")


if __name__ == "__main__":
    main()