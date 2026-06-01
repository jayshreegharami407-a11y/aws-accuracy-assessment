from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs("static", exist_ok=True)
os.makedirs("uploads", exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    file = request.files["file"]

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    aws = pd.read_excel(
        filepath,
        sheet_name=0
    )

    manual = pd.read_excel(
        filepath,
        sheet_name=1
    )

    # Remove serial number column if present
    if len(aws.columns) > 6:
        aws = aws.iloc[:, 1:]

    if len(manual.columns) > 6:
        manual = manual.iloc[:, 1:]

    cols = [
        "date",
        "time",
        "rainfall",
        "temperature",
        "rh",
        "mslp"
    ]

    aws.columns = cols
    manual.columns = cols

    # ---------- DATETIME ----------

    aws["time"] = (
        pd.to_numeric(
            aws["time"],
            errors="coerce"
        )
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(2)
        + ":00"
    )

    manual["time"] = (
        pd.to_numeric(
            manual["time"],
            errors="coerce"
        )
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(2)
        + ":00"
    )

    aws["datetime"] = pd.to_datetime(
        aws["date"].astype(str)
        + " "
        + aws["time"],
        format="%d/%m/%y %H:%M",
        errors="coerce"
    )

    manual["datetime"] = pd.to_datetime(
        manual["date"].astype(str)
        + " "
        + manual["time"],
        format="%d/%m/%y %H:%M",
        errors="coerce"
    )

    aws = aws.dropna(subset=["datetime"])
    manual = manual.dropna(subset=["datetime"])

    compare = aws.merge(
        manual,
        on="datetime",
        suffixes=("_aws", "_manual")
    )

    parameters = [
        "rainfall",
        "temperature",
        "rh",
        "mslp"
    ]

    html = ""

    for p in parameters:

        aws_val = compare[f"{p}_aws"]
        manual_val = compare[f"{p}_manual"]

        error = aws_val - manual_val

        mae = mean_absolute_error(
            manual_val,
            aws_val
        )

        rmse = np.sqrt(
            mean_squared_error(
                manual_val,
                aws_val
            )
        )

        r2 = r2_score(
            manual_val,
            aws_val
        )

        error_percent = (
            np.mean(
                np.abs(error)
                /
                manual_val.replace(
                    0,
                    np.nan
                )
            )
            * 100
        )

        mean_line = (
            aws_val +
            manual_val
        ) / 2

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(18, 10),
            sharex=True
        )

        # -------- TOP GRAPH --------

        axes[0].plot(
            compare["datetime"],
            aws_val,
            marker="o",
            linewidth=2.5,
            markersize=4,
            label="AWS"
        )

        axes[0].plot(
            compare["datetime"],
            manual_val,
            marker="s",
            linewidth=2.5,
            markersize=4,
            label="Manual"
        )

        axes[0].plot(
            compare["datetime"],
            mean_line,
            linestyle="--",
            linewidth=3,
            label="Mean"
        )

        axes[0].set_title(
            f"{p.upper()} Comparison",
            fontsize=16,
            fontweight="bold"
        )

        axes[0].set_ylabel(
            p.upper()
        )

        axes[0].grid(alpha=0.3)

        axes[0].legend()

        stats_text = (
            f"R² = {r2:.3f}\n"
            f"MAE = {mae:.2f}\n"
            f"RMSE = {rmse:.2f}\n"
            f"Error % = {error_percent:.2f}%"
        )

        axes[0].text(
            0.02,
            0.95,
            stats_text,
            transform=axes[0].transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="black"
            )
        )

        # -------- ERROR GRAPH --------

        axes[1].plot(
            compare["datetime"],
            error,
            linewidth=2,
            label="Error"
        )

        axes[1].axhline(
            0,
            linestyle="--",
            linewidth=2
        )

        axes[1].set_title(
            "Difference (AWS − Manual)",
            fontsize=14,
            fontweight="bold"
        )

        axes[1].set_ylabel("Error")

        axes[1].grid(alpha=0.3)

        axes[1].legend()

        plt.xticks(rotation=45)

        plt.tight_layout()

        graph = f"static/{p}.png"

        plt.savefig(
            graph,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        html += f"""
<div class="graph-card">
<h2>{p.upper()}</h2>
<img src="/{graph}?v={np.random.randint(100000)}">
</div>
"""

    return render_template(
        "dashboard.html",
        graphs=html
    )


if __name__ == "__main__":
    app.run(debug=True)