# analysis.py
# Author / Contact (comment): 22f2001391@ds.study.iitm.ac.in
#
# Marimo-style interactive analysis script
# - Designed for VS Code Interactive / Jupyter environments
# - Uses ipywidgets slider and dynamic Markdown updates
# - Cells are separated with "# %%" markers so they can be executed independently

# %%
# Cell 1: Imports and synthetic dataset creation
# Data flow note:
#   - This cell creates `raw_df` which is the canonical source of truth for the rest of the notebook.
#   - Downstream cells read `raw_df` and produce derived variables such as `processed_df`.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, clear_output
import ipywidgets as widgets
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

# Ensure plots render inline if in a notebook environment
%matplotlib inline

# Create a reproducible synthetic dataset
rng = np.random.default_rng(seed=42)
n_default = 200
x = rng.normal(loc=50, scale=10, size=n_default)     # independent variable
# underlying linear relationship with moderate noise
y = 0.8 * x + rng.normal(loc=0.0, scale=8.0, size=n_default)

raw_df = pd.DataFrame({"x": x, "y": y})
display(Markdown("**Cell 1:** synthetic dataset `raw_df` created ({} rows).".format(len(raw_df))))
display(raw_df.head())

# %%
# Cell 2: Processing function with dependency on a slider parameter
# Data flow note:
#   - This cell depends on `raw_df` from Cell 1.
#   - It defines `process_data(noise_scale)` that returns `processed_df`.
#   - `processed_df` is used by visualization and summary cells.
def process_data(additional_noise: float = 0.0, subset_fraction: float = 1.0):
    """
    Derive a new dataset from raw_df by adding gaussian noise and optionally subsampling.
    Returns a new DataFrame `processed_df`.
    """
    # Make a copy so we don't modify raw_df in place
    df = raw_df.copy()

    # Add controllable noise to y (simulates measurement or modeling perturbation)
    extra_noise = rng.normal(loc=0.0, scale=additional_noise, size=len(df))
    df["y_noisy"] = df["y"] + extra_noise

    # Optionally subsample the data
    if subset_fraction < 1.0:
        df = df.sample(frac=subset_fraction, random_state=1).reset_index(drop=True)

    # Add a simple linear fit using the noisy observations
    model = LinearRegression()
    X = df[["x"]].values
    model.fit(X, df["y_noisy"].values)
    df["y_pred"] = model.predict(X)

    # Compute correlation as a derived statistic
    corr_coef, pval = pearsonr(df["x"], df["y_noisy"])
    metadata = {"pearson_r": corr_coef, "pearson_p": pval, "slope": float(model.coef_[0]), "intercept": float(model.intercept_)}

    return df, metadata

# Example call (non-interactive): produce a default processed dataset
processed_df, processed_meta = process_data(additional_noise=0.0, subset_fraction=1.0)
display(Markdown("**Cell 2:** `process_data` defined. Example `processed_df` has {} rows.".format(len(processed_df))))
display(processed_df.head())

# %%
# Cell 3: Interactive slider widget + dynamic markdown + plotting
# Data flow note:
#   - This cell consumes the `process_data` function defined in Cell 2.
#   - It exposes an interactive UI so users can change `additional_noise` and `subset_fraction`.
#   - When the widget state changes, it regenerates `processed_df` and updates markdown & plot.
# Objective:
#   - Demonstrate relationship between x and y as noise/subsampling varies.
#   - Show dynamic markdown summarizing correlation and fitted slope.

# Create widgets
noise_slider = widgets.FloatSlider(value=0.0, min=0.0, max=20.0, step=0.5, description='Noise σ:')
subset_slider = widgets.FloatSlider(value=1.0, min=0.1, max=1.0, step=0.1, description='Subset frac:')

# Container to hold UI elements
ui = widgets.VBox([noise_slider, subset_slider])

# Output area for dynamic markdown and plot
out = widgets.Output()

def update_visualization(change=None):
    # This function runs whenever the widget values change
    with out:
        clear_output(wait=True)  # reduce flicker in interactive environments
        # 1) Recompute processed data based on widget state
        add_noise = float(noise_slider.value)
        fraction = float(subset_slider.value)
        df_proc, meta = process_data(additional_noise=add_noise, subset_fraction=fraction)

        # 2) Dynamic markdown: report correlation and fit
        md = f"""
### Live summary
- **Rows shown:** {len(df_proc)}
- **Added noise (σ):** {add_noise:.2f}
- **Subset fraction:** {fraction:.2f}
- **Pearson correlation (r):** {meta['pearson_r']:.3f} (p={meta['pearson_p']:.3g})
- **Linear fit:** slope = {meta['slope']:.3f}, intercept = {meta['intercept']:.3f}
"""
        display(Markdown(md))

        # 3) Plot the noisy data and the fitted line
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(df_proc["x"], df_proc["y_noisy"], alpha=0.6, label="Noisy observations")
        ax.plot(df_proc["x"], df_proc["y_pred"], color="C1", linewidth=2, label="Linear fit")
        ax.set_xlabel("x")
        ax.set_ylabel("y (noisy)")
        ax.set_title("x vs y (noisy) — interactive")
        ax.legend()
        plt.show()

# Wire the slider changes to the update function
noise_slider.observe(update_visualization, names="value")
subset_slider.observe(update_visualization, names="value")

# Initial draw
update_visualization()

# Display the UI + output together
display(ui, out)

# %%
# Cell 4: Additional dependent cell (calculations that other cells can use)
# Data flow note:
#   - This cell depends on the latest `process_data` behavior but is deliberately written
#     to be re-run to recompute summary statistics when needed.
#   - Example: compute RMSE for the current widget values (useful for downstream model evaluation).
def compute_rmse_for_current_state(additional_noise=0.0, subset_fraction=1.0):
    df_proc, meta = process_data(additional_noise=additional_noise, subset_fraction=subset_fraction)
    rmse = np.sqrt(np.mean((df_proc["y_noisy"] - df_proc["y_pred"])**2))
    return {"rmse": float(rmse), **meta}

# Example usage (non-interactive): compute RMSE at noise=5.0
example_stats = compute_rmse_for_current_state(additional_noise=5.0, subset_fraction=1.0)
display(Markdown(f"**Cell 4** example stats at noise=5: RMSE = {example_stats['rmse']:.3f}, r = {example_stats['pearson_r']:.3f}"))

# End of analysis.py
