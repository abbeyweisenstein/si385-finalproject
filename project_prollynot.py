# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.23.11",
#     "matplotlib>=3.11.2",
#     "pandas>=3.1.1",
#     "scikit-learn>=1.9.1",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # **Lifestyle Habits and Fatigue**
    ## SI 385 Final Project

    **Team**: prolly not

    **Members**: Abbey Halabis, Abbey Weisenstein, Gianna Borrelli, Olivia Lombardo
    """)
    return


@app.cell
def _():
    # Cell 1
    # Imports

    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from matplotlib.colors import to_rgb
    from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    return (
        ColumnTransformer,
        LinearRegression,
        LogisticRegression,
        OneHotEncoder,
        RandomForestRegressor,
        StandardScaler,
        make_pipeline,
        mean_absolute_error,
        mo,
        np,
        pd,
        plt,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ---

    # RUBRIC NOTES - DELETE CELL LATER

    ### further section details are in italics within their sections below, and will also be deleted later

    The notebook should run top to bottom from a clean kernel, and the report should be about 1,500 words, divided among the sections below.

    Section	Roughly	Points
    1. Question and context	150 words	20
    2. Exploratory data analysis	400 words	45
    3. Analysis	450 words	55
    4. Limitations	250 words	30
    5. One decision defended	250 words	30

    The word counts are a guide to where the effort belongs rather than a limit, and code cells do not count towards them.

    Session 26, on Monday December 7, will be an open lab and project clinic. Please bring the notebook in whatever state it is in, and we will spend the session going through drafts with teams.

    If your data are small enough to upload, please include them; if not, the notebook should download them in a cell, so that it runs for us as it ran for you.

    **NAME CELLS WITH NUMERICALS (ex. "Cell 1")**

    ---
    ---
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # **Question and Context**

    ### Question

    Among simulated adults, how much do modifiable pre-bedtime choices and physical activity explain next-day fatigue (`next_day_fatigue_score`) and sleep debt (`sleep_debt_category`), and does extending the dataset with LLM-generated exercise and physiological features (`exercise_type`, `exercise_rigor`, `sleep_hrv`) measurably improve those predictions?


    ### Context

    Fatigue is often blamed on hours slept, but the habits around bedtime may matter too. College students balancing coursework and late-night screen use would care which of these habits matter most, since they could change them without giving up their digital lives. Also, people increasingly use LLMs to generate or extend datasets, and it is worth knowing whether generated columns add value or only reiterate what the data already contained.

    Our data is synthetic at two levels. The original dataset is a Kaggle simulation of 8,500 adults with 23 variables, covering evening habits, caffeine, sleep metrics, and two outcomes `next_day_fatigue_score` and `sleep_debt_category.` We then used Claude to add three columns (`exercise_type,` `exercise_rigor,` and `sleep_hrv`), prompting it to ground each value in existing columns. Our findings then describe patterns in simulated data, not real sleep patterns. After exploring the data, we expanded our proposal question beyond `next_day_fatigue_score` and the exercise columns to include `sleep_debt_category` and `sleep_hrv`, while explicitly excluding overnight sleep metrics (such as `total_sleep_hours` and `sleep_efficiency_pct`) from our models so predictions rely strictly on controllable daytime and evening choices.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # **Exploratory Data Analysis**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Importing Datasets
    """)
    return


@app.cell
def _(pd):
    # Cell 2
    # KAGGLE DATASET (kaggle_df)

    # Import Dataset
    kaggle_df = pd.read_csv("data/sleep_debt_screen_time.csv")

    # Shape of the Dataset
    print(f"Dataset Shape: {kaggle_df.shape[0]} rows, {kaggle_df.shape[1]} columns\n")

    # General Dataset Information
    kaggle_df.info()

    # Preview the Dataset
    kaggle_df.head()
    return (kaggle_df,)


@app.cell
def _(pd):
    # Cell 3
    # AI-GENERATED EXTENSION (ai_df)

    # Import Dataset
    ai_df = pd.read_csv("data/synthetic_exercise_hrv_columns.csv")

    # Shape of the Dataset
    print(f"Dataset Shape: {ai_df.shape[0]} rows, {ai_df.shape[1]} columns\n")

    # General Dataset Information
    ai_df.info()

    # Preview the Dataset
    ai_df.head()
    return (ai_df,)


@app.cell
def _(ai_df, kaggle_df, np, pd):
    # Cell 4
    # FINALIZED SYNTHETIC DATASET (df)

    # Merge Datasets
    df = pd.merge(kaggle_df, ai_df, on="user_id")

    # Unwrap Bedtime Across Midnight (make hours)
    df["bedtime_hour_adj"] = np.where(df["bedtime_hour"] < 12, df["bedtime_hour"] + 24, df["bedtime_hour"])

    # Shape of the Dataset
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    # General Dataset Information
    df.info()

    # Preview the Dataset
    df.head()
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data Cleaning Discussion

    Since the original dataset is synthetic, and our additional columns are also artificially generated, our exploratory data analysis did not include as much data cleaning as a standard dataset would.

    ### Missing Values

    As shown in code cells 2 and 3, all columns in both the original Kaggle dataset and the AI-generated extension have no missing values.
    """)
    return


@app.cell
def _(df):
    # Cell 5
    # Missing Values Per Column

    print(f"Missing Values Per Column: {df.isna().sum().sum()}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outliers

    We used boxplots and the interquartile range to identify outliers. By doing this, it appears there are 67 outliers for next-day fatigue, 121 outliers for sleep HRV, and 405 outliers for physical activity. Physical activity had the highest percentage of outliers at 4.76%, but exercising for more than 93 minutes, isn't implausible.

    Since both components of our dataset were generated, it is difficult for us to determine whether the extreme values are demonstrative of realistic behavior or if there were mistakes in the generation process. It is best to retain these observations as just being classified as an outlier doesn't automatically mean there is an error. By choosing to keep these, this allows us to draw conclusions despite knowing that these outliers are here which could give us meaningful insights we would have otherwise lost.
    """)
    return


@app.cell
def _(df, plt):
    # Cell 6
    # Outlier Visualizations

    _fig, _axes = plt.subplots(1,3, figsize=(13,4))

    # Fatigue Outliers
    _axes[0].boxplot(df["next_day_fatigue_score"])
    _axes[0].set_title("Next-Day Fatigue")
    _axes[0].set_ylabel("Fatigue Score")

    # Sleep HRV Outliers
    _axes[1].boxplot(df["sleep_hrv"])
    _axes[1].set_title("Sleep HRV")
    _axes[1].set_ylabel("HRV (ms)")

    # Physical Activity Outliers
    _axes[2].boxplot(df["physical_activity_min"])
    _axes[2].set_title("Physical Activity")
    _axes[2].set_ylabel("Minutes")

    plt.tight_layout()
    _fig
    return


@app.cell
def _(df):
    # Cell 7
    # Outlier Counts

    for _col in ["next_day_fatigue_score", "sleep_hrv", "physical_activity_min"]:
        _q1 = df[_col].quantile(0.25)
        _q3 = df[_col].quantile(0.75)
        _iqr = _q3 - _q1

        _lower = _q1 - 1.5 * _iqr
        _upper = _q3 + 1.5 * _iqr

        _outliers = df[(df[_col] < _lower) | (df[_col] > _upper)]

        print(_col)

        print(f"Lower Bound: {round(_lower, 2)}")
        print(f"Upper Bound: {round(_upper, 2)}")

        print(f"Number of Outliers: {len(_outliers)}")
        print(f"Percentage: {round(len(_outliers) / len(df) * 100, 2)}%")
        print()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### AI-Generated Dataset Exploration & Visualizations
    """)
    return


@app.cell
def _(ai_df):
    # Cell 8
    # sleep_hrv Summary

    print("sleep_hrv Summary: ")
    ai_df["sleep_hrv"].describe().round(1)
    return


@app.cell
def _(ai_df):
    # Cell 9
    # sleep_hrv Summary by Rigor

    print("sleep_hrv Summary by Exercise Rigor: ")
    ai_df.groupby("exercise_rigor")["sleep_hrv"].agg(["count", "mean", "median"]).round(1).loc[["low", "moderate", "high"]]
    return


@app.cell
def _(ai_df, plt):
    # Cell 10
    # AI-Generated Dataset Visualizations

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))

    # Exercise Type Distribution
    ai_df["exercise_type"].value_counts().plot.bar(ax=axes[0], rot=20)
    axes[0].set_title("exercise_type")
    axes[0].set_ylabel("count")

    # Exercise Rigor Distribution
    ai_df["exercise_rigor"].value_counts()[["low", "moderate", "high"]].plot.bar(ax=axes[1], rot=0)
    axes[1].set_title("exercise_rigor")

    # Sleep HRV Distribution
    axes[2].hist(ai_df["sleep_hrv"], bins=40, edgecolor="white")
    axes[2].set_title("sleep_hrv")
    axes[2].set_xlabel("ms")

    plt.tight_layout()
    fig
    return


@app.cell
def _(df, kaggle_df, pd):
    # Cell 11
    # Correlation Matrix (Kaggle Cols & AI-Generated Cols)

    print("Correlations Between Kaggle Columns & AI-Generated Columns:")

    # Kaggle Numeric Columns 
    # bedtime_hour dropped: it wraps at midnight, so correlations would be warped
    kaggle_num = (df[kaggle_df.columns]
        .drop(columns=["user_id", "bedtime_hour"])
        .select_dtypes(["number", "bool"])
        .astype(float))

    # AI Columns in Numeric Form
    ai_num = pd.concat([df[["sleep_hrv"]],
        df["exercise_rigor"].map({"low": 0, "moderate": 1, "high": 2}).rename("rigor_score"),
        pd.get_dummies(df["exercise_type"]).astype(float),
    ], axis=1)

    pd.concat([ai_num, kaggle_num], axis=1).corr().loc[kaggle_num.columns, ai_num.columns].round(2)
    return


@app.cell
def _(df):
    # Cell 12
    # AI Cols Based on Kaggle Cols?

    df.groupby("exercise_rigor")["physical_activity_min"].agg(["count", "mean", "median"]).round(1).loc[["low", "moderate", "high"]]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Looking at the distributions of our AI-Generated Dataset, `exercise_type` is uneven (aerobic 32%, strength 31%, flexibility 26%, balance 11%), `exercise_rigor` is 40% low, 37% moderate and 23% high, and `sleep_hrv` is right-skewed (mean 48.8 ms, median 47.3). `sleep_hrv` rises with rigor, from 43.6 ms for low to 57.6 for high. The LLM built this pattern in, so it is a designed correlation, not evidence of a real physiological effect.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Merged Dataset Exploration & Visualizations
    """)
    return


@app.cell
def _(df):
    # Cell 13
    # Next-Day Fatigue Summary

    print("Next-Day Fatigue Summary: ")
    df["next_day_fatigue_score"].describe().round(2)
    return


@app.cell
def _(df):
    # Cell 14
    # Fatigue Summary by Exercise Type

    print("Fatigue Summary by Exercise Type: ")

    df.groupby("exercise_type")["next_day_fatigue_score"].agg(
        ["count", "mean", "median", "std"]
    ).round(2)
    return


@app.cell
def _(df):
    # Cell 15
    # Fatigue Summary by Exercise Rigor

    print("Fatigue Summary by Exercise Rigor: ")

    df.groupby("exercise_rigor")["next_day_fatigue_score"].agg(
        ["count", "mean", "median", "std"]
        ).round(2).loc[["low", "moderate", "high"]]
    return


@app.cell
def _(df):
    # Cell 16
    # Correlation Between Sleep HRV and Fatigue 

    print("Correlation Between Sleep HRV and Fatigue: ")

    df[["sleep_hrv", "next_day_fatigue_score"]].corr().round(2)
    return


@app.cell
def _(df, plt):
    # Cell 17
    # Merged Dataset Visualizations

    _fig, _axes = plt.subplots(1, 3, figsize=(15,4))

    #Average fatigue by excercise type 
    df.groupby("exercise_type")["next_day_fatigue_score"].mean().plot.bar(ax=_axes[0], rot = 20
    )
    _axes[0].set_title("Fatigue by Excercise Type")
    _axes[0].set_ylabel("Average Fatigue Score")


    #Average fatigue by exercise rigor 
    df.groupby("exercise_rigor")["next_day_fatigue_score"].mean().loc[["low", "moderate", "high"]
    ].plot.bar(ax=_axes[1], rot=0)

    _axes[1].set_title("Fatigue by Exercise Rigor")
    _axes[1].set_ylabel("Average Fatigue Score")

    #Relationship between sleep HRV and fatigue 
    _axes[2].scatter( 
        df["sleep_hrv"],
        df["next_day_fatigue_score"],
        alpha=0.2
    )
    _axes[2].set_title("Sleep HRV vs. Fatigue")
    _axes[2].set_xlabel("Sleep HRV (ms)")
    _axes[2].set_ylabel("Fatigue Score")

    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Across the 8,500 observations, the average next-day fatigue score was 4.55 (SD 0.95). Comparing the exercise types, balance had the highest average fatigue score of 4.77 while strength training had the lowest with a 4.49 mean. It is important to note that these differences between exercise types were fairly small.

    Exercise rigor showed even less variation, with only a 0.10 point difference between low and high rigor. Sleep HRV had a moderate negative correlation of -0.47 with fatigue. These findings suggest to us that HRV may be more useful in predicting fatigue levels than the other two AI generated variables. However, we still need to determine whether these two variables provide additional predictive value to our model beyond what the original dataset already displays.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Group and Aggregate
    """)
    return


@app.cell
def _(df, pd):
    # Cell 18
    # Exercise Type & Rigor

    pd.crosstab(df['exercise_type'], df['exercise_rigor'], margins=True)
    return


@app.cell
def _(df):
    # Cell 19
    # Pivot Table

    df.pivot_table(index="exercise_type", columns="exercise_rigor", values="next_day_fatigue_score", aggfunc="mean").round(2)
    return


@app.cell
def _(df):
    # Cell 20
    # Benchmark: Fatigue by Sleep Debt Category

    print("Fatigue by Sleep Debt Category:")
    df.groupby("sleep_debt_category")["next_day_fatigue_score"].agg(["count", "mean", "std"]).round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The exercise groups are unevenly sized and strongly linked. Strength training skews toward high and moderate rigor, while flexibility and balance skew toward low, and two cells (balance/high, n=22; flexibility/high, n=65) are very small.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <div align="center">

    ## **EDA Conclusions**

    </div>

    **Distributions and Missingness**

    The merged dataset has 8,500 rows and 27 columns, and no column has missing values, so there was nothing to impute and no missingness pattern to test. Both the Kaggle data and the generated columns are simulated, so this completeness reflects how the data were made. Our outcome, next-day fatigue, has a mean of 4.55 (SD 0.95). The generated variables are uneven. Exercise type is 32% aerobic, 31% strength, 26% flexibility, and 11% balance. Rigor is 40% low, 37% moderate, and 23% high. Sleep HRV is moderately right-skewed (mean 48.8 ms, median 47.3).

    **Outliers**

    Boxplots and the 1.5 x IQR rule flagged 67 fatigue scores, 121 HRV values, and 405 physical activity values. The activity outliers are plausible, since sessions over about 93 minutes are less common but not impossible, and the HRV outliers come from a skewed distribution. We cannot check any of them against real behavior, and being flagged does not make a value an error, so we kept all of them.

    **Bedtime wraps at midnight**

    In `bedtime_hour`, 0.06 means 00:04 but sits numerically next to 23.9, which distorts any correlation or model. We created `bedtime_hour_adj` (Cell 4) by adding 24 to values below 12, dropped the raw column from the correlation matrix, and used the adjusted version in every model.

    **What surprised us**

    1. The generated columns are not independent of the Kaggle data. `exercise_rigor` tracks `physical_activity_min` (r=0.66), and `sleep_hrv` correlates with deep sleep (0.50), sleep efficiency (0.45), age (-0.37), and caffeine intake (-0.36). Claude built them from existing columns, so they add little new information.
    2. The exercise variables barely relate to fatigue. Mean fatigue ranges only from 4.49 to 4.77 across exercise types and from 4.48 to 4.58 across rigor levels, and rigor correlates with fatigue at -0.04. By contrast, `sleep_hrv` correlates with fatigue at -0.47.
    3. Type and rigor overlap heavily. Flexibility is mostly low rigor (75%), and strength is mostly moderate or high. Two cells are very small (balance/high, n=22; flexibility/high, n=65), and balance/high has the highest mean fatigue (5.09), but there are too few people to trust.

    **What changed in our analysis**

    1. **Expanded targets and AI features:** Seeing almost no relationship between the exercise columns and fatigue (r = -0.04), while `sleep_hrv` correlated strongly (r = -0.47), led us to broaden our question to include `sleep_hrv` and `sleep_debt_category` rather than testing exercise columns on fatigue alone.
    2. **Excluded overnight sleep metrics:** Because `sleep_hrv` and existing overnight sleep columns (e.g., `total_sleep_hours`, `deep_sleep_pct`) are closely tied to fatigue and unavailable when someone is making pre-bedtime choices, we separated features into `CHOICES`, `ACTIVITY`, `DEMOGRAPHICS`, and `SLEEP` groups—testing models with and without the `SLEEP` and AI extensions to isolate actionable predictors.
    3. **Chose non-linear and regularized models over interaction terms:** Because `exercise_type` and `exercise_rigor` overlap heavily with sparse subgroups (n = 22 for balance/high), we avoided unstable manual interaction terms and used a Random Forest regressor for fatigue alongside regularized Logistic Regression for sleep debt.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # **Analysis**
    """)
    return


@app.cell
def _():
    # Cell 21
    # Column Categories

    # Inspecting All Columns 
    # df.columns

    # Target Columns
    TARGETS = ["next_day_fatigue_score", "sleep_debt_category"]

    # AI Dataset Extension Columns
    AI_COLS = ["exercise_type", "exercise_rigor", "sleep_hrv"]

    # Sets of (numeric cols list, categorical cols list)

    # Demographic Columns
    DEMOGRAPHICS = (["age"], ["gender", "chronotype", "occupation"])

    # Exercise Columns
    ACTIVITY = (["physical_activity_min"], ["exercise_type", "exercise_rigor"])

    # Nighttime Behavior & Choices Columns
    CHOICES = (["bedtime_hour_adj", "screen_time_before_bed_min", "screen_brightness_pct",
         "blue_light_filter_on", "caffeine_intake_mg", "caffeine_last_hour",
         "room_temperature_f", "ambient_noise_db"],
        ["primary_app_category"])

    # Sleep Info Columns 
    SLEEP = (["sleep_onset_latency_min", "total_sleep_hours", "rem_sleep_pct",
            "deep_sleep_pct", "awakenings_count", "sleep_efficiency_pct", "sleep_hrv"], [])

    return ACTIVITY, AI_COLS, CHOICES, DEMOGRAPHICS, SLEEP


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regression & Classification Models

    **Regression**:
    - Target Variable: `next_day_fatigue_score`
    - Model: Random Forest

    **Classification**:
    - Target Variable: `sleep_debt_category`
    - Model: Logistic Regression
    """)
    return


@app.cell
def _(
    AI_COLS,
    ColumnTransformer,
    LogisticRegression,
    OneHotEncoder,
    RandomForestRegressor,
    StandardScaler,
    make_pipeline,
    mean_absolute_error,
):
    # Cell 22
    # Helper Functions: Feature Builder, Pipeline & Evaluator

    # Merge Column Groups Chosen
    # include_ai=False Removes AI Extension Cols
    def build_features(groups, include_ai=True):

        numeric = [c for g in groups for c in g[0]]
        categorical = [c for g in groups for c in g[1]]

        if not include_ai:
            numeric = [c for c in numeric if c not in AI_COLS]
            categorical = [c for c in categorical if c not in AI_COLS]

        return numeric, categorical


    # Train Model On Chosen Cols
    # Returns Fitted Model
    def pipeline(data, groups, target, model_type, include_ai=True):

        numeric, categorical = build_features(groups, include_ai)

        if model_type == 'regression':
            scaler, estimator = 'passthrough', RandomForestRegressor(n_estimators=250, random_state=0, n_jobs=-1)
        else:
            scaler, estimator = StandardScaler(), LogisticRegression(max_iter=2000)

        preprocess = ColumnTransformer([
            ('numeric', scaler, numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical),
        ], verbose_feature_names_out=False)

        return make_pipeline(preprocess, estimator).fit(data[numeric + categorical], data[target])


    # Score a Fitted Model on the Test Set
    def evaluate(model, test, target, model_type):

        X_test = test[model.feature_names_in_] 
        out = {'n features': len(model.feature_names_in_)}

        if model_type == 'regression':
            out['R2'] = round(model.score(X_test, test[target]), 3)
            out['MAE (fatigue pts)'] = round(mean_absolute_error(test[target], model.predict(X_test)), 3)
        else:
            out['accuracy'] = round(model.score(X_test, test[target]), 3)

        return out

    return build_features, evaluate, pipeline


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Train/Test Split
    """)
    return


@app.cell
def _(df, train_test_split):
    # Cell 23
    # Train/Test Split

    df_train, df_test = train_test_split(df, test_size=0.25, shuffle=True, random_state=0)
    return df_test, df_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Baseline
    """)
    return


@app.cell
def _(df_test, df_train, mean_absolute_error):
    # Cell 24
    # Baseline: Always Predict the Training Mean / Most Common Class

    baseline_mae = mean_absolute_error(df_test['next_day_fatigue_score'], [df_train['next_day_fatigue_score'].mean()] * len(df_test))
    baseline_accuracy = (df_test['sleep_debt_category'] == df_train['sleep_debt_category'].mode()[0]).mean()
    baseline_mae, baseline_accuracy
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### **Regression & Classification (Business Value)**

    **Columns Included**: Activity & Choices Columns
    """)
    return


@app.cell
def _(ACTIVITY, CHOICES, df_test, df_train, evaluate, pipeline):
    # Cell 25
    # Regression: Activity & Choices

    busval_reg = pipeline(df_train, [ACTIVITY, CHOICES], 'next_day_fatigue_score', 'regression')
    busval_reg_eval = evaluate(busval_reg, df_test, 'next_day_fatigue_score', 'regression')

    print(busval_reg_eval)
    return (busval_reg_eval,)


@app.cell
def _(ACTIVITY, CHOICES, df_test, df_train, evaluate, pd, pipeline):
    # Cell 26
    # Classification: Activity & Choices

    busval_class = pipeline(df_train, [ACTIVITY, CHOICES], 'sleep_debt_category', 'classification')
    busval_class_eval = evaluate(busval_class, df_test, 'sleep_debt_category', 'classification')

    print(busval_class_eval)

    busval_class_preds = busval_class.predict(df_test[busval_class.feature_names_in_])
    pd.crosstab(df_test['sleep_debt_category'], busval_class_preds,
                rownames=['actual'], colnames=['predicted'])
    return (busval_class_eval,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Uncovering AI Variable Patterns
    """)
    return


@app.cell
def _(df, pd):
    # Cell 27
    # Planted Pattern 1: Rigor Tracks Activity Minutes and Type

    _mins = pd.cut(df["physical_activity_min"], bins=[-1, 10, 20, 40, 70, float("inf")],
                   labels=["0-10", "11-20", "21-40", "41-70", "71+"])
    _order = ["low", "moderate", "high"]

    print("Rigor by activity minutes (% of row)")
    print(pd.crosstab(_mins, df["exercise_rigor"], normalize="index")[_order].mul(100).round(0))
    print("\nRigor by exercise type (% of row)")
    print(pd.crosstab(df["exercise_type"], df["exercise_rigor"], normalize="index")[_order].mul(100).round(0))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Key says:** 0 to 10 min is 86% low and 71+ is 77% high; high rigor is common for strength (42%) but rare for flexibility and balance (2% to 3%).
    """)
    return


@app.cell
def _(df, pd):
    # Cell 28
    # Planted Pattern 2: Exercise Type Depends on Age

    _age = pd.cut(df["age"], bins=[15, 24, 34, 44, 54, 200],
                  labels=["16-24", "25-34", "35-44", "45-54", "55+"])
    pd.crosstab(_age, df["exercise_type"], normalize="index").mul(100).round(0)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Key says:** Balance exercise rises from 3% of 16–24s to 83% of those 55+; strength falls from 42% to 7% (45–54).
    """)
    return


@app.cell
def _(df, pd):
    # Cell 29
    # Planted Pattern 3: sleep_hrv Rises With Rigor and Falls With Age

    _age = pd.cut(df["age"], bins=[15, 24, 34, 44, 54, 200],
                  labels=["16-24", "25-34", "35-44", "45-54", "55+"])
    df.pivot_table(index=_age, columns="exercise_rigor", values="sleep_hrv",
                   aggfunc="mean", observed=True)[["low", "moderate", "high"]].round(1)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Key says:** mean HRV is about 43.6 (low), 49.0 (moderate), 57.6 (high), and falls with age (median 53 at 16 to 24 down to 31 at 55+). Each row should rise left to right (more rigor, more HRV), and each column should fall top to bottom (older, less HRV).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Can We Recover the LLM's Planted Patterns?

    | Pattern | Answer key says | Detectable? |
    |---|---|---|
    | Rigor tracks activity minutes | 86% low at 0-10 min; 77% high at 71+ | Yes |
    | Type depends on age | Balance 3% to 83%; strength 42% to ~0% |Yes |
    | HRV rises with rigor, falls with age | 43.6 to 57.6 ms by rigor; 53 to 31 ms by age |Yes |

    Comparing our findings to the answer key Claude produced, we recovered the main patterns it planted: rigor rises with activity minutes, exercise type shifts with age, and sleep_hrv rises with rigor and falls with age. Our grouped summaries matched the key's direction and approximate size, though not its exact formulas. Because all three columns were generated by formula, this shows the patterns are detectable in the data, not that they hold for real people. The full answer key is linked below.

    **Link:** https://drive.google.com/file/d/1DEM4_NF96loTzETN9RwJtFqfVGDuYFAT/view?usp=drive_link
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hypothesis Test
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Question**: Controlling for demographics, activity, and evening choices, does adding the three LLM-generated columns improve test $R^2$/MAE for fatigue or accuracy for sleep debt?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regression & Classification (+/- AI Extension)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Regression: AI Extension Included**
    """)
    return


@app.cell
def _(ACTIVITY, CHOICES, DEMOGRAPHICS, df_test, df_train, evaluate, pipeline):
    # Cell 30
    # Regression: AI Extension Included

    ai_reg = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES], 'next_day_fatigue_score', 'regression')
    ai_reg_eval = evaluate(ai_reg, df_test, 'next_day_fatigue_score', 'regression')

    print(ai_reg_eval)
    return ai_reg, ai_reg_eval


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Regression: AI Extension Excluded**
    """)
    return


@app.cell
def _(ACTIVITY, CHOICES, DEMOGRAPHICS, df_test, df_train, evaluate, pipeline):
    # Cell 31
    # Regression: AI Extension Excluded

    noai_reg = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES], 'next_day_fatigue_score', 'regression', include_ai=False)
    noai_reg_eval = evaluate(noai_reg, df_test, 'next_day_fatigue_score', 'regression')

    print(noai_reg_eval)
    return noai_reg, noai_reg_eval


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Classification: AI Extension Included**
    """)
    return


@app.cell
def _(
    ACTIVITY,
    CHOICES,
    DEMOGRAPHICS,
    df_test,
    df_train,
    evaluate,
    pd,
    pipeline,
):
    # Cell 32
    # Classification: AI Extension Included

    ai_class = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES], 'sleep_debt_category', 'classification')
    ai_class_eval = evaluate(ai_class, df_test, 'sleep_debt_category', 'classification')

    print(ai_class_eval)

    ai_class_preds = ai_class.predict(df_test[ai_class.feature_names_in_])
    pd.crosstab(df_test['sleep_debt_category'], ai_class_preds,
                rownames=['actual'], colnames=['predicted'])
    return ai_class, ai_class_eval


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Classification: AI Extension Excluded**
    """)
    return


@app.cell
def _(
    ACTIVITY,
    CHOICES,
    DEMOGRAPHICS,
    df_test,
    df_train,
    evaluate,
    pd,
    pipeline,
):
    # Cell 33
    # Classification: AI Extension Excluded

    noai_class = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES], 'sleep_debt_category', 'classification', include_ai=False)
    noai_class_eval = evaluate(noai_class, df_test, 'sleep_debt_category', 'classification')

    print(noai_class_eval)

    noai_class_preds = noai_class.predict(df_test[noai_class.feature_names_in_])
    pd.crosstab(df_test['sleep_debt_category'], noai_class_preds,
                rownames=['actual'], colnames=['predicted'])
    return noai_class, noai_class_eval


@app.cell
def _(
    ai_class,
    ai_class_eval,
    ai_reg,
    ai_reg_eval,
    df_test,
    noai_class,
    noai_class_eval,
    noai_reg,
    noai_reg_eval,
    np,
    pd,
):
    # Cell 34
    # Hypothesis Test: Paired Bootstrap for +/- AI Extension Improvement

    rng = np.random.default_rng(0)
    n_boot = 2000

    y_reg = df_test["next_day_fatigue_score"].to_numpy()
    pred_ai_reg = ai_reg.predict(df_test[ai_reg.feature_names_in_])
    pred_noai_reg = noai_reg.predict(df_test[noai_reg.feature_names_in_])

    y_cls = df_test["sleep_debt_category"].to_numpy()
    pred_ai_cls = ai_class.predict(df_test[ai_class.feature_names_in_])
    pred_noai_cls = noai_class.predict(df_test[noai_class.feature_names_in_])

    r2_diffs, acc_diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(df_test), len(df_test))
        ss_tot = np.sum((y_reg[idx] - y_reg[idx].mean()) ** 2)
        r2_ai = 1 - np.sum((y_reg[idx] - pred_ai_reg[idx]) ** 2) / ss_tot
        r2_noai = 1 - np.sum((y_reg[idx] - pred_noai_reg[idx]) ** 2) / ss_tot
        r2_diffs.append(r2_ai - r2_noai)
        acc_diffs.append((pred_ai_cls[idx] == y_cls[idx]).mean() - (pred_noai_cls[idx] == y_cls[idx]).mean())

    r2_diffs = np.array(r2_diffs)
    acc_diffs = np.array(acc_diffs)

    pd.DataFrame({
        "Metric": ["Test R² (Fatigue)", "Test Accuracy (Sleep Debt)"],
        "Without AI": [noai_reg_eval["R2"], noai_class_eval["accuracy"]],
        "With AI": [ai_reg_eval["R2"], ai_class_eval["accuracy"]],
        "Diff (AI - No AI)": [round(r2_diffs.mean(), 4), round(acc_diffs.mean(), 4)],
        "95% CI": [
            f"[{np.percentile(r2_diffs, 2.5):.4f}, {np.percentile(r2_diffs, 97.5):.4f}]",
            f"[{np.percentile(acc_diffs, 2.5):.4f}, {np.percentile(acc_diffs, 97.5):.4f}]",
        ],
        "One-sided p-value": [round((r2_diffs <= 0).mean(), 4), round((acc_diffs <= 0).mean(), 4)],
    })
    return


@app.cell
def _(
    ai_class_eval,
    ai_reg_eval,
    busval_class_eval,
    busval_reg_eval,
    noai_class_eval,
    noai_reg_eval,
    pd,
):
    # Cell 35
    # Summary of Primary Analysis Models

    pd.DataFrame({
        "Business Value (Activity + Choices)": {
            "Fatigue R2": busval_reg_eval["R2"],
            "Fatigue MAE (pts)": busval_reg_eval["MAE (fatigue pts)"],
            "Sleep Debt Accuracy": busval_class_eval["accuracy"],
        },
        "(No AI) Demographics + Activity + Choices": {
            "Fatigue R2": noai_reg_eval["R2"],
            "Fatigue MAE (pts)": noai_reg_eval["MAE (fatigue pts)"],
            "Sleep Debt Accuracy": noai_class_eval["accuracy"],
        },
        "(With AI) Demographics + Activity + Choices": {
            "Fatigue R2": ai_reg_eval["R2"],
            "Fatigue MAE (pts)": ai_reg_eval["MAE (fatigue pts)"],
            "Sleep Debt Accuracy": ai_class_eval["accuracy"],
        },
    }).T
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <div align="center">

    ## **Analysis Conclusions**

    </div>

    In order to test how strongly controllable pre-bedtime behaviors and LLM-generated features predict next-day fatigue and sleep debt, we grouped predictors into `CHOICES`, `ACTIVITY`, `DEMOGRAPHICS`, and `SLEEP`, held out a 25% test set, and benchmarked all models against a naive baseline that always predicts the training mean fatigue score or majority sleep-debt class (Cells 21, 23, 24). Because EDA revealed nonlinear relationships and overlapping exercise subgroups with small sample sizes (such as balance at high rigor, n = 22), we used a 250-tree Random Forest regressor for continuous `next_day_fatigue_score` and standardized Logistic Regression for multi-class `sleep_debt_category` (Cells 18, 22).

    **Controllable Choices & Activity**

    Using only daytime activity and evening choices (`CHOICES + ACTIVITY`), our Random Forest explains 0.317 of test variance in next-day fatigue with a mean absolute error of 0.624 fatigue points, improving substantially over the constant-mean baseline, while Logistic Regression classifies `sleep_debt_category` at 0.539 test accuracy (Cells 24, 25, 26, 35). To create more actionable conclusions, we also ran a linear regression. From it, adding 60 minutes of pre-bedtime screen time increases predicted fatigue by +0.53 points, consuming 100 mg of caffeine adds +0.31 points, delaying bedtime by one hour adds +0.13 points, and enabling a blue-light filter reduces fatigue by -0.29 points (Cell 40). Adding `DEMOGRAPHICS` raises Random Forest fatigue $R^2$ to 0.447 (lowering MAE to 0.560 fatigue points) and yields 0.538 sleep-debt classification accuracy, showing that age, chronotype, and occupation account for roughly an additional 13 percentage points of fatigue variance beyond evening habits alone (Cells 31, 33, 35).

    **Uncovering AI Extension Columns Patterns**

    Before testing predictive potential, we verified whether Claude's three synthetic columns contained coherent structure by comparing grouped summaries against the hidden answer key (Cells 27, 28, 29). We were able to uncover three planted patterns, which included high exercise rigor rising from 0% at 0–10 activity minutes to 77% above 70 minutes, balance exercise climbing from 3% among ages 16–24 to 83% among ages 55+, and mean `sleep_hrv` increasing from 43.6 ms at low rigor to 57.6 ms at high rigor while declining with age (Cells 27, 28, 29).

    **Hypothesis Test on the AI Extension**

    Controlling for `DEMOGRAPHICS`, `ACTIVITY`, and `CHOICES`, adding the AI-generated exercise features produces virtually zero out-of-sample gain. Random Forest test $R^2$ remains unchanged at 0.447 (MAE 0.560; diff = +0.0004, 95% CI `[-0.0023, 0.0032]`, one-sided $p = 0.3660$), and Logistic Regression sleep-debt accuracy shifts negligibly from 0.538 to 0.541 (diff = +0.0023, 95% CI `[-0.0056, 0.0094]`, $p = 0.2865$) (Cells 30, 31, 32, 33, 34, 35). Because Claude derived `exercise_type` and `exercise_rigor` directly from existing variables like `physical_activity_min` and `age`, the synthetic columns merely repackage signal already present in the baseline dataset rather than adding new predictive information (Cells 11, 34, 35).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # **Limitations**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <div align="center">

    ## **Limitation Discussion**

    </div>

    Our findings cannot be generalized to real-world sleep physiology because the dataset is synthetic at two levels: the 8,500-row Kaggle baseline was simulated, and Claude generated `exercise_type`, `exercise_rigor`, and `sleep_hrv` by formula from existing columns (Cells 2, 3, 11). Recovering strong patterns (such as sleep_hrv rising from 43.6 ms at low rigor to 57.6 ms at high rigor) only confirms that the LLM can generate a pattern from other information rather than proving real biological effects (Cells 9, 29).

    Additionally, while our motivation considers the interests of college students, our results do not capture college students specifically. Because the sample spans adults aged 16 to 55+ across multiple occupations and Claude linked exercise type heavily to age (such as strength training at 42% for ages 16–24 versus near 0% for ages 55+), averages across the dataset may obscure routines that are specific to students such as irregular sleep schedules or dorm noise/temperature constraints (Cells 21, 28).

    Several assumptions also limit our potential for accurate, reliable conclusions. The dataset only consists of a single night, violating the reality that fatigue and sleep debt accumulate over multiple consecutive nights. It also omits key behavioral confounders, like workout timing relative to bedtime, academic stress, and napping. Furthermore, severe class imbalance in our classification target variable `sleep_debt_category`, where Severe debt appears only 6 times in the test set, caused our classifier without sleep metrics to predict zero Severe cases (Cells 38, 39).

    A skeptical reader would want to see long-term data from wearable devices on real people participating in an expiriment before acting on these habit estimates. With more time and better data, we would collect long-term smartwatch logs and daily pre-bedtime surveys from undergraduate college students to model fatigue changes over time in our target demographic.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # **Decision We Would Defend**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regression & Classification (+/- Sleep Info Columns)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Regression: Sleep Info Included**
    """)
    return


@app.cell
def _(
    ACTIVITY,
    CHOICES,
    DEMOGRAPHICS,
    SLEEP,
    df_test,
    df_train,
    evaluate,
    pipeline,
):
    # Cell 36
    # Regression: Sleep Info Included

    sleep_reg = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES, SLEEP], 'next_day_fatigue_score', 'regression')
    sleep_reg_eval = evaluate(sleep_reg, df_test, 'next_day_fatigue_score', 'regression')

    print(sleep_reg_eval)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Regression: Sleep Info Excluded**
    """)
    return


@app.cell
def _(ACTIVITY, CHOICES, DEMOGRAPHICS, df_test, df_train, evaluate, pipeline):
    # Cell 37
    # Regression: Sleep Info Excluded

    nosleep_reg = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES], 'next_day_fatigue_score', 'regression')
    nosleep_reg_eval = evaluate(nosleep_reg, df_test, 'next_day_fatigue_score', 'regression')

    print(nosleep_reg_eval)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Classification: Sleep Info Included**
    """)
    return


@app.cell
def _(
    ACTIVITY,
    CHOICES,
    DEMOGRAPHICS,
    SLEEP,
    df_test,
    df_train,
    evaluate,
    pd,
    pipeline,
):
    # Cell 38
    # Classification: Sleep Info Included

    sleep_class = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES, SLEEP], 'sleep_debt_category', 'classification')
    sleep_class_eval = evaluate(sleep_class, df_test, 'sleep_debt_category', 'classification')

    print(sleep_class_eval)

    sleep_class_preds = sleep_class.predict(df_test[sleep_class.feature_names_in_])
    pd.crosstab(df_test['sleep_debt_category'], sleep_class_preds,
                rownames=['actual'], colnames=['predicted'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Classification: Sleep Info Excluded**
    """)
    return


@app.cell
def _(
    ACTIVITY,
    CHOICES,
    DEMOGRAPHICS,
    df_test,
    df_train,
    evaluate,
    pd,
    pipeline,
):
    # Cell 39
    # Classification: Sleep Info Excluded

    nosleep_class = pipeline(df_train, [DEMOGRAPHICS, ACTIVITY, CHOICES], 'sleep_debt_category', 'classification')
    nosleep_class_eval = evaluate(nosleep_class, df_test, 'sleep_debt_category', 'classification')

    print(nosleep_class_eval)

    nosleep_class_preds = nosleep_class.predict(df_test[nosleep_class.feature_names_in_])
    pd.crosstab(df_test['sleep_debt_category'], nosleep_class_preds,
                rownames=['actual'], colnames=['predicted'])
    return


@app.cell
def _(
    ACTIVITY,
    CHOICES,
    ColumnTransformer,
    DEMOGRAPHICS,
    LinearRegression,
    OneHotEncoder,
    SLEEP,
    build_features,
    df_test,
    df_train,
    make_pipeline,
    pd,
):
    # Cell 40
    # Habit Effects in Fatigue Points (+/- Sleep Info)

    def linear_coefficients(groups, include_ai=False):
        numeric, categorical = build_features(groups, include_ai)
        model = make_pipeline(
            ColumnTransformer([
                ("numeric", "passthrough", numeric),
                ("categorical", OneHotEncoder(drop="first"), categorical),
            ], verbose_feature_names_out=False),
            LinearRegression(),
        ).fit(df_train[numeric + categorical], df_train["next_day_fatigue_score"])
    
        coef = pd.Series(model[-1].coef_, index=model[0].get_feature_names_out())
        return {
            "Test R2": round(model.score(df_test[numeric + categorical], df_test["next_day_fatigue_score"]), 3),
            "+60 min screen time": round(coef["screen_time_before_bed_min"] * 60, 2),
            "+100 mg caffeine": round(coef["caffeine_intake_mg"] * 100, 2),
            "Blue-light filter on": round(coef["blue_light_filter_on"], 2),
            "+1 hr later bedtime": round(coef["bedtime_hour_adj"], 2),
        }

    pd.DataFrame({
        "Choices + Activity (Business Value)": linear_coefficients([CHOICES, ACTIVITY]),
        "Demographics + Activity + Choices": linear_coefficients([DEMOGRAPHICS, ACTIVITY, CHOICES]),
        "Same, with Sleep Info Added": linear_coefficients([DEMOGRAPHICS, ACTIVITY, CHOICES, SLEEP]),
    }).T
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <div align="center">

    ## **Decision We Would Defend**

    </div>

    **Decision**

    In defining our feature groups and primary models, we chose to exclude overnight sleep metrics (`SLEEP`: `total_sleep_hours`, `sleep_efficiency_pct`, `sleep_onset_latency_min`, `rem_sleep_pct`, `deep_sleep_pct`, `awakenings_count`, and `sleep_hrv`) from our main predictive models, rejecting the alternative of including all available physiological sleep columns (Cells 21, 30, 31, 32, 33).

    **Evidence from Our Models**

    Including `SLEEP` dramatically inflates our out-of-sample accuracy. Random Forest fatigue $R^2$ jumps from 0.447 (MAE 0.560) to 0.782 (MAE 0.354), and Logistic Regression sleep-debt classification accuracy jumps from 0.541 to 0.821 (Cells 36, 37, 38, 39). However, our Linear Regression comparison shows that adding `SLEEP` increases $R^2$ from 0.418 to 0.818 while shrinking the estimated habit effects significantly. `+60 min screen time` drops from +0.52 to +0.23 fatigue points, `+100 mg caffeine` falls from +0.31 to +0.07, `blue-light filter on` weakens from -0.29 to -0.16, and `+1 hr later bedtime` collapses from +0.13 to -0.01 (Cell 40). This means that including overnight sleep metrics makes evening habits look nearly irrelevant, shifting the model from measuring how bedtime choices affect next-day fatigue to asking how habits matter once sleep quality is already known.

    **Why We Reject the Strongest Counterargument**

    The strongest argument for including `SLEEP` is raw predictive performance ($R^2$ = 0.782 vs 0.447 and 0.821 vs 0.541 accuracy), especially for catching Severe sleep debt (Cells 36, 37, 38, 39). We reject this alternative for two main reasons:

    - **Actionability & Timing**: Our question targets actionable bedtime advice, when an individual cannot observe `total_sleep_hours` or `sleep_hrv` yet. By excluding `SLEEP`, our model relies exclusively on information a student actually has before going to sleep, keeping its predictions directly usable for changing evening habits.
    - **Causal Mediation & Target Leakage:** Overnight sleep metrics sit causally between evening habits and next-day fatigue (and `total_sleep_hours` borders on target/data leakage for `sleep_debt_category`), so holding them constant absorbs and obscures the very behavioral effects we set out to measure (Cell 40).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ### AI Disclosure

    **Tool Used**: Claude

    **Usage**:
    - **Synthetic Data Extension & Answer Key**: We used Claude to generate three additional columns (`exercise_type`, `exercise_rigor`, and `sleep_hrv`) grounded in existing columns using the prompt from our proposal, as well as the answer key linked in the *Uncovering AI Variable Patterns* section.
    - **EDA & Pattern Analysis Support**: We used Claude in the *Exploratory Data Analysis* and *Uncovering AI Variable Patterns* sections, including drafting a conclusion markdown cell from the EDA section and removing duplicated findings.
    - **Code & Formatting Assistance**: We used Claude to help format `pandas` syntax in EDA, generate repetitive code, and suggest clearer ways to present information.
    - **Final Notebook Review**: We are using Claude to review the final notebook to verify that nothing is overlooked and that the assignment scope is fully addressed and meeting expectations.

    **Output Verification**:
    - We executed the code directly, referenced materials from SI 385 and other UMSI courses, checked all numbers in our write-ups against the notebook outputs, and reviewed the final notebook to confirm accuracy and alignment with the assignment requirements.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
