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

__generated_with = "0.25.2"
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
        LogisticRegression,
        OneHotEncoder,
        RandomForestRegressor,
        StandardScaler,
        make_pipeline,
        mo,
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

    # Question and Context

    *~150 words, 20 points*

    *State the question your team set out to answer and say who would care about the answer. A good question names a population, a measurement and a comparison or relationship, and it can come out more than one way. If your question changed after the proposal, please say how and why; a question that narrowed once you saw the data is usually a better one. We will give most marks to a question the data can answer, scoped to what your team could do in six weeks.*

    ### Question

    Does adding the LLM-generated exercise variables (`exercise_type` and `exercise_rigor`) improve the model, and by how many fatigue points?

    [EDIT?]


    ### Context

    Fatigue is often blamed on hours slept, but the habits around bedtime may matter too. College students balancing coursework and late-night screen use would care which of these habits matter most, since they could change them without giving up their digital lives. Also, people increasingly use LLMs to generate or extend datasets, and it is worth knowing whether generated columns add value or only reiterate what the data already contained.

    Our data is synthetic at two levels. The original dataset is a Kaggle simulation of 8,500 adults with 23 variables, covering evening habits, caffeine, sleep metrics, and two outcomes `next_day_fatigue_score` and `sleep_debt_category.` We then used Claude to add three columns (`exercise_type,` `exercise_rigor,` and `sleep_hrv`), prompting it to ground each value in existing columns. Our findings then describe patterns in simulated data, not real sleep patterns.

    [ADD IN IF THE QUESTION CHANGED & HOW]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Exploratory Data Analysis

    *~400 words, 45 points*

    *Describe the data honestly before you model it. Show the distributions of the variables your question depends on, how much is missing and whether the missingness looks random, and the outliers, with a judgement about whether each is real or an artifact. Please say what surprised you, because that is usually where the analysis should have changed course, and say whether it did. We will give most marks to EDA whose findings change what you do in the analysis, and few marks to a plot of every column with nothing said about any of them. This is not the place for a tour-de-force demonstration of your visualization abilities.*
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
    # KAGGLE DATASET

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
    # AI-GENERATED EXTENSION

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
def _(ai_df, kaggle_df, pd):
    # Cell 4
    # FINALIZED SYNTHETIC DATASET

    # Merge Datasets
    df = pd.merge(kaggle_df, ai_df, on="user_id")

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

    Since the original dataset is synthetic, and our additional columns are also artificially generated, our exploratory data analysis did not include as much data cleaning as a standard dataset would. As shown in code cells 2 and 3, all columns in both the the original Kaggle dataset and the AI-generated extention show a full 8500 non-null values out of 8500 total records.
    """)
    return


app._unparsable_cell(
    r"""
    df.isna*(.sum())
    """,
    name="_"
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## AI-Generated Dataset Exploration & Visualizations
    """)
    return


@app.cell
def _():
    return


@app.cell
def _(ai_df):
    # Cell _
    # sleep_hrv Summary

    print("sleep_hrv Summary")
    print()
    ai_df["sleep_hrv"].describe().round(1)
    return


@app.cell
def _(ai_df):
    # Cell _
    # sleep_hrv Summary by Rigor

    print("sleep_hrv Summary by Exercise Rigor")
    ai_df.groupby("exercise_rigor")["sleep_hrv"].agg(["count", "mean", "median"]).round(1).loc[["low", "moderate", "high"]]
    return


@app.cell
def _(ai_df, plt):
    # Cell _
    # Visualizations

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
    # Cell _
    # Correlation Matrix (Kaggle Cols & AI-Generated Cols)

    print("Correlations Between Kaggle Columns & AI-Generated Columns")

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
    # Cell _
    # AI Cols Based on Kaggle Cols?

    df.groupby("exercise_rigor")["physical_activity_min"].agg(["count", "mean", "median"]).round(1).loc[["low", "moderate", "high"]]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Looking at the distributions of our AI-Generated Dataset, `exercise_type` is uneven (aerobic 32%, strength 31%, flexibility 26%, balance 11%), `exercise_rigor` is 40% low, 37% moderate and 23% high, and `sleep_hrv` is right-skewed (mean 48.8 ms, median 47.3). `sleep_hrv` rises with rigor, from 43.6 ms for low to 57.6 for high. The LLM built this pattern in, so it is a designed correlation, not evidence of a real physiological effect.

    **Surprising Discoveries:** Rather than generating randomly, the LLM appears to have derived its new columns from the Kaggle columns. `exercise_rigor` tracks `physical_activity_min` (r = 0.66) and is near zero with the evening behaviors. `sleep_hrv` correlates with deep sleep % (0.50), sleep efficiency (0.45), age (-0.37) and caffeine intake (-0.36). Exercise type tracks age, where strength training is 42% of people aged 25 and under and 0% of those over 55.

    **Analysis Changes:** While we expected the generated columns to add predictive power for fatigue, the exercise rigor correlates only -0.04 with fatigue, so we expect the exercise variables to add little. `sleep_hrv` is the exception (r = -0.47 with fatigue), but it is derived from existing sleep and evening columns, so we will test it with and without them. This influenced us to then widen our question, expanding beyond whether AI-generated data would improve a fatigue model, to include [INCLUDE EXTENSION HERE AFTER NEXT DISUCSSION]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Merged Dataset Exploration & Visualizations
    """)
    return


@app.cell
def _():
    return


@app.cell
def _(df):
    # Cell _ 
    #Next-Day Fatigue Summary

    print("Next-Day Fatigue Summary")
    df["next_day_fatigue_score"].describe().round(2)
    return


@app.cell
def _(df):
    # Cell _
    #Fatigue Summary by Exercise Type

    print("Fatigue Summary by Exercise Type")

    df.groupby("exercise_type")["next_day_fatigue_score"].agg(
        ["count", "mean", "median", "std"]
    ).round(2)
    return


@app.cell
def _(df):
    # Cell _ 
    #Fatigue Summary by Exercise Rigor

    print("Fatigue Summary by Exercise Rigor")

    df.groupby("exercise_rigor")["next_day_fatigue_score"].agg(
        ["count", "mean", "median", "std"]
        ).round(2).loc[["low", "moderate", "high"]]
    return


@app.cell
def _(df):
    # Cell _
    #Correlation Between Sleep HRV and Fatigue 

    print("Correlation Between Sleep HRV and Fatigue")

    df[["sleep_hrv", "next_day_fatigue_score"]].corr().round(2)

    return


@app.cell
def _(df, plt):
    # Cell _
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
    Across the 8,500 observations, the average next-day fatigue score was 4.55 with a standard deviation of 0.95. Comparing the exercise types, balance exercise had the highest average fatigue score of 4.77 while strength training had the lowest average score of 4.49. It is important to note that these differences between exercise types were fairly small.

    Exercise rigor showed less variation, with only a 0.10 point difference between low and high rigor. Sleep HRV had a moderate negative correlation of -0.47 with fatigue. These findings suggest to us that HRV may be more useful in predicting fatigue levels than the other two AI generated variables. However, despite this, we still need to determine whether these two variables provide additional predictive value to our model in some other way beyond what the original dataset already displays to us.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Outliers
    """)
    return


@app.cell
def _(df, plt):
    # Cell _
    # Outliers

    _fig, _axes = plt.subplots(1,3, figsize=(13,4))

    #Fatigue outliers
    _axes[0].boxplot(df["next_day_fatigue_score"])
    _axes[0].set_title("Next-Day Fatigue")
    _axes[0].set_ylabel("Fatigue Score")

    #Sleep HRV outliers
    _axes[1].boxplot(df["sleep_hrv"])
    _axes[1].set_title("Sleep HRV")
    _axes[1].set_ylabel("HRV (ms)")

    #Physical Activity outliers
    _axes[2].boxplot(df["physical_activity_min"])
    _axes[2].set_title("Physical Activity")
    _axes[2].set_ylabel("Minutes")

    plt.tight_layout()
    _fig
    return


@app.cell
def _(df):
    # Counts

    for _col in ["next_day_fatigue_score", "sleep_hrv", "physical_activity_min"]:
        _q1 = df[_col].quantile(0.25)
        _q3 = df[_col].quantile(0.75)
        _iqr = _q3 - _q1

        _lower = _q1 - 1.5 * _iqr
        _upper = _q3 + 1.5 * _iqr

        _outliers = df[(df[_col] < _lower) | (df[_col] > _upper)]

        print(_col)

        print("Lower bound:" , round(_lower, 2))
        print("Upper bound:", round(_upper, 2))


        #Outlier count
        print("Number of outliers:", len(_outliers))
        print("Percentage:", round(len(_outliers) / len(df) * 100, 2), "%")
        print()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    I used boxplots and the interquartile range to identify outlifers. By doing this, it appears there are 67 outliers (0.79%) for next-day fatigue, 121 outliers (1.42%) for sleep HRV, and 405 outliers (4.76%) for physcial activity. Physical activity had the highest percentage of outliers at 4.76%, but exercising for more than 93 minutes, for example, isn't exactly out of the ordinary.

    Since both of these datasets were generated, one a simulation and one with an AI tool, it is difficult for us to determine whether the extreme values are demonstrative of realistic behavior or if there were mistakes in the generation process. It is best to retain these observations as just being classified as an outlier doesn't automatically mean there is an error. By choosing to keep these, this allows us to draw conclusions despite knowing that these outliers are here which could give us meaningful insights we would have otherwise lost.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Group and Aggregate
    """)
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


@app.cell
def _(df, pd):
    pd.crosstab(df['exercise_type'], df['exercise_rigor'], margins=True)
    return


@app.cell
def _(df):
    print(df.groupby('exercise_type')['next_day_fatigue_score'].agg(['count', 'mean', 'std']).round(2))
    print(df.groupby('exercise_rigor')['next_day_fatigue_score'].agg(['count', 'mean', 'std']).round(2))
    return


@app.cell
def _(df):
    df.pivot_table(index="exercise_type", columns="exercise_rigor", values="next_day_fatigue_score", aggfunc="mean").round(2)
    return


@app.cell
def _(df):
    # Cell 9
    # Benchmark: Fatigue by Sleep Debt Category

    df.groupby("sleep_debt_category")["next_day_fatigue_score"].agg(["count", "mean", "std"]).round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The exercise groups are unevenly sized and strongly linked. Strength training skews toward high and moderate rigor, while flexibility and balance skew toward low, and two cells (balance/high, n=22; flexibility/high, n=65) are very small. Mean next-day fatigue differs little across groups: by type it ranges from 4.49 to 4.77 (std ≈ 0.95), and by rigor from 4.48 to 4.58. Balance exercise is highest, but the type-by-rigor pattern is inconsistent and the most extreme cell rests on 22 observations. We will therefore treat type and rigor cautiously because they overlap.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Analysis

    *~450 words, 55 points*

    *Carry out at least one inferential or model-based analysis, such as a hypothesis test, a regression, a clustering or a classifier. The method should be the one your question and your data can support, which is not always the most advanced one the course has covered. Check its assumptions, report its results in units a reader can use, and say what the result means for your question. We will give most marks to a method that suits the question, applied correctly, with its output interpreted rather than pasted.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Regression
    """)
    return


@app.cell
def _(df):
    df.columns
    return


@app.cell
def _(
    ColumnTransformer,
    LogisticRegression,
    OneHotEncoder,
    RandomForestRegressor,
    StandardScaler,
    make_pipeline,
):
    # Cell _

    # [put more cells and markdown here for the regression]
    # random forest & either ols or knn 

 
    # exclude next_day_fatigue_score, sleep_debt_category,

    _numeric = ['age', 'bedtime_hour', 'screen_time_before_bed_min',
                'screen_brightness_pct', 'blue_light_filter_on', 'caffeine_intake_mg',
                'caffeine_last_hour', 'physical_activity_min', 'room_temperature_f',
                'ambient_noise_db', 'sleep_onset_latency_min', 'total_sleep_hours',
                'rem_sleep_pct', 'deep_sleep_pct', 'awakenings_count']
    _categorical = ['gender', 'chronotype', 'occupation', 'primary_app_category']

    standard_features = _numeric, _categorical
    full_features = _numeric + ['sleep_hrv'], _categorical + ['exercise_type', 'exercise_rigor']

    cols = _numeric + _categorical
    full_cols = _numeric + ['sleep_hrv'] + _categorical + ['exercise_type', 'exercise_rigor']

    def prepare(numeric_step, numeric, categorical):
        return ColumnTransformer([('numeric', numeric_step, numeric),
                                  ('categorical', OneHotEncoder(handle_unknown='ignore'),
                                   categorical)], verbose_feature_names_out=False)


    def pipeline(data, feature_set, target, method):
        numeric, categorical = feature_set
        if method == 'rfr':
            step = 'passthrough'
            function = RandomForestRegressor(n_estimators=250, random_state=0)
        elif method == 'lgr':
            step = StandardScaler()
            function = LogisticRegression(max_iter=2000)
        model = make_pipeline(prepare(step, numeric, categorical), function)
        return model.fit(data[numeric + categorical], data[target])


    return cols, full_cols, full_features, pipeline, standard_features


@app.cell
def _(df, full_features, pipeline, standard_features, train_test_split):
    # rfr regressions
    # target: next_day_fatigue_score

    df_train, df_test = train_test_split(df, test_size=0.25, shuffle=True, random_state=0)
    standard_rfr = pipeline(df_train, standard_features, 'next_day_fatigue_score', 'rfr')
    standard_rfr_predict = standard_rfr.predict(df_test)

    full_rfr = pipeline(df_train, full_features, 'next_day_fatigue_score', 'rfr')
    full_rfr_predict = full_rfr.predict(df_test)


    return df_test, df_train, full_rfr, standard_rfr


@app.cell
def _(cols, df_test, full_cols, full_rfr, standard_rfr):
    standard_rfr.score(df_test[cols], df_test['next_day_fatigue_score']), full_rfr.score(df_test[full_cols], df_test['next_day_fatigue_score'])
    return


@app.cell
def _(df_test, df_train, full_features, pipeline, standard_features):
    standard_lgr = pipeline(df_train, standard_features, 'sleep_debt_category', 'lgr')
    standard_lgr_predict = standard_lgr.predict(df_test)


    full_lgr = pipeline(df_train, full_features, 'sleep_debt_category', 'lgr')
    full_lgr_predict = full_lgr.predict(df_test)

    standard_lgr_predict, full_lgr_predict
    return full_lgr, standard_lgr


@app.cell
def _(cols, df_test, full_cols, full_lgr, standard_lgr):
    standard_lgr.score(df_test[cols], df_test['sleep_debt_category']), full_lgr.score(df_test[full_cols], df_test['sleep_debt_category'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hypothesis Test
    """)
    return


@app.cell
def _():
    # Cell _ 

    # [put more cells and markdown here for the hypothesis test]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Uncovering AI Variable Patterns
    """)
    return


@app.cell
def _(df, pd):
    # Cell _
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
    # Cell _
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
    # Cell _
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


@app.cell
def _(df):
    df.columns
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Limitations

    *~250 words, 30 points*

    *Say what your analysis cannot support and why: what the data do not cover, which assumptions held only approximately or not at all, and what a sceptical reader would want to see before believing your conclusion, and then say what you would do with more time or better data. We will give most marks to limitations specific to your analysis, and few to ones that could be written about anybody’s project, such as “the sample may not be representative”, unless you say how it is unrepresentative and how that would affect your result.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    # Decision We Would Defend

    *~250 words, 30 points*

    *Choose the single analytical decision your team would defend, and the alternative you rejected. Please write this section in the same way as a DoU memo: name the cell where you made the choice, quote the numbers your notebook produced under both versions, and argue against the alternative in its strongest form. We will give most marks to a decision that changed the result, defended with numbers from your own notebook.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
