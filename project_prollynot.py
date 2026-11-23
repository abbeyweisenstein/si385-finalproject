# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.23.3",
#     "pandas>=3.1.1",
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

    return mo, pd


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

    ## Question and Context

    *~150 words, 20 points*

    *State the question your team set out to answer and say who would care about the answer. A good question names a population, a measurement and a comparison or relationship, and it can come out more than one way. If your question changed after the proposal, please say how and why; a question that narrowed once you saw the data is usually a better one. We will give most marks to a question the data can answer, scoped to what your team could do in six weeks.*

    ### Question

    Does adding the LLM-generated exercise variables (`exercise_type` and `exercise_rigor`) improve the model, and by how many fatigue points?

    ### Context

    [insert here]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Exploratory Data Analysis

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
    ### Data Cleaning Discussion

    [insert disclosure/discussion here]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualizations (AI-Generated and Merged Dataset)
    """)
    return


@app.cell
def _():
    # Cell 5
    # AI-Generarted Dataset Visualizations

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    [insert interpretation here]
    """)
    return


@app.cell
def _():
    # Cell 6 
    # Merged Dataset Visualizations

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    [insert interpretation here]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outliers
    """)
    return


@app.cell
def _():
    # Cell 7
    # Outliers

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    [insert interpretation here]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Group and Aggregate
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
def _(df, pd):
    # Cell 9
    # Benchmark: Fatigue by Sleep Debt Quartile

    df.groupby(pd.qcut(df["sleep_debt_category"], 4))["fatigue_score"].agg(["count", "mean"]).round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Analysis

    *~450 words, 55 points*

    *Carry out at least one inferential or model-based analysis, such as a hypothesis test, a regression, a clustering or a classifier. The method should be the one your question and your data can support, which is not always the most advanced one the course has covered. Check its assumptions, report its results in units a reader can use, and say what the result means for your question. We will give most marks to a method that suits the question, applied correctly, with its output interpreted rather than pasted.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Limitations

    *~250 words, 30 points*

    *Say what your analysis cannot support and why: what the data do not cover, which assumptions held only approximately or not at all, and what a sceptical reader would want to see before believing your conclusion, and then say what you would do with more time or better data. We will give most marks to limitations specific to your analysis, and few to ones that could be written about anybody’s project, such as “the sample may not be representative”, unless you say how it is unrepresentative and how that would affect your result.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Decision We Would Defend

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
