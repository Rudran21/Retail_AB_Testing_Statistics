# Retail Pricing Strategy Evaluation  
## A/B Testing & ANOVA-Based Statistical Analysis

---

## Project Overview
This project evaluates the effectiveness of promotional pricing strategies in a retail environment using hypothesis-driven statistical analysis. Instead of relying on intuition or descriptive trends, the analysis applies **A/B testing, ANOVA, post-hoc testing, and effect size measurement** to determine whether discounts meaningfully influence customer purchase behavior.

The focus of this project is on **statistical rigor, correct experimental design, and business interpretation**, making it particularly relevant for analytics, consulting, and strategy-oriented roles.

---

## Business Problem
Retail companies frequently use discounts to boost sales volume. However, excessive discounting can erode margins without delivering meaningful gains.

This project addresses the following questions:
- Do promotions significantly increase purchase quantity?
- Do different discount levels lead to different purchasing outcomes?
- Are statistically significant results also practically meaningful?
- How should pricing strategies be designed based on evidence rather than intuition?

---

## Dataset
**Retail Sales and Customer Demographics Dataset**  
- Source: Kaggle  
- Nature: Synthetic (designed to reflect real-world retail transactions)  
- Size: 1,000 transactions  

**Key Features**
- Customer demographics: Age, Gender  
- Product information: Product Category, Price per Unit  
- Transaction details: Quantity, Total Amount, Date  

> **Note:**  
> Although the dataset is synthetic, the emphasis of this project is on **methodology, statistical reasoning, and decision-making**, which are transferable to real-world business problems.

---

## Methodology & Statistical Techniques

### 1. Exploratory Data Analysis (EDA)
- Data integrity checks (missing values, data types)
- Visual outlier inspection with business context
- Distribution analysis using histograms and KDE plots
- Normality assessment using Shapiro–Wilk tests

---

### 2. A/B Testing
**Objective**  
Evaluate whether promotional pricing leads to a significant change in purchase quantity.

**Approach**
- Simulated randomized experiment (control vs treatment)
- Assumption checks:
  - Normality (visual + statistical)
  - Homogeneity of variance (Levene’s test)
- Independent two-sample t-test
- Practical significance measured using **Cohen’s d**

**Key Finding**
- No statistically or practically significant difference between control and treatment groups

---

### 3. ANOVA & Post-Hoc Analysis
**Objective**  
Compare purchase quantity across multiple discount levels.

**Approach**
- One-way ANOVA
- Homogeneity of variance testing
- Tukey HSD post-hoc analysis
- Effect size measurement using **Eta Squared (η²)**

**Key Findings**
- Statistically significant differences across discount levels
- Differences driven primarily by high vs low discount strategies
- Overall practical impact was very small

---

## Project Structure


Retail_AB_Testing_Statistics/
│
├── data/
│ ├── raw/
│ │ └── retail_sales.csv
│ └── processed/
│ └── retail_cleaned.csv
│
├── notebooks/
│ ├── 01_problem_and_hypotheses.ipynb
│ ├── 02_data_cleaning_and_eda.ipynb
│ ├── 03_ab_testing.ipynb
│ ├── 04_anova_posthoc.ipynb
│ └── 05_business_recommendations.ipynb
│
├── src/
│ └── utils.py
│
└── README.md

- The `src/` directory contains reusable statistical utilities to support experiment design and inference, ensuring clean and modular notebooks.

---

## Key Results Summary

**A/B Testing**
- t-test: Not statistically significant  
- Effect size (Cohen’s d): ≈ -0.02 (negligible)

**ANOVA**
- One-way ANOVA: Statistically significant  
- Tukey HSD: Significant difference between high and low discount levels  
- Effect size (η²): ≈ 0.008 (very small practical impact)

---

## Business Insights
- Blanket discounting does not meaningfully increase purchase quantity.
- Higher discounts may outperform low discounts statistically, but the practical impact is minimal.
- Discounting alone is a weak lever for driving customer volume.
- Businesses should consider complementary strategies such as:
  - Targeted promotions
  - Customer segmentation
  - Product bundling
  - Value-based pricing

---

## Key Learnings
- Statistical significance does not guarantee business significance.
- Effect size metrics are critical for decision-making.
- Proper assumption testing is essential before drawing conclusions.
- Null or negative results provide valuable business insights.

---

## Tools & Technologies
- Python
- pandas, numpy
- scipy, statsmodels
- matplotlib, seaborn
- Jupyter Notebook

---

## Why This Project Matters
This project demonstrates:
- Strong understanding of inferential statistics
- Correct application of A/B testing and ANOVA
- Ability to design and validate experiments
- Translation of statistical results into business recommendations
- A professional, reproducible analytics workflow

---


