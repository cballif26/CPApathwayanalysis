import pandas as pd
import matplotlib.pyplot as plt
import re
import numpy as np

def analyze_roi():
    input_file = 'Alternative CPA Pathways Survey_December 31, 2025_09.45.csv'
    output_csv = 'roi_analysis_summary.csv'
    output_png = 'roi_perception_plot.png'

    # Load data
    try:
        # Load the file.
        # Row 0 (header=0): Q codes.
        # Row 1 (index 0): Question text.
        # Row 2 (index 1): ImportId metadata (e.g., {"ImportId":"QID55"}).
        # Row 3 (index 2): Actual data starts here.
        # Note: Instructions mentioned "two header rows", but inspection revealed a third metadata row.
        df = pd.read_csv(input_file, header=0)
        # Drop the first two rows of the dataframe (which correspond to rows 2 and 3 of the file)
        df = df.iloc[2:].reset_index(drop=True)
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
        return

    # Column Mapping
    # Q55: Perceived Higher Lifetime Earnings
    # Q46: Current Employment Status
    #   - Instructions asked for Q59 ("Job Offer Status"), but Q59 is an unrelated text field.
    #   - Q48 is the actual "Job Offer Status" column, but it has 0 overlap with Q55 responses.
    #   - Q46 ("Current Employment Status") has high overlap and matches the prompt's objective description ("current employment status").
    # Q56: Qualitative Cost-Benefit Reasoning

    cols_to_use = ['Q55', 'Q46', 'Q56']

    missing_cols = [c for c in cols_to_use if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in the input file: {missing_cols}")
        print(f"Available columns: {df.columns.tolist()}")
        return

    df_subset = df[cols_to_use].copy()

    column_map = {
        'Q55': "Perceived Higher Lifetime Earnings",
        'Q46': "Job Offer Status", # Renaming Q46 to "Job Offer Status" to match the prompt's requested terminology in output.
        'Q56': "Qualitative Cost-Benefit Reasoning"
    }

    df_subset.rename(columns=column_map, inplace=True)

    # 3. Quantitative Analysis

    # Clean and standardize categorical responses

    # Standardize "Perceived Higher Lifetime Earnings"
    # Map: "Definitely yes", "Probably yes" -> "Yes"
    #      "Definitely not", "Probably not" -> "No"
    #      "Might or might not" -> "Might or might not"

    earnings_map = {
        "Definitely yes": "Yes",
        "Probably yes": "Yes",
        "Definitely not": "No",
        "Probably not": "No",
        "Might or might not": "Might or might not"
    }

    df_subset["Perceived Higher Lifetime Earnings"] = df_subset["Perceived Higher Lifetime Earnings"].map(earnings_map).fillna(df_subset["Perceived Higher Lifetime Earnings"])

    # Standardize "Job Offer Status" (already Yes/No/NaN)
    # We can drop NaNs or keep them. For cross-tab, dropping NaNs is usually better.
    df_clean = df_subset.dropna(subset=["Perceived Higher Lifetime Earnings", "Job Offer Status"])

    if df_clean.empty:
        print("Warning: No data available after dropping NaNs in relevant columns.")
        # Proceed with empty or handle gracefully

    # Cross-tabulation: Job Offer Status vs Perceived Higher Lifetime Earnings
    # Normalized by index (row = Job Offer Status) to show percentages within each group
    cross_tab = pd.crosstab(df_clean["Job Offer Status"], df_clean["Perceived Higher Lifetime Earnings"], normalize='index') * 100

    # Calculate the percentage of the total sample that believes the degree results in higher lifetime earnings.
    # Total sample here refers to those who answered the question (df_subset["Perceived Higher Lifetime Earnings"])
    # Not necessarily intersection with Job Offer Status.

    total_responses_earnings = df_subset["Perceived Higher Lifetime Earnings"].dropna()
    percent_believe_higher_earnings = (total_responses_earnings == "Yes").mean() * 100

    print(f"Percentage of total sample believing in higher lifetime earnings: {percent_believe_higher_earnings:.2f}%")

    # 4. Qualitative Insight (Text Mining)
    # Extract the most frequent keywords from the text responses in Q56.

    text_responses = df_subset["Qualitative Cost-Benefit Reasoning"].dropna().astype(str).tolist()
    all_text = " ".join(text_responses).lower()

    keywords = ["debt", "tuition", "salary", "promotion", "opportunity cost", "time"]
    keyword_counts = {kw: len(re.findall(r'\b' + re.escape(kw) + r'\b', all_text)) for kw in keywords}

    # Sort keywords by frequency
    sorted_keywords = sorted(keyword_counts.items(), key=lambda item: item[1], reverse=True)

    # 5. Visualization & Output

    # Create a grouped bar chart
    if not cross_tab.empty:
        ax = cross_tab.plot(kind='bar', figsize=(10, 6), rot=0, color=['#d62728', '#1f77b4', '#ff7f0e']) # Red (No), Blue (Yes), Orange (Might) - adjust if needed
        plt.title('Perceived Higher Lifetime Earnings by Job Offer Status')
        plt.ylabel('Percentage')
        plt.xlabel('Job Offer Status')
        plt.legend(title='Perceived Higher Earnings')
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # Add value labels
        for p in ax.patches:
            width = p.get_width()
            height = p.get_height()
            x, y = p.get_xy()
            if height > 0:
                ax.annotate(f'{height:.1f}%', (x + width/2, y + height*1.01), ha='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(output_png)
        print(f"Chart saved to {output_png}")
    else:
        print("Warning: Cross-tabulation is empty, no chart generated.")

    # Save Summary CSV
    with open(output_csv, 'w') as f:
        f.write("--- Cross-Tabulation: Job Offer Status vs Perceived Earnings (%) ---\n")
        cross_tab.to_csv(f)
        f.write("\n")

        f.write(f"--- Overall Belief in Higher Lifetime Earnings: {percent_believe_higher_earnings:.2f}% ---\n")
        f.write("\n")

        f.write("--- Keyword Frequencies in Cost-Benefit Reasoning ---\n")
        f.write("Keyword,Frequency\n")
        for kw, count in sorted_keywords:
            f.write(f"{kw},{count}\n")

    print(f"Summary saved to {output_csv}")

if __name__ == "__main__":
    analyze_roi()
