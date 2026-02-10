
import pandas as pd
import matplotlib.pyplot as plt

def analyze_survey():
    input_file = 'Alternative CPA Pathways Survey_December 31, 2025_09.45.csv'
    output_csv = 'hardest_to_replace_summary.csv'
    output_png = 'program_value_analysis.png'

    # Load data
    # The first row (header=0) contains the Q codes.
    # The second row (index 1) contains the question text.
    # We want to use the Q codes as columns, but skip the second row which is question text.
    try:
        df = pd.read_csv(input_file, header=0)
        # Drop the second row (index 0 in the dataframe if read with header=0)
        # Wait, if header=0, then the first line is columns. The second line is row 0.
        # Let's verify this assumption.
        # If the file looks like:
        # Q1, Q2...
        # Text1, Text2...
        # Val1, Val2...

        # pd.read_csv(header=0) will make Q1, Q2 columns. Row 0 will be Text1, Text2.
        # So we need to drop row 0.
        df = df.iloc[1:].reset_index(drop=True)
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
        return

    # Column Mapping
    column_map = {
        'Q24_1': "CPA Exam Preparation",
        'Q24_2': "Networking (Peers & Alumni)",
        'Q24_3': "Interaction with Faculty",
        'Q24_4': "Technical Accounting Skills",
        'Q24_5': "Soft Skills (Leadership/Comm)",
        'Q24_6': "Internship & Recruitment"
    }

    # Select relevant columns
    cols_to_use = list(column_map.keys())

    # Check if columns exist
    missing_cols = [c for c in cols_to_use if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in the input file: {missing_cols}")
        print(f"Available columns: {df.columns.tolist()}")
        return

    df_subset = df[cols_to_use].copy()

    # Rename columns
    df_subset.rename(columns=column_map, inplace=True)

    # Convert to numeric
    # Coerce errors to NaN in case there are non-numeric responses
    for col in df_subset.columns:
        df_subset[col] = pd.to_numeric(df_subset[col], errors='coerce')

    # Drop rows with all NaNs in these columns (optional, but good practice if there are empty responses)
    df_subset.dropna(how='all', inplace=True)

    if df_subset.empty:
        print("Error: No data available after processing.")
        return

    # Calculate Mean Rank
    # Note: 1 = Most Beneficial/Hardest to Replace; 6 = Least
    mean_ranks = df_subset.mean()

    # Calculate percentage of #1 rankings
    # Count how many times each feature got a 1
    count_first_choice = (df_subset == 1).sum()
    total_responses = df_subset.count() # Count of non-NA values per column

    # Avoid division by zero
    percent_first_choice = (count_first_choice / total_responses) * 100

    # Create Summary DataFrame
    summary_df = pd.DataFrame({
        'Mean Rank': mean_ranks,
        '% Ranked #1': percent_first_choice
    })

    # Sort by Mean Rank (ascending, since lower is "Hardest to Replace")
    summary_df.sort_values(by='Mean Rank', ascending=True, inplace=True)

    # Save Summary CSV
    summary_df.to_csv(output_csv)
    print(f"Summary saved to {output_csv}")
    print(summary_df)

    # Visualization
    plt.figure(figsize=(10, 6))

    # We want the "best" (lowest rank) at the top.
    # Horizontal bar charts typically plot from bottom to top.
    # If we want the top item (lowest mean) at the top of the chart,
    # we should invert the order for plotting.
    plot_data = summary_df.sort_values(by='Mean Rank', ascending=False)

    bars = plt.barh(plot_data.index, plot_data['Mean Rank'], color='skyblue')

    plt.xlabel('Average Ranking (1 = Hardest to Replace)')
    plt.title('Hardest to Replace Graduate Program Features')
    plt.grid(axis='x', linestyle='--', alpha=0.7)

    # Add value labels to the bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.05, bar.get_y() + bar.get_height()/2, f'{width:.2f}',
                 ha='left', va='center')

    plt.tight_layout()
    plt.savefig(output_png)
    print(f"Chart saved to {output_png}")

if __name__ == "__main__":
    analyze_survey()
