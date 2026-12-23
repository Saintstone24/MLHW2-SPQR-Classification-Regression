#!/usr/bin/env python3

import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from pathlib import Path



def visualize_findings(df, suffix="", save=False):

    print("="*25+" DF INFO "+"="*25)
    print(df.info())
    print("="*25+" DF MEM USG "+"="*25)
    print(df.memory_usage())
    print("="*50)

    density_df = pd.DataFrame({
        'total_images': df.groupby('class')['filename'].count(),
        'unique_files': df.groupby('class')['filename'].nunique()
    })
    # Set style
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    base_color = '#16b8f3'
    secondary_color = '#e44d2e'

    # 1. Class distribution per filename
    class_count_per_filename = df.groupby('filename')['class'].nunique()
    sns.histplot(class_count_per_filename, ax=axes[0,0], color=base_color)
    axes[0,0].set_title('Unique Classes per File')
    axes[0,0].set_xlabel('Number of Classes')
    axes[0,0].set_ylabel('File Count')
    axes[0,0].axvline(class_count_per_filename.mean(), color=secondary_color, linestyle='--', label=f'Avg: {class_count_per_filename.mean():.1f}')

    # 2. Total objects per filename
    total_counts = df.groupby('filename')['class'].count()
    sns.histplot(total_counts, ax=axes[0,1], color=base_color, kde=True)
    axes[0,1].set_title('Total objects per File')
    axes[0,1].set_xlabel('Number of objects')
    axes[0,1].set_ylabel('File Count')
    axes[0,1].axvline(total_counts.mean(), color=secondary_color, linestyle='--', label=f'Avg: {total_counts.mean():.1f}')

    # 3. Top classes by total images
    top_classes = density_df.nlargest(10, 'total_images')
    sns.barplot(data=top_classes.reset_index(), x='total_images', y='class', ax=axes[1,0], color=base_color)
    axes[1,0].set_title('Classes by Image Count')
    axes[1,0].set_xlabel('Total Images')

    # 4. Upper/Lower comparison
    upper_lower_data = pd.DataFrame({
        'Type': ['Upper', 'Lower'],
        'Count': [
            df['filename'].str.contains('upper', case=False, na=False).sum(),
            df['filename'].str.contains('lower', case=False, na=False).sum()
        ]
    })
    sns.barplot(data=upper_lower_data, x='Type', y='Count', ax=axes[1,1], color=base_color)
    axes[1,1].set_title('Upper vs Lower Image Count')

    plt.tight_layout()
    plt.show()

    # Also create a summary table visualization
    fig2, ax = plt.subplots(figsize=(10, 4))
    ax.axis('tight')
    ax.axis('off')

    summary_data = [
        ["Total Files", df['filename'].nunique()],
        ["Classes", df['class'].unique()],
        ["Total Objects", len(df)],
        ["Avg Classes/File", f"{class_count_per_filename.mean():.1f}"],
        ["Avg Objects/File", f"{total_counts.mean():.1f}"],
        ["Max Classes in File", f"{class_count_per_filename.max()} ({class_count_per_filename.idxmax()})"],
        ["Max Objects in File", f"{total_counts.max()} ({total_counts.idxmax()})"],
        ["Upper Images Objects", upper_lower_data.loc[0, 'Count']],
        ["Lower Images Objects", upper_lower_data.loc[1, 'Count']]
    ]

    table = ax.table(cellText=summary_data, loc='center', cellLoc='left')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title('Dataset Summary', pad=20)
    plt.show()
    if(save):
        dataset_statistics_filename = "dataset_visualization"+suffix+".png"
        dataset_tablesummary_filename = "dataset_summary"+suffix+".png"
        print("Saving both the table and the diagrams")
        fig.savefig(dataset_statistics_filename, dpi=150, bbox_inches='tight')
        print(f"Diagrams saved in {dataset_statistics_filename}")
        fig2.savefig(dataset_tablesummary_filename, dpi=150, bbox_inches='tight')
        print(f"Table saved in {dataset_tablesummary_filename}")

def sanity_check(df):
    print(">>> SANITY CHECK BEGIN\n")

    # Get directory where script is located
    script_dir = Path(__file__).parent.parent
    # Find images directory
    target_dir = script_dir / "spqr_dataset" / "images"
    # Convert target_dir to Path and get all image files
    target_path = Path(target_dir)
    existing_files = set(file.name for file in target_path.iterdir() if file.is_file())
    # Get unique filenames from dataframe
    files_in_df = set(df['filename'].unique())
    # Find missing files (simple set difference operation)
    missing_files = files_in_df - existing_files

    print(f"Total elements of the received df: {len(df)}")
    print(f"Total files found missing: {len(missing_files)}")

    # Save missing files to a text file
    if missing_files:
        output_path = script_dir / "missing_filenames.txt"
        with open(output_path, "w") as f:
            for filename in missing_files:
                f.write(f"{filename}\n")
        print(f"Full list of missing files saved to: {output_path}")

    # Count removed rows before deletion
    removed_rows = df['filename'].isin(missing_files).sum()
    removed_files = len(missing_files)

    # Remove rows with missing files
    df = df[~df['filename'].isin(missing_files)]

    print(f"Removed {removed_files} files and {removed_rows} rows")
    print(f"Final df size: {len(df)}")

    print("printing some of the files which were not found:")
    # Note: .pop() removes items from the set, so we do this last
    for i in range(10):
        if(len(missing_files)<1):
            break
        print(f"{i}: {missing_files.pop()}")

    print("\n>>> SANITY CHECK END")
    return df

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", help="The .csv file containing the image names and lables")
    args = parser.parse_args()
    df = pd.read_csv(args.manifest)
    df = sanity_check(df)
    #df.to_csv('corrected_manifest.csv', index=False)
    #visualize_findings(df, suffix="_purged_df")

if __name__ == "__main__":
    main()
