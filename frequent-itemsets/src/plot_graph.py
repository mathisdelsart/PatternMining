import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import pandas as pd

def candidates_generated_and_filtering_plot(filepath_naive, filepath_optimized, name_dataset, show_plot=False):
    colors = {
        "Naive": "blue",
        "Optimized": "green"
    }
    
    df_naive = pd.read_csv(filepath_naive)
    df_optimized = pd.read_csv(filepath_optimized)

    iterations_times = range(len(df_optimized["CandidatesGenerated"]))
    iterations = range(len(df_optimized["GenerationTime"]))
    
    naive_data = {
        "candidates_generated" : df_naive["CandidatesGenerated"],
        "candidates_filtered" :  df_naive["CandidatesFiltered"],
        "generation_time" : df_naive["GenerationTime"],
        "filtering_time" : df_naive["FilteringTime"]
    }

    optimized_data = {
        "candidates_generated" : df_optimized["CandidatesGenerated"],
        "candidates_filtered" :  df_optimized["CandidatesFiltered"],
        "generation_time" : df_optimized["GenerationTime"],
        "filtering_time" : df_optimized["FilteringTime"]
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=False)
    fig.subplots_adjust(wspace=0.3)

    axes[0].set_title("Time for the Generation and Filtering of Candidates", fontsize=18)
    axes[0].set_xlabel("Iteration (/)", fontsize=14)
    axes[0].set_ylabel("Time (seconds)", fontsize=14)
    axes[0].set_yscale("log")
    axes[0].tick_params(axis='both', labelsize=12)

    axes[1].set_title("Number of Candidates Generated and Filtered", fontsize=18)
    axes[1].set_xlabel("Iteration (/)", fontsize=14)
    axes[1].set_ylabel("Number of Candidates (/)", fontsize=14)
    axes[1].tick_params(axis='both', labelsize=12)

    axes[0].grid(True, which='both', axis='both', linestyle='--', linewidth=0.5)
    axes[1].grid(True, which='both', axis='both', linestyle='--', linewidth=0.5)

    legend_elements_times = []
    legend_elements_candidates = []

    version="Naive"
    color = colors[version]
    axes[0].plot(iterations_times, naive_data["generation_time"], label=f"{version} - Gen Time", marker='o', color=color, markersize=6, linewidth=2)
    axes[0].plot(iterations_times, naive_data["filtering_time"], label=f"{version} - Filter Time", marker='x', color=color, markersize=8, linewidth=2)
    legend_elements_times.append(mlines.Line2D([0], [0], color=color, lw=2, label=version))

    axes[1].plot(iterations, naive_data["candidates_generated"], label=f"{version} - Generated Candidates", marker='o', color=color, markersize=6, linewidth=2)
    axes[1].plot(iterations, naive_data["candidates_filtered"], label=f"{version} - Filtered Candidates", marker='x', color=color, markersize=8, linewidth=2)
    legend_elements_candidates.append(mlines.Line2D([0], [0], color=color, lw=2, label=version))

    version="Optimized"
    color = colors[version]
    axes[0].plot(iterations_times, optimized_data["generation_time"], label=f"{version} - Gen Time", marker='o', color=color, markersize=6, linewidth=2)
    axes[0].plot(iterations_times, optimized_data["filtering_time"], label=f"{version} - Filter Time", marker='x', color=color, markersize=8, linewidth=2)
    legend_elements_times.append(mlines.Line2D([0], [0], color=color, lw=2, label=version))

    axes[1].plot(iterations, optimized_data["candidates_generated"], label=f"{version} - Generated Candidates", marker='o', color=color, markersize=6, linewidth=2)
    axes[1].plot(iterations, optimized_data["candidates_filtered"], label=f"{version} - Filtered Candidates", marker='x', color=color, markersize=8, linewidth=2)
    legend_elements_candidates.append(mlines.Line2D([0], [0], color=color, lw=2, label=version))

    legend_elements_times.append(mlines.Line2D([0], [0], marker='o', color="black", label="Generation", markersize=8))
    legend_elements_times.append(mlines.Line2D([0], [0], marker='x', color="black", label="Filter", markersize=8))
    legend_elements_candidates.append(mlines.Line2D([0], [0], marker='o', color="black", label="Generation", markersize=8))
    legend_elements_candidates.append(mlines.Line2D([0], [0], marker='x', color="black", label="Filter", markersize=8))

    axes[0].legend(handles=legend_elements_times, loc="best", fontsize=14, frameon=True, facecolor='white', edgecolor='black')
    axes[1].legend(handles=legend_elements_candidates, loc="best", fontsize=14, frameon=True, facecolor='white', edgecolor='black')

    fig.suptitle(f"Comparing Candidate Generation and Filtering Time for Naive and\nOptimized Apriori Algorithms on {name_dataset} Dataset", fontsize=18, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(f"figures/apriori_version/{name_dataset}/generation_and_filtering_analysis.pdf", format="pdf", bbox_inches="tight")
    if show_plot: plt.show()
    
def plot_time_apriori_version(filepath_naive, filepath_optimized, name_dataset, show_plot=False):
    df_naive = pd.read_csv(filepath_naive)
    df_optimized = pd.read_csv(filepath_optimized)

    df_naive['Minimum Frequency'] = 100 * df_naive['Minimum Frequency']
    df_optimized['Minimum Frequency'] = 100 * df_optimized['Minimum Frequency']

    plt.figure(figsize=(12, 8))

    plt.plot(df_naive['Minimum Frequency'], df_naive['Mean Time (seconds)'], marker='o', label='Apriori - Naive', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_naive['Minimum Frequency'],
        df_naive['Mean Time (seconds)'] - df_naive['Variance (seconds^2)'] ** 0.5,
        df_naive['Mean Time (seconds)'] + df_naive['Variance (seconds^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )

    plt.plot(df_optimized['Minimum Frequency'], df_optimized['Mean Time (seconds)'], marker='s', label='Apriori - Optimized', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_optimized['Minimum Frequency'],
        df_optimized['Mean Time (seconds)'] - df_optimized['Variance (seconds^2)'] ** 0.5,
        df_optimized['Mean Time (seconds)'] + df_optimized['Variance (seconds^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    plt.yscale("log")
    plt.xlabel('Minimum Frequency (%)', fontsize=14)
    plt.ylabel('Mean Time (seconds)', fontsize=14)
    plt.title(f'Comparison of Mean Time with Variance for Apriori Algorithms\n(Naive vs Optimized) on {name_dataset} Dataset', fontsize=16, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.legend(fontsize=16)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.savefig(f"figures/apriori_version/{name_dataset}/time.pdf", format="pdf")
    if show_plot: plt.show()

def plot_memory_apriori_version(filepath_naive, filepath_optimized, name_dataset, show_plot=False):
    df_naive = pd.read_csv(filepath_naive)
    df_optimized = pd.read_csv(filepath_optimized)

    df_naive['Minimum Frequency'] = 100 * df_naive['Minimum Frequency']
    df_optimized['Minimum Frequency'] = 100 * df_optimized['Minimum Frequency']

    plt.figure(figsize=(12, 8))

    plt.plot(df_naive['Minimum Frequency'], df_naive['Mean Memory Usage (MB)'], marker='o', label='Apriori - Naive', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_naive['Minimum Frequency'],
        df_naive['Mean Memory Usage (MB)'] - df_naive['Variance Memory Usage (MB^2)'] ** 0.5,
        df_naive['Mean Memory Usage (MB)'] + df_naive['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )

    plt.plot(df_optimized['Minimum Frequency'], df_optimized['Mean Memory Usage (MB)'], marker='s', label='Apriori - Optimized', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_optimized['Minimum Frequency'],
        df_optimized['Mean Memory Usage (MB)'] - df_optimized['Variance Memory Usage (MB^2)'] ** 0.5,
        df_optimized['Mean Memory Usage (MB)'] + df_optimized['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    plt.yscale("log")
    plt.xlabel('Minimum Frequency (%)', fontsize=14)
    plt.ylabel('Mean Memory Usage (MB)', fontsize=14)
    plt.title(f'Comparison of Mean Memory Usage with Variance for Apriori Algorithms\n(Naive vs Optimized) on {name_dataset} Dataset', fontsize=16, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.legend(fontsize=16)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.savefig(f"figures/apriori_version/{name_dataset}/memory.pdf", format="pdf")
    if show_plot: plt.show()

def plot_time_apriori_eclat(filepath_apriori, filepath_eclat, name_dataset, show_plot=False):

    df_apriori = pd.read_csv(filepath_apriori)
    df_eclat = pd.read_csv(filepath_eclat)

    df_apriori['Minimum Frequency'] = 100 * df_apriori['Minimum Frequency']
    df_eclat['Minimum Frequency'] = 100 * df_eclat['Minimum Frequency']

    plt.figure(figsize=(12, 8))

    plt.plot(df_apriori['Minimum Frequency'], df_apriori['Mean Time (seconds)'], marker='o', label='Apriori', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_apriori['Minimum Frequency'],
        df_apriori['Mean Time (seconds)'] - df_apriori['Variance (seconds^2)'] ** 0.5,
        df_apriori['Mean Time (seconds)'] + df_apriori['Variance (seconds^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )

    plt.plot(df_eclat['Minimum Frequency'], df_eclat['Mean Time (seconds)'], marker='s', label='ECLAT', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_eclat['Minimum Frequency'],
        df_eclat['Mean Time (seconds)'] - df_eclat['Variance (seconds^2)'] ** 0.5,
        df_eclat['Mean Time (seconds)'] + df_eclat['Variance (seconds^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )
    
    plt.yscale("log")
    plt.xlabel('Minimum Frequency (%)', fontsize=14)
    plt.ylabel('Mean Time (seconds)', fontsize=14)
    plt.title(f'Comparison of Mean Time with Variance for Apriori Algorithm\nand ECLAT Algorithm on {name_dataset} Dataset', fontsize=16, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.legend(fontsize=16)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.savefig(f"figures/apriori_eclat/{name_dataset}/time.pdf", format="pdf")
    if show_plot: plt.show()

def plot_memory_apriori_eclat(filepath_apriori, filepath_eclat, name_dataset, show_plot=False):
    df_apriori = pd.read_csv(filepath_apriori)
    df_eclat = pd.read_csv(filepath_eclat)

    df_apriori['Minimum Frequency'] = 100 * df_apriori['Minimum Frequency']
    df_eclat['Minimum Frequency'] = 100 * df_eclat['Minimum Frequency']

    plt.figure(figsize=(12, 8))

    plt.plot(df_apriori['Minimum Frequency'], df_apriori['Mean Memory Usage (MB)'], marker='o', label='Apriori', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_apriori['Minimum Frequency'],
        df_apriori['Mean Memory Usage (MB)'] - df_apriori['Variance Memory Usage (MB^2)'] ** 0.5,
        df_apriori['Mean Memory Usage (MB)'] + df_apriori['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )

    plt.plot(df_eclat['Minimum Frequency'], df_eclat['Mean Memory Usage (MB)'], marker='s', label='ECLAT', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_eclat['Minimum Frequency'],
        df_eclat['Mean Memory Usage (MB)'] - df_eclat['Variance Memory Usage (MB^2)'] ** 0.5,
        df_eclat['Mean Memory Usage (MB)'] + df_eclat['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    plt.yscale("log")
    plt.xlabel('Minimum Frequency (%)', fontsize=14)
    plt.ylabel('Mean Memory Usage (MB)', fontsize=14)
    plt.title(f'Comparison of Mean Memory Usage with Variance for Apriori Algorithm\nand ECLAT Algorithm on {name_dataset} Dataset', fontsize=16, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.legend(fontsize=16)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.savefig(f"figures/apriori_eclat/{name_dataset}/memory.pdf", format="pdf")
    if show_plot: plt.show()

def special_plot_time(filepath_naive, filepath_naive_2, filepath_optimized, filepath_optimized_2, show_plot=False):
    df_naive_1 = pd.read_csv(filepath_naive)
    df_naive_2 = pd.read_csv(filepath_naive_2)
    df_optimized_1 = pd.read_csv(filepath_optimized)
    df_optimized_2 = pd.read_csv(filepath_optimized_2)
    
    df_naive_1['Minimum Frequency'] = 100 * df_naive_1['Minimum Frequency']
    df_naive_2['Minimum Frequency'] = 100 * df_naive_2['Minimum Frequency']
    df_optimized_1['Minimum Frequency'] = 100 * df_optimized_1['Minimum Frequency']
    df_optimized_2['Minimum Frequency'] = 100 * df_optimized_2['Minimum Frequency']

    plt.figure(figsize=(12, 8))

    plt.plot(df_naive_1['Minimum Frequency'], df_naive_1['Mean Time (seconds)'], marker='x', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_naive_1['Minimum Frequency'],
        df_naive_1['Mean Time (seconds)'] - df_naive_1['Variance (seconds^2)'] ** 0.5,
        df_naive_1['Mean Time (seconds)'] + df_naive_1['Variance (seconds^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )
    
    plt.plot(df_naive_2['Minimum Frequency'], df_naive_2['Mean Time (seconds)'], marker='x', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_naive_2['Minimum Frequency'],
        df_naive_2['Mean Time (seconds)'] - df_naive_2['Variance (seconds^2)'] ** 0.5,
        df_naive_2['Mean Time (seconds)'] + df_naive_2['Variance (seconds^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    plt.plot(df_optimized_1['Minimum Frequency'], df_optimized_1['Mean Time (seconds)'], marker='o', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_optimized_1['Minimum Frequency'],
        df_optimized_1['Mean Time (seconds)'] - df_optimized_1['Variance (seconds^2)'] ** 0.5,
        df_optimized_1['Mean Time (seconds)'] + df_optimized_1['Variance (seconds^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )
    
    plt.plot(df_optimized_2['Minimum Frequency'], df_optimized_2['Mean Time (seconds)'], marker='o', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_optimized_2['Minimum Frequency'],
        df_optimized_2['Mean Time (seconds)'] - df_optimized_2['Variance (seconds^2)'] ** 0.5,
        df_optimized_2['Mean Time (seconds)'] + df_optimized_2['Variance (seconds^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    legend_elements = [
        mlines.Line2D([0], [0], color='blue', lw=2, label='Accidents Dataset'),
        mlines.Line2D([0], [0], color='green', lw=2, label='Chess Dataset'),
        mlines.Line2D([0], [0], marker='o', color='black', lw=0, label='Optimized', markersize=8),
        mlines.Line2D([0], [0], marker='x', color='black', lw=0, label='Naive', markersize=8)
    ]

    plt.legend(handles=legend_elements, loc='best', fontsize=14, frameon=True, facecolor='white', edgecolor='black')

    plt.yscale("log")
    plt.xlabel('Minimum Frequency (%)', fontsize=14)
    plt.ylabel('Mean Time (seconds)', fontsize=14)
    plt.title('Comparison of Mean Time with Variance for Apriori Algorithms\n(Naive vs Optimized) Across Two Datasets', fontsize=16, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    plt.savefig("figures/apriori_version/time.pdf", format="pdf", bbox_inches="tight")
    if show_plot:
        plt.show()

def special_plot_memory(filepath_naive, filepath_naive_2, filepath_optimized, filepath_optimized_2, show_plot=False):
    df_naive_1 = pd.read_csv(filepath_naive)
    df_naive_2 = pd.read_csv(filepath_naive_2)
    df_optimized_1 = pd.read_csv(filepath_optimized)
    df_optimized_2 = pd.read_csv(filepath_optimized_2)
    
    df_naive_1['Minimum Frequency'] = 100 * df_naive_1['Minimum Frequency']
    df_naive_2['Minimum Frequency'] = 100 * df_naive_2['Minimum Frequency']
    df_optimized_1['Minimum Frequency'] = 100 * df_optimized_1['Minimum Frequency']
    df_optimized_2['Minimum Frequency'] = 100 * df_optimized_2['Minimum Frequency']

    plt.figure(figsize=(12, 8))

    plt.plot(df_naive_1['Minimum Frequency'], df_naive_1['Mean Memory Usage (MB)'], marker='x', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_naive_1['Minimum Frequency'],
        df_naive_1['Mean Memory Usage (MB)'] - df_naive_1['Variance Memory Usage (MB^2)'] ** 0.5,
        df_naive_1['Mean Memory Usage (MB)'] + df_naive_1['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )
    
    plt.plot(df_naive_2['Minimum Frequency'], df_naive_2['Mean Memory Usage (MB)'], marker='x', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_naive_2['Minimum Frequency'],
        df_naive_2['Mean Memory Usage (MB)'] - df_naive_2['Variance Memory Usage (MB^2)'] ** 0.5,
        df_naive_2['Mean Memory Usage (MB)'] + df_naive_2['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    plt.plot(df_optimized_1['Minimum Frequency'], df_optimized_1['Mean Memory Usage (MB)'], marker='o', color='blue', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_optimized_1['Minimum Frequency'],
        df_optimized_1['Mean Memory Usage (MB)'] - df_optimized_1['Variance Memory Usage (MB^2)'] ** 0.5,
        df_optimized_1['Mean Memory Usage (MB)'] + df_optimized_1['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightblue', alpha=0.3
    )
    
    plt.plot(df_optimized_2['Minimum Frequency'], df_optimized_2['Mean Memory Usage (MB)'], marker='o', color='green', markersize=8, linestyle='-', linewidth=2)
    plt.fill_between(
        df_optimized_2['Minimum Frequency'],
        df_optimized_2['Mean Memory Usage (MB)'] - df_optimized_2['Variance Memory Usage (MB^2)'] ** 0.5,
        df_optimized_2['Mean Memory Usage (MB)'] + df_optimized_2['Variance Memory Usage (MB^2)'] ** 0.5,
        color='lightgreen', alpha=0.3
    )

    legend_elements = [
        mlines.Line2D([0], [0], color='blue', lw=2, label='Accidents Dataset'),
        mlines.Line2D([0], [0], color='green', lw=2, label='Chess Dataset'),
        mlines.Line2D([0], [0], marker='o', color='black', lw=0, label='Optimized', markersize=8),
        mlines.Line2D([0], [0], marker='x', color='black', lw=0, label='Naive', markersize=8)
    ]

    plt.legend(handles=legend_elements, loc='best', fontsize=14, frameon=True, facecolor='white', edgecolor='black')

    plt.yscale("log")
    plt.xlabel('Minimum Frequency (%)', fontsize=14)
    plt.ylabel('Mean Memory Usage (MB)', fontsize=14)
    plt.title('Comparison of Mean Memory Usage with Variance for Apriori Algorithms\n(Naive vs Optimized) Across Two Datasets', fontsize=16, fontweight='bold')
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    plt.savefig("figures/apriori_version/memory.pdf", format="pdf", bbox_inches="tight")
    if show_plot:
        plt.show()

candidates_generated_and_filtering_plot("benchmark/chess/apriori_naive_benchmark.csv", "benchmark/chess/apriori_optimized_benchmark.csv", "Chess")
candidates_generated_and_filtering_plot("benchmark/mushroom/apriori_naive_benchmark.csv", "benchmark/mushroom/apriori_optimized_benchmark.csv", "Mushroom")
candidates_generated_and_filtering_plot("benchmark/accidents/apriori_naive_benchmark.csv", "benchmark/accidents/apriori_optimized_benchmark.csv", "Accidents")

plot_time_apriori_version('benchmark/chess/apriori_naive.csv', 'benchmark/chess/apriori_optimized.csv', 'Chess')
plot_time_apriori_version('benchmark/pumsb/apriori_naive.csv', 'benchmark/pumsb/apriori_optimized.csv', 'Pumsb')
plot_time_apriori_version('benchmark/accidents/apriori_naive.csv', 'benchmark/accidents/apriori_optimized.csv', 'Accidents')

plot_memory_apriori_version('benchmark/chess/apriori_naive.csv', 'benchmark/chess/apriori_optimized.csv', 'Chess')
plot_memory_apriori_version('benchmark/pumsb/apriori_naive.csv', 'benchmark/pumsb/apriori_optimized.csv', 'Pumsb')
plot_memory_apriori_version('benchmark/accidents/apriori_naive.csv', 'benchmark/accidents/apriori_optimized.csv', 'Accidents')

plot_time_apriori_eclat('benchmark/accidents/apriori_optimized.csv', 'benchmark/accidents/eclat.csv', 'Accidents')
plot_memory_apriori_eclat('benchmark/accidents/apriori_optimized.csv', 'benchmark/accidents/eclat.csv', 'Accidents')

plot_time_apriori_eclat('benchmark/chess/apriori_optimized.csv', 'benchmark/chess/eclat.csv', 'Chess')
plot_memory_apriori_eclat('benchmark/chess/apriori_optimized.csv', 'benchmark/chess/eclat.csv', 'Chess')

plot_time_apriori_eclat('benchmark/mushroom/apriori_optimized.csv', 'benchmark/mushroom/eclat.csv', 'Mushroom')
plot_memory_apriori_eclat('benchmark/mushroom/apriori_optimized.csv', 'benchmark/mushroom/eclat.csv', 'Mushroom')

plot_time_apriori_eclat('benchmark/retail/apriori_optimized.csv', 'benchmark/retail/eclat.csv', 'Retail')
plot_memory_apriori_eclat('benchmark/retail/apriori_optimized.csv', 'benchmark/retail/eclat.csv', 'Retail')

plot_time_apriori_eclat('benchmark/pumsb/apriori_optimized.csv', 'benchmark/pumsb/eclat.csv', 'Pumsb')
plot_memory_apriori_eclat('benchmark/pumsb/apriori_optimized.csv', 'benchmark/pumsb/eclat.csv', 'Pumsb')

plot_time_apriori_eclat('benchmark/connect/apriori_optimized.csv', 'benchmark/connect/eclat.csv', 'Connect')
plot_memory_apriori_eclat('benchmark/connect/apriori_optimized.csv', 'benchmark/connect/eclat.csv', 'Connect')

special_plot_time(
    'benchmark/accidents/apriori_naive.csv',
    'benchmark/chess/apriori_naive.csv',
    'benchmark/accidents/apriori_optimized.csv',
    'benchmark/chess/apriori_optimized.csv'
)

special_plot_memory(
    'benchmark/accidents/apriori_naive.csv',
    'benchmark/chess/apriori_naive.csv',
    'benchmark/accidents/apriori_optimized.csv',
    'benchmark/chess/apriori_optimized.csv'
)