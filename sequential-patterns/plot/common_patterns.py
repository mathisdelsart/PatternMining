import pandas as pd
import matplotlib.pyplot as plt
import ast

data_reuters_wracc = pd.read_csv("results/patterns_reuters_wracc.csv")
data_reuters = pd.read_csv("results/patterns_reuters.csv")

data_protein_wracc = pd.read_csv("results/patterns_protein_wracc.csv")
data_protein = pd.read_csv("results/patterns_protein.csv")

for df in [data_reuters_wracc, data_reuters, data_protein_wracc, data_protein]:
    df['Pattern'] = df['Pattern'].apply(ast.literal_eval)

def get_unique_patterns(df):
    return df.drop_duplicates(['k', 'Pattern']).groupby('k')['Pattern'].apply(set)

unique_spade_reuters = get_unique_patterns(data_reuters)
unique_wracc_reuters = get_unique_patterns(data_reuters_wracc)

unique_spade_protein = get_unique_patterns(data_protein)
unique_wracc_protein = get_unique_patterns(data_protein_wracc)

def compute_common_counts(spade, wracc):
    common_counts = []
    for k in spade.index:
        if k in wracc.index:
            common = spade[k] & wracc[k]
            common_counts.append({'k': k, 'Common Patterns': len(common)})
        else:
            common_counts.append({'k': k, 'Common Patterns': 0})
    return pd.DataFrame(common_counts)

common_df_reuters = compute_common_counts(unique_spade_reuters, unique_wracc_reuters)
common_df_protein = compute_common_counts(unique_spade_protein, unique_wracc_protein)

def plot_common_patterns(common_df_reuters, common_df_protein):
    plt.figure(figsize=(8, 6), dpi=120)
    ax = plt.gca()
    
    # Reuters dataset
    plt.plot(common_df_reuters['k'], common_df_reuters['Common Patterns'],
             'o-', color='#9467bd',  # Purple color
             markersize=8, linewidth=3, alpha=0.9,
             markeredgecolor='black', markeredgewidth=0.7,
             label='Reuters Dataset')
    
    # Protein dataset
    plt.plot(common_df_protein['k'], common_df_protein['Common Patterns'],
             's--', color='#17becf',
             markersize=8, linewidth=3, alpha=0.9,
             markeredgecolor='black', markeredgewidth=0.7,
             label='Protein Dataset')
    
    plt.title('Common Patterns Between\nSPADE and WRAcc Algorithms', 
             fontsize=18, pad=20, fontweight='bold')
    plt.xlabel('Number of Top-k Patterns (k)', fontsize=16, labelpad=10)
    plt.ylabel('Number of Common Patterns', fontsize=16, labelpad=10)
    
    ax.set_axisbelow(True)
    plt.grid(True, which='major', linestyle='--', alpha=0.6)
    all_ticks = sorted(set(common_df_reuters['k']).union(common_df_protein['k']))
    plt.xticks(range(0, max(all_ticks)+1, 5), fontsize=14)
    plt.yticks(fontsize=14)
    
    legend = plt.legend(loc='upper left', fontsize=16, framealpha=1)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(0.5)
    
    plt.tight_layout()
    plt.savefig('figures/common_patterns_comparison.pdf', dpi=300, bbox_inches='tight', transparent=False)
    plt.show()
    
plot_common_patterns(common_df_reuters, common_df_protein)