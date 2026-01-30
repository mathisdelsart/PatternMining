import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.classifier import Classifier

from matplotlib import pyplot as plt

def plot_accuracy_vs_k(pos_file, neg_file, max_k=20, dataset_name="Reuters", n_folds=4):
    classifier = Classifier(pos_file, neg_file)
    k_values = range(1, max_k + 1)
    
    acc_spade = [100 * classifier.cross_validate(k, 'spade', n_folds) for k in k_values]
    acc_wracc = [100 * classifier.cross_validate(k, 'wracc', n_folds) for k in k_values]
    
    plt.figure(figsize=(10, 6), dpi=120)
    ax = plt.gca()
    
    plt.plot(k_values, acc_spade, 'D-', color='#1f77b4', 
             label='SPADE (Frequent Patterns)', 
             markersize=8, linewidth=3, alpha=0.9,
             markeredgecolor='black', markeredgewidth=0.7)
    
    plt.plot(k_values, acc_wracc, 's-', color='#d62728', 
             label='WRAcc (Supervised Patterns)', 
             markersize=8, linewidth=3, alpha=0.9,
             markeredgecolor='black', markeredgewidth=0.7)
    
    plt.title('Classification Accuracy by Top-k Pattern Selection\nComparison of Frequent vs Supervised Mining', fontsize=18, pad=20, fontweight='bold')
    plt.xlabel('Number of Top-k Patterns (k)', fontsize=16, labelpad=10)
    plt.ylabel('Cross-Validated Test Accuracy [%]', fontsize=16, labelpad=10)
    
    ax.set_axisbelow(True)
    plt.grid(True, which='major', linestyle='--', alpha=0.6)
    plt.xticks(k_values, fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, max_k)
    
    legend = plt.legend(loc='lower right', fontsize=16, framealpha=1)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(0.5)
    
    plt.tight_layout()
    plt.savefig(f'figures/pattern_mining_accuracy_comparison_{dataset_name}.pdf', dpi=300, bbox_inches='tight', transparent=False)
    plt.show()
    
if __name__ == "__main__":
    pos_filepath = sys.argv[1]
    neg_filepath = sys.argv[2]
    plot_accuracy_vs_k(pos_filepath, neg_filepath)