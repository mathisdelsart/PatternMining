from matplotlib import pyplot as plt
import numpy as np

accuracies_WRAcc_Protein = [
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825)
]

accuracies_InfoGain_Protein = [
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.75509932894825),
    np.float64(85.46774300710915),
    np.float64(85.46774300710915),
    np.float64(85.46774300710915)
]

accuracies_WRAcc_Reuters = [
    np.float64(82.75152658751999),
    np.float64(88.9986601409964),
    np.float64(89.7685876772283),
    np.float64(90.71918324291742),
    np.float64(90.990758576408),
    np.float64(91.17191799669784),
    np.float64(91.03604843148047),
    np.float64(91.17191799669786),
    np.float64(89.90445724244569),
    np.float64(89.18006525670256),
    np.float64(88.27566042927903)
]

accuracies_InfoGain_Reuters = [
    np.float64(82.75152658751999),
    np.float64(89.85916738737323),
    np.float64(91.1267919385696),
    np.float64(91.98697159105798),
    np.float64(92.89211350473046),
    np.float64(93.16385263516524),
    np.float64(93.52608957727286),
    np.float64(93.84303666430799),
    np.float64(93.84303666430799),
    np.float64(93.7071670990906),
    np.float64(93.66187724401813),
]
    
def plot_accuracy_vs_k(accuracies_wracc, accuracies_infogain, location='lower right', dataset_name="Reuters"):
    assert len(accuracies_wracc) == len(accuracies_infogain)
    
    plt.figure(figsize=(10, 6), dpi=120)
    ax = plt.gca()
    
    max_k = len(accuracies_wracc)
    k_values = range(1, max_k + 1)
    
    plt.plot(k_values, accuracies_wracc, 'D-', color='#1f77b4',
         label='WRAcc', 
         markersize=8, linewidth=3, alpha=0.9,
         markeredgecolor='black', markeredgewidth=0.7)

    plt.plot(k_values, accuracies_infogain, 's-', color='#d62728',
            label='Information Gain', 
            markersize=8, linewidth=3, alpha=0.9,
            markeredgecolor='black', markeredgewidth=0.7)
    
    plt.title(f'Classification Cross-Validated Test Accuracy by Rule List Size', fontsize=18, pad=10, fontweight='bold')
    plt.xlabel('Maximum Number of Rules (k)', fontsize=16, labelpad=10)
    plt.ylabel('Cross-Validated Test Accuracy [%]', fontsize=16, labelpad=10)
    
    ax.set_axisbelow(True)
    plt.grid(True, which='major', linestyle='--', alpha=0.6)
    plt.xticks(k_values, fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, max_k + 0.2)
    
    legend = plt.legend(loc=location, fontsize=18, framealpha=1)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(0.5)
    
    plt.tight_layout()
    plt.savefig(f'results/sequential_covering_accuracy_{dataset_name}.pdf', dpi=300, bbox_inches='tight', transparent=False)
    plt.show()
    
plot_accuracy_vs_k(accuracies_WRAcc_Protein, accuracies_InfoGain_Protein, location="lower left", dataset_name="Protein")
plot_accuracy_vs_k(accuracies_WRAcc_Reuters, accuracies_InfoGain_Reuters, location="lower right", dataset_name="Reuters")