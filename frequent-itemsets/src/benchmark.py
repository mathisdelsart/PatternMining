import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from algorithms import apriori_naive, apriori_optimized, alternative_miner

import numpy as np
import threading
import psutil
import time
import csv

algorithms_apriori = {
    "apriori_naive" : apriori_naive,
    "apriori_optimized" : apriori_optimized,
    "eclat" : alternative_miner
}

def get_memory_usage():
    process = psutil.Process()
    return process.memory_info().rss / (1024 ** 2)

def benchmark_apriori(filepath, benchmark_filepath, frequencies, num_trials=100):
    """Runs Apriori for multiple frequency thresholds and logs the execution times."""
    for name_algo, apriori_algo in algorithms_apriori.items():
        with open(benchmark_filepath + name_algo + ".csv", mode='w', newline='') as file:
            writer = csv.writer(file)
            header = ["Minimum Frequency", "Version Algorithm", "Mean Time (seconds)", "Variance (seconds^2)", "Mean Memory Usage (MB)", "Variance Memory Usage (MB^2)"]
            writer.writerow(header)
        
        for min_freq in frequencies:
            print(f"Running Apriori for min frequency = {min_freq}")
            results_trial = []
            memory_trial = []
            for  _ in range(num_trials):
                mem_before = get_memory_usage()
                start_time = time.perf_counter()
                
                mem_usage = [mem_before]
                def run_algorithm():
                    apriori_algo(filepath, min_freq)
                
                t = threading.Thread(target=run_algorithm)
                t.start()
                while t.is_alive():
                    mem_usage.append(get_memory_usage())
                    time.sleep(0.001)
                t.join()
                
                end_time = time.perf_counter()
                elapsed_time = end_time - start_time
                peak_mem = max(mem_usage) - mem_before
                
                results_trial.append(elapsed_time)
                memory_trial.append(peak_mem)
                
            with open(benchmark_filepath + name_algo + ".csv", mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([
                    min_freq,
                    name_algo,
                    np.mean(results_trial),
                    np.var(results_trial),
                    np.mean(memory_trial),
                    np.var(memory_trial)
                ])
