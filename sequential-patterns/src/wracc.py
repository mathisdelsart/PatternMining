from collections import defaultdict

import csv
import time
import sys
import heapq

"""
Following the same algorithmic logic as the original implementation,
but with the priority queue sorted by WRAcc (Weighted Relative Accuracy)
rather than total support.
"""

class Wracc:
    """
    SPADE (Sequential Pattern Discovery using Equivalence classes) implementation
    for mining frequent sequential patterns between positive and negative datasets.
    
    This implementation uses a best-first search approach to find the top-k patterns
    with highest WRAcc (Weighted Relative Accuracy) score across datasets.
    """

    def __init__(self, pos_filepath, neg_filepath, k, pos_transactions=None, neg_transactions=None):
        """
        Initialize SPADE algorithm with positive and negative datasets.
        Args:
            pos_filepath (str): Path to file containing positive transactions
            neg_filepath (str): Path to file containing negative transactions
            k (int): Number of top patterns to return
        """
        if pos_transactions != None:
            self.pos_transactions = pos_transactions
        else:
            self.pos_transactions = self.get_transactions(pos_filepath)
        if neg_transactions != None:
            self.neg_transactions = neg_transactions
        else:
            self.neg_transactions = self.get_transactions(neg_filepath)

        self.k = k
        
        self.pos_repr, self.pos_covers = self.spade_repr_from_transaction(self.pos_transactions)
        self.neg_repr, self.neg_covers = self.spade_repr_from_transaction(self.neg_transactions)

        self.P = len(self.pos_transactions)
        self.N = len(self.neg_transactions)

        self.factor = (self.P / (self.P + self.N)) * (self.N / (self.P + self.N))

    @staticmethod
    def get_transactions(filepath):
        """
        Load transactions from a file.
        Args:
            filepath (str): Path to the transaction file
        Returns:
            list: List of transactions, where each transaction is a list of items
        """
        transactions = []
        with open(filepath) as f:
            new_transaction = True
            for line in f:
                if line.strip():
                    if new_transaction:
                        transactions.append([])
                        new_transaction = False
                    element = line.split(" ")
                    assert int(element[1]) - 1 == len(transactions[-1])
                    transactions[-1].append(element[0])
                else:
                    new_transaction = True
        return transactions

    @staticmethod
    def spade_repr_from_transaction(transactions):
        """
        Create SPADE representation and transaction coverage from transactions.
        Args:
            transactions (list): List of transactions
        Returns:
            tuple: (spade_repr, covers) where:
                  - spade_repr: Dictionary mapping items to lists of (transaction_id, position)
                  - covers: Dictionary mapping items to sets of transaction_ids
        """
        spade_repr = {}
        covers = {}
        for tid, transaction in enumerate(transactions):
            for i, item in enumerate(transaction):
                covers.setdefault(item, set()).add(tid)
                spade_repr.setdefault(item, []).append((tid, i))
        return spade_repr, covers

    def BFS(self, pos_database, neg_database, dict_pattern_support, PQ, best_queue):
        """
        Best-first search algorithm, prioritizing patterns with higher
        total support, to discover frequent patterns.
        Args:
            pos_database (dict): Positive pattern databases
            neg_database (dict): Negative pattern databases
            dict_pattern_support (dict): Dictionary to store discovered patterns and their supports
            PQ (list): Priority queue for the top-k patterns
            best_queue (list): Best-first search queue
        Returns:
            dict: Dictionary of discovered patterns with their support values
        """

        def update_database(database, transactions):
            """
            Extend the current pattern by updating the corresponding database.
            Args:
                database (dict): Pattern database to update
                transactions (list): List of transactions, where each transaction is a list of items
            Returns:
                set: Set of new pattern keys
            """
            new_keys = set()
            for tid, pos in database[pattern]:
                for i in range(pos + 1, len(transactions[tid])):
                    new_pattern = pattern + (transactions[tid][i], )
                    new_keys.add(new_pattern)
                    database[new_pattern].append((tid, i))
            return new_keys

        # Until best_queue is empty
        while best_queue:
            # heapq ordering
            pattern, *support = heapq.heappop(best_queue)[1]

            if pattern != tuple([]):
                support_pos, support_neg, support_tot, wracc = support

                # Still place available and not already in
                if len(PQ) < self.k and not any(wracc == elem[0] for elem in PQ): #hq has space left
                    heapq.heappush(PQ, (wracc, [support_pos, support_neg]))

                # Wracc not interesting
                elif round(self.factor * (support_pos / self.P), 5) < PQ[0][0]:
                    continue

                # Interesting but no place available -> Replacement
                elif PQ[0][0] < wracc and not any(wracc == elem[0] for elem in PQ):
                    heapq.heappop(PQ)
                    heapq.heappush(PQ, (wracc, [support_pos, support_neg]))

                dict_pattern_support[pattern] = [support_pos, support_neg, support_tot,
                    round(self.factor * (support_pos / self.P - support_neg / self.N), 5)] # Wracc Score

                new_pos_keys = update_database(pos_database, self.pos_transactions)
                new_neg_keys = update_database(neg_database, self.neg_transactions)

                new_pattern = new_pos_keys | new_neg_keys

            # Starting the algorithm with singleton pattern
            else:
                for item_pos, item_neg in zip(self.pos_repr.keys(), self.neg_repr.keys()):
                    pos_database[tuple([item_pos])] = self.pos_repr[item_pos]
                    neg_database[tuple([item_neg])] = self.neg_repr[item_neg]

                # Union (unique) patterns from pos and neg
                new_pattern = set(pos_database.keys()) | set(neg_database.keys())
                new_pattern.remove(tuple([]))

            for key in new_pattern:
                pos_support, neg_support = (len({element[0] for element in database[key]}) for database in (pos_database, neg_database))
                tot_support = pos_support + neg_support
                wracc_score = round(self.factor * (pos_support / self.P - neg_support / self.N), 5)
                # Use -wracc_score to prioritize the highest one
                heapq.heappush(best_queue,(-wracc_score, [key, pos_support, neg_support, tot_support, wracc_score]))  # insert with MINUS wracc bc retrieves the min first, and we want highest

        return dict_pattern_support

    def min_top_k(self):
        """
        Mine the top-k patterns with highest support.
        Returns:
            list: List of result strings containing patterns and their support values
        """
        # Empty database to start
        # tuple (tid, pos), initialize at (i, -1)
        pos_dababase = defaultdict(list)
        neg_database = defaultdict(list)
        pos_dababase[tuple([])] = [(i, -1) for i in range(len(self.pos_transactions))]
        neg_database[tuple([])] = [(i, -1) for i in range(len(self.neg_transactions))]

        PQ = [] # List-based min heap for top-k support values
        dict_pattern_support = defaultdict(list)  #Dict -> pattern : support
        best_queue = []  # List-based heap for best-first search over candidate patterns

        init_best_q = (float("-inf"), [tuple([]), self.P, self.N, self.P + self.N, 0]) #init wracc at 0
        heapq.heappush(best_queue, init_best_q)

        self.BFS(pos_dababase, neg_database, dict_pattern_support, PQ, best_queue)

        sorted_items = sorted(dict_pattern_support.items(), key=lambda item: item[1][3], reverse=True) #order by wracc
        new_dict_pattern_support = {key: value[3] for key, value in sorted_items}
        keys = list(new_dict_pattern_support.keys())
        results = []
        current_k = 0
        index = 0

        while current_k < self.k and index < len(keys):
            current_key = keys[index]
            count = new_dict_pattern_support[current_key]
            while index < len(keys) and new_dict_pattern_support[keys[index]] == count:
                key = keys[index]
                results.append((key, dict_pattern_support[key][0], dict_pattern_support[key][1], dict_pattern_support[key][3]))
                index += 1
            current_k += 1

        return results

def main():
    """
    Main function to run the SPADE algorithm.
    """
    if len(sys.argv) < 4:
        print("Usage: python script.py <pos_filepath> <neg_filepath> <k>")
        return
    
    running_benchmark = True
    run_data_for_plot = False

    pos_filepath = sys.argv[1]
    neg_filepath = sys.argv[2]
    k = int(sys.argv[3])
    
    spade = Wracc(pos_filepath, neg_filepath, k)
    results = spade.min_top_k()
    [print(f"[{', '.join(map(str, pattern))}] {pos_sup} {neg_sup} {wracc_value}") for (pattern, pos_sup, neg_sup, wracc_value) in results]
    
    # Save Data for plot
    if run_data_for_plot:
        with open('patterns_protein_wracc.csv', mode='w', newline='') as file:
            writer = csv.writer(file)
            
            writer.writerow(['k', 'Pattern'])
            
            for k_value in range(1, 31):
                spade = Wracc(pos_filepath, neg_filepath, k_value)
                results = spade.min_top_k()
                
                for (pattern, _, _, _) in results:
                    writer.writerow([k_value, pattern])

    # Benchmark performance
    if running_benchmark:
        times = 0.0
        for _ in range(1000):
            start = time.time()
            spade = Wracc(pos_filepath, neg_filepath, k)
            results = spade.min_top_k()
            end = time.time()
            times += end - start
        
        [print(f"[{', '.join(map(str, pattern))}] {pos_sup} {neg_sup} {wracc_value}") for (pattern, pos_sup, neg_sup, wracc_value) in results]
        print("Elapsed Time: ", end - start)

if __name__ == "__main__":
    main()
