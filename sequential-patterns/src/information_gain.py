from collections import defaultdict
import math
import csv
import time
import sys
import heapq

"""
Following the same algorithmic logic as the original implementation,
but with the priority queue sorted by information gain rather than total support.
"""

class InfoGain:
    """
    SPADE (Sequential Pattern Discovery using Equivalence classes) implementation
    for mining frequent sequential patterns between positive and negative datasets.
    
    This implementation uses a best-first search approach to find the top-k patterns
    with highest information gain score across datasets.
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
        else : 
            self.pos_transactions = self.get_transactions(pos_filepath)
        if neg_transactions != None:
            self.neg_transactions = neg_transactions
        else:
            self.neg_transactions = self.get_transactions(neg_filepath)

        self.pos_repr, self.pos_covers = self.spade_repr_from_transaction(self.pos_transactions)
        self.neg_repr, self.neg_covers = self.spade_repr_from_transaction(self.neg_transactions)

        self.P = len(self.pos_transactions)
        self.N = len(self.neg_transactions)

        self.entropy_total = self.entropy(self.P, self.N)

        self.k = k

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

    def upper_bound_info_gain(self, pos_support, neg_support):
        s = pos_support + neg_support
        S = self.P + self.N
        remaining_p = self.P - pos_support
        remaining_n = self.N - neg_support
        entropy_remaining = self.entropy(remaining_p, remaining_n)
        return self.entropy_total - ((S - s) / S) * entropy_remaining

    @staticmethod
    def entropy(p, n):
        total = p + n
        if total == 0:
            return 0
        prob_p = p / total
        prob_n = n / total
        entropy = 0
        if prob_p > 0:
            entropy -= prob_p * math.log2(prob_p)
        if prob_n > 0:
            entropy -= prob_n * math.log2(prob_n)
        return entropy

    def compute_info_gain(self, pos_sup, neg_sup, P, N):
        """
        Computes the information gain of a pattern given its positive and negative support.
        Higher info gain indicates a more informative pattern.
        """
        T = P + N
        H_parent = self.entropy(P, N)
        rule_count = pos_sup + neg_sup
        H_rule = self.entropy(pos_sup, neg_sup)
        complement_count = T - rule_count
        H_complement = self.entropy(P - pos_sup, N - neg_sup)
        weighted_entropy = (rule_count / T) * H_rule + (complement_count / T) * H_complement
        info_gain = H_parent - weighted_entropy
        return info_gain

    def BFS(self, pos_database, neg_database, dict_pattern_support, PQ, best_queue):
        """
        Best-first search algorithm, prioritizing patterns with higher
        information gain, to discover frequent patterns.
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
                support_pos, support_neg, support_tot, info_gain = support

                # Still place available and not already in
                if len(PQ) < self.k and not any(info_gain == elem[0] for elem in PQ): # heap has space left
                    heapq.heappush(PQ, (info_gain, [support_pos, support_neg]))

                # Check if upper bound is below the minimum info gain in our priority queue
                elif len(PQ) == self.k and round(self.upper_bound_info_gain(support_pos, support_neg), 5) < PQ[0][0]:
                    continue

                # Interesting but no place available -> Replacement
                elif len(PQ) == self.k and PQ[0][0] < info_gain and not any(info_gain == elem[0] for elem in PQ):
                    heapq.heappop(PQ)
                    heapq.heappush(PQ, (info_gain, [support_pos, support_neg]))

                dict_pattern_support[pattern] = [support_pos, support_neg, support_tot,
                    round(self.compute_info_gain(support_pos, support_neg, self.P, self.N), 5)]  # Info gain Score

                new_pos_keys = update_database(pos_database, self.pos_transactions)
                new_neg_keys = update_database(neg_database, self.neg_transactions)

                new_pattern = new_pos_keys | new_neg_keys

            # Starting the algorithm with singleton pattern
            else:
                for item_pos in self.pos_repr.keys():
                    pos_database[tuple([item_pos])] = self.pos_repr[item_pos]
                
                for item_neg in self.neg_repr.keys():
                    neg_database[tuple([item_neg])] = self.neg_repr[item_neg]

                # Union (unique) patterns from pos and neg
                new_pattern = set(pos_database.keys()) | set(neg_database.keys())
                new_pattern.remove(tuple([]))

            for key in new_pattern:
                pos_support = len({element[0] for element in pos_database.get(key, [])})
                neg_support = len({element[0] for element in neg_database.get(key, [])})
                tot_support = pos_support + neg_support
                info_gain_score = round(self.compute_info_gain(pos_support, neg_support, self.P, self.N), 5)
                
                # Calculate upper bound for pruning
                upper_bound = self.upper_bound_info_gain(pos_support, neg_support)
                
                # Prune if upper bound is not sufficient and PQ is full
                if len(PQ) >= self.k and upper_bound <= PQ[0][0]:
                    continue
                
                # Push to best_queue with negative info gain for max-heap behavior
                heapq.heappush(best_queue, (-info_gain_score, [key, pos_support, neg_support, tot_support, info_gain_score]))
    
        return dict_pattern_support

    def min_top_k(self):
        """
        Mine the top-k patterns with highest information gain.
        Returns:
            list: List of result strings containing patterns and their support values
        """
        # Empty database to start
        # tuple (tid, pos), initialize at (i, -1)
        pos_database = defaultdict(list)
        neg_database = defaultdict(list)
        pos_database[tuple([])] = [(i, -1) for i in range(len(self.pos_transactions))]
        neg_database[tuple([])] = [(i, -1) for i in range(len(self.neg_transactions))]

        PQ = [] # List-based min heap for top-k support values
        dict_pattern_support = defaultdict(list)  # Dict -> pattern : support
        best_queue = []  # List-based heap for best-first search over candidate patterns

        init_best_q = (float("-inf"), [tuple([]), self.P, self.N, self.P + self.N, 0]) # init info gain at 0
        heapq.heappush(best_queue, init_best_q)

        self.BFS(pos_database, neg_database, dict_pattern_support, PQ, best_queue)

        # Sort by information gain score (descending)
        sorted_items = sorted(dict_pattern_support.items(), key=lambda item: item[1][3], reverse=True)
        
        # Take only the top-k results
        results = []
        for key, value in sorted_items[:self.k]:
            pos_sup = value[0]
            neg_sup = value[1]
            info_gain = value[3]
            results.append((key, pos_sup, neg_sup, info_gain))
            
        return results

def main():
    """
    Main function to run the SPADE algorithm.
    """
    if len(sys.argv) < 4:
        print("Usage: python script.py <pos_filepath> <neg_filepath> <k>")
        return
    
    running_benchmark = False
    run_data_for_plot = False

    pos_filepath = sys.argv[1]
    neg_filepath = sys.argv[2]
    k = int(sys.argv[3])
    
    spade = InfoGain(pos_filepath, neg_filepath, k)
    results = spade.min_top_k()
    [print(f"[{', '.join(map(str, pattern))}] {pos_sup} {neg_sup} {info_gain}") for (pattern, pos_sup, neg_sup, info_gain) in results]
    
    # Save Data for plot
    if run_data_for_plot:
        with open('patterns_protein_info_gain.csv', mode='w', newline='') as file:
            writer = csv.writer(file)
            
            writer.writerow(['k', 'Pattern'])
            
            for k_value in range(1, 31):
                spade = InfoGain(pos_filepath, neg_filepath, k_value)
                results = spade.min_top_k()
                
                for (pattern, _, _, _) in results:
                    writer.writerow([k_value, pattern])

    # Benchmark performance
    if running_benchmark:
        times = 0.0
        for _ in range(100):
            start = time.time()
            spade = InfoGain(pos_filepath, neg_filepath, k)
            results = spade.min_top_k()
            end = time.time()
            times += end - start
        
        [print(f"[{', '.join(map(str, pattern))}] {pos_sup} {neg_sup} {info_gain}") for (pattern, pos_sup, neg_sup, info_gain) in results]
        print("Elapsed Time: ", times / 100)

if __name__ == "__main__":
    main()