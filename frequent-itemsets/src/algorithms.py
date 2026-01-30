from frequent_itemset_miner import Dataset

from collections import defaultdict
from itertools import combinations

def apriori_naive(filepath, minFrequency):
    """
    Runs the naive Apriori algorithm on the specified file with the given minimum frequency.
    Args:
        filepath (str): Path to the dataset file.
        minFrequency (float): Minimum frequency (support) for an itemset to be considered frequent.
    """
    # Load the dataset and calculate the minimum support value
    dataset = Dataset(filepath)
    transactions = dataset.transactions
    items = sorted(dataset.get_item())
    total_transactions = len(transactions)
    min_support = minFrequency * total_transactions

    def generate_candidates(last_candidates):
        """
        Generate candidates for the next level by joining pairs of frequent itemsets.
        Args:
            last_candidates (list): Frequent itemsets from the previous level.
        Returns:
            list: New candidate itemsets.
        """
        new_candidates = set()
        len_candidates = len(last_candidates[0]) + 1  # Size of the new candidates

        # Generate candidates by joining pairs of previous candidates
        for cand1, cand2 in combinations(last_candidates, 2):
            # Union the two candidates to create a new candidate
            union_set = tuple(sorted(set(cand1) | set(cand2)))
            if len(union_set) == len_candidates:
                new_candidates.add(union_set)
        return list(new_candidates)

    def get_frequent_candidates(candidates):
        """
        Filter candidates and return only those with frequencies higher than the minimum support.
        Args:
            candidates (list): Candidate itemsets to filter.
        Returns:
            list: Frequent itemsets that meet the minimum support.
        """
        frequent_candidates = []
        dict_candidate_support = defaultdict(int)

        # Count the support for each candidate
        for transaction in transactions:
            transaction_set = set(transaction)
            for candidate in candidates:
                if set(candidate).issubset(transaction_set):
                    candidate_tuple = tuple(candidate)
                    dict_candidate_support[candidate_tuple] += 1

        # Filter candidates based on the minimum support
        for candidate, support in dict_candidate_support.items():
            if support >= min_support:
                frequent_candidates.append(list(candidate))
        return frequent_candidates

    # Initialize frequent 1-itemsets
    candidates = [[item] for item in items]

    # Iterate to find frequent itemsets of larger sizes
    while candidates:
        # Filter candidates to keep only the frequent ones
        candidates = get_frequent_candidates(candidates)

        # If no more frequent candidates, break the loop
        if not candidates:
            break

        # Generate candidates for the next level
        candidates = generate_candidates(candidates)

def apriori_optimized(filepath, minFrequency):
    """
    Runs the optimized Apriori algorithm on the specified file with the given minimum frequency.
    Args:
        filepath (str): Path to the dataset file.
        minFrequency (float): Minimum frequency (support) for an itemset to be considered frequent.
    """
    # Load the dataset and calculate the minimum support value
    dataset = Dataset(filepath)
    transactions = dataset.transactions
    total_transactions = len(transactions)
    min_support = minFrequency * total_transactions
    
    # Dictionary to store transaction covers
    cover_candidates = defaultdict(set)

    def generate_candidates(last_candidates):
        """
        Generate candidates for the next level by joining pairs of frequent itemsets.  
        Args: last_candidates (list): Frequent itemsets from the previous level.
        Returns: list: New candidate itemsets.
        """
        new_candidates = []
        len_candidates = len(last_candidates[0]) + 1  # Size of the new candidates

        # Generate candidates by joining pairs of previous candidates
        for i in range(len(last_candidates)):
            for j in range(i + 1, len(last_candidates)):
                cand1, cand2 = last_candidates[i], last_candidates[j]
                # Check if the first k-1 items are the same (prefix condition)
                if cand1[:-1] == cand2[:-1]:
                    # Union the two candidates to create a new candidate
                    union_set = tuple(sorted(set(cand1) | set(cand2)))
                    if len(union_set) == len_candidates:
                        # Compute the intersection of the covers for the two candidates
                        new_cover = cover_candidates[cand1] & cover_candidates[cand2]
                        # Only keep the candidate if it meets the minimum support
                        if len(new_cover) >= min_support:
                            new_candidates.append(union_set)
                            cover_candidates[union_set] = new_cover
        return new_candidates

    def get_frequent_candidates(candidates):
        """
        Filter candidates and return only those with frequencies higher than the minimum support.
        Args: candidates (list): Candidate itemsets to filter.
        Returns: list: Frequent itemsets that meet the minimum support.
        """
        frequent_candidates = []
        for candidate in candidates:
            support = len(cover_candidates[candidate])
            if support >= min_support:  # Frequent itemset
                frequent_candidates.append(candidate)
        return frequent_candidates

    # Initialize frequent 1-itemsets and their covers
    candidates = [(item,) for item in dataset.items]
    for tid, transaction in enumerate(transactions):
        for item in transaction:
            cover_candidates[(item,)].add(tid)

    # Filter frequent 1-itemsets
    candidates = get_frequent_candidates(candidates)

    # Iterate to find frequent itemsets of larger sizes
    while candidates:
        # Generate candidates for the next level
        new_candidates = generate_candidates(candidates)
        
        # Filter frequent candidates
        candidates = get_frequent_candidates(new_candidates)


def alternative_miner(filepath, minFrequency):
    """
    Runs the ECLAT algorithm with optimizations to find frequent itemsets.
    Args:
        filepath (str): Path to the dataset file.
        minFrequency (float): Minimum frequency (support) for an itemset to be considered frequent.
    """
    # Load the dataset and calculate the minimum support value
    dataset = Dataset(filepath)
    transactions = dataset.transactions
    total_transactions = len(transactions)
    min_support = minFrequency * total_transactions

    def transactions_to_vertical_sets(transactions):
        """
        Convert horizontal transactions to vertical format using sets.
        Args: transactions (list): List of transactions, where each transaction is a list of items.
        Returns: dict: A dictionary where each key is an item and the value is a
                  set of transaction IDs (TIDs) where the item appears.
        """
        vertical_db = defaultdict(set)
        for tid, transaction in enumerate(transactions):
            for item in transaction:
                vertical_db[item].add(tid)  # Add the transaction ID to the item's set
        return vertical_db
    
    # Convert transactions to vertical format using sets
    vertical_db = transactions_to_vertical_sets(transactions)
    
    # Prune items with insufficient support (less than min_support)
    vertical_db = {item: tids for item, tids in vertical_db.items() if len(tids) >= min_support}
    
    # Sort the remaining items for consistent exploration order
    sorted_items = sorted(vertical_db.keys())

    # Initialize cover as a set with all transaction IDs
    # This represents the empty itemset, which is present in all transactions
    initial_cover = set(range(total_transactions))
    
    # Initialize the stack for Depth-First Search
    # Each element in the stack is a tuple: (current_itemset, items_to_explore, cover)
    stack = [( [], sorted_items, initial_cover )]
    
    while stack:
        itemset, items_to_explore, cover = stack.pop()

        # Skip this itemset if its cover does not meet the minimum support
        if len(cover) < min_support:
            continue
        
        # If the itemset is not empty, print it as a frequent itemset
        # if itemset:
        #     support = len(cover) / total_transactions
        #     print(f"{itemset} ({support})")
        
        # Explore extensions of the current itemset
        for i, item in reversed(list(enumerate(items_to_explore))):
            new_cover = cover & vertical_db[item]  # Intersect the current cover with the item's cover
            if len(new_cover) >= min_support:  # Check if the new cover meets the minimum support
                stack.append((itemset + [item], items_to_explore[i+1:], new_cover))