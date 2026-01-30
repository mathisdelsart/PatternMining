import sys
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from information_gain import InfoGain
# from wracc import Wracc

class SequentialCovering:
    def __init__(self, pos_filepath, neg_filepath, k):
        self.k = k
        self.score_metric = InfoGain("", "", 1, [(1, 1)], [(1, 1)])
        self.pos_transactions = self.score_metric.get_transactions(pos_filepath)
        self.neg_transactions = self.score_metric.get_transactions(neg_filepath)

    def get_top_patterns(self, pos_transactions, neg_transactions):
        spade = InfoGain("", "", 1, pos_transactions, neg_transactions)
        results = spade.min_top_k()
        if results:
            results.sort(key=lambda x: (-x[3], x[0]))
            best_score = results[0][3]
            best_patterns = [r for r in results if r[3] == best_score]
            best_patterns.sort(key=lambda x: x[0])
            return [best_patterns[0]]
        return None

    @staticmethod
    def is_pattern_in_transaction(transaction, pattern):
        it = iter(transaction)
        return all(symbol in it for symbol in pattern)
    
    def remove_covered_transactions(self, transactions, pattern):
        new_transactions = []
        for transaction in transactions:
            if not self.is_pattern_in_transaction(transaction, pattern):
                new_transactions.append(transaction)
        return new_transactions

    def sequential_covering(self):
        rules = []
        remaining_pos = self.pos_transactions.copy()
        remaining_neg = self.neg_transactions.copy()

        while len(rules) < self.k:
            patterns = self.get_top_patterns(remaining_pos, remaining_neg)
            if not patterns:
                break

            pattern, pos_sup, neg_sup, score = patterns[0]
            rules.append((pattern, pos_sup, neg_sup, score))
            
            remaining_pos = self.remove_covered_transactions(remaining_pos, pattern)
            remaining_neg = self.remove_covered_transactions(remaining_neg, pattern)

            if not remaining_pos and not remaining_neg:
                break

        default_class = 1 if len(remaining_pos) >= len(remaining_neg) else -1
        return rules, default_class

    def predict(self, transaction, rules, default_class):
        for pattern, pos_sup, neg_sup, _ in rules:
            if self.is_pattern_in_transaction(transaction, pattern):
                return 1 if pos_sup > neg_sup else -1
        return default_class
    
    def cross_validate(self, k_value, n_folds=4):
        original_pos = self.pos_transactions.copy()
        original_neg = self.neg_transactions.copy()
        original_k = self.k
        
        X = original_pos + original_neg
        y = [1] * len(original_pos) + [-1] * len(original_neg)

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
        accuracies = []
        
        for train_idx, test_idx in skf.split(X, y):
            
            X_train = [X[i] for i in train_idx]
            y_train = [y[i] for i in train_idx]
            X_test  = [X[i] for i in test_idx]
            y_test  = [y[i] for i in test_idx]
            
            pos_train = [X_train[i] for i in range(len(X_train)) if y_train[i] == 1]
            neg_train = [X_train[i] for i in range(len(X_train)) if y_train[i] == -1]
            
            self.pos_transactions = pos_train
            self.neg_transactions = neg_train
            self.k = k_value
            
            rules, default_class = self.sequential_covering()
            
            predictions = []
            for transaction in X_test:
                predictions.append(self.predict(transaction, rules, default_class))

            accuracies.append(accuracy_score(y_test, predictions))
        
        self.pos_transactions = original_pos
        self.neg_transactions = original_neg
        self.k = original_k
        
        return 100 * np.mean(accuracies)

def main():
    if len(sys.argv) < 4:
        print("Usage: python script.py <pos_filepath> <neg_filepath> <k> <n_fold>")
        return
    
    pos_filepath = sys.argv[1]
    neg_filepath = sys.argv[2]
    k = int(sys.argv[3])
    # n_folds = int(sys.argv[4])
    
    # k_values = range(1, k + 1)
    # classifier = SequentialCovering(pos_filepath, neg_filepath, k)
    # accuracies = [classifier.cross_validate(k_value, n_folds) for k_value in k_values]
    
    covering = SequentialCovering(pos_filepath, neg_filepath, k)
    rules, default_class = covering.sequential_covering()
    
    print("Learned Rules:")
    for rule in rules:
        pattern, pos_sup, neg_sup, score = rule
        chosen_class = "positive" if pos_sup > neg_sup else "negative"
        print(f"[{', '.join(pattern)}] {pos_sup} {neg_sup} {score} {chosen_class}")

    print("Default Class:", default_class)
    
if __name__ == '__main__':
    main()