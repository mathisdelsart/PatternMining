import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spade import Spade
from src.wracc import Wracc

import numpy as np
import sklearn

class Classifier:
    
    def __init__(self, pos_filepath, neg_filepath):
        self.pos_transactions = self.get_transactions(pos_filepath)
        self.neg_transactions = self.get_transactions(neg_filepath)
    
    @staticmethod
    def get_transactions(filepath):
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
    
    def _create_feature_matrix(self, transactions, patterns):
        
        def is_subseq(pattern, transaction):
            it = iter(transaction)
            return all(symbol in it for symbol in pattern)
            
        return [
            [1 if is_subseq(pattern, trans) else 0 for pattern in patterns]
            for trans in transactions
        ]

    def cross_validate(self, k, mining_type="spade", n_folds=4):
        X = self.pos_transactions + self.neg_transactions
        y = [1] * len(self.pos_transactions) + [-1] * len(self.neg_transactions)
        
        skf = sklearn.model_selection.StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
        accuracies = []
        
        for train_idx, test_idx in skf.split(X, y):
            
            X_train = [X[i] for i in train_idx]
            y_train = [y[i] for i in train_idx]
            X_test  = [X[i] for i in test_idx]
            y_test  = [y[i] for i in test_idx]
            
            pos_train = [X_train[i] for i in range(len(X_train)) if y_train[i] == 1]
            neg_train = [X_train[i] for i in range(len(X_train)) if y_train[i] == -1]
            
            if mining_type == 'spade':
                miner = Spade("", "", k, pos_train, neg_train)
            elif mining_type == 'wracc':
                miner = Wracc("", "", k, pos_train, neg_train)
            else:
                raise ValueError("Unknown mining type")
            
            patterns = miner.min_top_k()
            patterns = [pattern for pattern, _, _, _ in patterns]
            patterns = [pattern[0] if isinstance(pattern, tuple) and len(pattern) == 1 else pattern for pattern in patterns]

            X_train_feat = self._create_feature_matrix(X_train, patterns)
            X_test_feat = self._create_feature_matrix(X_test, patterns)
            
            clf = sklearn.tree.DecisionTreeClassifier(random_state=1)
            clf.fit(X_train_feat, y_train)
            preds = clf.predict(X_test_feat)
            accuracies.append(sklearn.metrics.accuracy_score(y_test, preds))
        
        return np.mean(accuracies)

if __name__ == "__main__":
    pos_filepath = sys.argv[1]
    neg_filepath = sys.argv[2]
    k = int(sys.argv[3])

    classifier = Classifier(pos_filepath, neg_filepath)
    k_values = range(1, k + 1)
    
    acc_spade = [100 * classifier.cross_validate(k, 'spade', 4) for k in k_values]
    print(acc_spade)
    
    acc_wracc = [100 * classifier.cross_validate(k, 'wracc', 4) for k in k_values]
    print(acc_wracc)