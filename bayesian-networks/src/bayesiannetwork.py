import copy
import itertools
import math
import os
import random
import re
import csv
import sys
import pandas as pd
import numpy as np

# A class for representing the CPT of a variable
class CPT:

    def __init__(self, head, parents):
        self.head = head # The variable this CPT belongs to (object)
        self.parents = parents # Parent variables (objects), in order
        self.entries = {} 
          # Entries in the CPT. The key of the dictionnary is an
          # assignment to the parents; the associated value is a dictionnary 
          # itself, reflecting one row in the CPT.
          # For a variable that has no parents, the key is the empty tuple.

    # String representation of the CPT according to the BIF format
    def __str__(self):
        comma = ", "
        if len(self.parents) == 0:
            return f"probability ( {self.head.name} ) {{" + "\n" \
                f"  table {comma.join ( map(str,self.entries[tuple()].values () ))};" + "\n" \
                f"}}" + "\n"
        else:
            return f"probability ( {self.head.name} | {comma.join ( [p.name for p in self.parents ] )} ) {{" + "\n" + \
                "\n".join ( [  \
                  f"  ({comma.join(names)}) {comma.join(map(str,values.values ()))};" \
                    for names,values in self.entries.items () \
                ] ) + "\n}\n" 


# A class for representing a variable
class Variable:
    
    def __init__(self, name, values):
        self.name = name # Name of the variable
        self.values = values 
          # The domain of the variable: names of the values
        self.cpt = None # No CPT initially

    # String representation of the variable according to the BIF format
    def __str__(self):
        comma = ", "
        return f"variable {self.name} {{" + "\n" \
             + f"  type discrete [ {len(self.values)} ] {{ {(comma.join(self.values))} }};" + "\n" \
             + f"}}" + "\n"


class BayesianNetwork:

    # Method for reading a Bayesian Network from a BIF file;
    # fills a dictionary 'variables' with variable names mapped to Variable
    # objects having CPT objects.
    def __init__(self, input_file):

        with open(input_file) as f:
            lines = f.readlines()

        self.variables = {} 
        # The dictionary of variables, allowing quick lookup from a variable
        # name.
        for i in range(len(lines)):
            lines[i] = lines[i].lstrip().rstrip().replace('/', '-')

        # Parsing all the variable definitions
        i = 0
        while i < len(lines) and not lines[i].startswith("probability"):
            if lines[i].startswith("variable"):
                variable_name = lines[i].rstrip().split(' ')[1]
                i += 1
                variable_def = lines[i].rstrip().split(' ')
                # only discrete BN are supported
                assert(variable_def[1] == 'discrete')
                variable_values = [x for x in variable_def[6:-1]]
                for j in range(len(variable_values)):
                    variable_values[j] = re.sub(r'\(|\)|,', '', variable_values[j])
                variable = Variable(variable_name, variable_values)
                self.variables[variable_name] = variable
            i += 1

        # Parsing all the CPT definitions
        while i < len(lines):
            if lines[i].startswith('probability'):
                split = lines[i].split(' ')
                target_variable_name = split[2]
                variable = self.variables[target_variable_name]

                parents = [self.variables[x.rstrip().lstrip().replace(',', '')] for x in split[4:-2]]

                assert(variable.name == split[2])

                cpt = CPT(variable, parents)
                i += 1

                if len(parents) > 0:
                    nb_lines = 1
                    for p in parents:
                        nb_lines *= len(p.values)

                    for _ in range(nb_lines):
                        cpt_line = [x for x in re.sub(r'\(|\)|,', '', lines[i][:-1]).split()]
                        parent_values = tuple([x for x in cpt_line[:len(parents)]])
                        probabilities = [float(p) for p in cpt_line[len(parents):]]
                        cpt.entries[parent_values] = { v:p for v,p in zip(variable.values,probabilities) }
                        i += 1
                else:
                    cpt_line = [x for x in re.sub(r'\(|\)|,', '', lines[i][:-1]).split()]
                    probabilities = [float(p) for p in cpt_line[1:]]
                    cpt.entries[tuple()] = { v:p for v,p in zip(variable.values,probabilities) }

                variable.cpt = cpt
            i += 1

    # Method for writing a Bayesian Network to an output file
    def write(self, filename):
        with open(filename,"w") as file:
            for var in self.variables.values ():
                file.write(str(var))
            for var in self.variables.values ():
                file.write(str(var.cpt))

    def load_transactions(self, filename):
        with open(filename, newline="") as f:
            reader = csv.DictReader(f)
            data = [row for row in reader]  # list of dicts var:val
        return data

    # Example method: returns the probability P(Y=y|X=x),
    # for one variable Y in the BN, y a value in its domain,
    # and x an assignment to its parents in the network, specified
    # in the correct order of parents.
    def P_Yisy_given_parents_x(self, Y, y, x=tuple()):
        return self.variables[Y].cpt.entries[x][y]

    # Example method: returns the probability P(Y=y|X=x),
    # for one variable Y in the BN, y a value in its domain,
    # and pa a dictionnary of assignments to the parents,
    # with for every parent variable its associated assignment.
    def P_Yisy_given_parents(self, Y, y, pa={}):
        x = tuple([ str(pa[parent.name]) for parent in self.variables[Y].cpt.parents ])
        return self.P_Yisy_given_parents_x(Y, y, x)

    ################
    #### STEP 1 ####
    ################

    def calculate_marginal_distribution(self, Y, evidence):
        """
        Calculate P(Y|evidence) where Y is a single variable and evidence is
        an assignment to all other variables.
        
        Parameters:
        -----------
        Y: The variable name for which we want to calculate the marginal distribution.
        evidence: A dictionary mapping variable names to their values, representing the evidence.
        
        Return:
        -------
        A dictionary mapping values of Y to their probabilities.
        """
        # Copy the evidence to avoid modifying the original
        evidence_copy = evidence.copy()
        # Initialize the probability dictionary
        prob_Y = {}
        # Get the variable object for Y
        variable = self.variables[Y]

        # For every value of Y, calculate the probability given the evidence
        for y in variable.values:

            # Create a full evidence set by adding the current value of Y
            evidence_copy[Y] = y

            # Initialize the probability
            p = 1.0
            evidence_copy[Y] = y
            for var, val in evidence_copy.items():
                pa = {parent.name: evidence_copy[parent.name] for parent in self.variables[var].cpt.parents}
                p *= self.P_Yisy_given_parents(var, str(val), pa)
            prob_Y[y] = p

        # Normalize the probabilities
        total = sum(prob_Y.values())
        if total == 0:
            print("WARNING: Total probability is zero, returning uniform distribution")
            return {y: 1.0 / len(variable.values) for y in variable.values}

        return {y: p / total for y, p in prob_Y.items()}

    def calculate_joint_marginal_distribution(self, Y1, Y2, evidence):
        """
        Calculate P(Y1,Y2|evidence) where Y1 and Y2 are two variables and evidence is
        an assignment to all other variables.
        
        Parameters:
        -----------
        Y1: The first variable name for which we want to calculate the joint distribution.
        Y2: The second variable name for which we want to calculate the joint distribution.
        evidence: A dictionary mapping variable names to their values, representing the evidence.
        
        Return:
        -------
        A nested dictionary mapping values of Y1 and Y2 to their joint probabilities.
        """
        # Copy the evidence to avoid modifying the original
        evidence_copy = evidence.copy()
        # Initialize the probability dictionary with a nested structure
        prob_Ys = {y1: {} for y1 in self.variables[Y1].values}

        # For every combination of values for Y1 and Y2
        for y1 in self.variables[Y1].values:
            for y2 in self.variables[Y2].values:
                # Create a full evidence set by adding the current values of Y1 and Y2
                evidence_copy[Y1] = y1
                evidence_copy[Y2] = y2

                # Initialize the probability
                p = 1.0

                # Iterate over all variables in the evidence
                for var_name, val in evidence_copy.items():
                    var = self.variables[var_name]

                    # Get the dict name : values of the parents of the variable
                    parent_values = {parent.name: evidence_copy[parent.name] for parent in var.cpt.parents if parent.name in evidence_copy}

                    # If the number of parent values matches the number of parents in the CPT
                    # then we can calculate the probability
                    if len(parent_values) == len(var.cpt.parents):
                        p *= self.P_Yisy_given_parents(var_name, val, parent_values)

                # Set the probability for the current combination of Y1 and Y2
                prob_Ys[y1][y2] = p

        # Normalize the probabilities
        total = sum(sum(y2_probs.values()) for y2_probs in prob_Ys.values())
        if total == 0:
            print("WARNING: Total probability is zero, returning uniform distribution")
            # Create uniform distribution for all combinations of Y1 and Y2
            uniform_value = 1.0 / (len(self.variables[Y1].values) * len(self.variables[Y2].values))
            return {y1: {y2: uniform_value for y2 in self.variables[Y2].values} for y1 in self.variables[Y1].values}

        # Normalize each probability by dividing by the total
        return {y1: {y2: prob_Ys[y1][y2] / total for y2 in prob_Ys[y1]} for y1 in prob_Ys}

    ################
    #### STEP 2 ####
    ################

    def learn_parameters(self, data_file, smoothing=False, alpha=1):
        """
        Learn the parameters (CPTs) of the network from data.
        If smoothing is True, use Laplace smoothing with parameter alpha.
        
        Parameters:
        -----------
        data_file: The path to the CSV file containing the training data.
        smoothing: Boolean indicating whether to use Laplace smoothing.
        alpha: The smoothing parameter (default is 1).
        
        Return: None
        """
        # Load the data from the CSV file
        data = self.load_transactions(data_file) # list of dicts var:val

        # Iterate over each variable in the network
        for var in self.variables.values():
            # Get the parents of the variable
            parents = [p.name for p in var.cpt.parents]
            # Initialize a dictionary to count occurrences
            counts = {}

            # Iterate over each entry in the data
            for entry in data: # entry = {var:val}
                # Create a tuple of parent values for this variable
                key = tuple(entry[p] for p in parents)
                # Initialize an empty dictionary for this parent configuration if it doesn't exist
                if key not in counts:
                    counts[key] = {val: 0 for val in var.values}
                # Get the observed value of our current variable in this data entry
                y = entry[var.name]
                # Increment the count for this specific value given the parent configuration
                counts[key][y] = counts[key].get(y, 0) + 1

            # Reset the CPT entries for this variable
            var.cpt.entries = {}

            # Get the unique values of the parents
            parent_values = [self.variables[p].values for p in parents]
            # Generate all unique combinations of parent values
            parent_configs = list(itertools.product(*parent_values))

            # Iterate over each unique parent configuration
            for key in parent_configs:

                # If smoothing is enabled, apply Laplace smoothing
                if smoothing:
                    K = len(var.values)
                    denom = sum(counts.get(key, {}).values()) + (alpha * K)
                    row = {
                        y: (counts.get(key, {}).get(y, 0) + alpha) / denom
                        for y in var.values
                    }

                # If smoothing is not enabled, use the counts directly
                else :
                    denom = sum(counts.get(key, {}).values())
                    row = {
                        y: counts[key].get(y, 0) / denom
                        if denom > 0 else 1.0 / len(var.values)
                        for y in var.values
                    }

                var.cpt.entries[key] = row

    ################
    #### STEP 3 ####
    ################

    def initialize_empty_structure(self, variables_data):
        """
        Initialize a network structure where all variables are independent.
        
        Parameters:
        -----------
        variables_data: A dictionary mapping variable names to their possible values.
        
        Return:
        -------
        A BayesianNetwork object with the specified variables and empty CPTs.
        """
        # Create a new BayesianNetwork object (without calling __init__)
        bn = BayesianNetwork.__new__(BayesianNetwork)
        # Initialize the variables dictionary
        bn.variables = {var_name: Variable(var_name, values) for var_name, values in variables_data.items()}

        # Initialize the CPTs for each variable
        for var in bn.variables.values():
            var.cpt = CPT(var, [])
            var.cpt.entries = {tuple(): {val: 1.0 / len(var.values) for val in var.values}}

        return bn

    def score_network(self, data, criterion='bic'):
        """
        Calculate the log-likelihood score of the network given the data.
        
        Parameters:
        -----------
        data: A list of dictionaries representing the data, where each dictionary
            contains variable names as keys and their corresponding values.
            
        Return:
        -------
        The log-likelihood score of the network given the data.
        """
        # Initialize the log-likelihood score
        log_likelihood = 0.0

        # Iterate over each entry in the data
        for instance in data:
            # Initialize the probability for this instance
            instance_log_prob = 0.0

            # Iterate over each variable in the network
            for var_name, var in self.variables.items():
                # Get the observed value of the variable in this data entry
                value = instance[var_name]

                # Get the parent values for this variable
                parent_values = {parent.name: instance[parent.name] for parent in var.cpt.parents}

                # Calculate the probability of the variable given its parents
                prob = self.P_Yisy_given_parents(var_name, value, parent_values)

                # Add the log of the instance probability to the total log-likelihood
                if prob > 0:
                    instance_log_prob += math.log(prob)
                else:
                    instance_log_prob += math.log(1e-10)

            # Add the instance log probability to the total
            log_likelihood += instance_log_prob

        # Count the number of parameters in the network
        num_parameters = 0
        for var_name, var in self.variables.items():
            # For each variable, count the number of independent parameters in its CPT
            # If a variable has k values and n parent configurations, we need k-1 parameters
            # for each parent configuration
            k = len(var.values)
            parent_configs = 1
            for parent in var.cpt.parents:
                parent_configs *= len(parent.values)

            # Add (k-1) * parent_configs parameters
            num_parameters += (k - 1) * parent_configs

        # Calculate the score based on the selected criterion
        if criterion.lower() == 'aic':
            # Akaike Information Criterion: -2 * log_likelihood + 2 * num_parameters * 1
            score = -2 * log_likelihood + 2 * num_parameters
        elif criterion.lower() == 'bic':
            # Bayesian Information Criterion: -2 * log_likelihood + num_parameters * log(n)
            score = -2 * log_likelihood + num_parameters * math.log(len(data))
        else:
            # Just use negative log-likelihood (smaller is better)
            score = -log_likelihood

        return score

    def make_local_move(self, data, operation_success, epsilon=0.1, verbose=True):
        """
        Make a random local move in the structure learning process:
        - ADD: Add a random edge
        - DELETE: Remove a random edge
        - REVERSE: Reverse a random edge
        
        Parameters:
        -----------
        data: A list of dictionaries representing the data
                
        Return:
        -------
        A new BayesianNetwork object with the updated structure, or None if no valid move can be made.
        """
        # Choose a random operation: ADD, DELETE, or REVERSE
        operations = ["ADD", "DELETE", "REVERSE"]
        
        if random.random() < epsilon:
            operation = random.choice(operations)
        else:
            total = sum(operation_success.values())
            probs = [operation_success[op] / total for op in operations]
            operation = np.random.choice(operations, p=probs)

        # Create the new network
        new_network = copy.deepcopy(self)
        
        def _would_create_cycle(source_name, target_name):
            """Check if adding an edge source → target would create a cycle."""
            visited = set()
            stack = [target_name]  # simulate the new edge

            while stack:
                current = stack.pop()
                if current == source_name:
                    return True
                visited.add(current)
                current_var = self.variables[current]
                stack.extend(p.name for p in current_var.cpt.parents if p.name not in visited)

            return False

        if operation == "ADD":

            # 1. For ADD operation, find variables that can have new parents
            possible_children = list(self.variables.keys())

            # Shuffle to randomize selection
            random.shuffle(possible_children)

            for child_name in possible_children:
                child_var = self.variables[child_name]

                # Find possible parents (variables that are not already parents and would not create a cycle)
                possible_parents = []
                for parent_name in self.variables.keys():
                    parent_var = self.variables[parent_name]

                    # Skip if same variable or already a parent
                    if parent_name == child_name or parent_var in child_var.cpt.parents:
                        continue

                    if not _would_create_cycle(parent_name, child_name):
                        possible_parents.append(parent_name)


                # If we found possible parents, select one randomly
                if not possible_parents:
                    return None, operation

                random_parent_name = random.choice(possible_parents)

                # Get the child and parent in the new network
                new_child_var = new_network.variables[child_name]
                new_parent_var = new_network.variables[random_parent_name]

                # Add the parent to existing parents
                new_parents = new_child_var.cpt.parents.copy() + [new_parent_var]

                # Create new CPT with additional parent
                new_child_var.cpt = CPT(new_child_var, new_parents)

                # Initialize the CPT entries
                new_child_var.cpt.entries = {}

                # Generate all possible parent configurations
                parent_values = [parent.values for parent in new_parents]

                for config in itertools.product(*parent_values):
                    new_child_var.cpt.entries[config] = {
                        val: 1.0 / len(new_child_var.values) 
                        for val in new_child_var.values
                    }

                if verbose:
                    print(f"Added random edge: {random_parent_name} -> {child_name}")
                break

        elif operation == "DELETE":
            # 2. For DELETE operation, find variables that have parents
            variables_with_parents = [
                var_name
                for var_name, var in self.variables.items()
                if len(var.cpt.parents) > 0
            ]

            # If no variable have parents, can't do DELETE
            if not variables_with_parents:
                return None, operation

            # Select a random variable that has parents
            random_child_name = random.choice(variables_with_parents)

            # Get the child variable object in the new network
            new_child_var = new_network.variables[random_child_name]

            # Select a random parent to remove
            random_parent = random.choice(new_child_var.cpt.parents)
            random_parent_name = random_parent.name

            # Remove the parent from the child's parents
            new_parents = [p for p in new_child_var.cpt.parents if p.name != random_parent_name]

            # Create new CPT without this parent
            new_child_var.cpt = CPT(new_child_var, new_parents)

            # Initialize the CPT entries
            new_child_var.cpt.entries = {}

            if len(new_parents) > 0:
                # Generate all possible parent configurations
                parent_values = [parent.values for parent in new_parents]

                for config in itertools.product(*parent_values):
                    new_child_var.cpt.entries[config] = {
                        val: 1.0 / len(new_child_var.values) 
                        for val in new_child_var.values
                    }
            else:
                # No parents case
                new_child_var.cpt.entries[tuple()] = {
                    val: 1.0 / len(new_child_var.values) 
                    for val in new_child_var.values
                }

            if verbose:
                print(f"Deleted random edge: {random_parent_name} -> {random_child_name}")

        elif operation == "REVERSE":
            # 3. For REVERSE operation, find variables that have parents
            variables_with_parents = [
                var_name
                for var_name, var in self.variables.items()
                if len(var.cpt.parents) > 0
            ]

            # If no variables have parents, can't do REVERSE
            if not variables_with_parents:
                return None, operation

            # Shuffle to randomize selection
            random.shuffle(variables_with_parents)

            # Try each variable until we find one that allows a valid reversal
            found_valid_reversal = False

            for child_name in variables_with_parents:
                child_var = self.variables[child_name]

                # Shuffle parents to randomize selection
                parents = child_var.cpt.parents.copy()
                random.shuffle(parents)

                for parent in parents:
                    parent_name = parent.name
                    if _would_create_cycle(child_name, parent_name):
                        continue  # skip invalid reversal

                    # Get the child and parent variable objects in the new network
                    new_child_var = new_network.variables[child_name]
                    new_parent_var = new_network.variables[parent_name]

                    # 1. Remove the edge from parent to child
                    new_child_parents = [p for p in new_child_var.cpt.parents if p.name != parent_name]
                    new_child_var.cpt = CPT(new_child_var, new_child_parents)

                    # 2. Add the edge from child to parent
                    new_parent_parents = new_parent_var.cpt.parents.copy() + [new_child_var]
                    new_parent_var.cpt = CPT(new_parent_var, new_parent_parents)

                    # Initialize the CPT entries for the child
                    new_child_var.cpt.entries = {}
                    if len(new_child_parents) > 0:
                        # Generate all possible parent configurations
                        child_parent_values = [p.values for p in new_child_parents]

                        for config in itertools.product(*child_parent_values):
                            new_child_var.cpt.entries[config] = {
                                val: 1.0 / len(new_child_var.values) 
                                for val in new_child_var.values
                            }
                    else:
                        # No parents case
                        new_child_var.cpt.entries[tuple()] = {
                            val: 1.0 / len(new_child_var.values) 
                            for val in new_child_var.values
                        }

                    # Initialize the CPT entries for the parent
                    new_parent_var.cpt.entries = {}

                    # Generate all possible parent configurations
                    parent_parent_values = [p.values for p in new_parent_parents]

                    for config in itertools.product(*parent_parent_values):
                        new_parent_var.cpt.entries[config] = {
                            val: 1.0 / len(new_parent_var.values) 
                            for val in new_parent_var.values
                        }

                    if verbose:
                        print(f"Reversed random edge: {parent_name} -> {child_name} to {child_name} -> {parent_name}")

                    found_valid_reversal = True
                    break

                if found_valid_reversal:
                    break

        # Learn the parameters of the new network
        temp_file = "temp_data.csv"
        with open(temp_file, "w") as f:
            f.write(",".join(self.variables.keys()) + "\n")
            for instance in data:
                f.write(",".join(instance[var_name] for var_name in self.variables.keys()) + "\n")

        # Learn the parameters of the new network
        new_network.learn_parameters(temp_file, smoothing=True, alpha=1)

        return new_network, operation

    def learn_structure(self, data_file, max_iterations=1000, criterion='bic', verbose=True):
        """
        Learn the structure of the network from data using local search.
        
        Parameters:
        -----------
        data_file: The path to the CSV file containing the training data.
        max_iterations: The maximum number of iterations for the local search.
        
        Return:
        -------
        A BayesianNetwork object with the learned structure.
        """
        # Load the data from the CSV file
        data = self.load_transactions(data_file)

        # Extract variable domains from data
        variables_data = {}
        for var_name in data[0].keys():
            values = sorted(list(set(instance[var_name] for instance in data)))
            variables_data[var_name] = values

        # Initialize the network structure
        bn = self.initialize_empty_structure(variables_data)
        best_network = copy.deepcopy(bn)

        # Calculate the initial score
        best_score = bn.score_network(data, criterion)
        if verbose:
            print(f"Initial score: {best_score}")
        
        # Define the operation success counts
        operation_success = {"ADD": 1, "DELETE": 1, "REVERSE": 1}
        
        # Define the initial temperature and cooling rate (simulated annealing)
        temperature = 1.0
        cooling_rate = 0.995
        
        # Define the number of iterations without improvement
        iterations_without_improvement = 0
        patience = 100
        
        # Define the maximum number of moves to try
        max_nb_moves = 5

        # Iterate for a maximum number of iterations
        for i in range(max_iterations):
            # Make several local moves to explore the space
            new_bn = bn
            operations = []
            for _ in range(max_nb_moves):
                new_bn2, new_op = new_bn.make_local_move(data, operation_success, verbose=False)
                if new_bn2 is None:
                    continue
                new_bn = new_bn2
                operations.append(new_op)

            # Calculate the new score
            new_score = new_bn.score_network(data, criterion)
            delta = new_score - best_score
    
            # Accept the new network with a probability based on the score difference
            if delta < 0 or random.random() < math.exp(-delta / temperature):
                if verbose:
                    print(f"Accepted new score: {new_score} (delta: {delta})")
                bn = new_bn
                
                if delta < 0:
                    best_score = new_score
                    best_network = copy.deepcopy(bn)
                    iterations_without_improvement = 0
                    if verbose:
                        print(f"New best score: {best_score}")

                for op in operations:
                    operation_success[op] += 1
            else:
                iterations_without_improvement += 1
                
            # Decrease the temperature
            temperature *= cooling_rate
            
            if patience <= iterations_without_improvement:
                if verbose:
                    print(f"Early stopping after {i+1} iterations without improvement")
                break
                
        if verbose:
            print(operation_success)

        # Return the best network found
        return best_network

    ################
    #### STEP 4 ####
    ################

    def impute_missing_values(self, data_file, output_file, verbose=False):
        """
        Impute missing values in the data file and write the complete data to output_file.
        
        Parameters:
        -----------
        data_file: The path to the CSV file containing data with missing values.
        output_file: The path to write the imputed data.
        
        Return:
        -------
        A tuple (original_data, imputed_data) for evaluation purposes.
        """
        data = self.load_transactions(data_file) # list of dicts var:val

        # Count missing values
        missing_values_count = sum(1 for entry in data for var_name in entry 
                                if entry[var_name] == "" or entry[var_name] is None)

        if verbose:
            print(f"Found {missing_values_count} missing values in the dataset")

        # If no missing values, just copy the file and return
        if missing_values_count == 0:
            print("No missing values to impute, copying original data to output")

            with open(output_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)

            return data

        # Create a copy for imputation
        imputed_data = copy.deepcopy(data)

        # Iterate over each record in the data
        for i, record in enumerate(imputed_data):

            # Find missing variables in the record
            missing_vars = [var for var in record if record[var] == "" or record[var] is None]

            # If there are missing variables
            if missing_vars:

                # Create a dictionary of evidence with non-missing variables
                evidence = {var: val for var, val in record.items() if var not in missing_vars}

                formatted_evidence = {}
                for var, val in evidence.items():
                    if val is not None and val != "":
                        # Convert to string if not already
                        val_str = str(val)
                        # Remove decimal part if it's ".0"
                        if val_str.endswith('.0'):
                            formatted_evidence[var] = val_str[:-2]
                        else:
                            formatted_evidence[var] = val_str

                evidence = formatted_evidence

                if len(missing_vars) == 1:
                    # Get the single missing variable
                    missing_var = missing_vars[0]

                    # Compute the marginal distribution for the missing variable
                    marginal = self.calculate_marginal_distribution(missing_var, evidence)

                    # Find the most probable value
                    most_probable_value = max(marginal.items(), key=lambda x: x[1])[0]

                    # Impute the missing value
                    record[missing_var] = most_probable_value

                    # Add the imputed value to the evidence
                    evidence[missing_var] = most_probable_value

                    if verbose:
                        print(f"Imputed record {i}, var {missing_var}: {most_probable_value}")

                elif len(missing_vars) == 2:
                    # Get the two missing variables
                    missing_var_1 = missing_vars[0]
                    missing_var_2 = missing_vars[1]

                    # Compute the marginal distribution for the missing variable
                    joint_marginal = self.calculate_joint_marginal_distribution(missing_var_1, missing_var_2, evidence)

                    # Find the combination of values with highest probability
                    max_prob = -1
                    max_y1 = None
                    max_y2 = None

                    # Iterate through the nested dictionary
                    for y1, y2_dict in joint_marginal.items():
                        for y2, prob in y2_dict.items():
                            if prob > max_prob:
                                max_prob = prob
                                max_y1 = y1
                                max_y2 = y2

                    # Impute the missing values with the most probable combination
                    most_probable_value_1 = max_y1
                    most_probable_value_2 = max_y2

                    # Impute the missing value
                    record[missing_var_1] = most_probable_value_1
                    record[missing_var_2] = most_probable_value_2

                    # Add the imputed value to the evidence
                    evidence[missing_var_1] = most_probable_value_1
                    evidence[missing_var_2] = most_probable_value_2

                    if verbose:
                        print(f"Imputed record {i}, vars {missing_var_1},{missing_var_2}: {most_probable_value_1},{most_probable_value_2}")

        # Write the imputed data to the output file
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(imputed_data)

        return imputed_data

def calculate_imputation_accuracy(original_file, missing_file, imputed_file):
    """
    Calculate the accuracy of imputation by comparing original values with imputed values.
    
    Parameters:
    -----------
    original_file: Path to the original dataset with complete values
    missing_file: Path to the dataset with missing values
    imputed_file: Path to the dataset with imputed values
    
    Returns:
    --------
    Dictionary with accuracy metrics
    """
    # Load datasets
    original_df = pd.read_csv(original_file)
    missing_df = pd.read_csv(missing_file)
    imputed_df = pd.read_csv(imputed_file)
    
    # Ensure all dataframes have the same shape
    if not (original_df.shape == missing_df.shape == imputed_df.shape):
        print(f"Warning: Dataframes have different shapes:")
        print(f"Original: {original_df.shape}, Missing: {missing_df.shape}, Imputed: {imputed_df.shape}")
    
    # Find which values were originally missing
    missing_mask = missing_df.isna()
    
    # For each column, calculate imputation accuracy
    results = {}
    overall_correct = 0
    overall_total = 0
    
    for column in original_df.columns:
        
        # Skip columns that don't exist in all dataframes
        if column not in missing_df.columns or column not in imputed_df.columns:
            continue
        
        # Get missing values in this column
        col_missing_mask = missing_mask[column]
        col_missing_count = col_missing_mask.sum()
        
        # Skip columns with no missing values
        if col_missing_count == 0:
            continue
        
        # Get original and imputed values for the missing locations
        original_values = original_df.loc[col_missing_mask, column]
        imputed_values = imputed_df.loc[col_missing_mask, column]
        
        # Calculate accuracy for this column
        matches = (original_values == imputed_values).sum()
        accuracy = matches / col_missing_count if col_missing_count > 0 else None
        
        # Store results
        results[column] = {
            'missing_count': col_missing_count,
            'correct_imputations': matches,
            'accuracy': accuracy
        }
        
        overall_correct += matches
        overall_total += col_missing_count
    
    # Calculate overall accuracy
    overall_accuracy = overall_correct / overall_total if overall_total > 0 else None
    
    # Add overall stats to results
    results['overall'] = {
        'missing_count': overall_total,
        'correct_imputations': overall_correct,
        'accuracy': overall_accuracy
    }
    
    return results

def analyze_imputation_results(accuracy_results, original_file, missing_file, imputed_file):
    """
    Analyze and print the results of imputation accuracy.
    
    Parameters:
    -----------
    accuracy_results: Dictionary containing accuracy metrics for each column
    
    Returns: None
    """
    print("\nImputation Accuracy by Column:")
    print("-" * 60)
    print(f"{'Column':<20} {'Missing Values':<15} {'Correct':<10} {'Accuracy':<10}")
    print("-" * 60)

    for column, stats in accuracy_results.items():
        if column != 'overall':
            accuracy_pct = f"{stats['accuracy']*100:.2f}%" if stats['accuracy'] is not None else "N/A"
            print(f"{column:<20} {stats['missing_count']:<15} {stats['correct_imputations']:<10} {accuracy_pct:<10}")
    
    # Get the original dataframe again within this function's scope for confusion matrices
    original_df = pd.read_csv(original_file)
    missing_df = pd.read_csv(missing_file)
    imputed_df = pd.read_csv(imputed_file)
    missing_mask = missing_df.isna()

    # Group rows by missing counts
    row_missing_counts = missing_df.isna().sum(axis=1)
    mask_1_missing = row_missing_counts == 1
    mask_2_missing = row_missing_counts == 2

    def compute_group_accuracy(mask, label):
        total_missing = 0
        total_correct = 0
        for column in original_df.columns:
            col_mask = missing_mask[column] & mask
            total_missing += col_mask.sum()
            total_correct += (original_df.loc[col_mask, column] == imputed_df.loc[col_mask, column]).sum()

        accuracy = total_correct / total_missing if total_missing > 0 else None
        accuracy_str = f"{accuracy*100:.2f}%" if accuracy is not None else "N/A"
        print(f"{label:<20} {total_missing:<15} {total_correct:<10} {accuracy_str:<10}")

    # Print per-missing-count stats
    print("-" * 60)
    compute_group_accuracy(mask_1_missing, "MISSING 1")
    compute_group_accuracy(mask_2_missing, "MISSING 2")

    # Print overall accuracy
    overall = accuracy_results['overall']
    overall_accuracy_pct = f"{overall['accuracy']*100:.2f}%" if overall['accuracy'] is not None else "N/A"
    print("-" * 60)
    print(f"{'OVERALL':<20} {overall['missing_count']:<15} {overall['correct_imputations']:<10} {overall_accuracy_pct:<10}")
    print("-" * 60)

    # Confusion matrix for categorical variables
    print("\nConfusion Matrices for Selected Columns:")
    print("-" * 60)

    # Limit to first 5 columns to avoid too much output
    for column in original_df.columns[:5]:
        
        col_missing_mask = missing_mask[column] if column in missing_mask.columns else pd.Series(False, index=missing_mask.index)
        col_missing_count = col_missing_mask.sum()
        
        # Skip columns with no missing values
        if col_missing_count == 0:
            continue
        
        # Get original and imputed values for the missing locations
        original_values = original_df.loc[col_missing_mask, column]
        imputed_values = imputed_df.loc[col_missing_mask, column]
        
        # Get unique values
        all_values = sorted(set(original_df[column].unique()) | set(imputed_df[column].unique()))
        
        if len(all_values) <= 10:  # Only show confusion matrix for categorical variables with few values
            print(f"\nConfusion Matrix for {column}:")
            conf_matrix = pd.crosstab(original_values, imputed_values, rownames=['Actual'], colnames=['Predicted'])
            print(conf_matrix)
            print("-" * 40)    
            
def accuracy_vs_iterations(
    empty_file, train_file, test_file, missing_file,
    results_folder, folder_name, nb_max_iter=50, iter_per_step=10, verbose=True
):
    """
    Evaluate the accuracy of imputation as a function of the number of iterations.
    """
    accuracies, nb_iterations = [], []
    for i in range(nb_max_iter + 1):
        iter_accuracies = []
        for j in range(iter_per_step):
            bn = BayesianNetwork(empty_file)
            bn = bn.learn_structure(train_file, max_iterations=i, criterion='bic', verbose=False)
            bn.impute_missing_values(missing_file, f"{results_folder}/{folder_name}_test_missing_learned_{i}_{j}.csv")
            accuracy_results = calculate_imputation_accuracy(
                test_file, missing_file, f"{results_folder}/{folder_name}_test_missing_learned_{i}_{j}.csv"
            )['overall']['accuracy']
            iter_accuracies.append(accuracy_results)

        accuracies.append(np.mean(np.array(iter_accuracies)))
        nb_iterations.append(i)
        
        if verbose and i % 10 == 0:
            print(f"Accuracies: {accuracies}")
        
    if verbose:
        print(accuracies)
        
    return accuracies


def main():
    """ 
    Main function to run the Bayesian Network imputation process.
    """
    # Check command line arguments
    if len(sys.argv) != 8:
        print("Usage: python main.py <bn_empty> <train_dataset> <test_dataset> <test_missing_dataset> <missing_output_file> <bn_output_file> <nber_of_iterations>")
        sys.exit(1)
    
    # Parse command line arguments  
    empty_file_bn = sys.argv[1]
    train_file = sys.argv[2]
    test_file = sys.argv[3]
    test_missing_file = sys.argv[4]
    missing_output_file = sys.argv[5]
    bn_output_file = sys.argv[6]
    max_iterations = int(sys.argv[7])
    
    # Learn structure from training data
    bn = BayesianNetwork(empty_file_bn)
    bn = bn.learn_structure(train_file, max_iterations=max_iterations)
    
    # Save the learned BN
    bn.write(bn_output_file)
    
    # Impute missing values on test set and save them
    bn.impute_missing_values(test_missing_file, missing_output_file)
    
    # Evaluate imputation quality
    accuracy_results = calculate_imputation_accuracy(test_file, test_missing_file, missing_output_file)
    analyze_imputation_results(accuracy_results, test_file, test_missing_file, missing_output_file)

if __name__ == "__main__": 
    main()

### Example usage ###

# python3 bayesiannetwork.py data/asia/asia_missing_probabilities.bif data/asia/train.csv data/asia/test.csv data/asia/test_missing.csv uuuu.csv uuuu.bif 50

# python3 bayesiannetwork.py data/alarm/alarm_missing_probabilities.bif data/alarm/train.csv data/alarm/test.csv data/alarm/test_missing.csv uuuu.csv uuuu.bif 50

# python3 bayesiannetwork.py data/sachs/sachs_missing_probabilities.bif data/sachs/train.csv data/sachs/test.csv data/sachs/test_missing.csv uuuu.csv uuuu.bif 50

# python3 bayesiannetwork.py data/sprinkler/sprinkler_missing_probabilities.bif data/sprinkler/train.csv data/sprinkler/test.csv data/sprinkler/test_missing.csv uuuu.csv uuuu.bif 50

# python3 bayesiannetwork.py data/water/water_missing_probabilities.bif data/water/train.csv data/water/test.csv data/water/test_missing.csv uuuu.csv uuuu.bif 50

# python3 bayesiannetwork.py data/andes/andes_missing_probabilities.bif data/andes/train.csv data/andes/test.csv data/andes/test_missing.csv uuuu.csv uuuu.bif 50