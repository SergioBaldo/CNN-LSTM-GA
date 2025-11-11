from dotenv import load_dotenv, find_dotenv
import numpy as np
import os
from src.neural_network import Model
load_dotenv(find_dotenv(), override=True)

PARAMETERS_NAMES = np.array(list(m for m in os.environ["PARAMETERS_NAMES"].replace("\n", "").split(",")))
ACTIVATION_CNN_LAYERS = os.environ["ACTIVATION_CNN_LAYERS"].split(",")
ACTIVATION_DENSE_LAYERS = os.environ["ACTIVATION_DENSE_LAYERS"].split(",")
EPOCHS = [int(x) for x in os.environ["EPOCHS"].split(",")]
OPTIMIZER = os.environ["OPTIMIZER"].split(",")
LEARNING_RATE = [float(x) for x in os.environ["LEARNING_RATE"].split(",")]
MOMENTUM = [float(x) for x in os.environ["MOMENTUM"].split(",")]
SCALER = os.environ["SCALER"].split(",")
CNN_FILTERS = [int(x) for x in os.environ["CNN_FILTERS"].split(",")]
CNN_KERNEL_SIZE = [int(x) for x in os.environ["CNN_KERNEL_SIZE"].split(",")]
LSTM_UNITS = [int(x) for x in os.environ["LSTM_UNITS"].split(",")]
DENSE_UNITS = [int(x) for x in os.environ["DENSE_UNITS"].split(",")]
POOL_SIZE = [int(x) for x in os.environ["POOL_SIZE"].split(",")]
DROPOUT = [float(x) for x in os.environ["DROPOUT"].split(",")]
PADDING = os.environ["PADDING"].split(",")
CLASSIFICATION_TYPE = os.environ["CLASSIFICATION_TYPE"]

if CLASSIFICATION_TYPE == "Binary":
    FEATURES_NAMES = np.array(list(m for m in os.environ["FEATURES_NAMES_BINARY"].replace("\n", "").split(",")))
elif CLASSIFICATION_TYPE == "Category":
    FEATURES_NAMES = np.array(list(m for m in os.environ["FEATURES_NAMES_CATEGORY"].replace("\n", "").split(",")))

def create_chromosome():
    """
    Creates a chromosome for a genetic algorithm representing hyperparameters 
    for a neural network model.

    Parameters:
    - nfeatures (int): Number of features to include in the chromosome.

    Returns:
    - chromosome (np.array): A chromosome representing hyperparameters and 
      features for a neural network model.
    """

    # Hyperparameters for the neural network model
    hyperparameter = {
        # 1 - Cov1d
        'layer_1_filters': np.random.choice(CNN_FILTERS, 1, replace=False)[0],
        'layer_1_kernel_size': np.random.choice(CNN_KERNEL_SIZE, 1, replace=False)[0],
        'layer_1_padding': np.random.choice(PADDING, 1, replace=False)[0],

        # 1 - Max Pooling
        'layer_2_pool_size': np.random.choice(POOL_SIZE, 1, replace=False)[0],

        # 1 - Dropout
        'layer_3_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 2 - Cov1d
        'layer_4_filters': np.random.choice(CNN_FILTERS, 1, replace=False)[0],
        'layer_4_kernel_size': np.random.choice(CNN_KERNEL_SIZE, 1, replace=False)[0],
        'layer_4_padding': np.random.choice(PADDING, 1, replace=False)[0],

        # 2 - Max Pooling
        'layer_5_pool_size': np.random.choice(POOL_SIZE, 1, replace=False)[0],

        # 2 - Dropout
        'layer_6_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 3 - Cov1d
        'layer_7_filters': np.random.choice(CNN_FILTERS, 1, replace=False)[0],
        'layer_7_kernel_size': np.random.choice(CNN_KERNEL_SIZE, 1, replace=False)[0],
        'layer_7_padding': np.random.choice(PADDING, 1, replace=False)[0],

        # 3 - Max Pooling
        'layer_8_pool_size': np.random.choice(POOL_SIZE, 1, replace=False)[0],

        # 3 - Dropout
        'layer_9_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 4 - Cov1d
        'layer_10_filters': np.random.choice(CNN_FILTERS, 1, replace=False)[0],
        'layer_10_kernel_size': np.random.choice(CNN_KERNEL_SIZE, 1, replace=False)[0],
        'layer_10_padding': np.random.choice(PADDING, 1, replace=False)[0],

        # 4 - Max Pooling
        'layer_11_pool_size': np.random.choice(POOL_SIZE, 1, replace=False)[0],

        # 4 - Dropout
        'layer_12_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 5 - LSTM
        'layer_13_units': np.random.choice(LSTM_UNITS, 1, replace=False)[0],

        # 5 - Dropout
        'layer_14_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 6 - LSTM
        'layer_15_units': np.random.choice(LSTM_UNITS, 1, replace=False)[0],

        # 6 - Dropout
        'layer_16_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 7 - LSTM
        'layer_17_units': np.random.choice(LSTM_UNITS, 1, replace=False)[0],

        # 7 - Dropout
        'layer_18_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 8 - Dense
        'layer_19_units': np.random.choice(DENSE_UNITS, 1, replace=False)[0],

        # 8 - Dropout
        'layer_20_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # 9 - Dense
        'layer_21_units': np.random.choice(DENSE_UNITS, 1, replace=False)[0],

        # 9 - Dropout
        'layer_22_dropout': np.random.choice(DROPOUT, 1, replace=False)[0],

        # Activation functions for CNN and Dense layers
        'activation_cnn_layers': np.random.choice(ACTIVATION_CNN_LAYERS, 1, replace=False)[0],
        'activation_dense_layers': np.random.choice(ACTIVATION_DENSE_LAYERS, 1, replace=False)[0],

        # Training parameters
        'epochs': np.random.choice(EPOCHS, 1, replace=False)[0],
        'optimizer': np.random.choice(OPTIMIZER, 1, replace=False)[0],
        'learning_rate': np.random.choice(LEARNING_RATE, 1, replace=False)[0],
        'momentum': np.random.choice(MOMENTUM, 1, replace=False)[0],
        'scaler': np.random.choice(SCALER, 1, replace=False)[0],
    }

    chromosome_part2 = np.array(list(hyperparameter.values()))

    # part of chromosome that defines features
    chromosome_part1 = np.random.choice(
        [0, 1], size=(len(FEATURES_NAMES), ), p=[0.75, 0.25])

    chromosome = np.concatenate((chromosome_part1, chromosome_part2))

    return chromosome

def transform_chromosome(chromosome):
    """
    Transforms a chromosome into a dictionary with named features and parameters.

    Parameters:
    chromosome (list or array-like): The chromosome to be transformed, containing feature and parameter values.

    Returns:
    dict: A dictionary where keys are the names of the features and parameters, 
          and values are the corresponding values from the chromosome.
    """

    # Define the names of the features and parameters
    names_parameters = np.array([
        # CNN parameters
        'layer_1_filters', 'layer_1_kernel_size', 'layer_1_padding', 'layer_2_pool_size', 'layer_3_dropout',
        'layer_4_filters', 'layer_4_kernel_size', 'layer_4_padding', 'layer_5_pool_size', 'layer_6_dropout',
        'layer_7_filters', 'layer_7_kernel_size', 'layer_7_padding', 'layer_8_pool_size', 'layer_9_dropout',
        'layer_10_filters', 'layer_10_kernel_size', 'layer_10_padding', 'layer_11_pool_size', 'layer_12_dropout',

        # LSTM parameters
        'layer_13_units', 'layer_14_dropout',
        'layer_15_units', 'layer_16_dropout',
        'layer_17_units', 'layer_18_dropout',

        # Dense layers
        'layer_19_units', 'layer_20_dropout',
        'layer_21_units', 'layer_22_dropout',

        # Other parameters
        'activation_cnn_layers',
        'activation_dense_layers',
        'epochs',
        'optimizer',
        'learning_rate',
        'momentum',
        'scaler'
    ])
    names_features_and_parameters = np.concatenate((FEATURES_NAMES, names_parameters))

    # Create a dictionary mapping feature and parameter names to chromosome values
    chromosome_with_names = dict(zip(names_features_and_parameters, chromosome))

    return chromosome_with_names

def tournament_selection(fitness, population, k_tour=2):
    """
    Perform tournament selection to choose two parents from the population based on their fitness values.

    Parameters:
        fitness (numpy.ndarray): Array containing the fitness values of individuals in the population.
        population (numpy.ndarray): Array containing the population of individuals.
        k_tour (int): Number of individuals to select in each tournament.

    Returns:
        tuple: A tuple containing two selected parents.
    """
    id_parent1 = np.random.choice(population.shape[0], k_tour, replace=True)
    id_parent2 = np.random.choice(population.shape[0], k_tour, replace=True)

    idx1 = np.argmax(fitness[id_parent1])
    idx2 = np.argmax(fitness[id_parent2])

    parent1 = population[id_parent1[idx1]]
    parent2 = population[id_parent2[idx2]]

    return parent1, parent2

def two_point_crossover(parent1, parent2, cprob):
    """
    Perform two-point crossover between two parents with a given crossover probability.

    Parameters:
        parent1 (numpy.ndarray): First parent for crossover.
        parent2 (numpy.ndarray): Second parent for crossover.
        cprob (float): Crossover probability.

    Returns:
        tuple: A tuple containing two children resulting from crossover.
    """
    if np.random.rand() < cprob:
        points_crossover = np.random.choice(np.arange(1, len(parent1)), 2, replace=True)
        points_crossover.sort()

        children1 = np.concatenate(
            (
                parent1[: points_crossover[0]],
                parent2[points_crossover[0] : points_crossover[1]],
                parent1[points_crossover[1] :],
            )
        )

        children2 = np.concatenate(
            (
                parent2[: points_crossover[0]],
                parent1[points_crossover[0] : points_crossover[1]],
                parent2[points_crossover[1] :],
            )
        )
    else:
        children1 = parent1.copy()
        children2 = parent2.copy()

    return children1, children2

def fitness_func(chromosome, df_train, df_test, nfeature=None):
    """
    Evaluates the fitness of a given chromosome by training a model and computing its performance.

    Parameters:
    - chromosome (np.array): Array representing the chromosome with features and model parameters.
    - df_train (pd.DataFrame): Training dataset.
    - df_test (pd.DataFrame): Testing dataset.
    - nfeature (int): Number of features in the chromosome.

    Returns:
    - tuple: Fitness score of the model.
    """
    chromosome_feature = chromosome[:nfeature].astype('int32')
    chromosome_model_architecture = chromosome[nfeature:]

    indices_features = np.array(chromosome_feature, dtype=bool)
    
    if indices_features.sum() == 0:
        return -1, -1

    model = Model(df_train, df_test, chromosome_features=indices_features, 
                  chromosome_parameters=chromosome_model_architecture)

    score = model.fit_predict()

    fitness = score
    
    return fitness, fitness

def window_mutation(array, value):
    """
    Performs a mutation by identifying the neighboring values of a given value within an array.

    Parameters:
    - array (np.array): Sorted array from which neighbors are selected.
    - value (int or float): The value whose neighbors are to be found.

    Returns:
    - list: List of neighboring values around the given value in the array.
    """
    window = []

    value1 = np.searchsorted(array, value, side='left') - 1
    if value1 >= 0:
        window.append(array[value1])

    value2 = np.searchsorted(array, value, side='right')
    if value2 < len(array):
        window.append(array[value2])

    return window

def mutation(children, prob = None):
    """
    Performs mutation on a given chromosome to introduce variations.

    Parameters:
    - children (np.array): The chromosome to mutate.

    Returns:
    - np.array: The mutated chromosome.
    """
    # children = np.array(list(children.values()))
    prob = 2 / children.shape[0]
    nfeature = len(FEATURES_NAMES)
    
    children_feature = children[:nfeature].astype('int32')
    children_model_architecture = dict(
        zip(PARAMETERS_NAMES, children[nfeature:])
    )

    for i in range(len(children_feature)):
        if np.random.rand() < prob:
            children_feature[i] = 1 - children_feature[i]

    for key, value in children_model_architecture.items():
        if np.random.rand() < prob:
            if key.startswith('filters'):
                new_values = window_mutation(CNN_FILTERS, int(value))
            elif key.startswith('kernel_size'):
                new_values = window_mutation(CNN_KERNEL_SIZE, int(value))
            elif key.startswith('padding'):
                new_values = PADDING.copy()
                new_values.remove(str(value))
            elif key.startswith('pool_size'):
                new_values = window_mutation(POOL_SIZE, int(value))
            elif key.startswith('dropout'):
                new_values = window_mutation(DROPOUT, float(value))
            elif key.startswith('lstm_units'):
                new_values = window_mutation(LSTM_UNITS, int(value))
            elif key.startswith('dense_units'):
                new_values = window_mutation(DENSE_UNITS, int(value))
            elif key.startswith('activation_cnn'):
                new_values = ACTIVATION_CNN_LAYERS.copy()
                new_values.remove(str(value))
            elif key.startswith('activation_dense'):
                new_values = ACTIVATION_DENSE_LAYERS.copy()
                new_values.remove(str(value))
            elif key.startswith('epochs'):
                new_values = window_mutation(EPOCHS, int(value))
            elif key.startswith('optimizer'):
                new_values = OPTIMIZER.copy()
                new_values.remove(str(value))
            elif key.startswith('learning_rate'):
                new_values = window_mutation(LEARNING_RATE, float(value))
            elif key.startswith('momentum'):
                new_values = window_mutation(MOMENTUM, float(value))
            elif key.startswith('scaler'):
                new_values = SCALER.copy()
                new_values.remove(str(value))

            children_model_architecture[key] = np.random.choice(
                new_values, 1, replace=False
            )[0]

    # Convert the model architecture part back to an array
    children_model_architecture = np.array(list(children_model_architecture.values()))

    # Concatenate the feature part and the model architecture part
    children = np.concatenate((children_feature, children_model_architecture))

    return children
