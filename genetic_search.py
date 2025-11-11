import numpy as np
import time
import matplotlib.pyplot as plt
import os
import tensorflow as tf
import gc
from src.ga_functions import create_chromosome, tournament_selection, mutation, two_point_crossover, fitness_func, transform_chromosome

class GeneticSearch:
    """
    Genetic algorithm for feature selection and hyperparameter optimization.

    Attributes:
        popsize (int): Population size.
        ngeneration (int): Number of generations.
        nFeatures (int): Number of features.
        nParameters (int): Number of parameters.
        cprob (float): Crossover probability.
        tour_size (int): Tournament size for selection.
        selection (callable): Selection function.
        elitism (bool): Whether to use elitism.
        mutation (callable): Mutation function.
        crossover (callable): Crossover function.
        fitness_function (callable): Fitness function.
        cwd (str): Current working directory.
        seed (int): Random seed.
    """
    
    def __init__(self, popsize=100, ngeneration=1000, nFeatures=None, nParameters=None, cprob=0.6, tour_size=2,
                 selection=tournament_selection, elitism=True, mutation=mutation, crossover=two_point_crossover, fitness_function=fitness_func, cwd=None, seed=None):
        self.popsize = popsize
        self.ngeneration = ngeneration
        self.nFeatures = nFeatures
        self.nParameters = nParameters
        self.cprob = cprob
        self.tour_size = tour_size
        self.selection = selection
        self.elitism = elitism
        self.mutation = mutation
        self.crossover = crossover
        self.fitness_function = fitness_function
        self.cwd = cwd
        self.seed = seed

    def search(self, df_train, df_test, cwd):
        """
        Executes the genetic algorithm search.

        Args:
            df_train (DataFrame): Training data.
            df_test (DataFrame): Test data.
            cwd (str): Current working directory.

        Returns:
            None
        """
        start_time_AG = time.time()
        chromosome_size = self.nFeatures + self.nParameters

        # Initialize population
        population = np.array([create_chromosome() for _ in range(self.popsize)], dtype='O')

        output = np.zeros((self.ngeneration, 4))
        output_score = np.zeros(self.ngeneration)
        bestFitness = float('-inf')

        results_dir = os.path.join(cwd, f'results_{self.seed}')
        os.makedirs(results_dir, exist_ok=True)

        with open(os.path.join(results_dir, 'bestIndivGen.txt'), 'w') as f_best_indiv_gen:
            for i in range(self.ngeneration):
                print(f'Generation {i}')
                start_time_generation = time.time()

                fitness = np.zeros(self.popsize)
                score = np.zeros(self.popsize)

                # Calculate the fitness of each individual
                for j in range(self.popsize):
                    gc.collect()
                    print(f'Generation: {i}, Individual: {j}')
                    with tf.device('/GPU:0'):
                        score[j], fitness[j] = self.fitness_function(
                            chromosome=population[j], 
                            df_train=df_train, 
                            df_test=df_test, 
                            nfeature=self.nFeatures
                        )

                output_score[i] = np.max(score)
                output[i, 0] = np.mean(fitness)  # Mean fitness of population
                output[i, 1] = np.std(fitness)   # Fitness standard deviation
                output[i, 2] = np.max(fitness)   # Best fitness

                bestFitness_Id = np.argmax(fitness)

                if bestFitness < np.max(fitness):
                    bestInd = population[bestFitness_Id]
                    bestFitness = np.max(fitness)

                best_ind_with_names = transform_chromosome(bestInd)
                features_array = np.array(bestInd[:self.nFeatures], dtype='int32')
                output[i, 3] = sum(features_array)  # Number of features

                f_best_indiv_gen.write(f'{best_ind_with_names}\n')
                print(f'Best Fitness gen. {i}: {bestFitness}')

                # Generate offspring
                children = np.zeros((self.popsize, chromosome_size), dtype='O')
                for j in range(int(self.popsize / 2)):
                    parent1, parent2 = self.selection(fitness, population, self.tour_size)
                    child1, child2 = self.crossover(parent1, parent2, self.cprob)
                    child1 = self.mutation(child1, prob=self.cprob)
                    child2 = self.mutation(child2, prob=self.cprob)
                    children[2 * j] = child1
                    children[2 * j + 1] = child2

                if self.elitism:
                    childId = np.random.choice(self.popsize, 1)
                    children[childId] = population[bestFitness_Id]

                population = children

                print(f'End of generation {i} ({(time.time() - start_time_generation) / 60:.2f}min)')

        print(f'End of AG ({(time.time() - start_time_AG) / 60:.2f}min)')
        print(f'End of AG in days ({((time.time() - start_time_AG) / 3600 / 24):.2f} days)')

        with open(os.path.join(results_dir, 'bestIndiv.txt'), 'w') as f:
            f.write(f'Fitness: {bestFitness}\n{best_ind_with_names}\nTime AG: {((time.time() - start_time_AG) / 3600 / 24):.2f} days')

        np.savetxt(os.path.join(results_dir, 'fitnessGenInfor.txt'), output, delimiter=',', fmt='%.5f',
                   header='meanFitness,stdFitness,maxFitness,quantAtt', comments='')

        self._plot_results(output, output_score, results_dir)

    def _plot_results(self, output, output_score, results_dir):
        """
        Plots the results of the genetic algorithm.

        Args:
            output (ndarray): Array containing the fitness information for each generation.
            output_score (ndarray): Array containing the best score for each generation.
            results_dir (str): Directory to save the plots.

        Returns:
            None
        """
        plt.figure()
        plt.plot(np.arange(self.ngeneration), output[:, 0], '-')
        plt.title('Average Fitness per Generation')
        plt.xlabel('Generations')
        plt.ylabel('Average Fitness')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'AverageFitnessEachGen.pdf'), format='pdf')
        plt.clf()

        plt.figure()
        plt.plot(np.arange(self.ngeneration), output[:, 1], 'ko-')
        plt.title('Fitness Standard Deviation per Generation')
        plt.xlabel('Generations')
        plt.ylabel('Fitness Standard Deviation')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'StdDevFitnessEachGen.pdf'), format='pdf')
        plt.clf()

        plt.figure()
        plt.plot(np.arange(self.ngeneration), output[:, 2], 'ko-')
        plt.title('Best Fitness per Generation')
        plt.xlabel('Generations')
        plt.ylabel('Best Fitness')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'BestFitnessEachGen.pdf'), format='pdf')
        plt.clf()

        plt.figure()
        plt.plot(np.arange(self.ngeneration), output_score, 'ko-')
        plt.title('Best Accuracy per Generation')
        plt.xlabel('Generations')
        plt.ylabel('Best F1 Score')
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'BestAccuracyEachGen.pdf'), format='pdf')
        plt.clf()

        fig, host = plt.subplots()
        fig.subplots_adjust(right=0.75)
        par1 = host.twinx()
        p1, = host.plot(output_score, "ko-", label="Fitness")
        p2, = par1.plot(output[:, 3], "r-", label="Number of Attributes")
        host.set_xlabel("Generations")
        host.set_ylabel("Fitness")
        par1.set_ylabel("Number of Attributes")
        lines = [p1, p2]
        host.legend(lines, [l.get_label() for l in lines])
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'FitnessAndAttributesEachGen.pdf'), format='pdf')
        plt.clf()
