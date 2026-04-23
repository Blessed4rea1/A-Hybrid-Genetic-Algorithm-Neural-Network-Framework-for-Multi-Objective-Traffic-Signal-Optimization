import random
from deap import base, creator, tools, algorithms


class GeneticAlgorithmOptimizer:
    """Genetic Algorithm for traffic signal optimization using DEAP."""
    
    def __init__(self, min_time=10, max_time=60, num_phases=4):
        """Initialize the GA optimizer.
        
        Args:
            min_time: Minimum signal phase duration (seconds)
            max_time: Maximum signal phase duration (seconds)
            num_phases: Number of signal phases
        """
        self.min_time = min_time
        self.max_time = max_time
        self.num_phases = num_phases
        self.best_individual = None
        self.best_fitness = None
        self.toolbox = None
        self.setup_deap()
    
    def setup_deap(self):
        """Set up DEAP framework for multi-objective optimization."""
        # Clear any previous DEAP definitions
        if hasattr(creator, "FitnessMin"):
            del creator.FitnessMin
        if hasattr(creator, "Individual"):
            del creator.Individual
        
        # Create fitness (minimize) and individual
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMin)
        
        self.toolbox = base.Toolbox()
        
        # Chromosome: signal timings for each phase
        self.toolbox.register(
            "attr_time", random.randint, self.min_time, self.max_time
        )
        self.toolbox.register(
            "individual",
            tools.initRepeat,
            creator.Individual,
            self.toolbox.attr_time,
            self.num_phases
        )
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
        # Genetic operators
        self.toolbox.register("mate", tools.cxOnePoint)
        self.toolbox.register(
            "mutate",
            tools.mutUniformInt,
            low=self.min_time,
            up=self.max_time,
            indpb=0.2
        )
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        
        print(f"DEAP setup complete! Phases: {self.num_phases}, Time range: {self.min_time}-{self.max_time}s")
    
    def simple_fitness(self, individual):
        """Basic fitness function (delay + fuel + emissions).
        
        Args:
            individual: Signal timing chromosome
            
        Returns:
            Tuple with fitness value
        """
        delay = sum(individual) * random.uniform(0.8, 1.2)
        fuel = delay * 0.5
        emissions = fuel * 2.31
        
        return (delay + fuel + emissions,)
    
    def hybrid_fitness(self, individual, predicted_traffic_mean):
        """Hybrid fitness function using NN predictions.
        
        Args:
            individual: Signal timing chromosome
            predicted_traffic_mean: Mean traffic prediction from NN
            
        Returns:
            Tuple with fitness value
        """
        delay = sum(individual) * predicted_traffic_mean * 0.01
        fuel = delay * 0.6
        emissions = fuel * 2.31
        
        return (delay + fuel + emissions,)
    
    def optimize(
        self,
        fitness_func,
        population_size=50,
        generations=50,
        cxpb=0.7,
        mutpb=0.2,
        verbose=True
    ):
        """Run genetic algorithm optimization.
        
        Args:
            fitness_func: Fitness function to use
            population_size: Number of individuals in population
            generations: Number of generations to evolve
            cxpb: Crossover probability
            mutpb: Mutation probability
            verbose: Print progress information
            
        Returns:
            best_individual: Best solution found
        """
        self.toolbox.register("evaluate", fitness_func)
        
        population = self.toolbox.population(n=population_size)
        
        # Run evolutionary algorithm
        population, logbook = algorithms.eaSimple(
            population,
            self.toolbox,
            cxpb=cxpb,
            mutpb=mutpb,
            ngen=generations,
            verbose=verbose
        )
        
        # Extract best individual
        self.best_individual = tools.selBest(population, 1)[0]
        self.best_fitness = self.best_individual.fitness.values[0]
        
        if verbose:
            print(f"\n=== Optimization Complete ===")
            print(f"Best Signal Timing: {self.best_individual}")
            print(f"Best Fitness Score: {self.best_fitness:.4f}")
        
        return self.best_individual
    
    def get_best_solution(self):
        """Get the best solution found.
        
        Returns:
            Tuple of (best_individual, best_fitness)
        """
        if self.best_individual is None:
            raise ValueError("No optimization has been run yet. Call optimize() first.")
        return self.best_individual, self.best_fitness


if __name__ == "__main__":
    # Example usage
    optimizer = GeneticAlgorithmOptimizer(num_phases=4)
    optimizer.optimize(
        fitness_func=optimizer.simple_fitness,
        population_size=50,
        generations=50
    )
