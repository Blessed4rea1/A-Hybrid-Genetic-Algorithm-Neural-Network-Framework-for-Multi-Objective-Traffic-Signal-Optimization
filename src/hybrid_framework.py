import pandas as pd
from neural_network import TrafficPredictor
from ga_optimization import GeneticAlgorithmOptimizer


class HybridTrafficOptimizer:
    """Hybrid GA + NN framework for traffic signal optimization."""
    
    def __init__(self, dataset_path):
        """Initialize the hybrid optimizer.
        
        Args:
            dataset_path: Path to the traffic dataset CSV file
        """
        self.dataset_path = dataset_path
        self.predictor = TrafficPredictor()
        self.optimizer = GeneticAlgorithmOptimizer()
        self.results = {}
    
    def train_neural_network(self, epochs=20):
        """Train the neural network for traffic prediction.
        
        Args:
            epochs: Number of training epochs
            
        Returns:
            Mean predicted traffic flow
        """
        print("\n" + "="*60)
        print("STEP 1: NEURAL NETWORK TRAINING")
        print("="*60)
        
        X_train, X_test, y_train, y_test = self.predictor.load_data(self.dataset_path)
        self.predictor.train(X_train, y_train, epochs=epochs)
        self.predictor.predict(X_test)
        
        mean_traffic = self.predictor.get_mean_prediction()
        print(f"Mean predicted traffic: {mean_traffic:.2f} vehicles\n")
        
        self.results['nn_mean_prediction'] = mean_traffic
        return mean_traffic
    
    def optimize_signal_timing(self, mean_traffic, generations=50):
        """Optimize signal timing using hybrid GA + NN.
        
        Args:
            mean_traffic: Mean traffic prediction from NN
            generations: Number of GA generations
            
        Returns:
            Best signal timing configuration
        """
        print("\n" + "="*60)
        print("STEP 2: GENETIC ALGORITHM OPTIMIZATION (HYBRID)")
        print("="*60)
        
        # Create hybrid fitness function with captured mean_traffic
        def hybrid_fitness_with_prediction(individual):
            return self.optimizer.hybrid_fitness(individual, mean_traffic)
        
        best_timing = self.optimizer.optimize(
            fitness_func=hybrid_fitness_with_prediction,
            population_size=50,
            generations=generations,
            verbose=True
        )
        
        print()
        self.results['best_timing'] = best_timing
        self.results['best_fitness'] = self.optimizer.best_fitness
        return best_timing
    
    def run_full_pipeline(self, nn_epochs=20, ga_generations=50):
        """Run the complete hybrid optimization pipeline.
        
        Args:
            nn_epochs: Neural network training epochs
            ga_generations: GA optimization generations
            
        Returns:
            Dictionary with results
        """
        print("\n" + "#"*60)
        print("# HYBRID GA + NN TRAFFIC SIGNAL OPTIMIZATION FRAMEWORK")
        print("#"*60)
        
        # Step 1: Train NN
        mean_traffic = self.train_neural_network(epochs=nn_epochs)
        
        # Step 2: Run GA with NN predictions
        best_timing = self.optimize_signal_timing(
            mean_traffic=mean_traffic,
            generations=ga_generations
        )
        
        # Generate summary report
        self.print_summary()
        
        return self.results
    
    def print_summary(self):
        """Print optimization results summary."""
        print("\n" + "="*60)
        print("OPTIMIZATION SUMMARY")
        print("="*60)
        print(f"\n📊 Neural Network Results:")
        print(f"   Mean Predicted Traffic: {self.results['nn_mean_prediction']:.2f} vehicles")
        print(f"\n🎯 Genetic Algorithm Results:")
        print(f"   Best Signal Timing: {list(self.results['best_timing'])}")
        print(f"   Phase Durations (seconds): Green={self.results['best_timing'][0]}, "
              f"Yellow={self.results['best_timing'][1]}, "
              f"Red={self.results['best_timing'][2]}, "
              f"All-Red={self.results['best_timing'][3]}")
        print(f"   Best Fitness Score: {self.results['best_fitness']:.4f}")
        print(f"   Total Cycle Time: {sum(self.results['best_timing'])} seconds")
        print("\n" + "="*60 + "\n")
    
    def save_results(self, output_path="optimization_results.txt"):
        """Save optimization results to file.
        
        Args:
            output_path: Path to save results
        """
        with open(output_path, 'w') as f:
            f.write("HYBRID GA + NN TRAFFIC SIGNAL OPTIMIZATION RESULTS\n")
            f.write("="*60 + "\n\n")
            f.write(f"Neural Network Mean Prediction: {self.results['nn_mean_prediction']:.2f}\n")
            f.write(f"Best Signal Timing: {list(self.results['best_timing'])}\n")
            f.write(f"Best Fitness Score: {self.results['best_fitness']:.4f}\n")
            f.write(f"Total Cycle Time: {sum(self.results['best_timing'])} seconds\n")
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    # Run the complete hybrid framework
    optimizer = HybridTrafficOptimizer("../dataset/traffic_dataset.csv")
    results = optimizer.run_full_pipeline(nn_epochs=20, ga_generations=50)
    optimizer.save_results()
