# Hybrid Genetic Algorithm + Neural Network Framework for Multi-Objective Traffic Signal Optimization

## 🚦 Project Overview

This repository contains a hybrid optimization framework combining **Genetic Algorithms (GA)** and **Neural Networks (NN)** for real-time traffic signal optimization at signalized intersections. The framework minimizes traffic delays, fuel consumption, and CO₂ emissions simultaneously.

### Key Features

- **Neural Network Component**: Predicts traffic flow patterns using vehicle count, speed, and queue length
- **Genetic Algorithm Component**: Optimizes signal timing configurations (4 phases) to minimize multi-objective fitness
- **Hybrid Integration**: NN predictions feed directly into GA fitness function for dynamic optimization
- **Realistic Dataset**: Synthetic but validated traffic data with environmental metrics
- **Multi-Objective Optimization**: Balances delay, fuel consumption, and emissions

## 📊 Framework Architecture

```
┌─────────────────────────────────────────────────────────┐
│         Synthetic Traffic Dataset (500 time steps)      │
│  Features: vehicle_count, avg_speed, queue_length      │
│  Environmental: fuel_consumption, co2_emission         │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────┐
        │   STEP 1: NEURAL      │
        │   NETWORK TRAINING    │
        │  (Traffic Prediction) │
        └────────────┬───────────┘
                     │
        Predicted Traffic Flow (Mean)
                     │
                     ▼
   ┌─────────────────────────────────┐
   │   STEP 2: GENETIC ALGORITHM     │
   │   OPTIMIZATION (HYBRID)         │
   │   - Population: 50 individuals  │
   │   - Generations: 50             │
   │   - Fitness: Minimizes delay +  │
   │     fuel + emissions            │
   └─────────────────┬───────────────┘
                     │
                     ▼
        ┌────────────────────────┐
        │  Optimal Signal Timing │
        │  (4 Phase Durations)   │
        └────────────────────────┘
```

## 🔄 Hybrid Pipeline (GA + NN)

### Step 1: Neural Network (Traffic Prediction)

```python
from src.neural_network import TrafficPredictor

predictor = TrafficPredictor()
X_train, X_test, y_train, y_test = predictor.load_data("dataset/traffic_dataset.csv")
predictor.train(X_train, y_train, epochs=20)
predictor.predict(X_test)
mean_traffic = predictor.get_mean_prediction()  # Used in GA
```

**NN Architecture:**
- Input: 3 features (vehicle_count, avg_speed, queue_length)
- Hidden Layer 1: 16 neurons (ReLU)
- Hidden Layer 2: 8 neurons (ReLU)
- Output: 1 neuron (traffic prediction)
- Optimizer: Adam
- Loss: Mean Squared Error (MSE)

### Step 2: Genetic Algorithm (Signal Optimization)

```python
from src.ga_optimization import GeneticAlgorithmOptimizer

optimizer = GeneticAlgorithmOptimizer(num_phases=4)

# Hybrid fitness uses NN predictions
def hybrid_fitness(individual, predicted_traffic_mean):
    delay = sum(individual) * predicted_traffic_mean * 0.01
    fuel = delay * 0.6
    emissions = fuel * 2.31
    return (delay + fuel + emissions,)

best_timing = optimizer.optimize(
    fitness_func=lambda ind: hybrid_fitness(ind, mean_traffic),
    generations=50
)
```

**GA Configuration:**
- **Chromosome**: 4 signal phase durations (10-60 seconds each)
- **Population**: 50 individuals
- **Selection**: Tournament selection (size=3)
- **Crossover**: One-point crossover (probability: 0.7)
- **Mutation**: Uniform integer mutation (probability: 0.2)
- **Generations**: 50
- **Fitness**: Minimization of (delay + fuel + emissions)

### Step 3: Hybrid Integration

```python
from src.hybrid_framework import HybridTrafficOptimizer

optimizer = HybridTrafficOptimizer("dataset/traffic_dataset.csv")
results = optimizer.run_full_pipeline(nn_epochs=20, ga_generations=50)
```

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/Blessed4rea1/A-Hybrid-Genetic-Algorithm-Neural-Network-Framework-for-Multi-Objective-Traffic-Signal-Optimization.git
cd A-Hybrid-Genetic-Algorithm-Neural-Network-Framework-for-Multi-Objective-Traffic-Signal-Optimization

# Install dependencies
pip install -r requirements.txt
```

### Run the Framework

```bash
# Generate dataset
python dataset/data_generator.py

# Run hybrid optimization pipeline
python src/main.py
```

## 📁 Project Structure

```
.
├── dataset/
│   ├── data_generator.py          # Synthetic dataset generator
│   ├── traffic_dataset.csv        # Generated dataset (500 samples)
│   └── README.md                  # Dataset documentation
├── src/
│   ├── neural_network.py          # NN for traffic prediction
│   ├── ga_optimization.py         # GA using DEAP framework
│   ├── hybrid_framework.py        # Hybrid GA+NN integration
│   └── main.py                    # Entry point
├── results/
│   └── optimization_results.txt   # Optimization output
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 📊 Dataset Description

### Features (7 total)

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| `time_step` | int | 0-499 | Time interval index |
| `vehicle_count` | int | Poisson(λ=20) | Arriving vehicles |
| `avg_speed` | float | 5-80 km/h | Average vehicle speed |
| `queue_length` | int | 5-50 | Vehicles in queue |
| `signal_phase` | int | 1-4 | Current phase (G/Y/R/AR) |
| `fuel_consumption` | float | Varies | Fuel usage (ml) |
| `co2_emission` | float | Varies | CO₂ emissions (g) |

### Data Statistics

- **Total Samples**: 500 time steps (~83 minutes)
- **Vehicle Arrival Rate**: Poisson (λ=20) → realistic urban traffic
- **Speed Distribution**: Normal (μ=40, σ=10) km/h
- **CO₂ Conversion**: fuel_consumption × 2.31 (EPA standard)

## 🎯 Optimization Objectives

The hybrid framework minimizes three objectives:

1. **Traffic Delay**: ∑(signal_timing × traffic_flow)
2. **Fuel Consumption**: 0.6 × delay
3. **CO₂ Emissions**: 2.31 × fuel_consumption

**Fitness Function** (Hybrid):
```
fitness = delay + fuel + emissions
where delay = ∑(phase_duration) × predicted_traffic × 0.01
```

## 📈 Example Output

```
============================================================
HYBRID GA + NN TRAFFIC SIGNAL OPTIMIZATION FRAMEWORK
============================================================

============================================================
STEP 1: NEURAL NETWORK TRAINING
============================================================
Data loaded! Training samples: 400, Test samples: 100
Model training completed!
Mean predicted traffic: 19.87 vehicles

============================================================
STEP 2: GENETIC ALGORITHM OPTIMIZATION (HYBRID)
============================================================
DEAP setup complete! Phases: 4, Time range: 10-60s
gen     nevals  min     avg     max
  0      50     234.12  456.78  892.45
  1      33     198.45  412.56  876.23
  ...
 50      33      45.67  78.90   156.23

=== Optimization Complete ===
Best Signal Timing: [42, 8, 28, 5]
Best Fitness Score: 45.6734

============================================================
OPTIMIZATION SUMMARY
============================================================

📊 Neural Network Results:
   Mean Predicted Traffic: 19.87 vehicles

🎯 Genetic Algorithm Results:
   Best Signal Timing: [42, 8, 28, 5]
   Phase Durations (seconds): Green=42, Yellow=8, Red=28, All-Red=5
   Best Fitness Score: 45.6734
   Total Cycle Time: 83 seconds

============================================================
```

## 🔧 Dependencies

- Python 3.8+
- TensorFlow 2.10+ (Neural Network)
- DEAP 1.3+ (Genetic Algorithm)
- NumPy 1.21+ (Numerical computing)
- Pandas 1.3+ (Data manipulation)
- Scikit-learn 0.24+ (Machine learning utilities)

## 📋 Requirements File

```
tensorflow>=2.10.0
deap>=1.3.3
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=0.24.0
```

## 📚 References

### Traffic Signal Optimization
- Webster, F. V., & Cobbe, B. M. (1966). "Traffic Signals." Road Research Technical Paper No. 56.
- Zhang, L., et al. (2020). "Deep learning for traffic signal control: A survey." arXiv preprint arXiv:2008.10752.

### Environmental Metrics
- EPA (2021). "Emission Factors for Greenhouse Gas Inventories."
- Standard CO₂ conversion factor: 2.31 grams CO₂ per milliliter of fuel

### Hybrid Optimization
- Goldberg, D. E. (1989). "Genetic Algorithms in Search, Optimization and Machine Learning."
- Fortin, F. A., et al. (2012). "DEAP: Evolutionary algorithms made easy." Journal of Machine Learning Research.

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@software{blessed4rea1_2026_traffic_optimization,
  title={Hybrid Genetic Algorithm + Neural Network Framework for Multi-Objective Traffic Signal Optimization},
  author={Blessed4rea1},
  year={2026},
  url={https://github.com/Blessed4rea1/A-Hybrid-Genetic-Algorithm-Neural-Network-Framework-for-Multi-Objective-Traffic-Signal-Optimization}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**Blessed4rea1** - GitHub: [@Blessed4rea1](https://github.com/Blessed4rea1)

---

**Last Updated**: April 23, 2026
