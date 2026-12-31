# Hybrid Genetic Algorithm + Neural Network Framework for Multi-Objective Traffic Signal Optimization

## 🚦 Project Overview

This repository contains a hybrid optimization framework combining **Genetic Algorithms (GA)** and **Neural Networks (NN)** for traffic signal timing at a signalized intersection. It is a learning prototype on synthetic data: it shows how a prediction can feed a GA, and is not a traffic model for real use. See [Limitations](#️-limitations).

### Key Features

- **Neural Network Component**: Predicts traffic flow patterns using vehicle count, speed, and queue length
- **Genetic Algorithm Component**: Optimizes signal timing configurations (4 phases) to minimize multi-objective fitness
- **Hybrid Integration**: The mean NN prediction feeds into the GA fitness function
- **Synthetic Dataset**: Randomly generated traffic data with environmental metrics, not validated against real measurements
- **Combined Score**: Adds delay, fuel and emissions into one number to minimize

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

# Install dependencies (tested with Python 3.12 and 3.13)
pip install -r requirements.txt
```

### Run the Framework

```bash
# Generate dataset
python dataset/data_generator.py

# Run hybrid optimization pipeline
python src/main.py
```

### Test

```bash
python -m unittest discover -s tests
```

The tests also check that the example output below is what the program really gives.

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

From `python src/main.py` with the pinned dependencies. The run is seeded, and gave the same result on Python 3.12 and 3.13:

```
============================================================
OPTIMIZATION SUMMARY
============================================================

📊 Neural Network Results:
   Mean Predicted Traffic: 18.78 vehicles

🎯 Genetic Algorithm Results:
   Best Signal Timing: [10, 10, 10, 10]
   Phase Durations (seconds): Green=10, Yellow=10, Red=10, All-Red=10
   Best Fitness Score: 22.4325
   Total Cycle Time: 40 seconds
```

## ⚠️ Limitations

- **The best timing is always the shortest allowed.** Every term of the fitness function grows with the total cycle time, so the GA correctly finds the lower limit of 10 seconds for each phase. A useful model needs a cost for phases that are too short, such as queues that don't clear and time lost at each change.
- **The prediction doesn't change which timing wins.** It scales the score of every timing equally.
- **It is one objective, not three.** Fuel and emissions are fixed multiples of delay, so there is nothing to trade off.
- **The data is random.** Each vehicle count is independent of the one before, so there is no pattern for the network to learn.

## 🔧 Dependencies

TensorFlow, DEAP, NumPy, Pandas and scikit-learn. The exact tested versions are in [`requirements.txt`](requirements.txt).

## 📚 References

### Traffic Signal Optimization
- Webster, F. V., & Cobbe, B. M. (1966). "Traffic Signals." Road Research Technical Paper No. 56.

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
  author={Mohamoud, Abdiqafar},
  year={2026},
  url={https://github.com/Blessed4rea1/A-Hybrid-Genetic-Algorithm-Neural-Network-Framework-for-Multi-Objective-Traffic-Signal-Optimization}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

**Abdiqafar Mohamoud** - GitHub: [@Blessed4rea1](https://github.com/Blessed4rea1)

---

**Last Updated**: December 31, 2026
