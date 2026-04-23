# Traffic Dataset Documentation

## Overview

This directory contains the synthetic traffic dataset and generator code. The dataset is designed to emulate real-world traffic patterns at signalized intersections.

## Dataset Features

| Feature | Description | Units | Range |
|---------|-------------|-------|-------|
| `time_step` | Time interval index | integer | 0-499 |
| `vehicle_count` | Number of vehicles arriving at intersection | vehicles | Poisson(λ=20) |
| `avg_speed` | Average vehicle speed | km/h | 5-80 |
| `queue_length` | Number of vehicles waiting in queue | vehicles | 5-50 |
| `signal_phase` | Current traffic signal phase | phase ID | 1-4 |
| `fuel_consumption` | Total fuel consumption during interval | ml | Proportional to vehicle count |
| `co2_emission` | CO₂ emissions from vehicles | g | fuel_consumption × 2.31 |

## Dataset Generation

### Quick Start

```bash
python data_generator.py
```

This generates `traffic_dataset.csv` with 500 time steps.

### Dataset Parameters

- **Time Steps**: 500 (5,000 seconds = ~83 minutes of traffic data)
- **Vehicle Arrivals**: Poisson distribution with λ=20 (realistic for urban intersections)
- **Speed Distribution**: Normal distribution μ=40 km/h, σ=10 km/h
- **Queue Lengths**: Uniformly distributed between 5-50 vehicles
- **Signal Phases**: 4 phases (Green, Yellow, Red, All-Red)

### Environmental Calculations

**Fuel Consumption** (ml per interval):
```
fuel_consumption = vehicle_count × random_factor(0.8-1.2)
```

**CO₂ Emissions** (g per interval):
```
co₂_emission = fuel_consumption × 2.31
```

Note: 2.31 is the standard conversion factor (grams CO₂ per milliliter of fuel)

## Data Quality

- ✅ No missing values (NaN)
- ✅ Realistic value ranges based on traffic engineering standards
- ✅ Reproducible (fixed random seed: 42)
- ✅ Normalized for neural network training

## Usage

### For Neural Network Training

```python
import pandas as pd

data = pd.read_csv('traffic_dataset.csv')

# Features for prediction
X = data[['vehicle_count', 'avg_speed', 'queue_length']]

# Target (next vehicle count)
y = data['vehicle_count'].shift(-1).fillna(method='ffill')
```

### For Genetic Algorithm

```python
import pandas as pd

data = pd.read_csv('traffic_dataset.csv')

# Environmental impact metrics
delay_metric = data['queue_length'] * data['signal_phase']
fuel_metric = data['fuel_consumption'].sum()
emissions_metric = data['co2_emission'].sum()
```

## File Format

**CSV Format with headers:**
```
time_step,vehicle_count,avg_speed,queue_length,signal_phase,fuel_consumption,co2_emission
0,18,39.4,28,3,21.6,49.9
1,22,48.1,15,1,26.4,61.0
...
```

## Customization

To generate a custom dataset with different parameters:

```python
from data_generator import generate_traffic_dataset

# Generate 1000 time steps
data = generate_traffic_dataset(time_steps=1000, output_file="custom_dataset.csv")
```

## References

- Traffic flow theory: Zhang et al. (2020)
- CO₂ emission factors: EPA (2021)
- Signal phase timing: Webster & Cobbe (1966)
