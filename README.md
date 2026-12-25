
# Smart City Traffic Light Scheduling Using Evolution Strategy

A traffic signal optimization system that applies Single-objective and Multi-objective Evolution Strategy (ES) to minimize vehicle delays at two signalized intersections in Dhahran, Saudi Arabia.

The project includes numerical optimization, statistical performance evaluation, sensitivity analysis, Pareto front analysis, and an interactive Streamlit dashboard.

---

## 1. Project Overview

Traffic congestion at signalized intersections increases vehicle waiting times and reduces transportation efficiency. Conventional fixed-time traffic signal schedules may not adequately accommodate differences in traffic demand across approaches.

This project applies Evolution Strategy, a population-based evolutionary optimization algorithm, to determine improved traffic signal green durations while satisfying predefined operational constraints.

Two optimization approaches are implemented:

- **Single-objective Evolution Strategy (SOES):** Minimizes traffic-volume-weighted average vehicle delay.
- **Multi-objective Evolution Strategy (MOES):** Simultaneously minimizes traffic-volume-weighted average vehicle delay and maximum approach delay.

The multi-objective approach provides alternative signal schedules representing different trade-offs between traffic efficiency and fairness.

---

## 2. Project Objectives

- Optimize traffic signal green durations using Evolution Strategy.
- Reduce average vehicle delay compared with existing signal timings.
- Minimize the maximum delay experienced by individual traffic approaches.
- Evaluate algorithm convergence, computational efficiency, numerical accuracy, and statistical consistency.
- Investigate the sensitivity of optimization results to different saturation flow assumptions.
- Provide an interactive dashboard for exploring precomputed results and performing live optimization.

---

## 3. Case Study and Traffic Dataset

The project uses traffic data from two signalized intersections in Dhahran, Saudi Arabia.

Each intersection consists of four traffic approaches:

- Northbound (NB)
- Southbound (SB)
- Westbound (WB)
- Eastbound (EB)

Traffic volumes from left-turn, through, and right-turn movements are aggregated for each approach.

### Traffic Demand

| Approach | Intersection 1 (veh/h) | Intersection 2 (veh/h) |
|---|---:|---:|
| Northbound | 192 | 147 |
| Southbound | 1,117 | 189 |
| Westbound | 976 | 1,372 |
| Eastbound | 432 | 2,085 |
| **Total** | **2,717** | **3,793** |

Both intersections are optimized independently using four sequential signal phases.

---

## 4. Traffic Model

Vehicle delay is estimated using a simplified Highway Capacity Manual (HCM) delay model.

The total approach delay consists of:

- Uniform delay (d1)
- Incremental delay (d2)

The total delay is calculated as:

d = d1 + d2

The model uses the following parameters:

| Parameter | Value |
|---|---:|
| Analysis period | 0.25 hours |
| Incremental delay factor | 0.5 |
| Upstream filtering factor | 1.0 |
| Saturation flow per lane | 1,800 veh/h |
| Effective lanes per approach, Intersection 1 | 2 |
| Effective lanes per approach, Intersection 2 | 3 |
| Saturation flow, Intersection 1 | 3,600 veh/h |
| Saturation flow, Intersection 2 | 5,400 veh/h |

Effective lane counts are modeling assumptions because the case study source does not specify the number of lanes.

### Objective Functions

**Objective 1: Traffic-volume-weighted average delay**

Minimize the average delay experienced by vehicles across all four approaches, weighted according to their respective traffic volumes.

**Objective 2: Maximum approach delay**

Minimize the highest average delay among the four approaches.

The single-objective algorithm minimizes Objective 1.

The multi-objective algorithm minimizes both objectives simultaneously.

---

## 5. Decision Variables and Constraints

The decision vector consists of four continuous green time variables:

```text
[g_NB, g_SB, g_WB, g_EB]
```

The cycle length is calculated as the sum of the four green durations and the total clearance time.

```text
Cycle Length = Sum of Green Times + 20 seconds
```

### Optimization Constraints

| Constraint | Value |
|---|---:|
| Minimum green time | 8 seconds |
| Maximum green time | 45 seconds |
| Minimum cycle length | 60 seconds |
| Maximum cycle length | 180 seconds |
| Yellow time per phase | 3 seconds |
| All-red time per phase | 2 seconds |
| Total lost/clearance time per phase | 5 seconds |
| Total clearance time | 20 seconds |
| Number of phases | 4 |

The existing signal timings are retained for baseline evaluation, even when they exceed the optimization constraints.

The optimization constraints are enforced on candidate optimized schedules.

---

## 6. Evolution Strategy Methodology

The optimization algorithm employs the following evolutionary mechanisms:

1. Random initialization of feasible individuals.
2. Uniform random parent selection.
3. Intermediate recombination.
4. Self-adaptive Gaussian mutation.
5. Constraint repair.
6. Fitness evaluation.
7. Elitist (mu + lambda) survivor selection.
8. Iterative evolution until the evaluation budget is reached.

For multi-objective optimization, survivor selection additionally incorporates:

- Pareto dominance
- Non-dominated sorting
- Crowding distance

These mechanisms preserve non-dominated solutions and encourage diversity across the approximate Pareto front.

### Experimental Configuration

| Parameter | Single-objective ES | Multi-objective ES |
|---|---:|---:|
| Parent population (mu) | 40 | 40 |
| Offspring population (lambda) | 40 | 40 |
| Generations | 100 | 300 |
| Fitness evaluations per run | 4,040 | 12,040 |
| Initial mutation step size | 5.0 | 5.0 |
| Minimum mutation step size | 0.1 | 0.1 |
| Maximum mutation step size | 20.0 | 20.0 |
| Self-adaptation learning rate | 0.5 | 0.5 |
| Default random seed | 42 | 42 |
| Independent runs per intersection | 30 | 30 |

The fitness evaluation count includes the initial population:

```text
Total Evaluations = mu + (lambda x Generations)
```

These configurations follow the standardized experimental settings agreed upon for the group algorithm comparison.

---

## 7. Experimental Results

### 7.1 Single-objective Optimization

Representative results obtained using random seed 42:

| Performance Metric | Intersection 1 | Intersection 2 |
|---|---:|---:|
| Existing cycle length (s) | 220.000 | 160.000 |
| Optimized cycle length (s) | 115.069 | 111.411 |
| Existing average delay (s/veh) | 109.9296 | 92.6021 |
| Optimized average delay (s/veh) | 57.506282 | 47.270822 |
| Average delay reduction | 47.688% | 48.953% |
| Fitness evaluations | 4,040 | 4,040 |
| Convergence generation | 11 | 9 |
| Feasible optimized solution | Yes | Yes |

The results demonstrate substantial reductions in estimated average vehicle delay under the assumed traffic model.

### 7.2 Statistical Performance

Thirty independent single-objective optimization runs were conducted for each intersection.

| Performance Metric | Intersection 1 | Intersection 2 |
|---|---:|---:|
| Independent runs | 30 | 30 |
| Best delay (s/veh) | 57.5063 | 47.2708 |
| Mean delay (s/veh) | 57.5063 | 47.2708 |
| Worst delay (s/veh) | 57.5064 | 47.2708 |
| Mean delay reduction | 47.6881% | 48.9528% |
| Mean convergence generation | 11.1667 | 11.1667 |
| Feasible runs | 30/30 | 30/30 |

The displayed delay values are rounded. Full-precision experimental records are available in the exported CSV files.

### 7.3 Numerical Solution Accuracy

ES performance is evaluated against the common numerical reference solutions agreed upon for the group comparison.

The reference solutions were independently checked using multi-start Sequential Least Squares Programming (SLSQP).

| Metric | Intersection 1 | Intersection 2 |
|---|---:|---:|
| Common reference delay (s/veh) | 57.50625 | 47.27080 |
| Mean relative reference gap | 0.000095% | 0.000008% |

The small numerical gaps indicate close agreement with the reference solutions under the specified traffic model.

This does not establish guaranteed global optimality or real-world traffic prediction accuracy.

### 7.4 Multi-objective Optimization

Representative results obtained using random seed 42:

| Performance Metric | Intersection 1 | Intersection 2 |
|---|---:|---:|
| Pareto front size | 40 | 40 |
| Unique Pareto objective pairs | 40 | 40 |
| Minimum average delay (s/veh) | 57.510159 | 47.270820 |
| Minimum maximum approach delay (s/veh) | 60.722190 | 50.591825 |
| Fitness evaluations | 12,040 | 12,040 |
| Feasible final population | Yes | Yes |

The minimum values of the two objectives may belong to different signal schedules.

Three representative solutions are extracted from the approximate Pareto front:

- **Efficiency-oriented:** Prioritizes minimum average vehicle delay.
- **Balanced:** Uses normalized ideal-point distance to identify a compromise between both objectives.
- **Fairness-oriented:** Prioritizes minimum maximum approach delay.

### 7.5 Efficiency-Fairness Trade-offs

The following percentages are measured relative to the efficiency-oriented multi-objective solution.

| Intersection | Solution | Average Delay Increase | Maximum Delay Reduction |
|---|---|---:|---:|
| 1 | Balanced | 1.4877% | 10.9355% |
| 1 | Fairness-oriented | 5.1838% | 17.2968% |
| 2 | Balanced | 2.5903% | 3.7314% |
| 2 | Fairness-oriented | 6.3916% | 6.4044% |

The results illustrate how a relatively small increase in average delay can produce improvements in worst-approach delay.

---

## 8. Multi-objective Performance Evaluation

Multi-objective performance is evaluated across 30 independent runs per intersection.

The main evaluation metrics include:

- Normalized hypervolume
- Number of Pareto solutions
- Number of unique Pareto objective pairs
- Minimum average vehicle delay
- Minimum maximum approach delay
- Computational execution time
- Pareto front consistency

### Hypervolume Normalization

Both objectives are normalized using the corresponding existing signal timing objective values.

```text
Normalized Objective 1 =
Optimized Average Delay / Existing Average Delay

Normalized Objective 2 =
Optimized Maximum Delay / Existing Maximum Delay
```

The normalized hypervolume reference point is:

```text
(1.0, 1.0)
```

| Intersection | Approximate Mean Hypervolume |
|---|---:|
| Intersection 1 | 0.2884 |
| Intersection 2 | 0.2752 |

Hypervolume comparisons between algorithms should use the same intersection, normalization method, and reference point.

All Pareto plans from the independent runs are exported to CSV to support standardized group comparison.

---

## 9. Sensitivity Analysis

Sensitivity analysis evaluates how changes in assumed saturation flow affect traffic signal optimization.

Three capacity scenarios are considered:

| Scenario | Saturation Flow per Approach |
|---|---:|
| Low | 3,600 veh/h |
| Medium | 5,400 veh/h |
| High | 7,200 veh/h |

Each scenario compares:

- Existing traffic signal schedule
- Fixed optimized ES schedule
- Reoptimized ES schedule

The nominal scenario is 3,600 veh/h for Intersection 1 and 5,400 veh/h for Intersection 2.

The alternative capacity scenarios are used for sensitivity analysis rather than the standardized group algorithm comparison.

---

## 10. Streamlit Dashboard

The interactive dashboard provides four main modules.

### Overview

- Traffic demand visualization
- Existing and optimized delay comparison
- Signal timing comparison
- Traffic model parameters
- Optimization constraints

### Single-objective Evolution Strategy

- Precomputed optimization results
- Live optimization
- Customizable algorithm parameters
- Customizable traffic demand
- Convergence analysis
- Approach-level delay analysis
- Degree of saturation
- CSV export

### Multi-objective Evolution Strategy

- Interactive Pareto front visualization
- Efficiency-oriented, balanced, and fairness-oriented solutions
- Adjustable objective preference
- Normalized hypervolume
- Convergence analysis
- Live multi-objective optimization
- Pareto solution export

### Performance Analysis

- Independent-run statistical analysis
- Numerical solution accuracy
- Hypervolume consistency
- Pareto front consistency
- Saturation flow sensitivity
- Single-objective and multi-objective comparison

The dashboard defaults follow the standardized experimental configuration.

Custom live optimization settings are intended for exploratory analysis and demonstration.

---

## 11. Project Structure

```text
ES-Traffic-Light-Optimization/
│
├── app.py
├── README.md
│
├── algorithms/
│   ├── traffic_model.py
│   ├── single_objective_es.py
│   └── multi_objective_es.py
│
├── utils/
│   └── data_loader.py
│
├── views/
│   ├── overview.py
│   ├── single_objective.py
│   ├── multi_objective.py
│   └── performance.py
│
└── data/
    ├── traffic_data.csv
    ├── single_objective_results.csv
    ├── approach_delay_results.csv
    ├── single_convergence_1.csv
    ├── single_convergence_2.csv
    ├── independent_runs.csv
    ├── statistical_summary.csv
    ├── sensitivity_runs.csv
    ├── sensitivity_summary.csv
    ├── ES_accuracy_comparison.csv
    ├── ES_accuracy_independent_runs.csv
    ├── ES_accuracy_summary.csv
    ├── pareto_front_1.csv
    ├── pareto_front_2.csv
    ├── representative_solutions_1.csv
    ├── representative_solutions_2.csv
    ├── multi_objective_comparison.csv
    ├── tradeoff_analysis.csv
    ├── multi_convergence_1.csv
    ├── multi_convergence_2.csv
    ├── mo_independent_runs.csv
    ├── mo_statistical_summary.csv
    └── mo_all_pareto_solutions.csv
```

The data directory contains 23 CSV files exported from the finalized Google Colab experiments.

---

## 12. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Algorithm implementation |
| NumPy | Numerical computation |
| Pandas | Data processing and statistical analysis |
| SciPy | Numerical reference optimization |
| Matplotlib | Experimental visualization in Google Colab |
| Plotly | Interactive dashboard visualization |
| Streamlit | Web application development |
| Google Colab | Algorithm development and experimentation |
| GitHub | Version control and project management |

---

## 13. Installation and Usage

### Step 1: Clone the repository

```bash
git clone https://github.com/hanafarihah/ES-Traffic-Light-Optimization.git
```

### Step 2: Navigate to the project directory

```bash
cd ES-Traffic-Light-Optimization
```

### Step 3: Install dependencies

If the repository contains requirements.txt:

```bash
pip install -r requirements.txt
```

Alternatively, install the required Python packages directly:

```bash
pip install streamlit numpy pandas plotly scipy matplotlib
```

### Step 4: Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit.

The default local application address is:

```text
http://localhost:8501
```

---

## 14. Assumptions and Limitations

- The traffic delay model is a simplified HCM model rather than a microscopic traffic simulation.
- Traffic demand is assumed to remain constant within each evaluated scenario.
- Each intersection is optimized independently.
- Effective lane counts are assumed rather than directly observed.
- Different movement volumes are aggregated at the approach level.
- Missing movement volumes are treated as zero.
- Existing signal timings are retained even when they violate the optimization constraints.
- Green durations are optimized as continuous variables.
- Numerical agreement with SLSQP does not establish guaranteed global optimality.
- Estimated delay reductions have not been validated through real-world signal implementation.

---

## 15. Conclusion

The project demonstrates the applicability of Evolution Strategy to traffic signal timing optimization.

Single-objective ES achieves substantial reductions in estimated average vehicle delay, while Multi-objective ES provides alternative signal schedules that balance average delay and worst-approach delay.

Independent experiments, numerical reference comparisons, sensitivity analysis, and Pareto front evaluation provide a structured basis for assessing algorithm performance.

The Streamlit dashboard supports interactive exploration of the optimization results and provides a platform for comparing Evolution Strategy with other evolutionary and population-based optimization algorithms under standardized experimental conditions.

---

## Academic Project

**Project:** Smart City Traffic Light Scheduling

**Course:** Evolutionary Computing

**Algorithm:** Evolution Strategy (ES)

**Optimization:** Single-objective and Multi-objective Optimization

**Case Study:** Dhahran, Saudi Arabia

Developed for academic and research purposes.
