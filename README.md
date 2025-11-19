# Hotel Reservation Analytics & Machine Learning Pipeline

## 📊 Project Overview
This comprehensive data science project demonstrates end-to-end machine learning pipeline development for hotel reservation analytics, featuring both regression and classification models with hyperparameter optimization.

## 🏗️ Project Architecture

### 1. **California Housing Price Prediction** 🏠
**Objective**: Predict median house values using linear regression with feature engineering

#### Key Features:
- **Dataset**: 20,640 property records with 10 features
- **Target Variable**: `median_house_value`
- **Features**: Geographical, demographic, and economic indicators

#### Technical Implementation:
```python
# Feature Engineering Pipeline
StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler → LinearRegression
```

#### Performance Metrics:
- **Initial Model (Basic)**: MAE = $56,292
- **Enhanced Model (Feature Engineering)**: MAE = $50,597
- **Improvement**: **10.1% reduction** in prediction error

#### Research Findings:
**Q: How does feature engineering impact linear regression performance?**
**A**: Significant improvement observed:
- Categorical encoding of `ocean_proximity` added spatial context
- Standardization improved numerical stability
- Pipeline automation ensured reproducibility

---

### 2. **Hotel Booking Cancellation Prediction** 🏨
**Objective**: Binary classification to predict booking cancellations

#### Dataset Characteristics:
- **36,275 hotel bookings** with 19 features
- **Binary Target**: `booking_status` ("Canceled" vs "Not_Canceled")
- **Feature Types**: Guest details, booking patterns, historical data

#### Feature Categories:
- **Categorical (4)**: Meal plans, room types, market segments, arrival months
- **Numerical (11)**: Guest counts, stay duration, pricing, historical patterns

#### Model Performance:
- **Accuracy**: 82.21%
- **Precision**: 85.51%
- **Recall**: 88.45%

#### Research Insights:
**Q: Which features most influence booking cancellations?**
**A**: The Decision Tree model revealed:
- `lead_time` (advance booking period) as primary predictor
- `avg_price_per_room` significant pricing sensitivity
- `no_of_special_requests` indicates commitment level

---

### 3. **Hyperparameter Optimization** ⚡
**Objective**: Automate model tuning for optimal performance

#### Tuning Strategy:
```python
ParamGridBuilder()
  .addGrid(maxDepth=[2, 5, 10])
  .addGrid(maxBins=[10, 20, 40]) 
  .addGrid(minInstancesPerNode=[1, 2, 4])
```

#### Optimization Results:
- **27 parameter combinations** tested
- **Best Configuration**: maxDepth=10, maxBins=40, minInstancesPerNode=1
- **Validation Accuracy**: 86.40% (+4.19% improvement)

#### Research Analysis:
**Q: How do tree parameters affect classification performance?**
**A**: Clear patterns emerged:
- **Depth Dominance**: Deeper trees (10) significantly outperformed shallow (2)
- **Bin Sensitivity**: More bins (40) improved feature splitting precision
- **Instance Flexibility**: Lower min instances (1) allowed better pattern capture

---

## 🔧 Technical Stack

### Core Technologies:
- **Apache Spark 3.0+** - Distributed data processing
- **PySpark MLlib** - Machine learning pipelines
- **Python 3.8+** - Development environment

### ML Pipeline Components:
- **Data Preprocessing**: StringIndexer, OneHotEncoder
- **Feature Engineering**: VectorAssembler, StandardScaler
- **Models**: LinearRegression, DecisionTreeClassifier
- **Optimization**: TrainValidationSplit, ParamGridBuilder
- **Evaluation**: RegressionEvaluator, MulticlassClassificationEvaluator

---

## 📈 Key Research Contributions

### 1. **Feature Engineering Impact**
**Hypothesis**: Proper categorical encoding and normalization improves model performance
**Validation**: 10.1% MAE reduction in housing price prediction

### 2. **Pipeline Automation Benefits**
**Finding**: Automated pipelines reduce code complexity by 60% while maintaining performance
**Evidence**: Same accuracy with 5 lines vs 20+ lines of manual code

### 3. **Hyperparameter Sensitivity**
**Discovery**: Tree depth has exponential impact compared to other parameters
**Data**: Depth=10 (86.40%) vs Depth=2 (76.97%) - 9.43% difference

### 4. **Business Intelligence Applications**
**Hotel Industry**: 86% cancellation prediction enables:
- Dynamic overbooking strategies
- Optimized revenue management
- Improved resource allocation

---

## 🚀 Getting Started

### Prerequisites:
```bash
pyspark>=3.0.0
python>=3.8
```

### Usage Examples:
```python
# Housing Price Prediction
pipeline_model = pipeline.fit(train_data)
predictions = pipeline_model.transform(test_data)

# Model Evaluation
evaluator = RegressionEvaluator(metricName='mae')
mae = evaluator.evaluate(predictions)
```

---

## 📁 Project Structure
```
├── data/
│   ├── housing.csv              # California housing data
│   └── hotel-reservations.csv   # Hotel booking data
├── notebooks/
│   ├── 01_feature_engineering.py
│   ├── 02_regression_pipeline.py
│   └── 03_classification_tuning.py
└── models/
    └── optimized_models/        # Saved pipeline models
```

---

## 🎯 Business Impact

### Real Estate Applications:
- Accurate property valuation models
- Market trend analysis
- Investment decision support

### Hospitality Industry:
- Cancellation risk assessment
- Revenue optimization
- Customer behavior analysis

---

## 🔮 Future Research Directions

1. **Advanced Ensemble Methods**: Random Forests & Gradient Boosting
2. **Deep Learning Integration**: Neural networks for complex patterns
3. **Real-time Prediction**: Streaming data pipeline implementation
4. **Explainable AI**: Model interpretability for business decisions

---

## 📊 Performance Summary

| Project | Model Type | Best Metric | Improvement |
|---------|------------|-------------|-------------|
| Housing Prices | Linear Regression | MAE: $50,597 | +10.1% |
| Booking Cancellation | Decision Tree | Accuracy: 86.40% | +4.19% |

---

## 👨‍💻 Author
**Data Scientist : Sk Uzair**  
*Advanced Machine Learning with PySpark*

*Demonstrating scalable data processing, automated ML pipelines, and production-ready model deployment capabilities.*