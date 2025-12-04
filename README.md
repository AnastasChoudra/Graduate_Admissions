# 🎓 Grad-Admission Predictor  
*A deep-learning regression model that estimates the probability a graduate-school applicant will be admitted.*

---

## 🎯 Purpose
I built this project to understand what really drives graduate-admission decisions.  
By training a neural network on 500 real applicant records I can:

* quantify how much GRE, TOEFL, GPA, research experience, etc. affect the admit chance  
* experiment with "what-if" scenarios (e.g. how many extra GRE points compensate for a lower GPA?)  
* optimise my own test-prep strategy instead of shooting in the dark

---

## 🗃️ Dataset (Kaggle)
| Column | Description | Range |
|--------|-------------|-------|
| **GRE Score** | GRE total | 290-340 |
| **TOEFL Score** | TOEFL total | 92-120 |
| **University Rating** | Target uni prestige | 1-5 |
| **SOP** | Statement-of-purpose strength | 1-5 |
| **LOR** | Letter-of-recommendation strength | 1-5 |
| **CGPA** | Under-grad GPA (10-pt scale) | 6.8-9.92 |
| **Research** | Binary flag | 0 / 1 |
| **Chance of Admit** | *(target)* continuous probability | 0.34-0.97 |

500 samples, no missing values, purely numeric after dropping the index column.

---

## ⚙️ What I did
1. **Pre-processing**  
   - Removed `Serial No.`  
   - Train / test split 67 % / 33 %  
   - `StandardScaler` fitted **only** on training data to prevent leakage

2. **Model architecture**  
   - Input layer: 7 features  
   - Hidden: 64-128 neurons, ReLU  
   - Dropout + L2 regularisation to fight over-fitting  
   - Output: 1 linear neuron (regression)

3. **Hyper-parameter tuning**  
   - 12-combo **RandomizedSearchCV** over:  
     units, dropout, L2 penalty, learning-rate, batch-size  
   - Early-stopping (`patience=15`) inside every CV fold

4. **Final metrics** *(best run)*  
