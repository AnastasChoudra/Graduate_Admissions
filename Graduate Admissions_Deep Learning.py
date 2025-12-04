# ------------------------------------------------------------------ imports
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # disable oneDNN messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'    # 0=all, 1=info, 2=warning, 3=error

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from scikeras.wrappers import KerasRegressor

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import randint as spint
from scipy.stats import uniform as spfloat

# ------------------------------------------------------------------ data
dataset = pd.read_csv('admissions_data.csv')
dataset = dataset.drop(columns='Serial No.')

features = dataset.iloc[:, :-1]
labels   = dataset.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.33, random_state=40)

# scale
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train),
                        columns=X_train.columns,
                        index=X_train.index)
X_test  = pd.DataFrame(scaler.transform(X_test),
                        columns=X_test.columns,
                        index=X_test.index)

# ------------------------------------------------------------------ model builder
def build_model(units=128, dropout=0.0, l2_reg=0.0, learning_rate=0.001):
    model = Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(units, activation='relu',
                        kernel_regularizer=l2(l2_reg)),
        layers.Dropout(dropout),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                    loss='mse', metrics=['mae'])
    return model

# -----------------  wrapper: declare every param we will tune  -----------------
keras_reg = KerasRegressor(
    model=build_model,
    units=128,
    dropout=0.0,
    l2_reg=0.0,
    learning_rate=0.001,
    batch_size=16,
    epochs=300,
    verbose=0
)

# -----------------  search space  -----------------
param_grid = {
    'model__units'        : [64, 128],
    'model__dropout'      : [0.0, 0.15, 0.3],
    'model__l2_reg'       : [0.0, 1e-4, 1e-3],
    'model__learning_rate': [0.0005, 0.001, 0.002],
    'batch_size'          : [4, 16]   # batch_size is an estimator param, leave without model__ prefix
}

rand_search = RandomizedSearchCV(
    keras_reg,
    param_distributions=param_grid,
    n_iter=12,
    cv=3,
    scoring='neg_mean_absolute_error',
    n_jobs=-1,
    random_state=42
)

print("Running random search …")
rand_search.fit(
    X_train, y_train,
    callbacks=[EarlyStopping(patience=15, restore_best_weights=True)]
)

print("Best params :", rand_search.best_params_)
print("CV MAE      :", -rand_search.best_score_)

# ------------------------------------------------------------------ final eval
best_model = rand_search.best_estimator_.model_   #  <-- note the underscore
test_mse, test_mae = best_model.evaluate(X_test, y_test, verbose=0)
test_r2 = r2_score(y_test, best_model.predict(X_test))
print(f"Test MAE : {test_mae:.4f}")
print(f"Test MSE : {test_mse:.4f}")
print(f"Test R²  : {test_r2:.4f}")

# ------------------------------------------------------------------ plots
def plot_history(hist, title_suffix=''):
    # accept either a Keras History object or a plain history dict
    data = hist.history if hasattr(hist, 'history') else hist

    # helper to find metric keys (scikeras/keras can use different names)
    def pick(*keys):
        for k in keys:
            if k in data:
                return data[k], k
        return None, None

    loss, loss_key = pick('loss')
    mae, mae_key = pick('mae', 'mean_absolute_error', 'mean_absolute_error', 'MAE')

    # shorten long title suffix so it doesn't overlap the plot
    if isinstance(title_suffix, str) and len(title_suffix) > 60:
        title_suffix = title_suffix[:57] + '...'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={'wspace': 0.3})

    # loss (always present)
    x_loss = np.arange(len(loss))
    ax1.plot(x_loss, loss, label='train')
    val_loss = data.get('val_loss') or data.get('val_loss')
    if val_loss is not None:
        ax1.plot(np.arange(len(val_loss)), val_loss, label='val')
    ax1.set_title('MSE' + title_suffix); ax1.legend()
    ax1.set_xlabel('epoch'); ax1.set_ylabel(loss_key or 'loss')

    # mae (robust to different key names)
    if mae is not None:
        x_mae = np.arange(len(mae))
        ax2.plot(x_mae, mae, label='train')
        # look for validation mae under common names
        val_mae = None
        for k in ('val_mae', 'val_mean_absolute_error', 'val_MAE'):
            if k in data:
                val_mae = data[k]; break
        if val_mae is not None:
            ax2.plot(np.arange(len(val_mae)), val_mae, label='val')
        ax2.set_title('MAE' + title_suffix); ax2.legend()
        ax2.set_xlabel('epoch'); ax2.set_ylabel(mae_key or 'mae')
    else:
        ax2.text(0.5, 0.5, 'MAE not found in history', ha='center', va='center')
        ax2.set_title('MAE' + title_suffix)
        ax2.set_xlabel('epoch')

    fig.tight_layout()
    plt.show()
    

plot_history(rand_search.best_estimator_.history_,
                f"  {rand_search.best_params_}")