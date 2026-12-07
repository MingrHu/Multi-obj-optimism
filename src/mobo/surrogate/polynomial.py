from .common import (load_and_preprocess_data,split_data_without_val,
                    save_model)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from typing import Any

from .hyperparameters import normalize_model_params

def prg_fun(file: str, vars_out: list[str], n_var: int,
            model_par: dict[str, Any] | None = None):
    X, Y = load_and_preprocess_data(file,vars_out,n_var)
    (X_train_scaled, X_test_scaled,
    Y_train_scaled_list, Y_test_scaled_list,
    scalers) = split_data_without_val(X, Y)            

    for idx in range(len(Y_train_scaled_list)):
        params = normalize_model_params("PRG", model_par)
        cur_model = make_pipeline(
            PolynomialFeatures(params["degree"], include_bias=params["include_bias"]),
            LinearRegression(fit_intercept=params["fit_intercept"]),
        )
        cur_model.fit(X_train_scaled, Y_train_scaled_list[idx])
        pred_scaled = cur_model.predict(X_test_scaled)
        test_scaled = Y_test_scaled_list[idx]
        pred = scalers[f'scaler_y_{idx}'].inverse_transform(pred_scaled.reshape(-1, 1)) # type: ignore
        fact = scalers[f'scaler_y_{idx}'].inverse_transform(test_scaled.reshape(-1, 1))
    
        r2 = r2_score(fact, pred)
        save_model(f"{vars_out[idx + n_var]}",cur_model,r2,fact,pred,scalers,"PRG")
