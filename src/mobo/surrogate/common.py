from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import joblib
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from keras.models import Model
from keras.layers import Dense, Dropout, BatchNormalization, Input
from keras.optimizers import Adam

from mobo.common.paths import MODELS_DIR

_MODEL_OUTPUT_DIR: ContextVar[str | None] = ContextVar(
    "mobo_model_output_dir", default=None
)


@contextmanager
def model_output_dir(path: str | os.PathLike[str]):
    """Temporarily isolate model artifacts for one training execution."""
    token = _MODEL_OUTPUT_DIR.set(os.fspath(path))
    try:
        yield
    finally:
        _MODEL_OUTPUT_DIR.reset(token)

def load_and_preprocess_data(data_file:str,vars_rst:list[str],vars_n:int):
    """加载数据并进行预处理"""
    df = pd.read_csv(data_file, sep ='\t', header = None)
    if len(vars_rst) != df.shape[1]:
        raise ValueError(f"列名列表长度({len(vars_rst)})与数据列数({df.shape[1]})不匹配")
    df.columns = vars_rst
    X = df.iloc[:, :vars_n].values
    Y = df.iloc[:,vars_n:len(vars_rst)].values
    return X, Y

def split_data_without_val(X:np.ndarray, Y:np.ndarray, test_size=0.2, random_state=42):

    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X 和 Y 的样本数不匹配，X样本数：{X.shape[0]}，Y样本数：{Y.shape[0]}")
    
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size = test_size, random_state=random_state
    )
    
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    n_targets = Y.shape[1]
    Y_train_scaled_list = []
    Y_test_scaled_list = []
    scalers_Y = {}
    
    for target_idx in range(n_targets):
        y_train_single = Y_train[:, target_idx].reshape(-1, 1)
        y_test_single = Y_test[:, target_idx].reshape(-1, 1)
        
        scaler_y_single = StandardScaler()
        y_train_scaled = scaler_y_single.fit_transform(y_train_single).ravel()
        y_test_scaled = scaler_y_single.transform(y_test_single).ravel()
        
        Y_train_scaled_list.append(y_train_scaled)
        Y_test_scaled_list.append(y_test_scaled)
        scalers_Y[f'scaler_y_{target_idx}'] = scaler_y_single  
    
    all_scalers = {
        'scaler_X': scaler_X,
        **scalers_Y
    }
    
    return (
        X_train_scaled, X_test_scaled,
        Y_train_scaled_list, Y_test_scaled_list,
        all_scalers
    )

def split_data_with_val(X, Y, test_size=0.2, val_size=0.2, random_state=42):
    if not isinstance(X, np.ndarray) or not isinstance(Y, np.ndarray):
        raise TypeError("X 和 Y 必须为 NumPy 数组类型")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X 和 Y 的样本数不匹配，X样本数：{X.shape[0]}，Y样本数：{Y.shape[0]}")
    
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X, Y,
        test_size=test_size + val_size,
        random_state=random_state
    )
    
    # 第二次拆分使用留出集内部的测试比例
    temp_test_ratio = test_size / (test_size + val_size)
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp,
        test_size=temp_test_ratio,
        random_state=random_state
    )
    
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    
    n_targets = Y.shape[1]
    Y_train_scaled_list = []
    Y_val_scaled_list = []
    Y_test_scaled_list = []
    scalers_Y = {}
    
    for target_idx in range(n_targets):
        y_train_single = Y_train[:, target_idx].reshape(-1, 1)
        y_val_single = Y_val[:, target_idx].reshape(-1, 1)
        y_test_single = Y_test[:, target_idx].reshape(-1, 1)
        
        # 仅用训练样本拟合每个输出的标准化器，避免验证集和测试集泄漏
        scaler_y_single = StandardScaler()
        y_train_scaled = scaler_y_single.fit_transform(y_train_single).ravel()
        y_val_scaled = scaler_y_single.transform(y_val_single).ravel()
        y_test_scaled = scaler_y_single.transform(y_test_single).ravel()
        
        Y_train_scaled_list.append(y_train_scaled)
        Y_val_scaled_list.append(y_val_scaled)
        Y_test_scaled_list.append(y_test_scaled)
        scalers_Y[f'scaler_y_{target_idx}'] = scaler_y_single
    
    all_scalers = {
        'scaler_X': scaler_X,
        **scalers_Y
    }
    
    return (
        X_train_scaled, X_val_scaled, X_test_scaled,
        Y_train_scaled_list, Y_val_scaled_list, Y_test_scaled_list,
        all_scalers
    )

def normal_max_absolute_error(y_true, y_pred):
    """
    计算 Normal Maximum Absolute Error (NMAE):
    NMAE = max(|y_true - y_pred|) / RMSE(y_true - y_pred)
    """
    errors = np.abs(y_true - y_pred)
    max_ae = np.max(errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    
    if rmse == 0:
        return np.inf if max_ae > 0 else 0.0
    return max_ae / rmse

def save_model(model_type:str,model,r2,fact,pred,scalers,model_name:str):
    model_dir = _MODEL_OUTPUT_DIR.get() or os.path.join(str(MODELS_DIR), model_name)
    os.makedirs(model_dir, exist_ok=True)
    if model is not None:
        if model_name == 'DNN':
            model.save(os.path.join(model_dir, f'{model_type}_model.keras'))
        else:
            joblib.dump(model, os.path.join(model_dir, f'{model_type}_model.pkl'))
        joblib.dump(scalers, os.path.join(model_dir, f'{model_type}_scalers.pkl'))
        print("\n=== 模型已保存 ===")
        print(f"R²分数: {r2:.4f}")
        
        print("\n模型预测结果(前5行):")
        for j in range(5):
            print(f"实际值: {fact[j][0]:.4f}, 预测值: {pred[j][0]:.4f}")
    else:
        print("警告：未找到有效模型！")


class Time:
    """记录代码块或函数执行时间的工具类（支持手动和自动模式）"""

    def __init__(self, name=None):
        self.name = name
        self.start_time = None
        self.end_time = None
        self.duration = None  # 存储计算后的时长（秒）

    def start(self):
        """手动开始计时"""
        self.start_time = time.perf_counter()
        return self

    def stop(self):
        """手动停止计时，并计算时长"""
        if self.start_time is None:
            raise RuntimeError("请先调用 start() 开始计时！")
        self.end_time = time.perf_counter()
        self.duration = self.end_time - self.start_time
        return self

    def get_duration(self, unit="s"):
        """
        获取计时时长
        :param unit: 时间单位，可选 "s"（秒）、"ms"（毫秒）、"us"（微秒）
        :return: 转换后的时长
        """
        if self.duration is None:
            raise RuntimeError("请先调用 stop() 停止计时！")
        if unit == "s":
            return self.duration
        elif unit == "ms":
            return self.duration * 1000
        elif unit == "us":
            return self.duration * 1_000_000
        else:
            raise ValueError("不支持的单位，请选择 's'、'ms' 或 'us'")

    def print_duration(self, unit="ms"):
        """打印计时结果"""
        duration = self.get_duration(unit)
        unit_name = {"s": "秒", "ms": "毫秒", "us": "微秒"}[unit]
        if self.name:
            print(f"[{self.name}] 耗时: {duration:.4f} {unit_name}")
        else:
            print(f"代码块耗时: {duration:.4f} {unit_name}")

    def __enter__(self):
        """上下文管理器入口，记录开始时间"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口，记录结束时间并打印耗时"""
        self.stop()
        self.print_duration(unit="ms")

    def __call__(self, func):
        """装饰器：记录被装饰函数的执行时间"""
        def wrapper(*args, **kwargs):
            with self:
                if self.name is None:
                    self.name = func.__name__
                return func(*args, **kwargs)
        return wrapper

    @staticmethod
    def record(func=None, name=None):
        """
        静态方法装饰器（支持带参数的装饰器）
        示例：
            @Time.record()
            def foo(): ...

            @Time.record(name="自定义名称")
            def bar(): ...
        """
        if func is None:
            return lambda f: Time(name=name)(f)
        return Time(name=name)(func)

def evaluate_model(R2, T, T_min, T_max, w1=0.5, w2=0.5):
    f_R2 = min(1.0, R2)
    g_T = 1 - (T - T_min) / (T_max - T_min) if T_max != T_min else 1.0
    score = w1 * f_R2 + w2 * g_T
    return score


def build_single_output_dnn(
    input_dim,
    *,
    hidden_layer_1=64,
    hidden_layer_2=32,
    hidden_layer_3=16,
    activation="relu",
    dropout_1=0.2,
    dropout_2=0.1,
    batch_normalization=True,
    learning_rate=0.001,
):
    """构建单输出DNN模型"""
    inputs = Input(shape=(input_dim,))
    
    x = Dense(hidden_layer_1, activation=activation)(inputs)
    if batch_normalization:
        x = BatchNormalization()(x)
    x = Dropout(dropout_1)(x)
    
    x = Dense(hidden_layer_2, activation=activation)(x)
    if batch_normalization:
        x = BatchNormalization()(x)
    x = Dropout(dropout_2)(x)
    
    out = Dense(hidden_layer_3, activation=activation)(x)
    out = Dense(1)(out)
    
    model = Model(inputs=inputs, outputs=out)
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss = 'mse',
        metrics = ['mae']
    )
    return model
