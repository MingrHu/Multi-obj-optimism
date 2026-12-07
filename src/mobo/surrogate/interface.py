from .kriging import kriging_fun
from .dnn import dnn_run
from .polynomial import prg_fun
from .svr import svr_fun
from .random_forest import rf_run
from typing import Any


class Doe_surrogateModel:
    def __init__(self, 
                 data_file: str,
                 vars_out:list[str],  # 前 n_vars 列为输入，其余列为输出
                 n_vars:int,
                ):
        self.file = data_file
        self.vars_out = vars_out
        self.n = n_vars
        self.model = [kriging_fun,dnn_run,prg_fun,svr_fun,rf_run]
    def train_save_model(
        self, which_model: int, model_par: dict[str, Any] | None = None
    ):
        self.model[which_model](self.file, self.vars_out, self.n, model_par or {})
