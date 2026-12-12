import numpy as np
import numpy.linalg as LA
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.lapack import dtrtri

from base.bayesian import BaseBayesianClassifier


class QDA_Chol1(BaseBayesianClassifier):
  def _fit_params(self, X, y):
    self.L_invs = [
        LA.inv(cholesky(np.cov(X[:,y.flatten()==idx], bias=True), lower=True))
        for idx in range(len(self.log_a_priori))
    ]

    self.means = [X[:,y.flatten()==idx].mean(axis=1, keepdims=True)
                  for idx in range(len(self.log_a_priori))]

  def _predict_log_conditional(self, x, class_idx):
    L_inv = self.L_invs[class_idx]
    unbiased_x =  x - self.means[class_idx]

    y = L_inv @ unbiased_x

    return np.log(L_inv.diagonal().prod()) -0.5 * (y**2).sum()


class QDA_Chol2(BaseBayesianClassifier):
  def _fit_params(self, X, y):
    self.Ls = [
        cholesky(np.cov(X[:,y.flatten()==idx], bias=True), lower=True)
        for idx in range(len(self.log_a_priori))
    ]

    self.means = [X[:,y.flatten()==idx].mean(axis=1, keepdims=True)
                  for idx in range(len(self.log_a_priori))]

  def _predict_log_conditional(self, x, class_idx):
    L = self.Ls[class_idx]
    unbiased_x =  x - self.means[class_idx]

    y = solve_triangular(L, unbiased_x, lower=True)

    return -np.log(L.diagonal().prod()) -0.5 * (y**2).sum()


class QDA_Chol3(BaseBayesianClassifier):
  def _fit_params(self, X, y):
    self.L_invs = [
        dtrtri(cholesky(np.cov(X[:,y.flatten()==idx], bias=True), lower=True), lower=1)[0]
        for idx in range(len(self.log_a_priori))
    ]

    self.means = [X[:,y.flatten()==idx].mean(axis=1, keepdims=True)
                  for idx in range(len(self.log_a_priori))]

  def _predict_log_conditional(self, x, class_idx):
    L_inv = self.L_invs[class_idx]
    unbiased_x =  x - self.means[class_idx]

    y = L_inv @ unbiased_x

    return np.log(L_inv.diagonal().prod()) -0.5 * (y**2).sum()

# Partimos de QDA_Chol3 porque en los benchmarks fue la de mejor fit y empato con
# la 1 en predict. La 2 queda descartada porque hace solve_triangular en cada prediccion,
# y ademas scipy no permite resolver un tensor (k, p, p) de una sola vez.
class TensorizedChol(QDA_Chol3):

    def _fit_params(self, X, y):
        super()._fit_params(X, y)

        self.tensor_L_inv = np.stack(self.L_invs) # (k, p, p)
        self.tensor_means = np.stack(self.means) # (k, p, 1)

        # el termino del determinante no depende de x, asi que lo calculamos una sola vez.
        # Usamos suma de logs en vez de log del producto (lo que se comento al explicar QDA_Chol1)
        # (k, p) -> (k,)
        self.log_dets = np.log(self.tensor_L_inv.diagonal(axis1=1, axis2=2)).sum(axis=1)

    def _predict_log_conditionals(self, x):
        # (k, p, 1)
        unbiased_x = x - self.tensor_means

        # (k, p, p) @ (k, p, 1) -> (k, p, 1)
        y = self.tensor_L_inv @ unbiased_x

        # norma al cuadrado de cada y, una por clase -> (k,)
        return self.log_dets - 0.5 * (y**2).sum(axis=(1, 2))

    def _predict_one(self, x):
        return np.argmax(self.log_a_priori + self._predict_log_conditionals(x))


class EfficientChol(TensorizedChol):

    def predict(self, X):
        # X es (p, n) y tensor_means es (k, p, n) -> unbiased_X es (k, p, n) mediante broadcasting de X
        unbiased_X = X - self.tensor_means

        # (k, p, p) @ (k, p, n) -> (k, p, n)
        Y = self.tensor_L_inv @ unbiased_X

        # Con Cholesky la forma cuadratica ya es una norma al cuadrado, asi que en ningun
        # momento aparece la de n x n: es el mismo truco de EfficientQDA con A = Y^T y B = Y,
        # sumando sobre p -> (k, n)
        sq_norms = (Y**2).sum(axis=1)

        log_posteriori = self.log_a_priori.reshape(-1, 1) + self.log_dets.reshape(-1, 1) - 0.5 * sq_norms

        return np.argmax(log_posteriori, axis=0).reshape(1, -1)
