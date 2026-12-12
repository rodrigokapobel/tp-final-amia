import numpy as np
import numpy.linalg as LA

from base.bayesian import BaseBayesianClassifier


class QDA(BaseBayesianClassifier):

  def _fit_params(self, X, y):
    # estimate each covariance matrix inv_covs = [Σ_1, Σ_2, ..., Σ_k]
    self.inv_covs = [LA.inv(np.cov(X[:,y.flatten()==idx], bias=True))
                      for idx in range(len(self.log_a_priori))]
    # Q5: por que hace falta el flatten y no se puede directamente X[:,y==idx]?
    # A5: Porque y es una matriz columna y y==idx devuelve una matriz booleana del mismo tamaño que y
    # Pero X[:,:] necesita una lista de booleanos en lugar de una matriz de booleanos
    # Q6: por que se usa bias=True en vez del default bias=False?
    # A6: Con bias true se utiliza la normalizacion por N (cantidad de muestras) en lugar de N-1.
    self.means = [X[:,y.flatten()==idx].mean(axis=1, keepdims=True)
                  for idx in range(len(self.log_a_priori))]
    # Q7: que hace axis=1? por que no axis=0?
    # A7: y.flatten()==idx devuelve un vector booleano que me indica que muestras son de esa clase
    # Luego X[:, y.flatten()==idx] selecciona solo esas muestras, por lo que tiene dimension (p, M_y) (M_y = cantidad de muestras de esa clase)
    # axis=1 significa que se calcula la media para todas las muestras, y asi se obtiene un vector de dimension (p, 1)
    # keepdims=True mantiene la forma (p, 1) en lugar de (p,)

  def _predict_log_conditional(self, x, class_idx):
    # predict the log(P(x|G=class_idx)), the log of the conditional probability of x given the class
    # this should depend on the model used
    inv_cov = self.inv_covs[class_idx]
    unbiased_x =  x - self.means[class_idx]
    return 0.5*np.log(LA.det(inv_cov)) -0.5 * unbiased_x.T @ inv_cov @ unbiased_x


class TensorizedQDA(QDA):

    def _fit_params(self, X, y):
        # ask plain QDA to fit params
        super()._fit_params(X,y)

        # stack onto new dimension
        self.tensor_inv_cov = np.stack(self.inv_covs)
        self.tensor_means = np.stack(self.means)

    def _predict_log_conditionals(self,x):
        # x shape: (p, 1)
        # tensor_means shape: (k, p, 1)
        # unbiased_x shape: (k, p, 1)
        unbiased_x = x - self.tensor_means
        # unbiased_x.transpose(0,2,1) shape: (k, 1, p)
        # tensor_inv_cov shape: (k, p, p)
        # inner_prod shape: (k, 1, 1)
        inner_prod = unbiased_x.transpose(0,2,1) @ self.tensor_inv_cov @ unbiased_x

        # (k, 1)
        return 0.5*np.log(LA.det(self.tensor_inv_cov)) - 0.5 * inner_prod.flatten()

    def _predict_one(self, x):
        # return the class that has maximum a posteriori probability
        return np.argmax(self.log_a_priori + self._predict_log_conditionals(x))

class FasterQDA(TensorizedQDA):

    # Por lo visto, si bien funciona, no es lo pedido.
    # def predict(self, X):
    #     m_obs = X.shape[1] # shape = (p, m)

    #     tensor_means_stack_t = np.stack([self.tensor_means] * m_obs).transpose(3, 1, 2, 0)
    #     # tensor_means_stack shape: (m, k, p, 1)
    #     # transpose da (m, k, p, 1) -> (1, k, p, m)
    #     unbiased_X = X - tensor_means_stack_t
    #     # unbiased_X shape: (1, k, p, m)
    #     tensor_inv_cov_m = np.stack([self.tensor_inv_cov] * m_obs)
    #     log_a_priori_m = np.stack([self.log_a_priori] * m_obs)

    #     # Acomodo las dimensiones para poder realizar el producto matricial
    #     # unbiased_X.transpose(3, 1, 0, 2): (1, k, p, m) -> (m, k, 1, p)
    #     # tensor_inv_cov_m: (m, k, p, p)
    #     # unbiased_X.transpose(3, 1, 2, 0): (1, k, p, m) -> (m, k, p, 1)
    #     inner_prod = unbiased_X.transpose(3, 1, 0, 2) @ tensor_inv_cov_m @ unbiased_X.transpose(3, 1, 2, 0)
    #     log_conditional = 0.5 * np.log(LA.det(tensor_inv_cov_m)) - 0.5 * np.squeeze(inner_prod, axis=(2, 3))
    #     # Para que calcule el argmax para las clases de CADA muestra, se usa axis=1 y luego keepdims=1 para conservar la dimension extra.
    #     Y_hat = np.argmax(log_a_priori_m + log_conditional, axis=1, keepdims=True)

    #     Y_res = Y_hat.reshape(1, -1) # (1, m), quiero (m, 1) ? (m, ) ? Rta: tal parece que (1, m) es lo que sirve, segun y_train tiene la misma dimension
    #     # Aca mareaba un poco averiguar el return shape porque de repente aparecia la dimension de train, con 124 muestras en vez de 54, durante el debugging
    #     return Y_res

    # El secreto era el broadcasting para hacer operaciones con vectores de diferentes shapes! y evitar repetir en memoria. Mucho mas eficiente!
    def predict(self, X):
        # X shape: (p, m)
        # self.tensor_means shape: (k, p, 1)
        # sucede lo que se llama broadcasting, donde se repite la matriz de means m veces en su ultima dimension
        # asi pasa de (p, m) a (k, p, m) y la resta matchea correctamente las dimensiones 1 y 2 de tensor_means
        unbiased_X = X - self.tensor_means
        # unbiased_X shape: (k, p, m)
        
        # Acomodo las dimensiones para poder realizar el producto matricial
        # U = unbiased_X: (k, p, m)
        # U.t = unbiased_X.transpose(0, 2, 1): (k, p, m) -> (k, m, p)
        # self.tensor_inv_cov: (k, p, p)
        # El producto entre U.t @ self.tensor_inv_cov es (k, m, p)
        # El producto final sera entre (k, m, p) @ (k, p, m) => (k, m, m)
        # Esta es la matrix que se menciona en el enunciado de (m x m) para cada feature
        inner_prod = unbiased_X.transpose(0, 2, 1) @ self.tensor_inv_cov @ unbiased_X
        # inner_prod shape: (k, m, m)
        # Dado que inner_prod computa todas las interacciones y por eso tiene para cada clase una matrix m x m,
        # tomamos la diagonal para obtener los valores de cada muestra para cada clase, que devolvera una matrix (k, m)
        inner_prod_diag = np.diagonal(inner_prod, axis1=1, axis2=2)
        # El log del determinante tendra dimension (k, ), asi que le tenemos que agregar una dimension
        # Para que la operacion resta pueda broadcastear correctamente
        # log_conditional tendra dimension (k, m)
        log_conditional = 0.5 * np.expand_dims(np.log(LA.det(self.tensor_inv_cov)), axis=1) - 0.5 * inner_prod_diag
        # Para que calcule el argmax para las clases de CADA muestra, se usa axis=0 y luego keepdims=1 para conservar la dimension extra.
        Y_hat = np.argmax(np.expand_dims(self.log_a_priori, axis=1) + log_conditional, axis=0, keepdims=True)
        return Y_hat

class EfficientQDA(TensorizedQDA):
    
    def predict(self, X):
        unbiased_X = X - self.tensor_means
        A = unbiased_X.transpose(0, 2, 1) @ self.tensor_inv_cov # (k, m, p)
        B = unbiased_X # (k, p, m)
        # A * B.t shape (k, m, p) asi que sumamos a lo largo del eje 2, que es el eje de las features
        inner_prod =  np.sum(A * np.transpose(B, (0, 2, 1)), axis=2) # (k, m)
        # El resto es igual pero usando inner_prod
        log_conditional = 0.5 * np.expand_dims(np.log(LA.det(self.tensor_inv_cov)), axis=1) - 0.5 * inner_prod
        # Para que calcule el argmax para las clases de CADA muestra, se usa axis=0 y luego keepdims=1 para conservar la dimension extra.
        Y_hat = np.argmax(np.expand_dims(self.log_a_priori, axis=1) + log_conditional, axis=0, keepdims=True)
        return Y_hat

