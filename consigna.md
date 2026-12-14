# Consigna QDA

**Notación**: en general notamos

* $k$ la cantidad de clases
* $n$ la cantidad de observaciones
* $p$ la cantidad de features/variables/predictores

**Sugerencia:** combinaciones adecuadas de `transpose`, `stack`, `reshape` y, ocasionalmente, `flatten` y `diagonal` suele ser más que suficiente. Se recomienda *fuertemente* explorar la dimensionalidad de cada elemento antes de implementar las clases.

## Tensorización

En esta sección nos vamos a ocupar de hacer que el modelo sea más rápido para generar predicciones, observando que incurre en un doble `for` dado que predice en forma individual un escalar para cada observación, para cada clase. Paralelizar ambos vía tensorización suena como una gran vía de mejora de tiempos.

### 1) Diferencias entre `QDA`y `TensorizedQDA`

1. ¿Sobre qué paraleliza `TensorizedQDA`? ¿Sobre las $k$ clases, las $n$ observaciones a predecir, o ambas?

Rta: Sobre las k clases. Antes teniamos un arreglo `inv_covs` = $[Σ_1, Σ_2, ..., Σ_k]$, y con tensorized tenemos un tensor de dimension $(k, p, p)$.
Para las n observaciones, se sigue iterando cada una de ellas.

2. Analizar los shapes de `tensor_inv_covs` y `tensor_means` y explicar paso a paso cómo es que `TensorizedQDA` llega a predecir lo mismo que `QDA`.

Rta:

`tensor_inv_covs.shape` = $(k, p, p)$ -> Cada matriz de covarianza para cada clase $k$
`tensor_means.shape` = $(k, p, 1)$ -> Cada vector de medias para cada clase $k$, cada vector de medias para una clase tiene $p$ medias (para cada feature dentro de $x$ se calcula una media dentro de la clase $k$)

$(k, p, 1)$ tiene 3 dimensiones para que la siguiente multiplicacion por tensor_inv_cov que tiene 3 dimensiones pueda realizarse
`unbiased_x = x - self.tensor_means` 

Para cada clase $k$, el tensor hara el producto de las matrices internas

Esto en un GPU, usando tensores de verdad (o en un TPU), entendemos, lo puede realizar en paralelo
Aqui se esta usando numpy stack, que simplemente apila las matrices en una unica estructura.

```
        self.tensor_inv_cov = np.stack(self.inv_covs)
        self.tensor_means = np.stack(self.means)
```

En este caso lo ejecutamos en CPU: Python ejecuta cada multiplicación en un nucleo del cpu distinto. No es paralelismo total porque depende de la cantidad de nucleos en el CPU pero en cierta forma lo logra para N matrices a la vez. Además la libreria de python que resuelve el calculo esta escrita en C y esta altamente optimizada para luego compilar y utilizar instrucciones SIMD (Single Instruction, Multiple Data), que permiten calcular varias operaciones de un producto matricial al mismo tiempo y ganar aun mas paralelismo.

De izquierda a derecha, asociando, mostramos como se produce el primer producto y luego con su resultado el 2do producto.

$((k, 1, p) \times (k, p, p)) \times (k, p, 1) -> (k, 1, p) \times (k, p, 1) -> (k, 1, 1)$
`inner_prod = unbiased_x.transpose(0,2,1) @ self.tensor_inv_cov @ unbiased_x`

Flatten cambia inner_prod de dimension $(k, 1, 1)$ a $(k, 1)$
`np.log(LA.det(self.tensor_inv_cov))` Obtiene el determinante de `tensor_inv_cov` que tiene shape $(k, p, p)$ y devuelve un vector de $(k, 1)$

$(k, 1)$
`return 0.5*np.log(LA.det(self.tensor_inv_cov)) - 0.5 * inner_prod.flatten()`


### 2) Optimización

Debido a la forma cuadrática de QDA, no se puede predecir para $n$ observaciones en una sola pasada (utilizar $X \in \mathbb{R}^{p \times n}$ en vez de $x \in \mathbb{R}^p$) sin pasar por una matriz de $n \times n$ en donde se computan todas las interacciones entre observaciones. Se puede acceder al resultado recuperando sólo la diagonal de dicha matriz, pero resulta ineficiente en tiempo y (especialmente) en memoria. Aún así, es *posible* que el modelo funcione más rápido.

3. Implementar el modelo `FasterQDA` (se recomienda heredarlo de `TensorizedQDA`) de manera de eliminar el ciclo for en el método predict.

Primero use stack para stacear $m$ veces (cantidad de muestras) el tensor de covarianzas y medias, hasta que entendi que no era necesario porque se podia hacer la multiplicacion matricial directamente con los tensores acomodando las dimensiones y recurriendo al broadcasting.

4. Mostrar dónde aparece la mencionada matriz de $n \times n$, donde $n$ es la cantidad de observaciones a predecir.

Rta: aparece en `inner_prod = unbiased_X.transpose(0, 2, 1) @ self.tensor_inv_cov @ unbiased_X`
inner_prod tiene dimension $(k, m, m)$ donde $k$ es la cantidad de clases y $m$ es la cantidad de observaciones
Como se menciona mas arriba, es $m \times m$ porque se calculan todas las interacciones entre las $m$ observaciones para cada una de las $k$ clases.
Para obtener los valores de cada muestra, se toma la diagonal de esta matriz.

5. Demostrar que
$$diag(A \cdot B) = \sum_{cols} A \odot B^T = np.sum(A \odot B^T, axis=1)$$ es decir, que se puede "esquivar" la matriz de $$n \times n$$ usando matrices de $$n \times p$$. También se puede usar, de forma equivalente,
$$np.sum(A^T \odot B, axis=0).T$$
queda a preferencia del alumno cuál usar.

Demostración:

Para que el producto sea válido, las dimensiones tienen que ser compatibles. Si $A$ es de tamaño $n \times p$, entoces $B$ es de tamaño $p \times n$. Luego $A \cdot B$ es de tamaño $n \times n$.

Por otro lado, podemos desarrollar el producto elemento a elemento:

$$ \sum_{cols} A \odot B^T = [a_{11}b_{11} + a_{12}b_{21} + ... + a_{1p}b_{p1}, a_{21}b_{12} + a_{22}b_{22} + ... + a_{2p}b_{p2}, ..., a_{n1}b_{1n} + a_{n2}b_{2n} + ... + a_{np}b_{pn}]$$

Por otro lado, un elemento de la diagonal de: $$(A \cdot B)$$ es:

$$(A \cdot B)_{ii} = \sum_{j=1}^{p} a_{ij} b_{ji}$$

Por ejemplo para 11 (fila 1, columna 1, primer elemento de la diagonal):

$$(A \cdot B)_{11} = \sum_{j=1}^{p} a_{1j} b_{j1} = a_{11} b_{11} + a_{12} b_{21} + ... + a_{1p} b_{p1}$$

Los otros elementos de la diagonal se calculan de la misma manera, cambiando el $i$ por un valor entre 2 y $n$ y puede verse que se obtendran los mismos resultados que en la suma de los productos de las columnas.

6. Utilizar la propiedad antes demostrada para reimplementar la predicción del modelo `FasterQDA` de forma eficiente en un nuevo modelo `EfficientQDA`.

7. Comparar la performance de las 4 variantes de QDA implementadas hasta ahora (no Cholesky) ¿Qué se observa? A modo de opinión ¿Se condice con lo esperado?

`EfficientQDA` fué más rápido que `FasterQDA`, como era esperado.
Por qué esperabamos que sea más rápido? Porque la operación de `EfficientQDA` sobre las matrices evita calcular la matriz de $m \times m$ para cada feature $p$, que es el calculo del 2do producto matricial de $U^t \cdot \Sigma^{-1} \cdot U$ que tiene una complejidad $O(m^2 \times p)$ en `FasterQDA` frente a los $O(k \cdot m \cdot p)$ de `EfficientQDA`, siendo $m$ >> a todos los otros parametros.

Esto no fué el caso todas las veces que lo corrimos (de hecho las conclusiones iban a ser diferentes porque en una ocasión el benchmark nos dió al reves). Entendemos que se puede deber a que aunque $m$ >> a los otros parámetros, sigue siendo relativamente chico en órdenes de magnitud a los que un problema real podría tener en cantidad de muestras, y termina ganando el hecho de que en el caso de `FasterQDA` se puede aprovechar multithreading que no se puede aprovechar con el producto elemento a elemento, y por eso `FasterQDA` puede ganar en algunas ocasiones.

También hay mucho ruido de medición (varianzas grandes) en algunas ejecuciones del benchmark, que puede deberse a como se realiza este mismo, y en algunos casos esto afecta bastante a `FasterQDA` (cuando pierde por ejemplo en fit por un gran margen) y también a `EfficientQDA`. De todas las corridas del benchmark por ejemplo, hay una en las que estan igualados y la varianza de las medias es bastante alta para fit en `EfficientQDA` que saca peor resultado por un margen no tan alto sólo en esta corrida.


Donde sí también fué más eficiente `EfficientQDA` es en el consumo de memoria, con 0.060089 mb frente a los 0.109116 mb de `FasterQDA`.
En este caso, entendemos que siempre lo será ya que `EfficientQDA` no calcula la matriz de $m \times m$ para cada feature $p$, lo que reduce el uso de memoria siempre que la cantidad de features sea mucho menor a la cantidad de muestras, que será lo usual.

## Cholesky

Hasta ahora todos los esfuerzos fueron enfocados en realizar una predicción más rápida. Los tiempos de entrenamiento (teóricos al menos) siguen siendo los mismos o hasta (minúsculamente) peores, dado que todas las mejoras siguen llamando al método `_fit_params` original de `QDA`.

La descomposición/factorización de [Cholesky](https://en.wikipedia.org/wiki/Cholesky_decomposition#Statement) permite factorizar una matriz definida positiva $A = LL^T$ donde $L$ es una matriz triangular inferior. En particular, si bien se asume que $p \ll n$, invertir la matriz de covarianzas $\Sigma$ para cada clase impone un cuello de botella que podría alivianarse. Teniendo en cuenta que las matrices de covarianza son simétricas y salvo degeneración, definidas positivas, Cholesky como mínimo debería permitir invertir la matriz más rápido.

*Nota: observar que calcular* $A^{-1}b$ *equivale a resolver el sistema* $Ax=b$.

### 3) Diferencias entre implementaciones de `QDA_Chol`

8. Si una matriz $A$ tiene fact. de Cholesky $A=LL^T$, expresar $A^{-1}$ en términos de $L$. ¿Cómo podría esto ser útil en la forma cuadrática de QDA?

En principio esta operación:

```
    y = L_inv @ unbiased_x

    return np.log(L_inv.diagonal().prod()) -0.5 * (y**2).sum()
```

Ya que:

$\Sigma^{-1} = (LL^T)^{-1} = L^{-t} L^{-1}$

Luego

$u \cdot \Sigma^{-1} \cdot u^t = u \cdot L^{-t} \cdot L^{-1} \cdot u^t = ||L^{-1} \cdot u||^2$ con $u = x - \mu$

La complejidad del producto matricial es $O(p^2)$. Así que técnicamente no hay mejora.

Pero si tenemos:

```
np.log(L_inv.diagonal().prod())
```

Esto es el producto de la diagonal de $L^{-1}$, que es la diagonal de $L$ elevada a $-1$. Esto solo tiene costo $O(p)$ frente a calcular $|\Sigma|$ que es $O(p^3)$.

Aquí esta la mayor ganancia y se nota más cuanto mayor es $p$.

7. Explicar las diferencias entre `QDA_Chol1`y `QDA` y cómo `QDA_Chol1` llega, paso a paso, hasta las predicciones.

Ya se menciona en el punto anterior para justificar la complejidad. En resumen, se calcula la descomposición de Cholesky de la matriz de covarianza de las muestras de cada clase, por lo que habrá una $L$ invertida por cada clase.

Además se calculan las medias por clase como en QDA.

Luego, para predicir para una clase $c$ se toma la matriz $L^{-1}_c$ matriz se multiplica al vector $(x - \mu_c)$ y se calcula la norma cuadrada del resultado.

Finalmente, se calcula el logaritmo del producto de la diagonal de $L^{-1}_c$ y se resta la mitad del resultado anterior (en el codigo la norma al cuadrado se calcula en este punto).

El $\frac{1}{2}$ que debería multiplicar el primer término del logaritmo del producto de la diagonal de $L^{-1}_c$ queda absorvido ya que:

$$
\log(|\Sigma|) = \log(|L L^T|) =  \log(|L| \cdot |L^T|) = \log(|L|^2) = 2 \log(|L|) = 2 \log(\prod_i L_{ii}) = 2 \sum_i \log(L_{ii})
$$ (Lo último es la propiedad de los logaritmos que en computación implica estabilidad numérica, pero en Cholesky 1 solo se realiza el producto aunque podría cambiarse y técnicamente seria mejor)

Luego $\frac{1}{2} \times 2 \log(\prod_i L_{ii}) = \log(\prod_i L_{ii})$

8. ¿Cuáles son las diferencias entre `QDA_Chol1`, `QDA_Chol2` y `QDA_Chol3`?

`QDA_Chol1` vs. `QDA_Chol2`: En fit son iguales, en predict:

La 2 usa `solve_triangular` por lo que es menos costoso resolver la inversa de $L$, ya que en comparación con la solución normal que tiene complejidad $O(p^3)$ y esta función toma $O(p^2)$ aprovechando que $L$ es triangular inferior y puede sustituir hacia adelante o hacia atras.

`QDA_Chol2` vs. `QDA_Chol3`:

La 3 usa `dtrtri` tiene costo $O(p^3)$ ya que es resolver la inversa de una triangular explicitamente, pero unicamente durante el fit, y luego no se usa durante el predict. Es decir el costo de calcular la inversa se paga una sola vezdurante el entrenamiento, en cambio en la 2 se calcula la inversa de $L$ en cada predicción.
Luego internet me indica que:

• Use solve_triangular by default: If you want x = A⁻¹b, solving directly is faster (O(n²) vs. O(n³)) and avoids floating-point precision loss from matrix inversion.

• Use dtrtri only when you truly need A⁻¹: For example, if you need the explicit inverse entries for statistical covariance matrices, determinant/trace formulas, or when you will multiply A⁻¹ by many right-hand sides later where \(k \gg n\) and BLAS-3 matrix-matrix multiplication (dtrmm) outweighs the upfront O(n³) inversion cost.

Así que, `dtrtri` es más precisa numéricamente cuando se trata de calcular la inversa de matrices de covarianza, que es nuestro caso.

9. Comparar la performance de las 7 variantes de QDA implementadas hasta ahora ¿Qué se observa?¿Hay alguna de las implementaciones de `QDA_Chol` que sea claramente mejor que las demás?¿Alguna que sea peor?

No se ve una implementación de `QDA_Chol` claramente mejor que las demás. Lo que si pude observarse es aspectos donde una es peor que las otras:

- `QDA_Chol1`: 0.230982	ms en tiempo de entrenamiento, frente a 0.18-0.20 ms de las demás (`QDA_Chol3` un poquito mejor que todas). Lo cual tiene sentido ya que la 1 calcula la inversa normal que tiene costo $O(p^3)$, mientras que la 2 no lo hace.
Lo que me sorprendió es que `QDA_Chol3` esta al nivel de `QDA_Chol2`, cuando `QDA_Chol3` calcula la inversa de $L$ explicitamente. Lo que averigue en internet es que `dtrtri` es más rápida que `LA.inv` porque:

"skips LU factorization and performs roughly 6 times fewer floating-point operations (FLOPs), even though both share the same O(n³) asymptotic scaling."

- `QDA_Chol2`: 2.160437 ms en tiempo de predicción, frente a 0.849 ms de la 1 y la 2. Esto tiene sentido porque la 2 translada el calculo de la inversa de $L$ a esta etapa con la función `solve_triangular`.

- En terminos de memoria, todas estan igualadas.

### 4) Optimización

12. Implementar el modelo `TensorizedChol` paralelizando sobre clases/observaciones según corresponda. Se recomienda heredarlo de alguna de las implementaciones de `QDA_Chol`, aunque la elección de cuál de ellas queda a cargo del alumno según lo observado en los benchmarks de puntos anteriores.
13. Implementar el modelo `EfficientChol` combinando los insights de `EfficientQDA` y `TensorizedChol`. Si se desea, se puede implementar `FasterChol` como ayuda, pero no se contempla para el punto.
13. Comparar la performance de las 9 variantes de QDA implementadas ¿Qué se observa? A modo de opinión ¿Se condice con lo esperado?

Rta:

Se observa que por la gracia de Cholesky, los calculos de la predicción se simplifican mucho, ya que la forma cuadrática se convierte en una norma al cuadrado, lo que reduce la cantidad de operaciones necesarias. Su complejidad es $O(k \cdot p \cdot n)$, donde $k$ es el número de clases, $p$ es el número de features y $n$ es el número de observaciones, para calcular $Y$, que es la operación más costosa. Algo mejor que `EfficientQDA` que tiene complejidad $O(k \cdot p \cdot n)$ para poder calcular `inner_prod`, pero además tiene que calcular el determinante del tensor de covarianzas que tiene complejidad $O(k \cdot p^3)$.