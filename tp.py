#!/usr/bin/env python
# coding: utf-8

# # TP 1: LDA/QDA y optimización matemática de modelos
# 
# Se puede consultar la introducción teórica en el mono-notebook, se prefiere mantener este lo más chico posible.

# In[1]:


# imports
import numpy as np
import numpy.linalg as LA

from base.qda import QDA, TensorizedQDA, FasterQDA, EfficientQDA
from base.cholesky import QDA_Chol1, QDA_Chol2, QDA_Chol3, TensorizedChol, EfficientChol
from utils.bench import Benchmark
from utils.datasets import (get_iris_dataset, get_letters_dataset, 
                            get_penguins_dataset, get_wine_dataset,
                            label_encode)


# ## Ejemplo

# In[6]:


# levantamos el dataset Wine, que tiene 13 features y 178 observaciones en total
X_full, y_full = get_wine_dataset()

X_full.shape, y_full.shape


# In[3]:


# encodeamos a número las clases
y_full_encoded = label_encode(y_full)

y_full[:5], y_full_encoded[:5]


# In[4]:


# generamos el benchmark
# observar que son valores muy bajos de runs para que corra rápido ahora
b = Benchmark(
    X_full, y_full_encoded,
    n_runs = 100,
    warmup = 20,
    mem_runs = 20,
    test_sz = 0.3,
    same_splits = False
)


# In[5]:


# bencheamos un par
to_bench = [EfficientChol]

for model in to_bench:
    b.bench(model)


# In[6]:


# como es una clase, podemos seguir bencheando más después
# b.bench(FasterQDA)


# In[7]:


# hacemos un summary
print(b.summary())


# In[8]:


# son muchos datos! nos quedamos con un par nomás
summ = b.summary()

# como es un pandas DataFrame, subseteamos columnas fácil
summ[['train_median_ms', 'test_median_ms','mean_accuracy']]


# In[9]:


# podemos setear un baseline para que fabrique columnas de comparación
summ = b.summary(baseline='FasterQDA')

print(summ)


# In[10]:


# volvemos a subsetear columnas
summ[[
    'train_median_ms', 'test_median_ms','mean_accuracy',
    'train_speedup', 'test_speedup',
    'train_mem_reduction', 'test_mem_reduction'
]]

