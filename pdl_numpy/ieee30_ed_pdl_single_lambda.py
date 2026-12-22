# -*- coding: utf-8 -*-
"""
Primal-dual learning for economic dispatch on the IEEE 30-bus system.
A neural network maps demand to generator outputs; the multiplier of the
power-balance constraint is a single scalar updated by dual ascent.

Author: Sojin Park, PhD Student in Electrical and Computer Engineering, UT Austin
Created on Sat Apr 13 18:55:13 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import time

# fix the NumPy random seed
np.random.seed(42)

# ---- Network initialization ----
def initialize_parameters(neurons_per_layer):
    L = len(neurons_per_layer)- 1  # number of layers
    parameters = {}
    
        # initialize weights and biases of layers 1..L
    for l in range(1, L+1):

        parameters['W' + str(l)] = (np.random.randn(neurons_per_layer[l],neurons_per_layer[l-1])) / (np.sqrt(neurons_per_layer[l]))
        parameters['b' + str(l)] = (np.random.randn(neurons_per_layer[l])) / (np.sqrt(neurons_per_layer[l]))
    
    return parameters

def initialize_zero_gradients(neurons_per_layer):
    L = len(neurons_per_layer) - 1  # number of layers (input layer not counted)
    gradients = {}

    # initialize weights and biases of layers 1..L
    for l in range(1, L + 1):
        gradients["dW" + str(l)] = np.zeros([neurons_per_layer[l], neurons_per_layer[l - 1]])
        gradients["db" + str(l)] = np.zeros([neurons_per_layer[l]])

    return gradients

# ---- Activation functions ----
def exp(x):
    
     return (np.exp(x))

def sigmoid(x):
    """Sigmoid activation."""
    return 1/((1 + exp(-x)))

def d_sigmoid(x):
    """Derivative of the sigmoid."""
    return (exp(-x))/((exp(-x)+1)**2)


# ---- ED cost and power-balance residual ----
def compute_fuel_cost(prediction, afc, bfc):
    
    """Incremental (marginal) cost of each generator (assumed to be given)."""
    inc_cost = 2*afc*prediction + bfc
    
    return inc_cost
def compute_power_balance(prediction, x):
    
    return sum(prediction) - np.average(x)


# ---- Forward propagation ----
def feed_forward(x, parameters):

    cache = {'a0': x}  
    L = len(parameters) // 2  # number of layers
    
    for l in range(1, L+1):
        a_prev = cache['a' + str(l-1)]
        W = parameters['W' + str(l)]
        b = parameters['b' + str(l)]
        
        z = W @ a_prev + b
        a = sigmoid(z)

        cache['z' + str(l)] = z
        cache['a' + str(l)] = a
                
    return a, cache

# ---- Backward propagation (gradient of the Lagrangian) ----
def back_prop(prediction, prediction_scaled, cache, parameters, lamb_list):
    gradients = {}
    L = len(cache) // 2

    da = compute_fuel_cost(prediction_scaled, afc, bfc) - lamb_list[len(lamb_list)-1]
    for layer in range(L, 0, -1):
        
        db = d_sigmoid(cache['z' + str(layer)]) * da
        dW = np.outer(db, cache['a' + str(layer-1)])
        da = (parameters['W' + str(layer)].T) @ db
    
        gradients['dW' + str(layer)] = dW
        gradients['db' + str(layer)] = db

    return gradients

# ---- Primal (weights) and dual (multiplier) updates ----
def update_theta(parameters, gradients_mean, alpha_theta):

    L = len(parameters) // 2
    
    for layer in range(1, L+1):
        parameters['W'+str(layer)] -= alpha_theta * gradients_mean['dW'+str(layer)] 
        parameters['b'+str(layer)] -= alpha_theta * gradients_mean['db'+str(layer)]
    
    return parameters

def update_lambda(D, prediction, alpha_lambda, m ,lamb_list):
    """Dual-ascent update of the multiplier."""

    error = np.sum(prediction)-np.average(D)
    lamb = lamb_list[len(lamb_list)-1] - (alpha_lambda) * error

    return lamb, error

def projection(prediction2, gen_min, gen_max):
    """Project the updated parameters onto the feasible set."""
    prediction_scaled = prediction2*(gen_max-gen_min)+ gen_min

    return prediction_scaled
    
# ---- Training loop ----
def train_nn(D, neurons_per_layer, epoch):
   parameters = initialize_parameters(neurons_per_layer)
   lamb_list = []
   prediction_list = []
   powerbalance_list = []
   lamb_list.append(np.array([0]))
   alpha_lambda = 0.01;
   alpha_theta = 0.0001;
   m = len(D)
   
   for i in range(epoch):

        gradients_mean = initialize_zero_gradients(neurons_per_layer)
        x = D
        prediction, cache = feed_forward(x, parameters)
        prediction_scaled = projection(prediction, gen_min, gen_max)
        
        gradients = back_prop(prediction, prediction_scaled, cache, parameters, lamb_list)
        for k, v in gradients.items():
            gradients_mean[k] += v / m
            
        parameters = update_theta(parameters, gradients_mean, alpha_theta)
        prediction2, cache2 = feed_forward(x, parameters)
        prediction_scaled = projection(prediction2, gen_min, gen_max)
        
        prediction_list.append(prediction_scaled)
        lambda_copy, error = update_lambda(D, prediction_scaled, alpha_lambda, m ,lamb_list)
        lamb_list.append(lambda_copy)   
        powerbalance_list.append(error)
        
        print('epoch {}, lambda: {}'.format(i+1, lamb_list[len(lamb_list)-1]))
        
        
   return prediction_list, lamb_list, parameters, powerbalance_list


# ---- Main script ----

bus_input = pd.read_excel("data/Input_case_ieee30_min.xlsx", header=None)
gen_input = pd.read_excel("data/Output_case_ieee30_min.xlsx", header=None)


D = [510.2]
afc = np.array(gen_input.iloc[:,3])
bfc = np.array(gen_input.iloc[:,4])
sys_lamb = bus_input.iloc[1,1]
gen_mu = gen_input.iloc[:,6]
gen_ml = gen_input.iloc[:,7]
gen_min = gen_input.iloc[:,2]
gen_max = gen_input.iloc[:,1]
gen_target = gen_input.iloc[:,0]

gen_num = len(gen_target)
neurons_per_layer = [len(D), 512, 128, 4, len(afc)]

start = time.time()
prediction_list, lamb_list, parameters, powerbalance_list = train_nn(D, neurons_per_layer, 10000)
end = time.time()

print(f"{end - start: .5f} sec")

# ---- Accuracy against the reference solution ----
perform_mae_gen = mean_absolute_error(prediction_list[-1], np.array(gen_target))
perform_mse_gen = mean_squared_error(prediction_list[-1], np.array(gen_target))
perform_mape_gen = mean_absolute_percentage_error(prediction_list[-1], np.array(gen_target))
perform_mae_lamb = lamb_list[-1] - sys_lamb

# ---- Convergence plots ----
plt.plot(prediction_list)
for i in range(gen_num):
    plt.axhline(y=gen_target[i], color='r', linestyle='-')

plt.xlabel('Epoch')
plt.ylabel('P_output')
plt.title('Convergence of the DNN output, by comparison with average ED output30')
plt.grid(True)
plt.show()

plt.plot(np.concatenate(lamb_list))
plt.axhline(y=sys_lamb, color='r', linestyle='-')
plt.xlabel('Epoch')
plt.ylabel('Lambda')
plt.title('Convergence of the lambda, by comparison with average ED lambda30')
plt.grid(True)
plt.show()

plt.plot((powerbalance_list))
plt.axhline(y=[0], color='r', linestyle='-')
plt.xlabel('Epoch')
plt.ylabel('Powerbalance Error')
plt.title('Convergence of powerbalance error30')
plt.grid(True)
plt.show()