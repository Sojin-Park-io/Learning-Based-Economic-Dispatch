# -*- coding: utf-8 -*-
"""
Primal-dual learning for economic dispatch on the IEEE 30-bus system with a
dual network: a second network predicts the multiplier of the power-balance
constraint, and demand is sampled from a truncated normal distribution.

Author: Sojin Park, PhD Student in Electrical and Computer Engineering, UT Austin
Created on Sat Apr 13 18:55:13 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import truncnorm
from sklearn.metrics import mean_absolute_error, mean_squared_error 
from math import pi

# fix the NumPy random seed
np.random.seed(42)


# ---- Demand sampling and early stopping ----
def generate_truncated_normal(mean, std_dev, lower_bound, upper_bound, size=1):
    a = (lower_bound - mean) / std_dev
    b = (upper_bound - mean) / std_dev
    return truncnorm.rvs(a, b, loc=mean, scale=std_dev, size=size).astype(int)

class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss < self.best_score - self.delta:
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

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
 
def ReLU(x):
    return np.maximum(0, x)

def sigmoid(x):
    """Sigmoid activation."""
    return 1/((1 + exp(-x)))

def d_sigmoid(x):
    """Derivative of the sigmoid."""
    return (exp(-x))/((exp(-x)+1)**2)



# ---- Forward propagation ----
def feed_forward(x, parameters):

    cache = {'a0': x}  
    L = len(parameters) // 2  # number of layers
    
    for l in range(1, L+1):
        a_prev = cache['a' + str(l-1)]
        W = parameters['W' + str(l)]
        b = parameters['b' + str(l)]
        
        z = W @ a_prev + b
        if l == L:
            a = sigmoid(z)
        else:
            a = ReLU(z)

        cache['z' + str(l)] = z
        cache['a' + str(l)] = a
                
    return a, cache

def feed_forwardd(x, parametersd):

    cached = {'a0': x}  
    L = len(parametersd) // 2  # number of layers
    
    for l in range(1, L+1):
        a_prev = cached['a' + str(l-1)]
        W = parametersd['W' + str(l)]
        b = parametersd['b' + str(l)]
        
        z = W @ a_prev + b
        a = ReLU(z)

        cached['z' + str(l)] = z
        cached['a' + str(l)] = a
                
    return a, cached


# ---- ED cost and power-balance residual ----
def compute_fuel_cost(prediction, afc, bfc):
    
    """Incremental (marginal) cost of each generator (assumed to be given)."""
    inc_cost = 2*afc*prediction + bfc
    
    return inc_cost
def compute_power_balance(prediction, x):
    
    return sum(prediction) - np.average(x)

# ---- Backward propagation (gradient of the Lagrangian) ----
def back_prop(prediction_scaled, cache, parameters, lamb_list):
    gradients = {}
    L = len(cache) // 2

    da = compute_fuel_cost(prediction_scaled, afc, bfc) - lamb_list[len(lamb_list)-1]
    
    for layer in range(L, 0, -1):
        
        if layer == L:
            db = d_sigmoid(cache['z' + str(layer)]) * da
            dW = np.outer(db, cache['a' + str(layer-1)])
            da = (parameters['W' + str(layer)].T) @ db
        else: 
            db = ReLU(cache['z' + str(layer)]) * da
            dW = np.outer(db, cache['a' + str(layer-1)])
            da = (parameters['W' + str(layer)].T) @ db
            
        gradients['dW' + str(layer)] = dW
        gradients['db' + str(layer)] = db

    return gradients

def back_propd(x, prediction_scaled, cached, parametersd, lamb_list):
    gradientsd = {}
    L = len(cached) // 2

    da = -1 * compute_power_balance(prediction_scaled, x)
    
    for layer in range(L, 0, -1):
        
        db = ReLU(cached['z' + str(layer)]) * da
        dW = np.outer(db, cached['a' + str(layer-1)])
        da = (parametersd['W' + str(layer)].T) @ db
    
        gradientsd['dW' + str(layer)] = dW
        gradientsd['db' + str(layer)] = db


    return gradientsd


# ---- Primal (weights) and dual (multiplier) updates ----
def update_theta(parameters, gradients_mean, alpha_theta):

    L = len(parameters) // 2
    
    for layer in range(1, L+1):
        parameters['W'+str(layer)] -= alpha_theta * gradients_mean['dW'+str(layer)] 
        parameters['b'+str(layer)] -= alpha_theta * gradients_mean['db'+str(layer)]
    
    return parameters

def update_lambdad(parametersd, gradients_meand, alpha_lambda):

    L = len(parametersd) // 2
    
    for layer in range(1, L+1):
        parametersd['W'+str(layer)] += alpha_lambda * gradients_meand['dW'+str(layer)] 
        parametersd['b'+str(layer)] += alpha_lambda * gradients_meand['db'+str(layer)]
    
    return parametersd

# def update_lambda(D, prediction, alpha_lambda, m ,lamb_list):
#     """Dual-ascent update of the multiplier."""

#     error = np.sum(prediction)-np.average(D)
#     lamb = lamb_list[len(lamb_list)-1] - (alpha_lambda) * error

#     return lamb, error

def projection(prediction2, gen_min, gen_max):
    """Project the updated parameters onto the feasible set."""
    prediction_scaled = prediction2*(gen_max-gen_min)+ gen_min

    return prediction_scaled
    

# ---- Training loop ----
def train_nn(D, neurons_per_layer, epoch):
    
   parameters = initialize_parameters(neurons_per_layer)
   parametersd = initialize_parameters(neurons_per_layerd)
   lamb_list = []
   prediction_list = []
   powerbalance_list = []
   alpha_list = []
   alphad_list = []
   
   alpha_lambda = 1;
   alpha_theta = 0.01;
   
   lamb_list.append(np.array([0]))
   alpha_list.append(alpha_theta)
   alphad_list.append(alpha_lambda)
   m = len(D)

   for i in range(epoch):

       
        #primal network
        gradients_mean = initialize_zero_gradients(neurons_per_layer)
        
        x = D
        prediction, cache = feed_forward(x, parameters)
        prediction_scaled = projection(prediction, gen_min, gen_max)
        gradients = back_prop(prediction_scaled, cache, parameters, lamb_list)
        
        for k, v in gradients.items():
            gradients_mean[k] += v / m
            
        parameters = update_theta(parameters, gradients_mean, alpha_theta)
        prediction2, cache2 = feed_forward(x, parameters)
        prediction_scaled = projection(prediction2, gen_min, gen_max)
        prediction_list.append(prediction_scaled)
        
        #dual network
        gradients_meand = initialize_zero_gradients(neurons_per_layerd)
        predictiond, cached = feed_forwardd(x, parametersd)

        gradientsd = back_propd(x, prediction_scaled, cached, parametersd, lamb_list)
        for k, v in gradientsd.items():
            gradients_meand[k] += v / m
        
        parametersd = update_lambdad(parametersd, gradients_meand, alpha_lambda)
        predictiond2, cached2 = feed_forward(x, parametersd)
        error = compute_power_balance(prediction_scaled, x)
        
        lamb_list.append(predictiond2)   
        powerbalance_list.append(error)
        
        print('epoch {}, lambda: {}'.format(i+1, lamb_list[len(lamb_list)-1]))
        
        #learning rate decay(exponential)
        if i > (epoch/5):
            alpha_theta *= 0.95
            alpha_lambda *= 0.99
    
        #stopping: validation loss
        if (alphad_list[-1] == 0)|(abs(powerbalance_list[len(powerbalance_list)-1]) < 0.0001):
            print("terminate!")
            break

        
   return prediction_list, lamb_list, parameters, powerbalance_list, alpha_list



# ---- Main script ----

bus_input = pd.read_excel("data/Input_case_ieee30_fuel.xlsx", header=None)
gen_input = pd.read_excel("data/Output_case_ieee30_fuel.xlsx", header=None)

mean = sum(bus_input.iloc[:,0])
std_dev = 1
lower_bound = mean*0.98
upper_bound = mean*1.02
size = 1
D = generate_truncated_normal(mean, std_dev, lower_bound, upper_bound, size)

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
neurons_per_layerd = [len(D), 8, 4, 1]


prediction_list, lamb_list, parameters, powerbalance_list, alpha_list = train_nn(D, neurons_per_layer, 10000)
# ---- Accuracy against the reference solution ----
perform_mae_gen = mean_absolute_error(prediction_list[-1], np.array(gen_target))
perform_mse_gen = mean_squared_error(prediction_list[-1], np.array(gen_target))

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
