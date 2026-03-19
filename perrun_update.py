import numpy as np
import pandas as pd
import utils
from scipy.stats import norm
import matplotlib.pyplot as plt

utils.set_runner()

def update_M_sequentially(paces):
    likelihood_var = utils.get_prior_var()
    prior_mu = utils.get_goal_marathon_pace_sec()
    prior_var = likelihood_var
    for pace in paces:
        precision_prior = 1.0 / prior_var
        precision_lik = 1.0 / likelihood_var
        posterior_var = 1.0 / (precision_prior + precision_lik)
        posterior_mu = (prior_mu * precision_prior + pace * precision_lik) * posterior_var
        prior_mu = posterior_mu
        prior_var = posterior_var

    all_possible_M = np.arange(235, 825, 2.29)
    all_M_probabilities = np.array([norm.pdf(M, loc=prior_mu, scale=np.sqrt(prior_var)) for M in all_possible_M])
    all_M_probabilities /= all_M_probabilities.sum()
    return all_possible_M, all_M_probabilities
    
def update_marathon_prob(M, paces, prior_mu, prior_var):
    P_M =  norm.pdf(M, loc=prior_mu, scale=np.sqrt(prior_var))
    P_paces_given_M = 1
    for pace in paces:
        P_paces_given_M *= norm.pdf(pace, loc=M, scale=np.sqrt(prior_var))
    return P_paces_given_M * P_M

def update_all_marathon_probabilities(paces):
    all_possible_M = np.arange(235,825,2.29)
    all_M_probabilities = []
    prior_var = utils.get_prior_var()
    for M in all_possible_M:
        all_M_probabilities.append(update_marathon_prob(M, paces, utils.get_goal_marathon_pace_sec(), prior_var))
    all_M_probabilities = np.array(all_M_probabilities) / np.sum(all_M_probabilities)
    return all_possible_M, all_M_probabilities


data = utils.load_runs(utils.get_runs_csv())
all_possible_M, all_M_probabilities = update_all_marathon_probabilities(data['HR-Adjusted Pace'])
b_all_possible_M, b_all_M_probabilities = update_M_sequentially(data['HR-Adjusted Pace'])

utils.compare_plot_probabilities(all_possible_M, all_M_probabilities, 'Batch Update', b_all_possible_M, b_all_M_probabilities, 'Per-Run Updates')
