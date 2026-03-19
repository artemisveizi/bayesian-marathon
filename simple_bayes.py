import numpy as np
import pandas as pd
import utils
from scipy.stats import norm

utils.set_runner()

def update_marathon_prob(M, paces, prior_mu, prior_var):
    P_M =  norm.pdf(M, loc = prior_mu, scale = np.sqrt(prior_var))
    P_paces_given_M = 1
    for pace in paces:
        P_paces_given_M *= norm.pdf(pace, loc=M, scale=np.sqrt(prior_var))
    return P_paces_given_M * P_M

def update_all_marathon_probabilities(paces):
    all_possible_M = np.arange(235,825,2.29)
    all_M_probabilities = []
    prior_var = utils.get_prior_var()
    for M in all_possible_M:
        prior_M = utils.get_goal_marathon_pace_sec()
        all_M_probabilities.append(update_marathon_prob(M, paces, prior_M, prior_var))
    all_M_probabilities = np.array(all_M_probabilities) / np.sum(all_M_probabilities)
    return all_possible_M, all_M_probabilities


data = utils.load_runs(utils.get_training_runs_csv())
all_possible_M, all_M_probabilities = update_all_marathon_probabilities(data['Pace'])

utils.plot_probabilities(all_possible_M, all_M_probabilities, 'All ``Marathon-Quality" Long Runs')

data = utils.load_runs(utils.get_best_runs_csv())
b_all_possible_M, b_all_M_probabilities = update_all_marathon_probabilities(data['Pace'])

utils.compare_plot_probabilities(all_possible_M, all_M_probabilities, 'All ``Marathon-Quality" Long Runs', b_all_possible_M, b_all_M_probabilities, 'Best ``Marathon-Quality" Long Runs')
