import numpy as np
import pandas as pd
import utils
from scipy.stats import norm

utils.set_runner()

def update_marathon_prob(M, paces, dists, prior_mu, prior_var):
    P_M =  norm.pdf(M, loc = prior_mu, scale = np.sqrt(prior_var))
    P_paces_given_M = 1
    for pace, dist in zip(paces, dists):
        P_paces_given_M *= norm.pdf(pace, loc = M, scale = np.sqrt(utils.scale_variance_by_dist(prior_var, dist)))
    return P_paces_given_M * P_M

def update_all_marathon_probabilities(paces, dists):
    all_possible_M = np.arange(235,825,2.29)
    all_M_probabilities = []
    prior_var = utils.get_prior_var()
    for M in all_possible_M:
        prior_M = utils.get_goal_marathon_pace_sec()
        all_M_probabilities.append(update_marathon_prob(M, paces, dists, prior_M, prior_var))
    all_M_probabilities = np.array(all_M_probabilities) / np.sum(all_M_probabilities)
    return all_possible_M, all_M_probabilities

data = utils.load_runs(utils.get_runs_csv())
all_possible_M, all_M_probabilities = update_all_marathon_probabilities(data['HR-Adjusted Pace'], data['Miles'])

utils.plot_probabilities(all_possible_M, all_M_probabilities, 'Heart-Rate Adjusted Paces, Distance-Based Variances')
