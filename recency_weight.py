import numpy as np
import pandas as pd
import utils
from scipy.stats import norm
from math import sqrt

utils.set_runner()


def update_marathon_log_prob(M, paces, dists, weeks, prior_mu, prior_var):
    paces = np.asarray(paces)
    dists = np.asarray(dists)
    weeks = np.asarray(weeks)

    # log prior
    prior_sigma = np.sqrt(prior_var)
    log_post = norm.logpdf(M, loc=prior_mu, scale=prior_sigma)

    # log likelihood (weighted by week)
    for pace, dist, week in zip(paces, dists, weeks):
        var_i = utils.scale_variance_by_dist(prior_var, dist)
        sigma_i = np.sqrt(var_i)
        log_lik_i = norm.logpdf(pace, loc=M, scale=sigma_i)
        log_post += (week / 32) * log_lik_i   # exponentiate likelihood by 'week'

    # Return unnormalized posterior (in prob space)
    return log_post

def update_all_marathon_probabilities(paces, dists, weeks):
    prior_var = utils.get_prior_var()
    # Grid of possible true marathon paces M (in seconds per mile)
    all_possible_M = np.arange(235, 825, 2.29)  # adjust as needed

    log_probs = []
    for M in all_possible_M:
        prior_M = utils.get_goal_marathon_pace_sec()  # prior mean in seconds/mile
        log_p = update_marathon_log_prob(M, paces, dists, weeks,
                                         prior_mu=prior_M,
                                         prior_var=prior_var)
        log_probs.append(log_p)

    log_probs = np.array(log_probs)

    # log-sum-exp normalization to avoid underflow
    log_probs -= log_probs.max()         # shift for numerical stability
    probs = np.exp(log_probs)            # back to probability space
    probs /= probs.sum()                 # normalize to sum to 1

    return all_possible_M, probs

data = utils.load_runs(utils.get_runs_csv())
all_possible_M, all_M_probabilities = update_all_marathon_probabilities(data['HR-Adjusted Pace'], data['Miles'], data['Weeks'])

utils.plot_probabilities(all_possible_M, all_M_probabilities, 'Heart-Rate Adjusted Paces, Distance-Based Variances\nRecency Weights')

"""
process_per_week = {}
for max_week in range(data['Weeks'].max(), 0, -1):
    # Get all runs from max_week down to week 1
    subset = data[data['Weeks'] >= max_week]
    
    w_possible_M, w_M_probabilities = update_all_marathon_probabilities(subset['Pace'], subset['Miles'], subset['Weeks'])
    print(f"Processing weeks {max_week} to 1: {len(subset)} runs")
    process_per_week[max_week] = (w_possible_M, w_M_probabilities)
utils.compare_per_week_probabilities(process_per_week)
"""
