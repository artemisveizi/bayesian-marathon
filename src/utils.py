from datetime import timedelta
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import sqrt

import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')

RUNNERS = {
    'artemis': {
        'goal_pace': 540,       # 9:00/mi
        'actual_pace': 507,     # 8:27/mi
        'marathon_hr': 175,
        'runs_csv': 'artemis_runs.csv',
        'training_runs_csv': 'artemis_training_runs.csv',
        'best_runs_csv': 'artemis_best_runs.csv',
    },
    'katie': {
        'goal_pace': 430,       # 7:10/mi
        'actual_pace': 440,     # 7:20/mi
        'marathon_hr': 180,
        'runs_csv': 'katie_runs.csv',
        'training_runs_csv': 'katie_training_runs.csv',
    },
    'elsa': {
        'goal_pace': 410,       # 6:50/mi
        'actual_pace': 406,     # 6:46/mi
        'marathon_hr': 185,
        'runs_csv': 'elsa_runs.csv',
    },
}

_current_runner = 'artemis'

def set_runner(name=None):
    global _current_runner
    if name is None:
        name = sys.argv[1] if len(sys.argv) > 1 else 'artemis'
    name = name.lower()
    if name not in RUNNERS:
        print(f"Unknown runner '{name}'. Available: {', '.join(RUNNERS.keys())}")
        sys.exit(1)
    _current_runner = name

def get_runner():
    return RUNNERS[_current_runner]

def get_runner_name():
    return _current_runner

# MARATHON VALUES
def get_goal_marathon_pace_sec():
    return get_runner()['goal_pace']

def get_actual_marathon_pace():
    return get_runner()['actual_pace']

def get_marathon_avg_HR():
    return get_runner()['marathon_hr']

def get_delta_t_HR_ratio():
    return 42.0 / 20.0 # About 2.1 for *all* marathon paces, based on Boston Marathon Pace Chart
    
def get_prior_var():
    sigma = 0.05 * get_goal_marathon_pace_sec()
    return sigma * sigma

def scale_variance_by_dist(var, dist):
    return var * sqrt(26.2 / dist)

def get_runs_csv():
    return os.path.join(DATA_DIR, get_runner()['runs_csv'])

def get_training_runs_csv():
    r = get_runner()
    if 'training_runs_csv' not in r:
        print(f"No training runs CSV for {_current_runner}")
        sys.exit(1)
    return os.path.join(DATA_DIR, r['training_runs_csv'])

def get_best_runs_csv():
    r = get_runner()
    if 'best_runs_csv' not in r:
        print(f"No best runs CSV for {_current_runner}")
        sys.exit(1)
    return os.path.join(DATA_DIR, r['best_runs_csv'])

# TIME UTILS
def pace_str_to_sec(timestring):
    minutes = int(timestring.split(":")[0])
    seconds = int(timestring.split(":")[1])
    return minutes * 60 + seconds

def sec_to_pace_str(total_sec):
    minutes = total_sec // 60
    seconds = total_sec % 60
    return f'{minutes}:{seconds:02}'

def pace_to_mara_time(pace_seconds):
    return str(timedelta(seconds = pace_seconds * 26.2))

def sec_to_pace_str_array(nparray):
    timestrings = np.empty(len(nparray), dtype=object)
    for i in range(len(nparray)):
        td = pace_to_mara_time(nparray[i])
        timestrings[i] = ':'.join(str(td).split(':')[:2])
    return timestrings
    
def date_weeks_since_start(date, d0):
    return (date - d0).days // 7 + 1

# DATA LOADING
def load_runs(fname):
    data = pd.read_csv(fname)
    data['Pace'] = data['Pace'].apply(pace_str_to_sec)
    data['Date'] = data['Date'].apply(pd.to_datetime)
    data['Weeks'] = data['Date'].apply(lambda date: date_weeks_since_start(date, data['Date'].min()))
    
    hr_diff = data["HR"] - get_marathon_avg_HR()
    data["HR-Adjusted Pace"] = data["Pace"] + hr_diff * get_delta_t_HR_ratio()

    return data

def exclude_marathon(data, threshold=26.0):
    return data[data['Miles'] < threshold].copy()

def exclude_taper(data, taper_weeks=2):
    max_week = data['Weeks'].max()
    return data[data['Weeks'] <= max_week - taper_weeks].copy()

# PLOTTING UTILS
def get_expected_M(all_possible_M, all_M_probabilities):
    return np.sum(all_possible_M * all_M_probabilities)
def plot_probabilities(all_possible_M, all_M_probabilities, a_label, save_as=None):
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Computer Modern"]
    plt.rcParams["axes.labelsize"] = 10  # or your preferred size
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["axes.titlesize"] = 12
    
    plt.figure(figsize=(12, 5))
    # Find the range where probabilities are significant
    threshold = 5e-05
    nonzero_indices = np.where(all_M_probabilities > threshold)[0]
    start_idx = nonzero_indices[0]
    end_idx = nonzero_indices[-1] + 1

    filtered_M = all_possible_M[start_idx:end_idx]
    filtered_probs = all_M_probabilities[start_idx:end_idx]

    plt.bar(filtered_M, filtered_probs, alpha=0.5, label=a_label, color='blue', edgecolor='black', width=2.29, linewidth=0.5)
    plt.axvline(x = get_actual_marathon_pace(), color='red', linestyle='--', linewidth=1, label='Actual Marathon Time')
    plt.axvline(x = get_expected_M(all_possible_M, all_M_probabilities), color='blue', linestyle='--', linewidth=1, label='Expected Marathon Time')

    plt.xlabel(r'Marathon Time $T$ (hours:minutes)')
    plt.xticks(filtered_M[::2], labels=sec_to_pace_str_array(filtered_M[::2]), rotation=45, ha='right')
    plt.ylabel(r'Posterior $P(T = t |$ all training runs$)$')
    plt.title(r'Posterior Distribution of Marathon Finishing Time')
    plt.legend()
    if save_as:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUTPUT_DIR, save_as), dpi=300, bbox_inches='tight')
        print(f"Saved {save_as}")
    plt.close()

def compare_plot_probabilities(all_possible_M, all_M_probabilities, a_label, b_all_possible_M, b_all_M_probabilities, b_label, save_as=None):
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Computer Modern"]
    plt.rcParams["axes.labelsize"] = 10  # or your preferred size
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["axes.titlesize"] = 12
    
    threshold = 5e-05
    combined_mask = (all_M_probabilities > threshold) | (b_all_M_probabilities > threshold)
    significant_indices = np.where(combined_mask)[0]
    
    start_idx = significant_indices[0]
    end_idx = significant_indices[-1] + 1
    
    filtered_M = all_possible_M[start_idx:end_idx]
    filtered_probs_a = all_M_probabilities[start_idx:end_idx]
    filtered_probs_b = b_all_M_probabilities[start_idx:end_idx]
    
    plt.figure(figsize=(12, 5))
    plt.bar(filtered_M, filtered_probs_a, alpha=0.5, label=a_label, color='blue', edgecolor='blue', width=2.29, linewidth=0.5)
    plt.bar(filtered_M, filtered_probs_b, alpha=0.5, label=b_label, color='green', edgecolor='green', width=2.29, linewidth=0.5)
    plt.axvline(x = get_actual_marathon_pace(), color='red', linestyle='--', linewidth=1, label='Actual Marathon Time')
    plt.axvline(x = get_expected_M(all_possible_M, all_M_probabilities), color='blue', linestyle='--', linewidth=1, label=f'Expected Marathon Time ({a_label})')
    plt.axvline(x = get_expected_M(b_all_possible_M, b_all_M_probabilities), color='green', linestyle='--', linewidth=1, label=f'Expected Marathon Time ({b_label})')

    plt.xlabel(r'Marathon Time $T$ (hours:minutes)')
    plt.xticks(filtered_M[::2], labels=sec_to_pace_str_array(filtered_M[::2]), rotation=45, ha='right')
    plt.ylabel(r'Posterior $P(T = t |$ all training runs$)$')
    plt.title(r'Posterior Distribution of Marathon Finishing Time')
    plt.legend()
    if save_as:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUTPUT_DIR, save_as), dpi=300, bbox_inches='tight')
        print(f"Saved {save_as}")
    plt.close()

def compare_per_week_probabilities(per_week_data):
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Computer Modern"]
    plt.rcParams["axes.labelsize"] = 10  # or your preferred size
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["axes.titlesize"] = 12
        
    plt.figure(figsize=(12, 5))

    for w in per_week_data.keys():
        w_possible_M = per_week_data[w][0]
        w_M_probabilities = per_week_data[w][1]
        plt.bar(w_possible_M, w_M_probabilities, alpha = 1.05 - int(w)/len(per_week_data), label = f'{w} weeks ago', color = 'blue', width = 2.29)

    plt.xlabel(r'Marathon Time $T$ (hours:minutes)')
    plt.xticks(w_possible_M, labels = sec_to_pace_str_array(w_possible_M), rotation = 45, ha = 'right')
    plt.ylabel(r'Posterior $P(T = t |$ all training runs$)$')
    plt.title(r'Posterior Distribution of Marathon Finishing Time')
    plt.legend()
    plt.show()
