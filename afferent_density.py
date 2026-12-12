# - Importing the relevant modules - #
import touchsim as ts
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import pandas as pd

# - Seeding noise for higher reproducability across trials - #
np.random.seed(42)

# - Parameters for Simulation. Parameters are set by a collaborator's experiement on human participants - #
n_trials = 10
noise_multipliers = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]
sig_ratios = 0.7
stimulus_frequencies = [30, 80, 130, 180, 230, 250]
band_pass = [0.1, 500]
stimulus_radius = 4 
trial_duration = 0.5
ramp_duration = 0.2
sample_rate = 5000

# - Creating afferent populations of varying densities. These values are based on the experent afferent density loss from young adult to older adult (x) - #
afferent_densities = [1, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]
a = {}
for afd in afferent_densities:
    a[afd] = ts.affpop_hand(region='D2d', density_multiplier = afd)

# -  Threshold Estimation Algorithms - #
thresholds = {}
threshold_search_trials = 10
spike_count_threshold = 20

def count_spikes(response):
        return sum(len(sp) for sp in response.spikes) # Helper function designed to count the number of spikes during stimulation. Responses are stored as an array, so this looks at the total number of spikes across the total length of the repsonse array

threshold_search_trials = 100
spike_count_threshold = 20

# - Helper Function that conducts a binary search algorithm to detect the baseline thresholds for both sinusoidal noise and for Gaussian white noise - #
def find_threshold(make_stim, n_trials, spike_criterion,
                   min_amp=1e-7, max_amp=1.0, rel_tol=0.01):
    """Bisection search for the amplitude at which
    mean spike count first reaches spike_criterion."""

    def mean_spikes(amp):
        return np.mean([count_spikes(a[afd].response(make_stim(amp)))
                        for _ in range(n_trials)])

    if mean_spikes(max_amp) < spike_criterion:
        raise ValueError(f"Criterion not reached even at max_amp={max_amp}")

    while (max_amp / min_amp) > (1 + rel_tol):
        middle = np.sqrt(min_amp * max_amp)   # geometric midpoint
        if mean_spikes(middle) >= spike_criterion:
            max_amp = middle
        else:
            min_amp = middle
    return max_amp # Absolute threshold

# - Stimulus detection thresholds - #
print("Calculating Biological Population Thresholds...")
for afd in afferent_densities:
    for frequency in stimulus_frequencies:
        thresholds[afd, frequency] = find_threshold(
            make_stim=lambda amp, f=frequency: ts.stim_sine(
                freq=f, amp=amp, pin_radius=stimulus_radius,
                len=trial_duration, ramp_len=ramp_duration),
            n_trials=threshold_search_trials,
            spike_criterion=spike_count_threshold,
            max_amp=1.0,
        )
        print(f" Afferent Density: {afd}x , {frequency:3d} Hz Threshold: {thresholds[afd, frequency]:.6f} mm")

noise_base = {}
print("\nCalculating Noise Baseline")
for afd in afferent_densities:
    noise_base[afd] = find_threshold(
        make_stim=lambda amp: ts.stim_noise(
            amp=amp, freq=band_pass, pin_radius=stimulus_radius,
            len=trial_duration, ramp_len=ramp_duration),
        n_trials=threshold_search_trials,
        spike_criterion=spike_count_threshold,
        max_amp=1,
    )
    print(f" {afd}x Afferent Density | Noise Baseline: {noise_base[afd]:.6f} mm")

# - Creating keys so that important results can be stored for future analysis - #
accuracy_results = {}
d_prime_results = {}
optimal_noise = {}
best_accuracy = {}
spike_sn_results = {}
spike_n_results = {}
dprime_peak = {}
dprime_ci_upper = {}
dprime_ci_lower = {}
dprime_sem = {} 
pc_ci_lower = {}
pc_ci_upper = {}
dprime_peak_se = {}


# Yes-No experimental paradigm. An observer undergoes either the signal + noise condition, where noise is superimposed onto a subthreshold signal, or a noise condition (no signal) - #
# False alarm if signal detection (set by spike count threshold) occurs in noise condition, hit if this occurs in the signal + noise condition #
print("\nStarting Population-Coded Simulation...\n" + "="*50)
for afd in afferent_densities:
    for frequency in stimulus_frequencies:
        sig_amp = thresholds[afd, frequency] * sig_ratios
        target_threshold = spike_count_threshold
        optimal_noise[afd, frequency] = None
        best_accuracy[afd, frequency] = 0
        dprime_peak[afd,frequency] = -100
        dprime_sum = []

        # Stimulus created each time to mimic real-life conditions
        stim_sig = ts.stim_sine(amp = sig_amp, freq = frequency, 
                                pin_radius = stimulus_radius, 
                                len = trial_duration, ramp_len = ramp_duration
                                ) 

        for mult in noise_multipliers:
            noise_amp = noise_base[afd] * mult
            hits = 0
            false_alarms = 0
            trial_spikes_n = []
            trial_spikes_sn = []
            
            for trial in range(n_trials):
                if noise_amp > 0:
                    noise_stim_sn = ts.stim_noise(amp = noise_amp, freq= band_pass, 
                                                pin_radius = stimulus_radius, 
                                                len = trial_duration, ramp_len = ramp_duration
                                                )
                    noise_trace_sn = noise_stim_sn.trace
                else:
                    noise_trace_sn = np.zeros(int(trial_duration * sample_rate)) 
                
                comb_stim = ts.Stimulus(trace = stim_sig.trace + noise_trace_sn, 
                                        location = stim_sig.location, 
                                        pin_radius = stimulus_radius, fs = sample_rate
                                        )
                spikes_sn = count_spikes(a[afd].response(comb_stim))
                if spikes_sn >= target_threshold:
                    hits += 1
                trial_spikes_sn.append(spikes_sn)

                if noise_amp > 0:
                    noise_stim_n = ts.stim_noise(amp = noise_amp, freq = band_pass, 
                                                pin_radius = stimulus_radius, 
                                                len = trial_duration, ramp_len = ramp_duration)
                    noise_trace_n = noise_stim_n.trace
                else:
                    noise_trace_n = np.zeros(int(trial_duration * sample_rate))

                blank_stim = ts.Stimulus(trace = noise_trace_n, location = stim_sig.location, 
                                        pin_radius = stimulus_radius, fs = sample_rate)
                spikes_n = count_spikes(a[afd].response(blank_stim))
                if spikes_n >= target_threshold:
                    false_alarms += 1
                trial_spikes_n.append(spikes_n)

            # - Calculating and storing data for future analysis - #
            spike_sn_results[afd,frequency, mult] = np.mean(trial_spikes_sn)
            spike_n_results[afd, frequency, mult] = np.mean(trial_spikes_n)
            hit_rate = (hits + 0.5) / (n_trials + 1)
            fa_rate = (false_alarms + 0.5) / (n_trials + 1)
            p_correct = ((hit_rate + (1.0 - fa_rate)) / 2.0) * 100
            z_hit = stats.norm.ppf(hit_rate)
            z_fa = stats.norm.ppf(fa_rate)
            d_prime = z_hit - z_fa
            se_hit = np.sqrt(hit_rate * (1 - hit_rate) / n_trials)
            se_fa = np.sqrt(fa_rate * (1 - fa_rate) / n_trials)    
            se_p = 0.5 * np.sqrt(se_hit**2 + se_fa**2) * 100
            pc_ci_lower[afd, frequency, mult] = max(0, p_correct - 1.96 * se_p)
            pc_ci_upper[afd, frequency, mult] = min(100, p_correct + 1.96 * se_p)
            se_z_hit = se_hit / stats.norm.pdf(z_hit)
            se_z_fa = se_fa / stats.norm.pdf(z_fa)
            se_dprime = np.sqrt(se_z_hit**2 + se_z_fa**2)
            dprime_ci_lower[afd, frequency, mult] = d_prime - 1.96 * se_dprime
            dprime_ci_upper[afd, frequency, mult] = d_prime + 1.96 * se_dprime
            if p_correct > best_accuracy[afd, frequency]:
                best_accuracy[afd, frequency] = p_correct
                optimal_noise[afd, frequency] = mult
            if d_prime > dprime_peak[afd, frequency]:
                dprime_peak[afd, frequency] = d_prime
                dprime_peak_se[afd, frequency] = se_dprime
            accuracy_results[(afd, frequency, mult)] = p_correct
            d_prime_results[(afd, frequency, mult)] = d_prime

            dprime_sum.append(d_prime)
            print(f"{afd}x Afferent Density | {mult:<4} mult | {frequency:3d} Hz | HR: {hit_rate:.2f} | FAR: {fa_rate:.2f} | d': {d_prime:.2f} | Acc: {p_correct:.1f}%")
