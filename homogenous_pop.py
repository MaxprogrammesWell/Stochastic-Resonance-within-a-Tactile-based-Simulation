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

# - Allowing for afferent populations of each class, based on what afferents are within TouchSim, to be created.
b = {}
aff_class = ['SA1', 'RA', 'PC']
for afc in aff_class:
    b[afc] = ts.affpop_hand(region='D2d', affclass = afc)

# -  Threshold Estimation Algorithms - #
thresholds = {}
threshold_search_trials = 10
spike_count_threshold = 20

def count_spikes(response):
        return sum(len(sp) for sp in response.spikes) # Helper function designed to count the number of spikes during stimulation. Responses are stored as an array, so this looks at the total number of spikes across the total length of the repsonse array

# - Helper Function that conducts a binary search algorithm to detect the baseline thresholds for both sinusoidal noise and for Gaussian white noise - #
def find_threshold(make_stim, n_trials, spike_criterion,
                   min_amp=1e-7, max_amp=1.0, rel_tol=0.01):
    """Bisection search for the amplitude at which
    mean spike count first reaches spike_criterion."""

    def mean_spikes(amp):
            return np.mean([count_spikes(b[afc].response(make_stim(amp)))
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
for afc in aff_class:
    for frequency in stimulus_frequencies:
        thresholds[afc, frequency] = find_threshold(
            make_stim=lambda amp, f=frequency: ts.stim_sine(
                freq=f, amp=amp, pin_radius=stimulus_radius,
                len=trial_duration, ramp_len=ramp_duration),
            n_trials=threshold_search_trials,
            spike_criterion=spike_count_threshold,
            max_amp=1.0,
        )
        print(f" {afc:<4} afferent class, {frequency:3d} Hz Threshold: {thresholds[afc, frequency]:.6f} mm")

noise_base = {}
print("\nCalculating Noise Baseline")
for afc in aff_class:
    noise_base[afc] = find_threshold(
        make_stim=lambda amp: ts.stim_noise(
            amp=amp, freq=band_pass, pin_radius=stimulus_radius,
            len=trial_duration, ramp_len=ramp_duration),
        n_trials=threshold_search_trials,
        spike_criterion=spike_count_threshold,
        max_amp=1.0,
    )
    print(f"  {afc: <4} afferent class, Noise Baseline: {noise_base[afc]:.6f} mm")

# - Creating keys so that important results can be stored for future analysis - #
accuracy_results = {}
d_prime_results = {}
optimal_noise = {}
best_accuracy = {}

# Yes-No experimental paradigm. An observer undergoes either the signal + noise condition, where noise is superimposed onto a subthreshold signal, or a noise condition (no signal) - #
# False alarm if signal detection (set by spike count threshold) occurs in noise condition, hit if this occurs in the signal + noise condition #
print("\nStarting Population-Coded Simulation...\n")
for afc in aff_class:
    for frequency in stimulus_frequencies:
        sig_amp = thresholds[afc, frequency] * sig_ratios
        target_threshold = spike_count_threshold
        optimal_noise[afc, frequency] = None 
        best_accuracy[afc, frequency] = 0

        # Stimulus created each time to mimic real-life conditions
        stim_sig = ts.stim_sine(amp = sig_amp, freq = frequency, 
                                pin_radius = stimulus_radius, 
                                len = trial_duration, ramp_len = ramp_duration
                                ) 
        for mult in noise_multipliers:
            noise_amp = noise_base[afc] * mult
            hits = 0
            false_alarms = 0
            for trial in range(n_trials):
                # Building noise stimulus for the signal + noise trial
                if noise_amp > 0:
                    noise_stim_sn = ts.stim_noise(amp = noise_amp, freq= band_pass, 
                                                pin_radius = stimulus_radius, 
                                                len = trial_duration, ramp_len = ramp_duration
                                                )
                    noise_trace_sn = noise_stim_sn.trace # Extracting the amplitude values over the course of the trial duration to allow noise to be applied to stimulus
                else:
                    noise_trace_sn = np.zeros(int(trial_duration * sample_rate))
                
                # - Signal + Noise Trial (Hits) - #
                comb_stim = ts.Stimulus(trace = stim_sig.trace + noise_trace_sn, 
                                        location = stim_sig.location, 
                                        pin_radius = stimulus_radius, fs = sample_rate
                                        )
                if count_spikes(b[afc].response(comb_stim)) >= target_threshold:
                    hits += 1

                if noise_amp > 0:
                    noise_stim_n = ts.stim_noise(amp = noise_amp, freq = band_pass, 
                                                pin_radius = stimulus_radius, 
                                                len = trial_duration, ramp_len = ramp_duration)
                    noise_trace_n = noise_stim_n.trace
                else:
                    noise_trace_n = np.zeros(int(trial_duration * sample_rate))

                # - Noise Only Trial (False Alarms) - #
                blank_stim = ts.Stimulus(trace = noise_trace_n, location = stim_sig.location, 
                                        pin_radius = stimulus_radius, fs = sample_rate)
                if count_spikes(b[afc].response(blank_stim)) >= target_threshold:
                    false_alarms += 1
            
            # Calculating hit rates and false alarm rates in order to calculate detection accuracy - Hautus correction applied
            hit_rate = (hits + 0.5) / (n_trials + 1)
            fa_rate = (false_alarms + 0.5) / (n_trials + 1)
            # Z values are calculated to find d'
            z_hit = stats.norm.ppf(hit_rate)
            z_fa = stats.norm.ppf(fa_rate)
            d_prime = z_hit - z_fa
            # Pecentage of correct decisions
            p_correct = ((hit_rate + (1.0 - fa_rate)) / 2.0) * 100
            # Calculating Confidence Intervals
            se_hit = np.sqrt(hit_rate * (1 - hit_rate) / n_trials)
            se_fa = np.sqrt(fa_rate * (1 - fa_rate) / n_trials)
            se_p = 0.5 * np.sqrt(se_hit**2 + se_fa**2) * 100
            ci_lower = max(0, p_correct - 1.96 * se_p)
            ci_upper = min(100, p_correct + 1.96 * se_p)
            # Calculating the highest chance of detection as well as what noise multiplier is applied
            if p_correct > best_accuracy[afc, frequency]:
                best_accuracy[afc, frequency] = p_correct
                optimal_noise[afc, frequency] = mult
            # Storing accuracy and d' results for statistical analysis
            accuracy_results[(afc, frequency, mult)] = p_correct
            d_prime_results[(afc, frequency, mult)] = d_prime

            print(f"{afc:<4} | {mult:<4} mult | {frequency:3d} Hz | HR: {hit_rate:.2f} | FAR: {fa_rate:.2f} | d': {d_prime:.2f} | Acc: {p_correct:.1f}% | CI Upper: {ci_upper:.1f} | CI Lower: {ci_lower:.1f}")

print("Simulation Complete!")
