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

# - Creating Afferent Population - #
a = ts.affpop_hand(region='D2d')

# - Creating Noise Regions that are Incrementally Further from Target Population - #
noise_regions = {
    '10mm off D2d': [10, -0.5],
    '15mm off D2d': [15, -0.75],
    '20mm off D2d': [20, -1],
    'D2m': [26.43641435, -1.357563374]
}

# -  Threshold Estimation Algorithms - #
thresholds = {}
threshold_search_trials = 2
spike_count_threshold = 20

def count_spikes(response):
        return sum(len(sp) for sp in response.spikes) # Helper function designed to count the number of spikes during stimulation. Responses are stored as an array, so this looks at the total number of spikes across the total length of the repsonse array

# - Helper Function that conducts a binary search algorithm to detect the baseline thresholds for both sinusoidal noise and for Gaussian white noise - #
def find_threshold(make_stim, n_trials, spike_criterion,
                   min_amp=1e-7, max_amp=1.0, rel_tol=0.01):

    def mean_spikes(amp):
            return np.mean([count_spikes(a.response(make_stim(amp)))
                            for _ in range(n_trials)])

    if mean_spikes(max_amp) < spike_criterion:
        raise ValueError(f"Criterion not reached even at max_amp={max_amp}")

    while (max_amp / min_amp) > (1 + rel_tol):
        middle = np.sqrt(min_amp * max_amp)   # geometric midpoint
        if mean_spikes(middle) >= spike_criterion:
            max_amp = middle
        else:
            min_amp = middle
    return max_amp

# - Stimulus detection thresholds - #
print("Calculating Biological Population Thresholds...")
for frequency in stimulus_frequencies:
    thresholds[frequency] = find_threshold(
        make_stim=lambda amp, f=frequency: ts.stim_sine(
            freq=f, amp=amp, pin_radius=stimulus_radius,
            len=trial_duration, ramp_len=ramp_duration),
        n_trials=threshold_search_trials,
        spike_criterion=spike_count_threshold,
        max_amp=1.0,
    )
    print(f" {frequency:3d} Hz Threshold: {thresholds[frequency]:.6f} mm")

# - Detections for each Noise Region - #
noise_base = {}
for nr, loc in noise_regions.items():
    noise_base[nr] = find_threshold(
        make_stim=lambda amp, loc=loc: ts.stim_noise(
            amp=amp, freq=band_pass, loc=loc, pin_radius=stimulus_radius,
            len=trial_duration, ramp_len=ramp_duration),
        n_trials=threshold_search_trials,
        spike_criterion=spike_count_threshold)
    print(f" Region {nr} | Noise Baseline: {noise_base[nr]: .6f} mm")

# - Creating keys so that important results can be stored for future analysis - #
accuracy_results = {}
d_prime_results = {}
optimal_noise = {}
best_accuracy = {}
trial_spikes_sn = {}
trial_spikes_n = {}
dprime_ci_upper = {}
dprime_ci_lower = {}


# Yes-No experimental paradigm. An observer undergoes either the signal + noise condition, where noise is superimposed onto a subthreshold signal, or a noise condition (no signal) - #
# False alarm if signal detection (set by spike count threshold) occurs in noise condition, hit if this occurs in the signal + noise condition #
print("\nStarting Population-Coded Simulation...\n")
for frequency in stimulus_frequencies:
    for nr, loc in noise_regions.items():
        sig_amp = thresholds[frequency] * sig_ratios
        target_threshold = spike_count_threshold
        optimal_noise[frequency, nr] = None 
        best_accuracy[frequency, nr] = 0
        # Stimulus is generated outside of loop to avoid extra computational cost - amplitude set to below what would pass threshold
        stim_sig = ts.stim_sine(amp = sig_amp, freq = frequency, 
                                pin_radius = stimulus_radius, 
                                len = trial_duration, ramp_len = ramp_duration, location = [0, 0]
                                ) 
        for mult in noise_multipliers:
            noise_amp = noise_base[nr] * mult
            hits = 0
            false_alarms = 0

            trial_spikes_sn[frequency, nr, mult] = []
            trial_spikes_n[frequency, nr, mult] = []

            for trial in range(n_trials):
                # Building noise stimulus for the signal + noise trial
                if noise_amp > 0:
                    noise_stim_sn = ts.stim_noise(amp = noise_amp, freq= band_pass, 
                                                pin_radius = stimulus_radius, 
                                                len = trial_duration, ramp_len = ramp_duration
                                                )
                    noise_trace_sn = noise_stim_sn.trace.reshape(1, -1)
                else:
                    noise_trace_sn = np.zeros(int(trial_duration * sample_rate))
                
                # - Signal + Noise Trial (Hits) - #
                comb_trace = np.vstack((stim_sig.trace.reshape(1, -1), noise_trace_sn))
                comb_loc = np.vstack(([0, 0], loc))

                comb_stim = ts.Stimulus(
                                    trace=comb_trace,
                                    location=comb_loc,
                                    pin_radius=stimulus_radius,
                                    fs=sample_rate
                                )
                
                spikes_sn = count_spikes(a.response(comb_stim))
                trial_spikes_sn[frequency, nr, mult].append(spikes_sn)
                if spikes_sn >= target_threshold:
                    hits += 1

                if noise_amp > 0:
                    noise_stim_n = ts.stim_noise(amp = noise_amp, freq = band_pass, 
                                                pin_radius = stimulus_radius, 
                                                len = trial_duration, ramp_len = ramp_duration, location = loc)
                    noise_trace_n = noise_stim_n.trace.reshape(1, -1)
                else:
                    noise_trace_n = np.zeros(int(trial_duration * sample_rate))

                # - Noise Only Trial (False Alarms) - #
                blank_stim = ts.Stimulus(trace = noise_trace_n, location = loc, 
                                        pin_radius = stimulus_radius, fs = sample_rate)
                spikes_n = count_spikes(a.response(blank_stim))
                trial_spikes_n[frequency, nr, mult].append(spikes_n)
                if spikes_n >= target_threshold:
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
            se_z_hit = se_hit / stats.norm.pdf(z_hit)
            se_z_fa = se_fa / stats.norm.pdf(z_fa)
            se_dprime = np.sqrt(se_z_hit**2 + se_z_fa**2)
            dprime_ci_lower[frequency, nr, mult] = d_prime - 1.96 * se_dprime
            dprime_ci_upper[frequency, nr, mult] = d_prime + 1.96 * se_dprime
            # Calculating the highest chance of detection as well as what noise multiplier is applied
            if p_correct > best_accuracy[frequency, nr]:
                best_accuracy[nr, frequency] = p_correct
                optimal_noise[nr, frequency] = mult
            # Storing accuracy and d' results for statistical analysis
            accuracy_results[frequency, nr, mult] = p_correct
            d_prime_results[frequency, nr, mult] = d_prime

            print(f"{mult:<4} mult | {frequency:3d} Hz | Noise Region: {nr} HR: {hit_rate:.2f} | FAR: {fa_rate:.2f} | d': {d_prime:.2f} | Acc: {p_correct:.1f}%")

print("Simulation Complete!")
