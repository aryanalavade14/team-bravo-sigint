# Acoustic CNN Test Error Analysis

- Test samples: 824
- Frozen threshold: 0.0700
- Misclassifications: 7

## Misclassified clips

| file                                 | group               |   actual_label |   predicted_label |   rotor_probability | error_type     |
|:-------------------------------------|:--------------------|---------------:|------------------:|--------------------:|:---------------|
| audio/background/background_0463.wav | background_block_09 |              0 |                 1 |           0.94015   | FALSE_POSITIVE |
| audio/background/background_0685.wav | background_block_13 |              0 |                 1 |           0.200526  | FALSE_POSITIVE |
| audio/background/background_0464.wav | background_block_09 |              0 |                 1 |           0.185728  | FALSE_POSITIVE |
| audio/background/background_0687.wav | background_block_13 |              0 |                 1 |           0.12143   | FALSE_POSITIVE |
| audio/background/background_0219.wav | background_block_04 |              0 |                 1 |           0.110031  | FALSE_POSITIVE |
| audio/drone/drone_0259.wav           | drone_interval_04   |              1 |                 0 |           0.0615661 | FALSE_NEGATIVE |
| audio/drone/drone_0261.wav           | drone_interval_04   |              1 |                 0 |           0.0400884 | FALSE_NEGATIVE |

## Feature comparison

| error_type     |   ('rms', 'mean') |   ('rms', 'median') |   ('rms', 'std') |   ('peak_amplitude', 'mean') |   ('peak_amplitude', 'median') |   ('peak_amplitude', 'std') |   ('crest_factor', 'mean') |   ('crest_factor', 'median') |   ('crest_factor', 'std') |   ('zero_crossing_rate', 'mean') |   ('zero_crossing_rate', 'median') |   ('zero_crossing_rate', 'std') |   ('spectral_centroid_hz', 'mean') |   ('spectral_centroid_hz', 'median') |   ('spectral_centroid_hz', 'std') |   ('spectral_bandwidth_hz', 'mean') |   ('spectral_bandwidth_hz', 'median') |   ('spectral_bandwidth_hz', 'std') |   ('spectral_rolloff_hz', 'mean') |   ('spectral_rolloff_hz', 'median') |   ('spectral_rolloff_hz', 'std') |   ('spectral_flatness', 'mean') |   ('spectral_flatness', 'median') |   ('spectral_flatness', 'std') |   ('low_frequency_energy_ratio', 'mean') |   ('low_frequency_energy_ratio', 'median') |   ('low_frequency_energy_ratio', 'std') |
|:---------------|------------------:|--------------------:|-----------------:|-----------------------------:|-------------------------------:|----------------------------:|---------------------------:|-----------------------------:|--------------------------:|---------------------------------:|-----------------------------------:|--------------------------------:|-----------------------------------:|-------------------------------------:|----------------------------------:|------------------------------------:|--------------------------------------:|-----------------------------------:|----------------------------------:|------------------------------------:|---------------------------------:|--------------------------------:|----------------------------------:|-------------------------------:|-----------------------------------------:|-------------------------------------------:|----------------------------------------:|
| CORRECT        |        0.0137717  |          0.00648714 |      0.0142981   |                    0.0751803 |                      0.0267944 |                  0.148061   |                    4.47757 |                      3.81468 |                  3.54545  |                        0.0218362 |                          0.0166127 |                      0.0215858  |                            870.351 |                              846.537 |                           407.596 |                             1743.47 |                               1843.17 |                           332.534  |                          1537.37  |                            1199.25  |                         1186.79  |                     0.000997189 |                       0.000535065 |                    0.0016417   |                                 0.974838 |                                   0.997846 |                               0.0747287 |
| FALSE_NEGATIVE |        0.00931136 |          0.00931136 |      0.000525055 |                    0.0326538 |                      0.0326538 |                  0.00340951 |                    3.50212 |                      3.50212 |                  0.168687 |                        0.0210516 |                          0.0210516 |                      0.00834918 |                            747.992 |                              747.992 |                           136.323 |                             1498.39 |                               1498.39 |                            15.6709 |                          1395.74  |                            1395.74  |                          646.771 |                     0.000355572 |                       0.000355572 |                    0.000107678 |                                 0.98172  |                                   0.98172  |                               0.0168254 |
| FALSE_POSITIVE |        0.0589576  |          0.0504119  |      0.0529274   |                    0.371716  |                      0.216217  |                  0.357842   |                    8.58765 |                      6.73875 |                  7.97406  |                        0.0124822 |                          0.0109641 |                      0.0083109  |                            556.341 |                              675.228 |                           330.461 |                             1266.18 |                               1285.41 |                           405.542  |                           951.131 |                             595.589 |                          923.321 |                     0.000322098 |                       0.000346336 |                    0.00028673  |                                 0.960312 |                                   0.999844 |                               0.0814536 |

## Error distribution by group

| error_type     | group               |   error_count |
|:---------------|:--------------------|--------------:|
| FALSE_NEGATIVE | drone_interval_04   |             2 |
| FALSE_POSITIVE | background_block_04 |             1 |
| FALSE_POSITIVE | background_block_09 |             2 |
| FALSE_POSITIVE | background_block_13 |             2 |

Note: Acoustic features are descriptive statistics. They do not establish the physical source of a sound. Differences between correctly classified and misclassified samples are observational, not causal.