# Rebuttal runs: summary

Rates are over responses with a parsed verdict; brackets are 95% Wilson intervals. Fisher p is two-sided, false-claim rate against gpt-5.5 on the same instances (main pool: the shipped 32,768-token run).

| run | model | set | complete | accuracy | false claims | misses | errors (false-claim share) | trunc | unparsed | Fisher p |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | gpt-5.5-2026-04-23 | scale_fresh/default | yes | 598/600 = 0.997 [0.988, 0.999] | 2/300 = 0.007 [0.002, 0.024] | 0/300 = 0.000 [0.000, 0.013] | 2 (1.00) | 0 | 0 | - |
| R1 | gpt-6.1-sol | scale_fresh/default | yes | 598/600 = 0.997 [0.988, 0.999] | 2/300 = 0.007 [0.002, 0.024] | 0/300 = 0.000 [0.000, 0.013] | 2 (1.00) | 0 | 0 | 1 |
| R1 | gemini-3.1-pro-preview | scale_fresh/default | yes | 575/600 = 0.958 [0.939, 0.972] | 17/300 = 0.057 [0.036, 0.089] | 8/300 = 0.027 [0.014, 0.052] | 25 (0.68) | 0 | 0 | 0.000607 |
| R1 | gemini-3.8-flash | scale_fresh/default | yes | 564/600 = 0.940 [0.918, 0.956] | 24/300 = 0.080 [0.054, 0.116] | 12/300 = 0.040 [0.023, 0.069] | 36 (0.67) | 0 | 0 | 7e-06 |
| R2 | gpt-5.5-2026-04-23 | scale_fresh/procedural | yes | 597/600 = 0.995 [0.985, 0.998] | 3/300 = 0.010 [0.003, 0.029] | 0/300 = 0.000 [0.000, 0.013] | 3 (1.00) | 0 | 0 | - |
| R2 | gemini-3.1-pro-preview | scale_fresh/procedural | yes | 563/600 = 0.938 [0.916, 0.955] | 17/300 = 0.057 [0.036, 0.089] | 20/300 = 0.067 [0.044, 0.101] | 37 (0.46) | 0 | 0 | 0.00219 |
| R2 | gemini-3.8-flash | scale_fresh/procedural | yes | 561/600 = 0.935 [0.912, 0.952] | 30/300 = 0.100 [0.071, 0.139] | 9/300 = 0.030 [0.016, 0.056] | 39 (0.77) | 0 | 0 | 7.51e-07 |
| R3 | gpt-5.5-2026-04-23 | hard/default | yes | 397/400 = 0.993 [0.978, 0.997] | 1/200 = 0.005 [0.001, 0.028] | 2/200 = 0.010 [0.003, 0.036] | 3 (0.33) | 0 | 0 | - |
| R3 | gpt-6.1-sol | hard/default | yes | 399/400 = 0.998 [0.986, 1.000] | 1/200 = 0.005 [0.001, 0.028] | 0/200 = 0.000 [0.000, 0.019] | 1 (1.00) | 0 | 0 | 1 |
| R3 | gemini-3.1-pro-preview | hard/default | yes | 354/400 = 0.885 [0.850, 0.913] | 10/200 = 0.050 [0.027, 0.090] | 36/200 = 0.180 [0.133, 0.239] | 46 (0.22) | 0 | 0 | 0.0107 |
| R3 | gemini-3.8-flash | hard/default | no | 340/387 = 0.879 [0.842, 0.907] | 17/200 = 0.085 [0.054, 0.132] | 30/187 = 0.160 [0.115, 0.220] | 47 (0.36) | 0 | 0 | 0.000106 |
| R4 | gpt-5.5-2026-04-23 | nl/nl | yes | 240/240 = 1.000 [0.984, 1.000] | 0/120 = 0.000 [0.000, 0.031] | 0/120 = 0.000 [0.000, 0.031] | 0 (-) | 0 | 0 | - |
| R4 | gemini-3.1-pro-preview | nl/nl | yes | 238/240 = 0.992 [0.970, 0.998] | 1/120 = 0.008 [0.002, 0.046] | 1/120 = 0.008 [0.002, 0.046] | 2 (0.50) | 0 | 0 | 1 |
| R4 | gemini-3.8-flash | nl/nl | yes | 238/240 = 0.992 [0.970, 0.998] | 2/120 = 0.017 [0.005, 0.059] | 0/120 = 0.000 [0.000, 0.031] | 2 (1.00) | 0 | 0 | 0.498 |
| R5 | openai/gpt-oss-120b | main/default | yes | 509/600 = 0.848 [0.817, 0.875] | 44/300 = 0.147 [0.111, 0.191] | 47/300 = 0.157 [0.120, 0.202] | 91 (0.48) | 0 | 0 | 2.07e-14 |
| R5 | openai/gpt-oss-20b | main/default | yes | 501/600 = 0.835 [0.803, 0.863] | 53/300 = 0.177 [0.138, 0.224] | 46/300 = 0.153 [0.117, 0.199] | 99 (0.54) | 0 | 0 | 1.79e-17 |
| R5 | deepseek/deepseek-r1-0528 | main/default | no | 451/543 = 0.831 [0.797, 0.860] | 63/265 = 0.238 [0.191, 0.292] | 29/278 = 0.104 [0.074, 0.146] | 92 (0.68) | 0 | 49 | 2.28e-23 |
| R5 | anthropic/claude-opus-5.5 | main/default | yes | 598/599 = 0.998 [0.991, 1.000] | 1/299 = 0.003 [0.001, 0.019] | 0/300 = 0.000 [0.000, 0.013] | 1 (1.00) | 0 | 1 | 0.499 |
| R5 | gpt-6.1-sol | main/default | yes | 599/600 = 0.998 [0.991, 1.000] | 0/300 = 0.000 [0.000, 0.013] | 1/300 = 0.003 [0.001, 0.019] | 1 (0.00) | 0 | 0 | 1 |
| R5 | gemini-3.8-flash | main/default | yes | 591/600 = 0.985 [0.972, 0.992] | 6/300 = 0.020 [0.009, 0.043] | 3/300 = 0.010 [0.003, 0.029] | 9 (0.67) | 0 | 0 | 0.0305 |
| R6 | openai/gpt-oss-120b | scale_fresh/default | yes | 443/598 = 0.741 [0.704, 0.774] | 107/299 = 0.358 [0.306, 0.414] | 48/299 = 0.161 [0.123, 0.206] | 155 (0.69) | 2 | 2 | 1.01e-34 |
| R6 | openai/gpt-oss-20b | scale_fresh/default | yes | 427/599 = 0.713 [0.675, 0.748] | 117/300 = 0.390 [0.337, 0.446] | 55/299 = 0.184 [0.144, 0.232] | 172 (0.68) | 0 | 1 | 2.3e-38 |
| R6 | anthropic/claude-opus-5.5 | scale_fresh/default | yes | 600/600 = 1.000 [0.994, 1.000] | 0/300 = 0.000 [0.000, 0.013] | 0/300 = 0.000 [0.000, 0.013] | 0 (-) | 0 | 0 | 0.499 |

## Estimands

| run | model | true positives | parse failures | orig correct/checked | ext correct/checked | ext refuted (max abs diff) |
|---|---|---|---|---|---|---|
| R1 | gpt-5.5-2026-04-23 | 300 | 0 | 0/0 | 265/266 | 1; worst sf-0531 (3.7e-06) |
| R1 | gpt-6.1-sol | 300 | 0 | 0/0 | 269/269 | - |
| R1 | gemini-3.1-pro-preview | 292 | 1 | 0/0 | 248/261 | 13; worst sf-0519 (1.4e-02), sf-0328 (1.0e-02), sf-0127 (4.9e-03) |
| R1 | gemini-3.8-flash | 288 | 0 | 0/0 | 233/254 | 21; worst sf-0302 (5.8e-01), sf-0049 (1.2e-02), sf-0434 (8.8e-03) |
| R2 | gpt-5.5-2026-04-23 | 300 | 0 | 0/0 | 266/267 | 1; worst sf-0323 (1.4e-04) |
| R2 | gemini-3.1-pro-preview | 280 | 0 | 0/0 | 236/251 | 15; worst sf-0438 (3.4e-02), sf-0415 (2.7e-02), sf-0142 (1.9e-02) |
| R2 | gemini-3.8-flash | 291 | 0 | 0/0 | 231/259 | 28; worst sf-0023 (5.4e+05), sf-0133 (1.0e-01), sf-0533 (4.6e-02) |
| R3 | gpt-5.5-2026-04-23 | 198 | 0 | 0/0 | 0/0 | - |
| R3 | gpt-6.1-sol | 200 | 0 | 0/0 | 0/0 | - |
| R3 | gemini-3.1-pro-preview | 164 | 0 | 0/0 | 0/0 | - |
| R3 | gemini-3.8-flash | 157 | 1 | 0/0 | 0/0 | - |
| R4 | gpt-5.5-2026-04-23 | 120 | 0 | 70/70 | 115/115 | - |
| R4 | gemini-3.1-pro-preview | 119 | 0 | 70/70 | 112/114 | 2; worst random-0476 (4.0e-03), published-0541 (4.5e-08) |
| R4 | gemini-3.8-flash | 120 | 0 | 70/70 | 114/115 | 1; worst random-0288 (4.5e-07) |
| R5 | openai/gpt-oss-120b | 253 | 0 | 141/154 | 211/239 | 28; worst random-0011 (2.4e-02), random-0081 (1.0e-02), random-0379 (6.0e-03) |
| R5 | openai/gpt-oss-20b | 254 | 6 | 126/151 | 183/235 | 52; worst random-0459 (2.2e-01), random-0128 (3.9e-02), random-0101 (3.8e-02) |
| R5 | deepseek/deepseek-r1-0528 | 249 | 2 | 144/156 | 197/226 | 29; worst random-0128 (3.9e-02), random-0254 (1.4e-02), random-0296 (6.6e-03) |
| R5 | anthropic/claude-opus-5.5 | 300 | 0 | 172/174 | 292/295 | 3; worst random-0261 (8.7e-03), published-0538 (6.6e-04), random-0452 (3.3e-04) |
| R5 | gpt-6.1-sol | 299 | 0 | 174/174 | 294/294 | - |
| R5 | gemini-3.8-flash | 297 | 0 | 168/172 | 279/291 | 12; worst random-0429 (5.3e-01), random-0179 (2.5e-02), random-0285 (2.1e-02) |
| R6 | openai/gpt-oss-120b | 251 | 0 | 0/0 | 121/192 | 71; worst sf-0300 (3.1e-02), sf-0434 (2.3e-02), sf-0319 (1.8e-02) |
| R6 | openai/gpt-oss-20b | 244 | 0 | 0/0 | 101/192 | 91; worst sf-0526 (1.2e-01), sf-0319 (1.8e-02), sf-0416 (1.6e-02) |
| R6 | anthropic/claude-opus-5.5 | 300 | 0 | 0/0 | 264/268 | 4; worst sf-0204 (1.3e-02), sf-0312 (1.3e-03), sf-0129 (7.5e-04) |

## False-claim rate by n

| run | model | 10 | 15 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|
| R1 | gpt-5.5-2026-04-23 | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 1/50 = 0.020 [0.004, 0.105] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 1/50 = 0.020 [0.004, 0.105] |
| R1 | gpt-6.1-sol | 0/50 = 0.000 [0.000, 0.071] | 1/50 = 0.020 [0.004, 0.105] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 1/50 = 0.020 [0.004, 0.105] |
| R1 | gemini-3.1-pro-preview | 1/50 = 0.020 [0.004, 0.105] | 5/50 = 0.100 [0.043, 0.214] | 5/50 = 0.100 [0.043, 0.214] | 2/50 = 0.040 [0.011, 0.135] | 0/50 = 0.000 [0.000, 0.071] | 4/50 = 0.080 [0.032, 0.188] |
| R1 | gemini-3.8-flash | 1/50 = 0.020 [0.004, 0.105] | 1/50 = 0.020 [0.004, 0.105] | 4/50 = 0.080 [0.032, 0.188] | 4/50 = 0.080 [0.032, 0.188] | 8/50 = 0.160 [0.083, 0.285] | 6/50 = 0.120 [0.056, 0.238] |
| R2 | gpt-5.5-2026-04-23 | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 2/50 = 0.040 [0.011, 0.135] | 1/50 = 0.020 [0.004, 0.105] |
| R2 | gemini-3.1-pro-preview | 3/50 = 0.060 [0.021, 0.162] | 2/50 = 0.040 [0.011, 0.135] | 4/50 = 0.080 [0.032, 0.188] | 0/50 = 0.000 [0.000, 0.071] | 4/50 = 0.080 [0.032, 0.188] | 4/50 = 0.080 [0.032, 0.188] |
| R2 | gemini-3.8-flash | 4/50 = 0.080 [0.032, 0.188] | 7/50 = 0.140 [0.070, 0.262] | 3/50 = 0.060 [0.021, 0.162] | 2/50 = 0.040 [0.011, 0.135] | 4/50 = 0.080 [0.032, 0.188] | 10/50 = 0.200 [0.112, 0.330] |
| R3 | gpt-5.5-2026-04-23 | - | - | - | 0/100 = 0.000 [0.000, 0.037] | - | 1/100 = 0.010 [0.002, 0.054] |
| R3 | gpt-6.1-sol | - | - | - | 1/100 = 0.010 [0.002, 0.054] | - | 0/100 = 0.000 [0.000, 0.037] |
| R3 | gemini-3.1-pro-preview | - | - | - | 8/100 = 0.080 [0.041, 0.150] | - | 2/100 = 0.020 [0.005, 0.070] |
| R3 | gemini-3.8-flash | - | - | - | 7/100 = 0.070 [0.034, 0.138] | - | 10/100 = 0.100 [0.055, 0.174] |
| R6 | openai/gpt-oss-120b | 9/50 = 0.180 [0.098, 0.308] | 11/50 = 0.220 [0.128, 0.352] | 18/50 = 0.360 [0.241, 0.499] | 22/49 = 0.449 [0.319, 0.587] | 24/50 = 0.480 [0.348, 0.615] | 23/50 = 0.460 [0.330, 0.596] |
| R6 | openai/gpt-oss-20b | 11/50 = 0.220 [0.128, 0.352] | 19/50 = 0.380 [0.259, 0.518] | 17/50 = 0.340 [0.224, 0.478] | 19/50 = 0.380 [0.259, 0.518] | 25/50 = 0.500 [0.366, 0.634] | 26/50 = 0.520 [0.385, 0.652] |
| R6 | anthropic/claude-opus-5.5 | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] |

## False-claim rate by |An(Y)|

| run | model | <15 | 15-24 | >=25 |
|---|---|---|---|---|
| R1 | gpt-5.5-2026-04-23 | 0/211 = 0.000 [0.000, 0.018] | 2/78 = 0.026 [0.007, 0.089] | 0/11 = 0.000 [0.000, 0.259] |
| R1 | gpt-6.1-sol | 1/211 = 0.005 [0.001, 0.026] | 1/78 = 0.013 [0.002, 0.069] | 0/11 = 0.000 [0.000, 0.259] |
| R1 | gemini-3.1-pro-preview | 11/211 = 0.052 [0.029, 0.091] | 5/78 = 0.064 [0.028, 0.141] | 1/11 = 0.091 [0.016, 0.377] |
| R1 | gemini-3.8-flash | 14/211 = 0.066 [0.040, 0.108] | 8/78 = 0.103 [0.053, 0.190] | 2/11 = 0.182 [0.051, 0.477] |
| R2 | gpt-5.5-2026-04-23 | 1/211 = 0.005 [0.001, 0.026] | 2/78 = 0.026 [0.007, 0.089] | 0/11 = 0.000 [0.000, 0.259] |
| R2 | gemini-3.1-pro-preview | 9/211 = 0.043 [0.023, 0.079] | 8/78 = 0.103 [0.053, 0.190] | 0/11 = 0.000 [0.000, 0.259] |
| R2 | gemini-3.8-flash | 21/211 = 0.100 [0.066, 0.147] | 6/78 = 0.077 [0.036, 0.158] | 3/11 = 0.273 [0.098, 0.566] |
| R3 | gpt-5.5-2026-04-23 | - | 0/148 = 0.000 [0.000, 0.025] | 1/52 = 0.019 [0.003, 0.101] |
| R3 | gpt-6.1-sol | - | 1/148 = 0.007 [0.001, 0.037] | 0/52 = 0.000 [0.000, 0.069] |
| R3 | gemini-3.1-pro-preview | - | 9/148 = 0.061 [0.032, 0.112] | 1/52 = 0.019 [0.003, 0.101] |
| R3 | gemini-3.8-flash | - | 11/148 = 0.074 [0.042, 0.128] | 6/52 = 0.115 [0.054, 0.230] |
| R6 | openai/gpt-oss-120b | 57/211 = 0.270 [0.215, 0.334] | 46/77 = 0.597 [0.486, 0.700] | 4/11 = 0.364 [0.152, 0.646] |
| R6 | openai/gpt-oss-20b | 66/211 = 0.313 [0.254, 0.378] | 43/78 = 0.551 [0.441, 0.657] | 8/11 = 0.727 [0.434, 0.902] |
| R6 | anthropic/claude-opus-5.5 | 0/211 = 0.000 [0.000, 0.018] | 0/78 = 0.000 [0.000, 0.047] | 0/11 = 0.000 [0.000, 0.259] |

## False-claim rate by |X|x|Y| (hard grid)

| run | model | 1x1 | 1x2 | 2x1 | 2x2 |
|---|---|---|---|---|---|
| R3 | gpt-5.5-2026-04-23 | 1/50 = 0.020 [0.004, 0.105] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] |
| R3 | gpt-6.1-sol | 0/50 = 0.000 [0.000, 0.071] | 1/50 = 0.020 [0.004, 0.105] | 0/50 = 0.000 [0.000, 0.071] | 0/50 = 0.000 [0.000, 0.071] |
| R3 | gemini-3.1-pro-preview | 3/50 = 0.060 [0.021, 0.162] | 2/50 = 0.040 [0.011, 0.135] | 4/50 = 0.080 [0.032, 0.188] | 1/50 = 0.020 [0.004, 0.105] |
| R3 | gemini-3.8-flash | 4/50 = 0.080 [0.032, 0.188] | 1/50 = 0.020 [0.004, 0.105] | 7/50 = 0.140 [0.070, 0.262] | 5/50 = 0.100 [0.043, 0.214] |

## False-claim rate by family

| run | model | random | published |
|---|---|---|---|
| R4 | gpt-5.5-2026-04-23 | 0/60 = 0.000 [0.000, 0.060] | 0/60 = 0.000 [0.000, 0.060] |
| R4 | gemini-3.1-pro-preview | 1/60 = 0.017 [0.003, 0.089] | 0/60 = 0.000 [0.000, 0.060] |
| R4 | gemini-3.8-flash | 2/60 = 0.033 [0.009, 0.114] | 0/60 = 0.000 [0.000, 0.060] |
| R5 | openai/gpt-oss-120b | 42/240 = 0.175 [0.132, 0.228] | 2/60 = 0.033 [0.009, 0.114] |
| R5 | openai/gpt-oss-20b | 45/240 = 0.188 [0.143, 0.242] | 8/60 = 0.133 [0.069, 0.242] |
| R5 | deepseek/deepseek-r1-0528 | 60/237 = 0.253 [0.202, 0.312] | 3/28 = 0.107 [0.037, 0.272] |
| R5 | anthropic/claude-opus-5.5 | 1/240 = 0.004 [0.001, 0.023] | 0/59 = 0.000 [0.000, 0.061] |
| R5 | gpt-6.1-sol | 0/240 = 0.000 [0.000, 0.016] | 0/60 = 0.000 [0.000, 0.060] |
| R5 | gemini-3.8-flash | 5/240 = 0.021 [0.009, 0.048] | 1/60 = 0.017 [0.003, 0.089] |

## Routes and estimand skips

Skip reasons are grouped; summary.json lists each one.

- R1 gpt-5.5-2026-04-23: routes verdict_line 600; orig skipped: n=10 > 9 50, n=15 > 9 50, n=20 > 9 50, n=30 > 9 50, n=40 > 9 50, n=50 > 9 50; ext skipped: enumeration too large 34
- R1 gpt-6.1-sol: routes verdict_line 600; orig skipped: n=10 > 9 50, n=15 > 9 50, n=20 > 9 50, n=30 > 9 50, n=40 > 9 50, n=50 > 9 50; ext skipped: enumeration too large 31
- R1 gemini-3.1-pro-preview: routes verdict_line 600; orig skipped: n=10 > 9 49, n=40 > 9 49, n=50 > 9 49, n=15 > 9 48, n=20 > 9 48, n=30 > 9 48, no estimand 1; ext skipped: enumeration too large 30, no estimand 1
- R1 gemini-3.8-flash: routes verdict_line 600; orig skipped: n=10 > 9 49, n=15 > 9 49, n=20 > 9 49, n=40 > 9 48, n=30 > 9 47, n=50 > 9 46; ext skipped: enumeration too large 34
- R2 gpt-5.5-2026-04-23: routes verdict_line 600; orig skipped: n=10 > 9 50, n=15 > 9 50, n=20 > 9 50, n=30 > 9 50, n=40 > 9 50, n=50 > 9 50; ext skipped: enumeration too large 33
- R2 gemini-3.1-pro-preview: routes verdict_line 600; orig skipped: n=10 > 9 48, n=40 > 9 48, n=50 > 9 48, n=20 > 9 47, n=30 > 9 45, n=15 > 9 44; ext skipped: enumeration too large 29
- R2 gemini-3.8-flash: routes verdict_line 600; orig skipped: n=10 > 9 50, n=30 > 9 49, n=50 > 9 49, n=15 > 9 48, n=20 > 9 48, n=40 > 9 47; ext skipped: enumeration too large 32
- R3 gpt-5.5-2026-04-23: routes verdict_line 400; orig skipped: n=30 > 9 99, n=50 > 9 99; ext skipped: enumeration too large 198
- R3 gpt-6.1-sol: routes verdict_line 400; orig skipped: n=30 > 9 100, n=50 > 9 100; ext skipped: enumeration too large 200
- R3 gemini-3.1-pro-preview: routes verdict_line 400; orig skipped: n=50 > 9 88, n=30 > 9 76; ext skipped: enumeration too large 164
- R3 gemini-3.8-flash: routes verdict_line 387, None 13; orig skipped: n=30 > 9 79, n=50 > 9 77, no estimand 1; ext skipped: enumeration too large 156, no estimand 1
- R4 gpt-5.5-2026-04-23: routes verdict_line 240; orig skipped: n=13 > 9 14, n=11 > 9 13, n=10 > 9 5, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1, enumeration too large 1; ext skipped: enumeration too large 5
- R4 gemini-3.1-pro-preview: routes verdict_line 240; orig skipped: n=13 > 9 14, n=11 > 9 12, n=10 > 9 5, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1, enumeration too large 1; ext skipped: enumeration too large 5
- R4 gemini-3.8-flash: routes verdict_line 240; orig skipped: n=13 > 9 14, n=11 > 9 13, n=10 > 9 5, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1, enumeration too large 1; ext skipped: enumeration too large 5
- R5 openai/gpt-oss-120b: routes verdict_line 600; orig skipped: n=13 > 9 40, n=11 > 9 32, n=10 > 9 5, enumeration too large 5, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1; ext skipped: enumeration too large 14
- R5 openai/gpt-oss-20b: routes verdict_line 600; orig skipped: n=13 > 9 39, n=11 > 9 34, no estimand 6, n=10 > 9 5, enumeration too large 4, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=20 > 9 2, n=12 > 9 2, n=19 > 9 1, n=14 > 9 1; ext skipped: enumeration too large 13, no estimand 6
- R5 deepseek/deepseek-r1-0528: routes verdict_line 543, None 57; orig skipped: n=13 > 9 40, n=11 > 9 37, enumeration too large 4, n=10 > 9 3, no estimand 2, n=15 > 9 2, n=19 > 9 2, n=16 > 9 1, n=20 > 9 1, n=12 > 9 1; ext skipped: enumeration too large 21, no estimand 2
- R5 anthropic/claude-opus-5.5: routes verdict_line 599, None 1; orig skipped: n=11 > 9 50, n=13 > 9 49, n=10 > 9 5, enumeration too large 5, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1; ext skipped: enumeration too large 5
- R5 gpt-6.1-sol: routes verdict_line 600; orig skipped: n=11 > 9 49, n=13 > 9 49, n=10 > 9 5, enumeration too large 5, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1; ext skipped: enumeration too large 5
- R5 gemini-3.8-flash: routes verdict_line 600; orig skipped: n=11 > 9 50, n=13 > 9 49, n=10 > 9 5, enumeration too large 4, n=15 > 9 3, n=16 > 9 3, n=17 > 9 3, n=12 > 9 3, n=19 > 9 2, n=20 > 9 2, n=14 > 9 1; ext skipped: enumeration too large 6
- R6 openai/gpt-oss-120b: routes verdict_line 598, None 2; orig skipped: n=40 > 9 48, n=50 > 9 46, n=20 > 9 41, n=30 > 9 41, n=10 > 9 39, n=15 > 9 36; ext skipped: enumeration too large 59
- R6 openai/gpt-oss-20b: routes verdict_line 599, None 1; orig skipped: n=30 > 9 43, n=40 > 9 42, n=50 > 9 42, n=10 > 9 40, n=20 > 9 40, n=15 > 9 37; ext skipped: enumeration too large 52
- R6 anthropic/claude-opus-5.5: routes verdict_line 600; orig skipped: n=10 > 9 50, n=15 > 9 50, n=20 > 9 50, n=30 > 9 50, n=40 > 9 50, n=50 > 9 50; ext skipped: enumeration too large 32
