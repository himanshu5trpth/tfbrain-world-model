# Real machines, same test windows for everybody

Mean error over 5 seeds. In brackets: in how many seeds our equation is better.

## seen situation

| Machine | Training data | Equation | Neural version | Transformer | LSTM | GRU |
|---|---|---|---|---|---|---|
| fan | as it is | 0.113 | 0.081 (1 of 5) | 0.195 (5 of 5) | 0.184 (5 of 5) | 0.246 (5 of 5) |
| fan | no gap | 0.097 | 0.086 (0 of 5) | 0.237 (5 of 5) | 0.201 (5 of 5) | 0.283 (5 of 5) |
| fan | state visible | 0.085 | 0.066 (0 of 5) | 0.152 (5 of 5) | 0.176 (5 of 5) | 0.201 (5 of 5) |
| emps | as it is | 0.031 | 0.024 (1 of 5) | 0.107 (5 of 5) | 0.065 (5 of 5) | 0.137 (5 of 5) |
| emps | no gap | 0.027 | 0.026 (2 of 5) | 0.101 (5 of 5) | 0.062 (5 of 5) | 0.132 (5 of 5) |
| emps | state visible | 0.027 | 0.020 (0 of 5) | 0.010 (0 of 5) | 0.010 (0 of 5) | 0.011 (0 of 5) |
| silverbox | as it is | 0.039 | 0.039 (3 of 5) | 0.087 (5 of 5) | 0.016 (0 of 5) | 0.015 (0 of 5) |
| silverbox | no gap | 0.047 | 0.058 (5 of 5) | 0.079 (5 of 5) | 0.019 (0 of 5) | 0.019 (0 of 5) |
| silverbox | state visible | 0.073 | 0.039 (0 of 5) | 0.018 (0 of 5) | 0.020 (0 of 5) | 0.019 (0 of 5) |

## new situation

| Machine | Training data | Equation | Neural version | Transformer | LSTM | GRU |
|---|---|---|---|---|---|---|
| fan | as it is | 0.681 | 0.628 (0 of 5) | 0.665 (3 of 5) | 0.729 (4 of 5) | 0.790 (5 of 5) |
| fan | no gap | 0.084 | 0.078 (1 of 5) | 0.211 (5 of 5) | 0.190 (5 of 5) | 0.268 (5 of 5) |
| fan | state visible | 0.450 | 0.464 (3 of 5) | 0.201 (0 of 5) | 0.379 (1 of 5) | 0.293 (0 of 5) |
| emps | as it is | 0.107 | 0.059 (0 of 5) | 0.171 (5 of 5) | 0.076 (0 of 5) | 0.156 (5 of 5) |
| emps | no gap | 0.038 | 0.032 (0 of 5) | 0.112 (5 of 5) | 0.062 (5 of 5) | 0.131 (5 of 5) |
| emps | state visible | 0.130 | 0.054 (0 of 5) | 0.025 (0 of 5) | 0.022 (0 of 5) | 0.021 (0 of 5) |
| silverbox | as it is | 0.073 | 0.133 (5 of 5) | 0.161 (5 of 5) | 0.057 (0 of 5) | 0.047 (0 of 5) |
| silverbox | no gap | 0.101 | 0.195 (5 of 5) | 0.169 (5 of 5) | 0.077 (0 of 5) | 0.066 (0 of 5) |
| silverbox | state visible | 0.112 | 0.129 (4 of 5) | 0.065 (0 of 5) | 0.052 (0 of 5) | 0.042 (0 of 5) |
