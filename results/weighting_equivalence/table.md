Accuracy (%) of four supervised weightings inside ONE identical pipeline (sublinear tf x w, L2, LinearSVC),
and the percentage of test documents on which each gives the same prediction as the signed log-odds.

| corpus   |   signed |     abs |   deltaidf |   nb_ratio |   agree_abs |   agree_delta |   agree_nb |
|:---------|---------:|--------:|-----------:|-----------:|------------:|--------------:|-----------:|
| WELFake  |  97.601  | 97.601  |    97.601  |    97.6329 |         100 |           100 |      99.86 |
| MegaFake |  91.4583 | 91.4583 |    91.4583 |    91.3125 |         100 |           100 |      99.44 |
| ISOT     |  99.7571 | 99.7571 |    99.7571 |    99.7571 |         100 |           100 |     100    |
| Kaggle   |  98.0184 | 98.0184 |    98.0184 |    98.115  |         100 |           100 |      99.37 |
| LIAR     |  59.4986 | 59.4986 |    59.4986 |    59.1069 |         100 |           100 |      98.82 |
