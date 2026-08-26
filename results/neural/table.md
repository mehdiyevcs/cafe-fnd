| corpus              | model                |     acc |   macro_f1 |   train_s | hw                         |   p_vs_cafe |
|:--------------------|:---------------------|--------:|-----------:|----------:|:---------------------------|------------:|
| welfake_recon       | CAFE-FND             |  98.313 |     98.303 |     141.9 | CPU (Apple M4 Pro, 1 core) |     nan     |
| welfake_recon       | distilbert           |  99.68  |     99.678 |     384.1 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon       | bert                 |  99.52  |     99.517 |     704.4 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon       | roberta              |  99.904 |     99.903 |     702.9 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon       | deberta              |  99.832 |     99.831 |    1994.7 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon       | bilstm_att           |  99.328 |     99.324 |      33.2 | cuda                       |       0     |
| welfake_recon       | roberta+deberta ens. |  99.968 |     99.968 |    2697.6 | NVIDIA A100-SXM4-40GB      |       0     |
| megafake            | CAFE-FND             |  92.521 |     92.52  |      57.3 | CPU (Apple M4 Pro, 1 core) |     nan     |
| megafake            | distilbert           |  93.417 |     93.415 |     145.5 | NVIDIA A100-SXM4-40GB      |       0.019 |
| megafake            | bert                 |  93.042 |     93.041 |     267.2 | NVIDIA A100-SXM4-40GB      |       0.211 |
| megafake            | roberta              |  94.562 |     94.562 |     267   | NVIDIA A100-SXM4-40GB      |       0     |
| megafake            | deberta              |  94.188 |     94.187 |     761.6 | NVIDIA A100-SXM4-40GB      |       0     |
| megafake            | bilstm_att           |  90.104 |     90.101 |      12.8 | cuda                       |       0     |
| megafake            | roberta+deberta ens. |  94.854 |     94.854 |    1028.6 | NVIDIA A100-SXM4-40GB      |       0     |
| isot                | CAFE-FND             |  99.885 |     99.884 |     108.5 | CPU (Apple M4 Pro, 1 core) |     nan     |
| isot                | distilbert           | 100     |    100     |     238.6 | NVIDIA A100-SXM4-40GB      |       0.004 |
| isot                | bert                 |  99.987 |     99.987 |     436.7 | NVIDIA A100-SXM4-40GB      |       0.021 |
| isot                | roberta              | 100     |    100     |     437.7 | NVIDIA A100-SXM4-40GB      |       0.004 |
| isot                | deberta              | 100     |    100     |    1244.9 | NVIDIA A100-SXM4-40GB      |       0.004 |
| isot                | bilstm_att           |  99.885 |     99.884 |      20.9 | cuda                       |       1     |
| isot                | roberta+deberta ens. | 100     |    100     |    1682.6 | NVIDIA A100-SXM4-40GB      |       0.004 |
| kaggle              | CAFE-FND             |  98.598 |     98.598 |      53   | CPU (Apple M4 Pro, 1 core) |     nan     |
| kaggle              | distilbert           |  99.952 |     99.952 |     127.6 | NVIDIA A100-SXM4-40GB      |       0     |
| kaggle              | bert                 |  99.952 |     99.952 |     230.9 | NVIDIA A100-SXM4-40GB      |       0     |
| kaggle              | roberta              |  99.952 |     99.952 |     232.8 | NVIDIA A100-SXM4-40GB      |       0     |
| kaggle              | deberta              |  99.976 |     99.976 |     659.5 | NVIDIA A100-SXM4-40GB      |       0     |
| kaggle              | bilstm_att           |  99.71  |     99.71  |      11   | cuda                       |       0     |
| kaggle              | roberta+deberta ens. | 100     |    100     |     892.3 | NVIDIA A100-SXM4-40GB      |       0     |
| liar                | CAFE-FND             |  62.789 |     61.274 |       8   | CPU (Apple M4 Pro, 1 core) |     nan     |
| liar                | distilbert           |  63.611 |     62.312 |      76.3 | NVIDIA A100-SXM4-40GB      |       0.441 |
| liar                | bert                 |  63.494 |     61.683 |     139.7 | NVIDIA A100-SXM4-40GB      |       0.504 |
| liar                | roberta              |  64.865 |     63.819 |     139.9 | NVIDIA A100-SXM4-40GB      |       0.034 |
| liar                | deberta              |  66.353 |     65     |     399.3 | NVIDIA A100-SXM4-40GB      |       0.001 |
| liar                | bilstm_att           |  60.635 |     58.317 |       7   | cuda                       |       0.021 |
| liar                | roberta+deberta ens. |  66.706 |     65.339 |     539.2 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon_clean | CAFE-FND             |  97.393 |     97.377 |     277.4 | CPU (Apple M4 Pro, 1 core) |     nan     |
| welfake_recon_clean | distilbert           |  99.48  |     99.477 |     381.1 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon_clean | roberta              |  99.912 |     99.911 |     703.2 | NVIDIA A100-SXM4-40GB      |       0     |
| welfake_recon_clean | bilstm_att           |  97.073 |     97.04  |      32.9 | cuda                       |       0.083 |
| isot_clean          | CAFE-FND             |  99.489 |     99.485 |     158.1 | CPU (Apple M4 Pro, 1 core) |     nan     |
| isot_clean          | distilbert           |  99.949 |     99.948 |     235.7 | NVIDIA A100-SXM4-40GB      |       0     |
| isot_clean          | roberta              | 100     |    100     |     437.4 | NVIDIA A100-SXM4-40GB      |       0     |
| isot_clean          | bilstm_att           |  99.322 |     99.317 |      20.6 | cuda                       |       0.142 |
| kaggle_clean        | CAFE-FND             |  97.704 |     97.704 |      64.3 | CPU (Apple M4 Pro, 1 core) |     nan     |
| kaggle_clean        | distilbert           |  99.638 |     99.637 |     125   | NVIDIA A100-SXM4-40GB      |       0     |
| kaggle_clean        | roberta              |  99.855 |     99.855 |     231.7 | NVIDIA A100-SXM4-40GB      |       0     |
| kaggle_clean        | bilstm_att           |  99.396 |     99.396 |      11.3 | cuda                       |       0     |