| Model | Pipeline (vectoriser -> transform -> learner), non-default settings only |
|---|---|
| TFIDF_LinearSVM | TfidfVectorizer(max_features=40000, min_df=3, ngram_range=(1, 2), sublinear_tf=True) -> LinearSVC() |
| NBSVM | CountVectorizer(max_features=60000, min_df=3, ngram_range=(1, 2)) -> _NBSVMWeights() -> LinearSVC() |
| DeltaTFIDF | CountVectorizer(max_features=60000, min_df=3, ngram_range=(1, 2)) -> _DeltaIDFWeights() -> LinearSVC() |
| TFIDF_LogReg | TfidfVectorizer(max_features=40000, min_df=3, ngram_range=(1, 2), sublinear_tf=True) -> LogisticRegression(C=4, max_iter=1000) |
| TFIDF_ComplementNB | TfidfVectorizer(max_features=40000, min_df=3, ngram_range=(1, 2), sublinear_tf=True) -> ComplementNB() |
| TFIDF_PassiveAggressive | TfidfVectorizer(max_features=40000, min_df=3, ngram_range=(1, 2), sublinear_tf=True) -> PassiveAggressiveClassifier(max_iter=50, random_state=0) |
| TFIDF_RandomForest | TfidfVectorizer(max_features=20000, min_df=3, ngram_range=(1, 2), sublinear_tf=True) -> RandomForestClassifier(n_estimators=80, random_state=0) -> DecisionTreeClassifier() |
| VotingEnsemble_Verma | TfidfVectorizer(max_features=40000, min_df=3, ngram_range=(1, 2), sublinear_tf=True) -> TruncatedSVD(n_components=100, random_state=0) -> Normalizer() -> _Shift() -> VotingClassifier(flatten_transform=True, voting=hard, weights=None) -> LinearSVC() -> DecisionTreeClassifier(max_depth=30, random_state=0) -> MultinomialNB() -> BaggingClassifier(n_estimators=15, random_state=0) -> AdaBoostClassifier(n_estimators=40, random_state=0) -> KNeighborsClassifier(n_neighbors=7) |
| CAFE view sgd_char | HashingVectorizer(analyzer=char_wb, ngram=(3,5) [(3,4) if n_train>30k], n_features=2^18 [2^17], first 1200 [800] chars, alternate_sign=False)() -> SGDClassifier(alpha=1e-05, loss=log_loss, max_iter=25, random_state=0) |
| CAFE view hgb_style | StylometricFeatures(), 25 dense features() -> HistGradientBoostingClassifier(max_iter=300, random_state=0) |
| CAFE view svm_logodds | CountVectorizer(ngram=(1,2), min_df=3, max_features=60000) -> sublinear tf x |log-odds| (alpha=1, training folds only) -> L2() -> CalibratedClassifierCV(cv=3) -> LinearSVC() |
| CAFE view cnb_word | TfidfVectorizer(ngram=(1,2), min_df=3, max_features=60000, sublinear_tf=True)() -> ComplementNB() |
| CAFE meta-learner | LogisticRegression(max_iter=1000, inputs=4 out-of-fold probabilities (StratifiedKFold K=3, shuffle, seed 42)) |

Common protocol: documents truncated to the first 3000 characters; stratified 80/20 split (train_test_split, random_state=seed); word TF-IDF = ngram (1,2), min_df=3, max_features=40000 (random forest: 20000), sublinear_tf; voting ensemble = TF-IDF(40000) -> TruncatedSVD(100) -> Normalizer -> shift to positive -> hard vote; no class weighting; no tuning on the test set.

Environment: python 3.14.2, sklearn 1.9.0, numpy 2.5.0, scipy 1.18.0, pandas 3.0.3