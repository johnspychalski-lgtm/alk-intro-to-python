# <div style="text-align: center"> Group project: Tuning & neural networks for our gift shop 🧠🛒 → on the class website 🌐

### <span style="color:red"> CLASS: w03 &nbsp;&nbsp; GROUP NUMBER: 4 &nbsp;&nbsp; CARD: 4 (nn_forecast) &nbsp;&nbsp; MEMBERS: Jan Spychalski, Lena Starnawska, Zuzanna Skirska </span>

**Before you start:** save a copy of this notebook as `w03_groupN_project.ipynb` (N = your group number). Keep it in today's folder
(next to `ml_base.py` and the folders `data/` and `groups_9_10/`).
## 🎯 The mission
The board of our gift shop has read about **neural networks** and asks two questions: *are they better than last week's models?* and
*can we make every model better by tuning its settings?* Six cards, one page each, on our **class website** - in the new section
*Classes 9+10*.

Like last week: **one class** that inherits from `Analysis` (in `ml_base.py`), works like scikit-learn (**create → `fit()` → use**),
and **one Streamlit page** that imports it. **Your presentation is your page.**
New on the page: `@st.cache_resource` (Part 3) - your model is trained **once**, not on every click.

### ⏱️ Timeline (55 min + presentations)
| Time | Step |
|---|---|
| 0-5 min | Read your card, split the roles (everybody codes! one *web person*, one *test person*) |
| 5-15 | **Step 1-3 - Spec**: the module with the class line, the method signatures + docstrings, and your tests - *before* any body |
| 15-32 | **Build**: AI writes bodies, tests decide. **Step 4**: answer your card's business question |
| 32-45 | **Step 5 - Your page**: fill in the template, test it with `preview()` |
| 45-50 | **Step 6 - Publish**: send your 2 files to GitHub (pull request) - into the folder **`groups_9_10/`** |
| 50-55 | Rehearse: everybody clicks through the page once and can explain `fit()` |
| then | 🎲 **Random group, random presenter - from the live website**: 3 min + 1 question about your code |
## ✅ Definition of done = how you are graded (0-2 points each, max 10)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| **Works** | doesn't run | runs, but wrong/unchecked numbers | runs on the real data and the numbers make sense (you checked one by hand!) |
| **Tested & safe** | no tests | some asserts | ≥ 2 asserts per method **+** bad input raises a clear error (`ValueError`, or `RuntimeError` before `fit()`) |
| **Reusable** | code only in the notebook | `.py` module, weak docstrings | `.py` module with a class and docstrings good enough that another group could use it with `help()` |
| **Explained** | presenter can't explain | explains *what*, not *how* | presenter explains any line I point at + honest AI log + **one reason the number might not be real** |
| **Published** 🌐 | no page | page only on your laptop, or it crashes online | **live on the class website**: the 3 sections, at least **one widget that calls your class**, no error, first names only |

**Submission (today, 23:59, Blackboard):** `w03_groupN_project.ipynb` **+** `w03_groupN_<module>.py` **+** `w03_groupN_page.py` - one upload per group,
all full names in the notebook (on the **website**: first names only - it is public).
---
# ⚙️ Setup (run it, don't change it)
%load_ext autoreload
%autoreload 2

import sys
sys.path.insert(0, "groups_9_10")       # today's modules live in the folder groups_9_10/ - exactly like on the website

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # "the network stopped before it settled" - a warning, not an error

from ml_base import (load_digits_table, load_customers, load_titanic, load_daily, load_cars, titanic_split, time_split,
                     weekday_dummies, show_digit, PIXELS, WEEKDAYS, Analysis, expect_error, preview, stop_preview)

digits = load_digits_table()      # Cards 1, 6: one row per handwritten digit
customers = load_customers()      # Card 2:     one row per customer
titanic = load_titanic()          # Card 3:     one row per passenger
daily = load_daily()              # Card 4:     one row per day with sales
cars = load_cars()                # Card 5:     one row per car
print("digits", digits.shape, "| customers", customers.shape, "| titanic", titanic.shape,
      "| daily", daily.shape, "| cars", cars.shape)
### 📖 The five tables

| Table | One row = | Target | Important columns |
|---|---|---|---|
| **`digits`** (1,797) | one handwritten digit, 8 × 8 pixels | `digit` (0-9) | `p0` … `p63` = the pixels row by row, **0 (white) … 16 (black)**; the list of names: `PIXELS`. One row as a picture: `show_digit(digits.loc[i, PIXELS])` |
| **`customers`** (3,306) | a customer who bought Dec 2010 - Aug 2011 | `returned` (1 = bought again Sep - Dec 2011) | `orders`, `revenue`, `recency_days`, `tenure_days`, `products` - long tails → `np.log1p` |
| **`titanic`** (891) | a passenger | `survived` | `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked` · **`titanic_split(titanic)`** → `X_train, X_test, y_train, y_test` with 8 numeric columns, ages filled (Part 1) |
| **`daily`** (305) | a day with sales | `revenue` (GBP) | `weekday`, `day_number` (trend), `temp_mean`, `rain_mm`, ... · `time_split(daily)` → train (to Sep 2011), test (Oct - Dec) · `weekday_dummies()` |
| **`cars`** (201) | a car from 1985 | `price` (USD) | `horsepower` (2 missing), `engine-size`, `curb-weight`, `city-mpg`, `width` - already cleaned (`"?"` → NaN) |

### 🧬 Your class inherits from `Analysis` (the same as last week)
| You get | What it does |
|---|---|
| `MyClass(data)` | checks `data` is a DataFrame (`TypeError`) with the `required_columns` (`ValueError`), stores a **copy** in `self.data`, sets `self.results_ = None` |
| `self.check_fitted()` | raises `RuntimeError` if `fit()` hasn't been called - call it at the start of every method except `fit()` |
| `print(obj)` | `MyClass(305 rows, fitted)` |

All cards have **extra arguments** → write your own `__init__` and call `super().__init__(data)` **first**.

### ⚠️ Three things from Parts 1-2 you will need
- `MLPClassifier(hidden_layer_sizes=(64,), ...)` / `MLPRegressor(hidden_layer_sizes=(32,), ...)` - always write **`hidden_layer_sizes=`**
  (in new scikit-learn the first positional argument of `MLPRegressor` is something else!).
- Networks want **small inputs**: pixels `/ 16`, other columns `StandardScaler` (inside a `make_pipeline`).
- Choose settings on **training / validation** data (or cross-validation) - the **test** part is opened once.
help(Analysis)
---
# 🃏 The cards
Class names, method names and arguments are **requirements**. Your file names: **`groups_9_10/w03_groupN_<module>.py`** and
**`groups_9_10/w03_groupN_page.py`** (e.g. group 2 → `groups_9_10/w03_group2_svm_tuner.py` + `groups_9_10/w03_group2_page.py`).
The website finds your page by this name.
## Card 1 - `digit_reader` - can a network read handwritten order numbers? ✍️
Works on `digits`. Our shop gets order forms by post; every order number has **6 digits**.

| Method | Does / returns |
|---|---|
| `DigitReader(digits, hidden=(64,), alpha=0.0001)` | `required_columns = ["digit"]`; `hidden` must be a **tuple** of positive ints (e.g. `(64,)`, `(32, 16)`), otherwise `ValueError` |
| `.fit()` | `X` = the `PIXELS` columns, `y` = `digit`; `train_test_split(..., test_size=0.25, random_state=0, stratify=y)`; keep the test part in `self.X_test_` (pixels 0-16) and `self.y_test_`; `MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=500, random_state=0)` trained on the pixels **/ 16**; `self.results_` = **dict** `{"accuracy", "baseline_accuracy", "n_train", "n_test"}` (test part; baseline = `DummyClassifier`); returns `self` |
| `.predict(image)` | the digit (**int**) for ONE image - an 8×8 array or 64 values, 0-16; not 64 values or outside 0-16 → `ValueError` (Task 4!) |
| `.probabilities(image)` | **Series**, index 0-9: the probability of each digit (3 decimals) |
| `.confusion()` | **DataFrame** 10×10 on the test images: rows `real 0` … `real 9`, columns `read 0` … `read 9` |

**Business question:** How often will a whole **6-digit** order number be read right? Which digits get confused? How much does a bigger or
smaller network change it? What happens on **dirty scans** (add noise: `np.clip(image + rng.normal(0, 4, 64), 0, 16)`)?
**Your page must have:** accuracy next to the baseline · a test-image slider (+ noise slider) → the image, what the network reads, the probabilities.

*Useful:* `from sklearn.neural_network import MLPClassifier`; `from sklearn.dummy import DummyClassifier`;
`pd.DataFrame(values.reshape(1, 64) / 16, columns=PIXELS)` = one image as a one-row table with the training column names;
`from sklearn.metrics import confusion_matrix`; on a page: `st.pyplot(show_digit(image).figure)`, `st.bar_chart(series)`
## Card 2 - `svm_tuner` - can tuning make last week's return model better? 🎛️
Works on `customers`. Target: `returned`. Last week's logistic regression reached ~68% (baseline 59%). Does a **tuned SVM** do better?

| Method | Does / returns |
|---|---|
| `ReturnTuner(customers, features=("orders", "revenue", "recency_days", "tenure_days", "products"), C_values=(0.1, 1, 10, 100), gamma_values=(0.01, 0.1, 1, 10))` | `required_columns = ["returned"]`; a feature that is not a column → `ValueError` |
| `.fit()` | `X = np.log1p(features)`; `train_test_split(..., test_size=0.25, random_state=0)`; `GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": ..., "svc__gamma": ...}, cv=5)` on the **training** part (keep it in `self.search_`); `self.results_` = **DataFrame** of the mean CV accuracies, index `C`, columns `gamma` (3 decimals); returns `self` |
| `.best()` | **dict** `{"C", "gamma", "cv_accuracy", "test_accuracy", "logistic_accuracy", "baseline_accuracy"}` - the winner's test accuracy (the test part used **once**), next to a scaled `LogisticRegression` and the baseline on the same test part |
| `.accuracy(C, gamma)` | the CV accuracy of one setting; a setting that is not in the grid → `ValueError` |

**Business question:** How much did tuning buy compared with the logistic regression - and is that more than the noise? Which settings overfit?
**Your page must have:** the tuned SVM next to the logistic regression and the baseline · the grid table · two selectors (C, gamma) → CV accuracy.
⏱️ `fit()` takes ~10 s (80 SVMs) - fine in the notebook, **the cache on the page is a must**.

*Useful:* `pd.DataFrame(search.cv_results_).pivot_table(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")`;
`search.best_params_`, `search.best_score_`, `search.score(X_test, y_test)`; `st.select_slider(label, options, value)`
## Card 3 - `early_stop` - how long should a neural network learn? ⏱️
Works on `titanic`. A network learns epoch by epoch. Too short = it hasn't learned; too long = it **memorises** the training passengers.

| Method | Does / returns |
|---|---|
| `TrainingCurve(titanic, hidden=(256, 256), epochs=300)` | `required_columns = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]`; `epochs` not an int ≥ 1 → `ValueError` |
| `.fit()` | `titanic_split(self.data)` → rest + **test**; the rest split again `train_test_split(..., test_size=0.25, random_state=0)` → train + **validation**; `StandardScaler` fitted on train; `MLPClassifier(hidden_layer_sizes=hidden, random_state=0)`; for every epoch: `net.partial_fit(X_train, y_train, classes=[0, 1])` (= one more epoch), then record train and validation accuracy (and the test accuracy in a separate `self.test_scores_` - **not** used for choosing); `self.results_` = **DataFrame** index `epoch` (1, 2, …), columns `train_accuracy`, `val_accuracy` (3 decimals); returns `self` |
| `.best_epoch()` | the (first) epoch with the highest validation accuracy (int) |
| `.report()` | **dict** `{"best_epoch", "val_accuracy", "test_at_best", "test_at_end", "train_at_end"}` |
| `.plot()` | train + validation accuracy per epoch, dashed line at the best epoch; returns the `Axes` |

**Business question:** After how many epochs should we stop? What happens to train and validation accuracy after that? Does the **test** part
agree with the validation part - and why might it not (how many passengers are in the validation part)? Try a small network `hidden=(16,)`.
**Your page must have:** the learning curve · best epoch + test accuracy there · a slider "stop after N epochs" → train / validation accuracy and the gap.

*Useful:* `net.partial_fit(...)` continues training where it stopped (`fit` would start again); `self.results_.plot(ax=ax)`;
`ax.axvline(x, linestyle="--")`; `idxmax()`; scikit-learn can stop by itself: `MLPClassifier(early_stopping=True)`
## Card 4 - `nn_forecast` - does a neural network forecast sales better? 📈
Works on `daily`: `train, test = time_split(daily)` (train = Dec 2010 - Sep 2011, test = Oct - Dec 2011). Last week's best linear model: MAE £12,554.

| Method | Does / returns |
|---|---|
| `NetForecaster(train, extra=("day_number",), hidden=(32,), scale_target=True, seed=0)` | `required_columns = ["revenue", "weekday"]`; an `extra` column that is not in the table → `ValueError` |
| `.fit()` | `X` = `weekday_dummies(self.data)` + the `extra` columns; the network = `make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=hidden, max_iter=5000, random_state=seed))`; if `scale_target`: wrap it in `TransformedTargetRegressor(regressor=..., transformer=StandardScaler())` (revenue ~30,000 → mean 0, std 1); also fit a `LinearRegression` on the same `X`; `self.results_` = **dict** `{"train_mae_net", "train_mae_linear"}` (whole GBP); returns `self` |
| `.predict(days)` | **NumPy array**: the network's forecast for a table of days (`weekday` + the `extra` columns) - also for **one** day |
| `.score(test)` | **dict** `{"net", "linear", "baseline"}`: test MAE in whole GBP (baseline = the training mean) |
| `.seed_spread(test, seeds=range(5))` | **Series** index seed: the network's test MAE for each random seed (same data, same settings) |

**Business question:** Is the network better than the linear regression - with `extra=()`, `("day_number",)`, `("day_number", "temp_mean", "rain_mm")`?
What happens with `scale_target=False` - and why? How much does the result move with the **seed** alone?
**Your page must have:** the three MAEs · feature selector + "scale" checkbox · the seed spread · a one-day input → forecast.

*Useful:* `from sklearn.neural_network import MLPRegressor`; `from sklearn.compose import TransformedTargetRegressor`;
`pd.concat([weekday_dummies(df), df[self.extra]], axis=1)`; MAE = `np.mean(np.abs(actual - predicted))`
## Card 5 - `model_arena` - which model prices cars best - fairly compared? 🏁
Works on `cars`. Four models, the **same** folds, one honest table.

| Method | Does / returns |
|---|---|
| `ModelArena(cars, features=("horsepower", "engine-size", "curb-weight", "city-mpg", "width"), folds=5)` | `required_columns = ["price"]`; an unknown feature → `ValueError`; `folds` not an int ≥ 2 → `ValueError` |
| `.fit()` | drop cars with missing features/price; `KFold(folds, shuffle=True, random_state=0)`; `cross_val_score(model, X, y, cv=folds, scoring="neg_mean_absolute_error")` (minus → MAE) for: `"baseline"` `DummyRegressor()`, `"linear"` `LinearRegression()`, `"knn"` `make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))`, `"neural_net"` `TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=0)), transformer=StandardScaler())`; `self.results_` = **DataFrame** index model, columns `mean_mae`, `std_mae` (whole USD), **best first**; returns `self` |
| `.winner()` | the name of the model with the lowest mean MAE |
| `.clear_winner()` | `True` if the second model's mean MAE is higher than the winner's by **more than the winner's std** |
| `.predict(model_name, **car)` | the price (whole USD) of ONE car from that model, trained on all cars; unknown model or a missing feature → `ValueError` |
| `.plot()` | bars of `mean_mae` with `std_mae` as error bars; returns the `Axes` |

**Business question:** Which model should the board use? Is the win **clear**, or within the noise of the folds? Try 3 and 10 folds.
What happens to the neural network **without** `TransformedTargetRegressor` (prices in the thousands)?
**Your page must have:** the results table + plot · winner + "clear?" · car sliders + model selector → price.

*Useful:* `from sklearn.model_selection import KFold, cross_val_score`; `from sklearn.neighbors import KNeighborsRegressor`;
`from sklearn.dummy import DummyRegressor`; `pd.DataFrame([car])[self.features]` = one car as a one-row table; `ax.bar(x, y, yerr=std, capsize=6)`
## Card 6 - `data_hunger` - more data or a bigger network? 📚
Works on `digits`. Collecting handwriting samples costs money. Would a **bigger network** do the same job?

| Method | Does / returns |
|---|---|
| `DataHunger(digits, sizes=(25, 50, 100, 200, 400, 800, 1347), hidden=(64,))` | `required_columns = ["digit"]`; a size < 10 or > 1347 (the training part) → `ValueError` |
| `.fit()` | pixels **/ 16**; `train_test_split(..., test_size=0.25, random_state=0, stratify=y)`; for every size `n`: `MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=0)` trained on the **first n** training images, tested on **all** test images; `self.results_` = **DataFrame** index `n_train`, columns `train_accuracy`, `test_accuracy` (3 decimals); returns `self` |
| `.images_needed(target=0.95)` | the smallest `n_train` with test accuracy ≥ target, or `None` |
| `.bigger_network(n_train, hidden=(256, 256))` | the test accuracy of a **bigger** network trained on the first `n_train` images; `n_train` outside 10 … 1347 → `ValueError` |
| `.plot()` | the learning curve: train and test accuracy over `n_train` (log x axis); returns the `Axes` |

**Business question:** How many handwriting samples do we need for 90% / 95%? With 100 images: does a 4× bigger network help as much as more data?
Why is the **train** accuracy useless here?
**Your page must have:** the learning curve · images needed · a size selector → our network vs the bigger network.

*Useful:* `self.X_train_[:n]` = the first n rows; `self.results_.plot(ax=ax, marker="o", logx=True)`; on the page cache `bigger_network`
with `@st.cache_data` (it trains a network on every call)
---
# 🛠️ Work area

## Step 1 - Spec: your module (class, signatures, docstrings)
Change the file name in the first line (`groups_9_10/w03_groupN_<module>.py`), write the class line, `required_columns`, `__init__` and all
method signatures + docstrings, bodies `...`. Run the cell to save the file. Then (Step 3) your tests. **Only then** the bodies - with
Copilot - and re-run this cell after every change.
%%writefile groups_9_10/w03_group4_nn_forecast.py
"""Group 4 (w03) - nn_forecast: forecasts the gift shop's daily revenue with a small neural network
and compares it with a linear regression and with a baseline (the training mean).

Authors: Jan, Lena, Zuzanna
"""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_base import Analysis, WEEKDAYS, weekday_dummies


def mae(actual, predicted):
    """Mean absolute error in whole GBP: on average, how far is the forecast from the real revenue?"""
    return int(round(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)))))


class NetForecaster(Analysis):
    """Forecasts daily revenue (GBP) from the weekday (+ extra columns) with a neural network.

    Usage:
        train, test = time_split(load_daily())
        model = NetForecaster(train, extra=("day_number",)).fit()
        model.results_              # {"train_mae_net": ..., "train_mae_linear": ...}   (TRAINING days)
        model.score(test)           # {"net": ..., "linear": ..., "baseline": ...}      (test MAE, GBP)
        model.predict(test)         # NumPy array: the network's forecast for every day of a table
        model.seed_spread(test)     # Series: the network's test MAE for the seeds 0, 1, 2, 3, 4

    Args:
        data (DataFrame): the TRAINING days, one row per day, with the columns revenue, weekday
            ("Monday" ... "Sunday") and every column named in `extra`. Nothing missing.
        extra (tuple of str): number columns used next to the weekday, e.g. () or ("day_number",)
            or ("day_number", "temp_mean", "rain_mm"). Default ("day_number",).
        hidden (tuple of int): neurons in each hidden layer, e.g. (32,) or (32, 16). Default (32,).
        scale_target (bool): True (default) = the revenue is standardised (mean 0, std 1) before the
            network learns it and turned back into GBP for the forecast. False = raw GBP (~30,000).
        seed (int): random_state of the network (its random starting weights). Default 0.

    Raises:
        TypeError: if data is not a DataFrame
        ValueError: if a required or extra column is missing, has missing values,
            or if hidden is not a tuple of positive whole numbers
    """
    required_columns = ["revenue", "weekday"]

    def __init__(self, data, extra=("day_number",), hidden=(32,), scale_target=True, seed=0):
        """Checks the table and the settings and stores them (see the class docstring for the arguments)."""
        super().__init__(data)             # FIRST: the checks of Analysis + self.data + self.results_ = None
        if isinstance(extra, str):         # "day_number" instead of ("day_number",) - we know what was meant
            extra = (extra,)
        unknown = [col for col in extra if col not in self.data.columns]
        if unknown:
            raise ValueError(f"extra columns {unknown} are not in the table")
        if not isinstance(hidden, tuple) or len(hidden) == 0 or any(
                isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in hidden):
            raise ValueError(f"hidden must be a tuple of positive whole numbers like (32,), got {hidden!r}")
        self.extra = list(extra)
        self.hidden = hidden
        self.scale_target = bool(scale_target)
        self.seed = seed
        if self.data[["revenue", "weekday"] + self.extra].isna().any().any():
            raise ValueError("revenue, weekday and the extra columns must not have missing values")

    # ------------------------------------------------------------ helpers
    def _features(self, days):
        """The X table of the models: the five weekday 0/1 columns + the extra columns.

        Checks first that `days` has what we need - the same check for 300 days and for one day.
        """
        if not isinstance(days, pd.DataFrame):
            raise TypeError("days must be a pandas DataFrame (one row per day)")
        missing = [col for col in ["weekday"] + self.extra if col not in days.columns]
        if missing:
            raise ValueError(f"the table of days is missing the columns {missing}")
        if len(days) == 0:
            raise ValueError("the table of days is empty")
        bad = [day for day in days["weekday"].unique() if day not in WEEKDAYS]
        if bad:
            raise ValueError(f"unknown weekday {bad} - use one of {WEEKDAYS}")
        if (days["weekday"] == "Saturday").any():
            raise ValueError("the shop never sells on Saturdays - there is nothing to forecast")
        if days[self.extra].isna().any().any():
            raise ValueError(f"the columns {self.extra} must not have missing values")
        return pd.concat([weekday_dummies(days), days[self.extra]], axis=1)

    def _new_network(self, seed):
        """A new, untrained network with our settings and the given seed."""
        net = make_pipeline(StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=self.hidden, max_iter=5000, random_state=seed))
        if self.scale_target:              # revenue ~30,000 -> mean 0, std 1 for learning, back to GBP for predict
            net = TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
        return net

    # ------------------------------------------------------------ the public methods
    def fit(self):
        """Trains the network and a linear regression on the same X (weekday dummies + extra columns).

        Stores the two models in self.net_ and self.linear_, and in self.results_ the dict
        {"train_mae_net", "train_mae_linear"}: the MAE on the TRAINING days in whole GBP
        (a number the models have already seen - the honest one comes from score(test)).

        Returns:
            self
        """
        X = self._features(self.data)
        y = self.data["revenue"]
        self.net_ = self._new_network(self.seed).fit(X, y)
        self.linear_ = LinearRegression().fit(X, y)
        self.results_ = {"train_mae_net": mae(y, self.net_.predict(X)),
                         "train_mae_linear": mae(y, self.linear_.predict(X))}
        return self

    def predict(self, days):
        """The network's revenue forecast (GBP) for a table of days - also for ONE day.

        Args:
            days (DataFrame): one row per day with the column weekday + the extra columns
                (revenue is not needed). Example for one day:
                pd.DataFrame({"weekday": ["Wednesday"], "day_number": [350]})   # 16 Nov 2011

        Returns:
            NumPy array with one forecast per row

        Raises:
            RuntimeError: if fit() was not called
            TypeError: if days is not a DataFrame
            ValueError: if a column is missing, a weekday is unknown or a Saturday (shop closed)
        """
        self.check_fitted()
        return self.net_.predict(self._features(days))

    def score(self, test):
        """The MAE on days the models have NOT seen, in whole GBP.

        Args:
            test (DataFrame): the test days, with revenue, weekday and the extra columns

        Returns:
            dict {"net", "linear", "baseline"} - baseline = always forecast the mean revenue of the
            training days. Smaller = better.

        Raises:
            RuntimeError: if fit() was not called
            ValueError: if test has no revenue column (or the problems listed in predict())
        """
        self.check_fitted()
        X = self._features(test)
        if "revenue" not in test.columns:
            raise ValueError("test needs the column revenue (the real numbers to compare with)")
        actual = test["revenue"]
        return {"net": mae(actual, self.net_.predict(X)),
                "linear": mae(actual, self.linear_.predict(X)),
                "baseline": mae(actual, self.data["revenue"].mean())}

    def seed_spread(self, test, seeds=range(5)):
        """How much does the network's test MAE move when ONLY the random seed changes?

        Trains one new network per seed - the same training days, the same settings - and
        measures each on `test`. (It does not change the network trained by fit().)

        Args:
            test (DataFrame): the test days, with revenue, weekday and the extra columns
            seeds (iterable of int): the seeds to try. Default 0, 1, 2, 3, 4.

        Returns:
            Series, index = seed, values = the test MAE in whole GBP

        Raises:
            RuntimeError: if fit() was not called
            ValueError: if seeds is empty or test has no revenue column
        """
        self.check_fitted()
        seeds = list(seeds)
        if len(seeds) == 0:
            raise ValueError("seeds must contain at least one seed")
        X_test = self._features(test)
        if "revenue" not in test.columns:
            raise ValueError("test needs the column revenue (the real numbers to compare with)")
        X_train, y_train = self._features(self.data), self.data["revenue"]
        maes = [mae(test["revenue"], self._new_network(seed).fit(X_train, y_train).predict(X_test))
                for seed in seeds]
        return pd.Series(maes, index=pd.Index(seeds, name="seed"), name="test_mae")
## Step 2 - Import and try it
import w03_group4_nn_forecast as gm

help(gm.NetForecaster)
# try our class on the real data
train, test = time_split(daily)            # train = Dec 2010 - Sep 2011, test = Oct - Dec 2011
print(len(train), "training days,", len(test), "test days")

model = gm.NetForecaster(train).fit()      # the defaults: weekday + day_number, 32 neurons, target scaled
print(model)
print("train MAE:", model.results_)
print("test MAE: ", model.score(test))
print("first 3 forecasts:", model.predict(test)[:3].round(), "| real:", test["revenue"][:3].to_numpy())
## Step 3 - Tests
At least **2 asserts per method** + checks that bad input / a missing `fit()` raise errors. Some ideas:
```python
model = gm.MyAnalysis(digits)
assert expect_error(model.my_method, error=RuntimeError)     # not fitted yet
assert expect_error(gm.MyAnalysis, digits, setting=0)        # bad argument -> ValueError
assert model.fit() is model                                  # fit() returns self
assert isinstance(model.results_, dict)                      # the right type
assert expect_error(gm.MyAnalysis, "not a table", error=TypeError)   # comes from Analysis
```
**Check one number by hand** (e.g. the baseline, the number of test rows). **Train vs test:** is the number you report on data the model has
**not** seen? For a page, also test the **one-row case**: one image, one day, one car.
Networks are slow-ish: test with **small** settings (`epochs=20`, few `sizes`) - and run the full version once for Step 4.
# tests
train, test = time_split(daily)

# --- __init__: bad input raises a clear error
assert expect_error(gm.NetForecaster, "not a table", error=TypeError)              # comes from Analysis
assert expect_error(gm.NetForecaster, train.drop(columns="revenue"))               # required column missing
assert expect_error(gm.NetForecaster, train, extra=("no_such_column",))            # unknown extra column
assert expect_error(gm.NetForecaster, train, hidden=32)                            # hidden must be a tuple
assert expect_error(gm.NetForecaster, train, hidden=(0,))                          # ... of positive numbers
holes = train.copy(); holes.iloc[0, holes.columns.get_loc("temp_mean")] = np.nan
assert expect_error(gm.NetForecaster, holes, extra=("temp_mean",))                 # missing values
assert gm.NetForecaster(train, extra="day_number").extra == ["day_number"]         # a single name is fine

# --- not fitted yet -> RuntimeError
model = gm.NetForecaster(train)
assert expect_error(model.predict, test, error=RuntimeError)
assert expect_error(model.score, test, error=RuntimeError)
assert expect_error(model.seed_spread, test, error=RuntimeError)

# --- fit()
assert model.fit() is model                                                        # fit() returns self
assert isinstance(model.results_, dict)
assert set(model.results_) == {"train_mae_net", "train_mae_linear"}
assert all(isinstance(v, int) and v > 0 for v in model.results_.values())          # whole GBP
assert len(model.data) == 245 and len(test) == 60                                  # checked in the calendar: 245 + 60 = 305 days
assert "revenue" not in model._features(train).columns                             # the target is not a feature

# --- predict()
forecast = model.predict(test)
assert isinstance(forecast, np.ndarray) and forecast.shape == (60,)                # one number per day
assert 0 < forecast.min() and forecast.max() < 200_000                             # plausible GBP (real days: 3,255 - 109,008)
one_day = pd.DataFrame({"weekday": ["Wednesday"], "day_number": [350]})            # the ONE-row case of the page (16 Nov 2011)
assert model.predict(one_day).shape == (1,)
assert np.isclose(model.predict(one_day)[0], model.predict(test[test["day_number"] == 350])[0])   # same day, same forecast
assert expect_error(model.predict, pd.DataFrame({"weekday": ["Wednesday"]}))       # day_number missing
assert expect_error(model.predict, pd.DataFrame({"weekday": ["Saturday"], "day_number": [350]}))   # shop closed
assert expect_error(model.predict, pd.DataFrame({"weekday": ["monday"], "day_number": [350]}))     # typo
assert expect_error(model.predict, [1, 2, 3], error=TypeError)

# --- score()
maes = model.score(test)
assert set(maes) == {"net", "linear", "baseline"}
assert all(isinstance(v, int) for v in maes.values())
by_hand = np.mean(np.abs(test["revenue"] - train["revenue"].mean()))              # the baseline BY HAND
assert maes["baseline"] == round(by_hand) == 23100
assert maes["net"] < maes["baseline"] and maes["linear"] < maes["baseline"]        # both models beat "always the mean"
assert model.results_["train_mae_net"] < maes["net"]                               # train error < test error (train vs test!)
assert expect_error(model.score, test.drop(columns="revenue"))                     # nothing to compare with
full = gm.NetForecaster(train, extra=("day_number", "temp_mean", "rain_mm")).fit()
assert full.score(test)["linear"] == 12554                                         # = last week's best linear model

# --- seed_spread()
spread = model.seed_spread(test, seeds=range(3))
assert isinstance(spread, pd.Series) and list(spread.index) == [0, 1, 2]
assert spread.loc[0] == maes["net"]                                                # seed 0 = the network of fit()
assert spread.nunique() > 1                                                        # the seed alone changes the result
assert model.score(test) == maes                                                   # ... and fit()'s network is untouched
assert expect_error(model.seed_spread, test, seeds=[])

print(model)
print("All tests passed ✅")
## Step 4 - Answer the business question (use YOUR class)
# business question 1: is the network better than the linear regression? (test MAE in GBP, target scaled)
rows = {}
for extra in [(), ("day_number",), ("day_number", "temp_mean", "rain_mm")]:
    m = gm.NetForecaster(train, extra=extra).fit()
    maes, spread = m.score(test), m.seed_spread(test)
    rows["weekday + " + ", ".join(extra) if extra else "weekday only"] = {
        "net (seed 0)": maes["net"], "net best seed": spread.min(), "net worst seed": spread.max(),
        "linear": maes["linear"], "baseline": maes["baseline"],
        "net wins with seeds": f"{(spread < maes['linear']).sum()} of {len(spread)}"}
answer = pd.DataFrame(rows).T
display(answer)

# business question 2: what happens with scale_target=False?
raw = gm.NetForecaster(train, scale_target=False).fit()
print("scale_target=False:", raw.score(test), "| train:", raw.results_)
print("rounds of learning used:", raw.net_[-1].n_iter_, "of max 5000   | with scaling:", model.net_.regressor_[-1].n_iter_)
print("average forecast without scaling: £%.0f   | real average of the test days: £%.0f"
      % (raw.predict(test).mean(), test["revenue"].mean()))

# business question 3: how much does the result move with the seed alone?
spread = model.seed_spread(test, seeds=range(10))
print("\n10 seeds, weekday + day_number: min £%d, max £%d, mean £%d, std £%d"
      % (spread.min(), spread.max(), spread.mean(), spread.std()))
ax = spread.plot.bar(figsize=(7, 3), title="The same network, 10 random seeds: test MAE (GBP)")
ax.axhline(model.score(test)["linear"], linestyle="--", color="black", label="linear regression")
ax.legend();
### Our answer to the board
All numbers are the **test MAE** (Oct - Dec 2011, 60 days the models never saw), in GBP. Baseline (always the training mean): **£23,100** -
checked by hand in the tests: `np.mean(np.abs(test["revenue"] - train["revenue"].mean()))` = 23,100.3.

**1. Is the network better than the linear regression? It depends on the inputs.**

| Inputs | Network (5 seeds) | Linear | Who wins |
|---|---|---|---|
| weekday only | £21,109 - £21,820 | £21,460 | **tie** - the network wins with 2 of 5 seeds; the gap is smaller than the seed spread |
| + `day_number` | £12,820 - £14,846 | £18,558 | **network**, with all 5 seeds (~£4,700 better). It can bend the trend; a line can't |
| + `day_number`, `temp_mean`, `rain_mm` | £12,823 - £14,269 | **£12,554** | **linear**, it beats all 5 seeds (= last week's best model) |

So the network does **not** beat last week's best model. Our advice: keep the linear regression - same error, no seed lottery, and every
coefficient can be explained.

**2. `scale_target=False`:** the test MAE jumps to **£42,519** - almost twice as bad as the baseline. The network starts with weights near 0,
so its first forecasts are near £0, and it has to climb to ~£30,000 in tiny steps. It used all 5,000 rounds (with scaling: 333) and its
average forecast was still only £6,127 (the real test average: £48,646). Even on the *training* days its MAE is £22,420. With
`TransformedTargetRegressor` the target has mean 0 and std 1, so the network starts close to the answer.

**3. The seed alone:** with weekday + day_number, 10 seeds give £12,820 - £15,214 (mean £14,028, std £747). Same data, same settings - a
difference of ~£2,400 from luck. Any "improvement" smaller than that is not a result.

**One reason the number might not be real:** the test part is one single period - the 60 days before Christmas 2011, when the average
revenue (£48,646) is far above the training average (£27,730). We have one year of data, so "the network follows the trend better" may only
mean "it guessed this one Christmas better". And `day_number` 305 - 373 is outside what the network saw in training (0 - 303).
## Step 5 - Your page 🌐
Fill in the template: change the **two import lines** and the `<...>` gaps, add your widget(s). Rules:
- the **first line** of the docstring = the name of your page in the menu, e.g. `Group 2 - Can tuning make our return model better?`
- the page **uses your class** - no copy-pasted model code on the page
- **`@st.cache_resource`**: the function that creates + fits your model runs **once** (per argument value) - otherwise every click retrains
- **first names only** (the site is public); one-row inputs with **the same columns** your class expects

Test it: run the cell, then `preview()` - the whole site opens; your page is under *Classes 9+10 · w03*.
After every change: re-run the cell → in the browser **Rerun** (or `R`). A red box on the page = read the last line of the error.
%%writefile groups_9_10/w03_group4_page.py
"""Group 4 - Does a neural network forecast sales better?"""
import warnings

import pandas as pd
import streamlit as st
from sklearn.exceptions import ConvergenceWarning

from ml_base import load_daily, time_split
from w03_group4_nn_forecast import NetForecaster          # OUR module and OUR class

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # "the network stopped before it settled" - shown as a number below

EXTRA_COLUMNS = ["day_number", "temp_mean", "rain_mm"]            # what the user may add to the weekday
FIRST_DAY = pd.Timestamp("2010-12-01")                            # day_number 0

train, test = time_split(load_daily())       # train = Dec 2010 - Sep 2011 (245 days), test = Oct - Dec 2011 (60 days)


@st.cache_resource                           # trained ONCE per combination of settings - not on every click
def get_model(extra, scale_target):
    return NetForecaster(train, extra=extra, scale_target=scale_target).fit()


@st.cache_data                               # 5 more networks - also only once per combination
def get_seed_spread(extra, scale_target):
    return get_model(extra, scale_target).seed_spread(test)


@st.cache_data                               # the table of our answer: 3 sets of inputs, target scaled
def get_comparison():
    rows = {}
    for label, extra in [("weekday only", ()),
                         ("+ day_number", ("day_number",)),
                         ("+ day_number, temp_mean, rain_mm", tuple(EXTRA_COLUMNS))]:
        maes = get_model(extra, True).score(test)
        spread = get_seed_spread(extra, True)
        rows[label] = {"network: best seed": spread.min(), "network: worst seed": spread.max(),
                       "linear regression": maes["linear"], "baseline": maes["baseline"],
                       "network wins with": f"{int((spread < maes['linear']).sum())} of {len(spread)} seeds"}
    return pd.DataFrame(rows).T


st.title("📈 Does a neural network forecast sales better?")
st.caption("Card 4 · Team: Jan, Lena, Zuzanna")

st.header("1️⃣ What we built")
st.markdown("""
`NetForecaster(train, extra, hidden, scale_target, seed)` - forecasts the shop's **daily revenue** from the weekday
(+ extra columns) with a small **neural network** (one hidden layer, 32 neurons) and, on the same inputs, with a
**linear regression**.
`.fit()` → trains both on Dec 2010 - Sep 2011 · `.score(test)` → the error (MAE) of network, linear model and baseline
on Oct - Dec 2011 · `.seed_spread(test)` → the network's error for 5 random seeds · `.predict(days)` → the forecast in GBP.
""")

st.header("2️⃣ Our answer to the board")
left, right = st.columns([2, 1])
chosen = left.multiselect("What the models know besides the weekday", EXTRA_COLUMNS, default=["day_number"])
scale = right.checkbox("Scale the revenue for the network", value=True,
                       help="On = the network learns revenue as mean 0, std 1 (TransformedTargetRegressor). Off = raw GBP.")
extra = tuple(col for col in EXTRA_COLUMNS if col in chosen)      # always the same order -> the cache finds it again

model = get_model(extra, scale)
maes = model.score(test)                     # the 60 test days - the models have never seen them

col1, col2, col3 = st.columns(3)
col1.metric("Neural network: test MAE", f"£{maes['net']:,}", f"{maes['net'] - maes['linear']:+,} vs linear",
            delta_color="inverse")
col2.metric("Linear regression: test MAE", f"£{maes['linear']:,}")
col3.metric("Baseline (the training mean): test MAE", f"£{maes['baseline']:,}")
st.caption(f"MAE = on an average day the forecast is this many pounds off. Smaller is better. "
           f"On the training days: network £{model.results_['train_mae_net']:,}, "
           f"linear £{model.results_['train_mae_linear']:,}.")

st.subheader("The same network, 5 random seeds")
spread = get_seed_spread(extra, scale)
col1, col2 = st.columns([2, 1])
col1.bar_chart(spread.rename(index=lambda seed: f"seed {seed}"), y_label="test MAE (GBP)")
col2.metric("Best seed → worst seed", f"£{spread.min():,} → £{spread.max():,}")
col2.metric("The seed alone moves the MAE by", f"£{spread.max() - spread.min():,}")
beaten = int((spread < maes["linear"]).sum())
col2.markdown(f"The network beats the linear model with **{beaten} of {len(spread)}** seeds.")

if not scale:
    st.warning("Without scaling the network must hit numbers around 30,000 with weights that start near 0. "
               "After 5,000 rounds it is still far away - worse than the baseline. Scaling the target fixes it.")

st.subheader("Our answer: test MAE (GBP) for three sets of inputs")
st.dataframe(get_comparison())
st.markdown("""
**It depends on what the models are given - not simply "yes".**
- **Weekday only:** a tie - the difference is smaller than what the seed alone does to the network.
- **+ day_number:** the network wins clearly, with every seed. It can bend the trend; a line can't.
- **+ temperature and rain:** the linear regression is back in front and beats every seed of the network.

So there is no reason to replace last week's linear model (£12,554). The network only works with a scaled target,
and its result moves by up to ~£2,000 with the seed alone.
""")

st.subheader("The test days: real revenue and the network's forecast")
st.line_chart(pd.DataFrame({"real revenue": test["revenue"], "network forecast": model.predict(test)}),
              y_label="GBP per day")

st.header("🎛️ Try it yourself: one day")
col1, col2, col3 = st.columns(3)
date = pd.Timestamp(col1.date_input("Day to forecast", pd.Timestamp("2011-12-12"),
                                    min_value=FIRST_DAY, max_value=pd.Timestamp("2012-12-31")))
day = {"weekday": [date.day_name()], "day_number": [(date - FIRST_DAY).days]}
if "temp_mean" in extra:
    day["temp_mean"] = [col2.slider("Mean temperature (°C)", -5.0, 30.0, 8.0, 0.5)]
if "rain_mm" in extra:
    day["rain_mm"] = [col3.slider("Rain (mm)", 0.0, 30.0, 0.0, 0.5)]
one_day = pd.DataFrame(day)                  # ONE day = a table with ONE row and the same columns as in training

if date.day_name() == "Saturday":
    st.info("That is a Saturday - the shop never sells on Saturdays, so there is nothing to forecast.")
else:
    forecast = model.predict(one_day)[0]
    st.metric(f"The network's forecast for {date:%A, %d %B %Y}", f"£{forecast:,.0f}")
    if date > train.index.max() and "day_number" in extra:
        st.caption(f"Day number {day['day_number'][0]} - the network was trained on days 0 - "
                   f"{int(train['day_number'].max())} only. The further away, the more it is a guess.")

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **One test period, one Christmas:** the test part is only 60 days (Oct - Dec 2011), the busiest weeks of the year
  (average revenue £48,600 vs £27,700 in training). We have **one** year - "the network follows the trend better"
  could just mean "it happened to guess this one Christmas better".
- **The seed:** the same network with another random start is up to ~£2,000 better or worse. A difference smaller
  than that is not a result. We report all 5 seeds, not the best one.
- **Temperature is a calendar in disguise:** cold days are the days before Christmas. With one year of data the model
  cannot tell "cold" from "December".
- **AI:** the AI wrote our one-day test with "day number 350 = a Thursday". 16 Nov 2011 was a **Wednesday** - the test
  failed. Worse: the class itself accepts such an impossible day without complaining (it does not know the calendar)
  and returns a confident number. That is why this page asks for **one date** and works out weekday and day number itself.
""")
preview()                 # the whole class website: open "Classes 9+10 · w03" in the menu -> your page
stop_preview()
## Step 6 - Publish 🚀 (one person, ~5 min)
Into the folder **`groups_9_10`**. You need a **GitHub account** (free: https://github.com/signup) - one per group is enough.
The class repository address is on the board / on the Home page of the site.

⚠️ **Fork FIRST, then create the files in YOUR fork.** (The shortcut *Add file → Create new file* directly in the class repository →
*Fork this repository* has a known GitHub bug - the fork fails every time. Don't use it.)

**A. Your own copy (fork) - once:**
- **No fork yet:** open the class repository → button **Fork** (top right) → **Create fork**.
- **Fork from last week:** open *your* fork (`github.com/<your-name>/alk-intro-to-python`) → **Sync fork → Update branch** - otherwise
  the folder `groups_9_10` is missing there.

Check the address bar: from now on you are in **`github.com/<your-name>/...`**, not in `kciech/...`.

**B. Your two files - in YOUR fork** (first the module, then the page):
1. Click the folder **`groups_9_10`** (not `groups`!) → **Add file → Create new file**.
2. File name: exactly `w03_groupN_<module>.py` for the module, `w03_groupN_page.py` for the page - with **today's** group number N
   (you are already inside `groups_9_10/`; a wrong name = your page is not in the menu). Open your file in VS Code → `Ctrl+A`, `Ctrl+C` →
   paste it into GitHub.
3. **Commit changes…** → *Commit directly to the `main` branch* → **Commit changes**. Then the second file the same way.

**C. ONE pull request with both files:**
1. On the main page of your fork: **Contribute → Open pull request**. Check: *base repository* = `kciech/alk-intro-to-python`, and
   **Files changed** shows your 2 files in `groups_9_10/`.
2. Title: `w03 group N (9+10)` → **Create pull request**.
3. Tell the instructor "pull request sent". After the **merge** the page appears on the live site within ~1-2 minutes, in the menu
   *Classes 9+10 · w03*. The first visit trains your model (cache!) - wait a few seconds.

**Something wrong?** Edit the file in *your fork* (✏️) → paste the new version → *Commit changes*. Not merged yet → the open pull request
updates by itself. Already merged → **Contribute → Open pull request** again. ***No GitHub at all?*** Send the two files to the
instructor (Blackboard) - Plan B.
## Step 7 - Peer check (if you have 3 minutes) 🔄
Open the page of the next group (group 1 → 2, …, last → 1). Use **only the page**. Then write below and tell them:
- Did I understand the question and the answer without asking? ____
- Did the widget work? Was it fast after the first click? ____
- One suggestion: ____
---
## 🤖 AI log (required - this is your disclosure)
We used **Claude Code** (Anthropic) for most of the code: it wrote the method bodies, the tests, the Step 4 cell and the page from the
card's specification. We ran everything on the real data, read it and can explain it.

| # | Tool | Prompt (what we asked) | What was wrong / what we changed |
|---|---|---|---|
| 1 | Claude Code | Build the module for Card 4 (`NetForecaster`) from the card's table, with docstrings and input checks | Ran without changes and the linear model reproduced last week's £12,554. To check ourselves: `weekday_dummies()` turns a Saturday or a typo like `"monday"` into five zeros = a Monday, silently. The class therefore raises `ValueError` for those - we tested both. |
| 2 | Claude Code | Write the tests (≥ 2 asserts per method, bad input, the one-day case) | **Wrong:** the one-day test said "day number 350 = Thursday" and compared it with the real day 350 of the test table. 16 Nov 2011 is a **Wednesday** → the assert failed. Fixed the weekday in the test. Lesson: the class cannot know that a weekday and a day number don't fit together - it returns a number anyway. |
| 3 | Claude Code | Build the Streamlit page from the template (three MAEs, feature selector, scale checkbox, seed spread, one-day input) | The first text of "Our answer" had the numbers typed in by hand and said "the seed moves the result by £1,000 - £2,000" - with weekday only it is £711. Changed: the table is now computed by the class on the page, the sentence says "up to ~£2,000". Because of #2 the page asks for one **date** and derives weekday + day number itself. |

## 👥 Who did what
| Name (full name - this notebook is NOT public) | Contribution (module / tests / page / publishing / presentation) |
|---|---|
| Jan Spychalski | Step 4 (business question), Step 5 (the page), Step 6 (publishing) |
| Lena Starnawska | Step 1 (module: class, signatures, docstrings), Step 2 (import and try on the real data) |
| Zuzanna Skirska | Step 3 (tests), Step 7 (Peer Check) |
