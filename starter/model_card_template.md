# Model Card

## Model Details

This educational model was developed by the repository author, K. Jakimek,
for the census income classification project. Version 1.0 uses scikit-learn
1.7.2 and a RandomForestClassifier with 100 trees and random_state=42. The
model was retrained on December 1, 2026. The saved artifact contains the
classifier, the fitted OneHotEncoder, and the fitted LabelBinarizer. The
repository's educational content is subject to the terms in LICENSE.txt;
this card does not grant additional rights to the source dataset.

## Intended Use

The model is intended to demonstrate a reproducible machine learning pipeline,
slice evaluation, and inference through a FastAPI service. Its users are
students and reviewers of this project. It predicts whether a record's annual
income is greater than $50,000 or at most $50,000. It should not be used to
make employment, credit, insurance, or other consequential decisions about
individuals.

## Training Data

The input is the UCI Adult census income dataset stored in
starter/data/census.csv, as identified in the project README. These are census
records, not synthetic people or face images. The file contains 32,561 records,
14 input features, and a salary label. There are 24,720 records labeled <=50K
and 7,841 labeled >50K. Leading spaces in the CSV fields and column names are
removed when loading the data. The 2,399 records with at least one '?' value
are retained, and '?' is treated as a categorical value.

A stratified split with random_state=42 assigns 26,048 records to training.
The eight categorical features are workclass, education, marital-status,
occupation, relationship, race, sex, and native-country. They are one-hot
encoded, while the six numerical features are passed through unchanged. The
encoder and label binarizer are fitted only on the training partition.

## Evaluation Data

The remaining 6,513 records form the held-out test partition. This partition
uses the same columns and label definitions as training and does not overlap
with it. It is transformed using the saved training encoder and label
binarizer. Categories unseen during training are ignored by the encoder.
Evaluation on this split measures performance within this dataset; it does
not establish performance on current populations or other income thresholds.

## Metrics

The positive class is >50K. On the held-out test partition, precision is
0.7353, recall is 0.6378, and F1 is 0.6831. Precision measures the proportion
of predicted positive records whose labels are positive. Recall measures the
proportion of positive records the model identifies. F1, calculated with
beta=1, is the harmonic mean of precision and recall. Undefined metric values
are reported as one, following the existing metric function's convention.

The file starter/slice_output.txt reports precision, recall, F1, and sample
count for each observed value of all eight categorical features in the test
partition. For example, recall is 0.6082 for records labeled Female and 0.6432
for records labeled Male. Some slices contain very few records, so their
scores are unstable and should not be interpreted as reliable group rankings.

## Ethical Considerations

Historical income labels can reflect discrimination and unequal access to
education and employment. Race and sex are included as model inputs, and
other features may also act as proxies for protected characteristics. The
source data represents sex with only two categories and does not capture the
full range of gender identities. Differences in slice performance can lead
to unequal errors across groups. Reporting these metrics is not evidence
that the model is fair, and no fairness guarantee is made.

## Caveats and Recommendations

The data is historical and geographically limited, the classes are imbalanced,
and missing categorical values are represented by '?'. The model predicts
an income category rather than an exact salary, and its API returns a class
label rather than a calibrated probability. Small slices and a single test
split limit the strength of the evaluation. Before any use beyond this
exercise, evaluate representative recent data, investigate subgroup errors,
review the need for sensitive inputs, and assess privacy, fairness, and
applicable dataset licensing terms.
