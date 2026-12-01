# Script to train machine learning model.
from contextlib import redirect_stdout
from sklearn.model_selection import train_test_split
from starter.starter.ml import model
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


# Add code to load in the data.
df = model.import_data()
# Optional enhancement:
# use K-fold cross validation instead of a train-test split.
train, test = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["salary"])

cat_features = model.CAT_FEATURES

x_train, x_test, y_train, y_test, encoder, lb = model.process_test_train_data(
    train, test, cat_features)

# Train and save a model.
train_model = model.train_model(x_train, y_train)
predictions = model.inference(train_model, x_test)
precision, recall, fbeta = model.compute_model_metrics(y_test, predictions)
logging.info(f"Metrics: precision={precision} recall={recall} fbeta={fbeta}")

model.save_model(train_model, encoder, lb)
with open("./starter/slice_output.txt", "w") as output:
    with redirect_stdout(output):
        model.evaluate_slices(train_model, test, encoder, lb, cat_features)
