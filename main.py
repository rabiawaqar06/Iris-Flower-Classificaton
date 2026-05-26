from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def load_data() -> tuple[pd.DataFrame, pd.Series]:
	iris = load_iris(as_frame=True)
	features = iris.frame.drop(columns=["target"])
	target = iris.target.map(dict(enumerate(iris.target_names)))
	return features, target


def train_model(features: pd.DataFrame, target: pd.Series) -> tuple[KNeighborsClassifier, pd.DataFrame, pd.Series]:
	x_train, x_test, y_train, y_test = train_test_split(
		features,
		target,
		test_size=0.3,
		random_state=42,
		stratify=target,
	)

	model = KNeighborsClassifier(n_neighbors=3)
	model.fit(x_train, y_train)
	predictions = model.predict(x_test)

	print("Accuracy:", accuracy_score(y_test, predictions))
	print(classification_report(y_test, predictions))

	return model, x_test, y_test


def predict_sample(model: KNeighborsClassifier) -> None:
	sample = pd.DataFrame(
		{
			"sepal length (cm)": [6.7],
			"sepal width (cm)": [3.0],
			"petal length (cm)": [5.2],
			"petal width (cm)": [2.3],
		}
	)
	prediction = model.predict(sample)
	print("Sample prediction:", prediction[0])


def main() -> None:
	features, target = load_data()
	print(features.head())
	model, _, _ = train_model(features, target)
	predict_sample(model)


if __name__ == "__main__":
	main()
