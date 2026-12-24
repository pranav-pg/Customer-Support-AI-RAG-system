
# # """Test the existing ticket category classifier."""

# # import joblib
# # import warnings

# # from sklearn.exceptions import InconsistentVersionWarning

# # warnings.filterwarnings("default", category=InconsistentVersionWarning)

# # MODEL_PATH = "models/best_ticket_classifier.pkl"


# # def test_classifier():
# #     print("Loading ticket classifier...")

# #     saved_data = joblib.load(MODEL_PATH)

# #     model = saved_data["model"]
# #     tfidf = saved_data["tfidf"]

# #     print("Model:", saved_data["model_name"])
# #     print("Vocabulary size:", len(tfidf.vocabulary_))

# #     test_tickets = [
# #         "I want to request a refund for my order.",
# #         "My payment was deducted twice.",
# #         "My product has not been delivered yet.",
# #         "I cannot log into my account.",
# #         "The product I received is damaged.",
# #     ]

# #     for ticket in test_tickets:
# #         print("\nTicket:", ticket)

# #         try:
# #             features = tfidf.transform([ticket])

# #             prediction = model.predict(features)

# #             print("Predicted category:", prediction[0])

# #             if hasattr(model, "predict_proba"):
# #                 probabilities = model.predict_proba(features)[0]
# #                 confidence = max(probabilities)

# #                 print(
# #                     "Confidence:",
# #                     round(float(confidence), 4),
# #                 )

# #         except Exception as error:
# #             print("Prediction failed:", repr(error))


# # if __name__ == "__main__":
# #     test_classifier()


# """Test ticket category prediction service."""

# from src.ml.ticket_classifier import predict_ticket_category


# def test_ticket_category_prediction():
#     result = predict_ticket_category(
#         "I want to request a refund for my order."
#     )

#     assert result["category"]
#     assert result["model_name"] == "Logistic Regression"
#     assert 0 <= result["confidence"] <= 1

#     print("\nPrediction result:")
#     print(result)


# if __name__ == "__main__":
#     test_ticket_category_prediction()
import joblib
import __main__

from src.ml.priority import to_dense_transform

# Make the original function available to the pickle loader.
__main__.to_dense_transform = to_dense_transform

model_path = "models/ticket_priority_model.pkl"

try:
    saved_data = joblib.load(model_path)

    print("Model loaded successfully!")
    print("Object type:", type(saved_data))

    if isinstance(saved_data, dict):
        print("Dictionary keys:", list(saved_data.keys()))

    print("Has predict:", hasattr(saved_data, "predict"))
    print("Has predict_proba:", hasattr(saved_data, "predict_proba"))

except Exception as error:
    print("Model loading failed:", repr(error))

print("\nPipeline steps:")
print(saved_data.named_steps.keys())

preprocessor = saved_data.named_steps["preprocessing"]

print("\nExpected input columns:")
print(preprocessor.feature_names_in_)

print("\nPreprocessor:")
print(preprocessor)

print("\nPreprocessor transformers:")
for name, transformer, columns in preprocessor.transformers_:
    print("\nTransformer:", name)
    print("Columns:", columns)
    print("Transformer type:", type(transformer))

print("\nCategorical pipeline:")
print(preprocessor.named_transformers_["hot"])

print("\nCategorical pipeline steps:")
print(
    preprocessor.named_transformers_["hot"].named_steps
)

print("\nCategorical encoder:")
encoder = preprocessor.named_transformers_["hot"].named_steps.get(
    "onehot"
)

if encoder is not None:
    print("Categories:", encoder.categories_)
encoder = (
    preprocessor
    .named_transformers_["hot"]
    .named_steps["onehotencoder"]
)

print("\nEncoder categories:")
for column, categories in zip(
    ["ticket_channel", "ticket_type"],
    encoder.categories_
):
    print(column, ":", categories)

print("\nPreprocessor output feature count:")
print(preprocessor.transformers_)