import pandas as pd
import numpy as np
from src.models.classifier import MedicalQAModel
from src.utils.data_loader import get_training_data
from src.preprocessing.text_cleaner import clean_text
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

def evaluate_model():
    try:
        # Load test data
        print("Loading test data...")
        processed_file_path = "data/processed/processed_qa.csv"
        drive_url = "https://drive.google.com/uc?id=1upzfj8bXP012zZsq01jcoeO9NyhmTHnQ"
        
        df = get_training_data(processed_file_path, drive_url)
        
        # Clean test data
        df['question_clean'] = df['question'].apply(clean_text)
        df['answer_clean'] = df['answer'].apply(lambda x: str(x).strip())
        df = df[(df['question_clean'].str.len() > 5) & (df['answer_clean'].str.len() > 3)]
        
        # Use unique questions for testing
        unique_questions = df['question_clean'].unique()
        test_questions = unique_questions[-50:]  # Test on last 50 unique questions
        
        print(f"Testing on {len(test_questions)} unique questions")
        
        # Load model
        print("Loading model...")
        model = MedicalQAModel()
        model.load("trained_model.pkl")
        
        # Initialize TF-IDF for answer similarity calculation
        answer_vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        
        # Collect all answers for vectorization
        all_answers = df['answer_clean'].tolist()
        answer_vectorizer.fit(all_answers)
        
        # Evaluate
        print("Making predictions...")
        total_similarity = 0
        valid_predictions = 0
        
        for i, question in enumerate(test_questions):
            # Get prediction
            predicted_answer, confidence = model.predict(question)
            
            # Get all actual answers for this question
            actual_answers = df[df['question_clean'] == question]['answer_clean'].tolist()
            
            # Calculate similarity with best matching actual answer
            if actual_answers and predicted_answer != "I don't have enough information to answer this question.":
                pred_vec = answer_vectorizer.transform([predicted_answer])
                actual_vecs = answer_vectorizer.transform(actual_answers)
                
                # Find best similarity
                similarities = cosine_similarity(pred_vec, actual_vecs)[0]
                best_similarity = np.max(similarities)
                
                total_similarity += best_similarity
                valid_predictions += 1
                
                if i < 10:  # Show first 10 examples
                    best_idx = np.argmax(similarities)
                    print(f"\nExample {i+1}:")
                    print(f"Question: {question}")
                    print(f"Predicted: {predicted_answer[:150]}...")
                    print(f"Best Match: {actual_answers[best_idx][:150]}...")
                    print(f"Confidence: {confidence:.4f}")
                    print(f"Similarity: {best_similarity:.4f}")
                    print(f"Total answers for question: {len(actual_answers)}")
                    print("-" * 50)
        
        # Calculate final metrics
        if valid_predictions > 0:
            avg_similarity = total_similarity / valid_predictions
            print(f"\nEvaluation Results:")
            print(f"Average Answer Similarity: {avg_similarity:.4f}")
            print(f"Valid Predictions: {valid_predictions}/{len(test_questions)}")
        else:
            print("No valid predictions made!")
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    evaluate_model()