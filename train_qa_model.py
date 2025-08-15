import pandas as pd
from sklearn.model_selection import train_test_split
from src.models.classifier import MedicalQAModel
from src.utils.data_loader import get_training_data
from src.preprocessing.text_cleaner import clean_text

def train_model():
    try:
        # Paths and Google Drive URL
        processed_file_path = "data/processed/processed_qa.csv"
        drive_url = "https://drive.google.com/uc?id=1upzfj8bXP012zZsq01jcoeO9NyhmTHnQ"

        # Load or preprocess the training data
        print("Downloading and preprocessing data...")
        df = get_training_data(processed_file_path, drive_url)
        print(f"Original dataset size: {len(df)} Q&A pairs")
        
        # Clean the data
        print("Cleaning text data...")
        df['question_clean'] = df['question'].apply(clean_text)
        df['answer_clean'] = df['answer'].apply(lambda x: str(x).strip())
        
        # Remove empty or very short questions/answers
        df = df[(df['question_clean'].str.len() > 5) & (df['answer_clean'].str.len() > 3)]
        print(f"After cleaning: {len(df)} Q&A pairs")
        
        # Analyze the data
        print("\nAnalyzing question-answer distribution...")
        question_counts = df['question_clean'].value_counts()
        print(f"Total unique questions: {len(question_counts)}")
        print(f"Questions with multiple answers: {sum(question_counts > 1)}")
        print(f"Questions with single answer: {sum(question_counts == 1)}")
        
        # Show examples of questions with multiple answers
        multi_answer_questions = question_counts[question_counts > 1].head(5)
        print("\nExamples of questions with multiple answers:")
        for question, count in multi_answer_questions.items():
            print(f"Question: {question}")
            answers = df[df['question_clean'] == question]['answer_clean'].unique()
            for i, answer in enumerate(answers[:3]):  # Show first 3 answers
                print(f"  Answer {i+1}: {answer[:100]}...")
            print(f"  Total answers: {count}")
            print("-" * 50)
        
        # Initialize and train the model
        model = MedicalQAModel()
        model.train(df['question_clean'], df['answer_clean'])
        
        # Save the model
        model.save("trained_model.pkl")
        
        # Test with some sample questions
        print("\nTesting model with sample questions:")
        print("=" * 80)
        
        # Test with unique questions
        unique_questions = df['question_clean'].unique()[:5]
        
        for question in unique_questions:
            predicted_answer, confidence = model.predict(question)
            
            # Get actual answers for this question
            actual_answers = df[df['question_clean'] == question]['answer_clean'].unique()
            
            print(f"\nQuestion: {question}")
            print(f"Predicted Answer: {predicted_answer[:200]}...")
            print(f"Confidence: {confidence:.4f}")
            print(f"Number of actual answers: {len(actual_answers)}")
            print(f"First actual answer: {actual_answers[0][:200]}...")
            print("-" * 50)
        
        return model
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    train_model()