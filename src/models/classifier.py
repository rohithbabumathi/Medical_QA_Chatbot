from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import pickle
import numpy as np
import pandas as pd

class MedicalQAModel:
    def __init__(self):
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            stop_words='english',
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        # Store question-answer mappings
        self.question_answer_db = {}
        self.question_vectors = None
        self.questions_list = []
        self.answers_list = []

    def train(self, questions, answers):
        """Train the model by creating a question-answer database"""
        print("Building question-answer database...")
        
        # Clean questions and answers
        questions_clean = [str(q).strip().lower() for q in questions]
        answers_clean = [str(a).strip() for a in answers]
        
        # Group answers by question
        qa_dict = {}
        for q, a in zip(questions_clean, answers_clean):
            if q not in qa_dict:
                qa_dict[q] = []
            if a not in qa_dict[q]:  # Avoid duplicates
                qa_dict[q].append(a)
        
        # Create unique question list and vectorize
        self.questions_list = list(qa_dict.keys())
        self.answers_list = [qa_dict[q] for q in self.questions_list]
        
        print(f"Unique questions: {len(self.questions_list)}")
        print(f"Total question-answer pairs: {sum(len(answers) for answers in self.answers_list)}")
        
        # Vectorize all unique questions
        print("Vectorizing questions...")
        self.question_vectors = self.vectorizer.fit_transform(self.questions_list)
        
        # Store the question-answer mapping
        self.question_answer_db = qa_dict
        
        print("Training completed!")

    def predict(self, question, top_k=3):
        """Predict answer(s) for a given question using similarity matching"""
        # Clean and vectorize the input question
        question_clean = str(question).strip().lower()
        question_vector = self.vectorizer.transform([question_clean])
        
        # Calculate similarity with all stored questions
        similarities = cosine_similarity(question_vector, self.question_vectors)[0]
        
        # Get top-k most similar questions
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Collect answers from top similar questions
        all_answers = []
        confidences = []
        
        for idx in top_indices:
            if similarities[idx] > 0.1:  # Minimum similarity threshold
                similar_question = self.questions_list[idx]
                answers_for_question = self.answers_list[idx]
                
                for answer in answers_for_question:
                    all_answers.append(answer)
                    confidences.append(similarities[idx])
        
        if not all_answers:
            return "I don't have enough information to answer this question.", 0.0
        
        # Return the answer with highest confidence
        best_idx = np.argmax(confidences)
        best_answer = all_answers[best_idx]
        best_confidence = confidences[best_idx]
        
        return best_answer, best_confidence

    def get_all_possible_answers(self, question, similarity_threshold=0.3):
        """Get all possible answers for a question above similarity threshold"""
        question_clean = str(question).strip().lower()
        question_vector = self.vectorizer.transform([question_clean])
        
        similarities = cosine_similarity(question_vector, self.question_vectors)[0]
        
        results = []
        for idx, sim in enumerate(similarities):
            if sim > similarity_threshold:
                similar_question = self.questions_list[idx]
                answers_for_question = self.answers_list[idx]
                
                for answer in answers_for_question:
                    results.append({
                        'question': similar_question,
                        'answer': answer,
                        'similarity': sim
                    })
        
        # Sort by similarity
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results

    def save(self, model_path):
        """Save the model components"""
        print(f"Saving model to {model_path}...")
        model_data = {
            'vectorizer': self.vectorizer,
            'question_answer_db': self.question_answer_db,
            'question_vectors': self.question_vectors,
            'questions_list': self.questions_list,
            'answers_list': self.answers_list
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

    def load(self, model_path):
        """Load the model components"""
        print(f"Loading model from {model_path}...")
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.vectorizer = model_data['vectorizer']
        self.question_answer_db = model_data['question_answer_db']
        self.question_vectors = model_data['question_vectors']
        self.questions_list = model_data['questions_list']
        self.answers_list = model_data['answers_list']