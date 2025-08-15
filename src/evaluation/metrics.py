import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def calculate_qa_metrics(predictions, test_answers, vectorizer):
    """Calculate comprehensive evaluation metrics"""
    predicted_answers = [pred[0] for pred in predictions]
    confidences = [pred[1] for pred in predictions]
    
    metrics = {}
    
    # Confidence metrics
    metrics['avg_confidence'] = np.mean(confidences)
    metrics['std_confidence'] = np.std(confidences)
    metrics['median_confidence'] = np.median(confidences)
    
    # Similarity metrics
    similarities = []
    for pred, true in zip(predicted_answers, test_answers):
        vec = vectorizer.transform([pred, true])
        sim = cosine_similarity(vec[0:1], vec[1:2])[0][0]
        similarities.append(sim)
    
    metrics['avg_answer_similarity'] = np.mean(similarities)
    metrics['std_answer_similarity'] = np.std(similarities)
    metrics['min_similarity'] = np.min(similarities)
    metrics['max_similarity'] = np.max(similarities)
    
    return metrics