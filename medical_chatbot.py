# test_model.py
from src.models.classifier import MedicalQAModel

def interactive_chatbot():
    # Load model
    model = MedicalQAModel()
    model.load("trained_model.pkl")
    
    print("🏥 Medical Q&A Chatbot")
    print("Ask me any medical question (type 'quit' to exit)")
    print("-" * 50)
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() in ['quit', 'exit', 'bye']:
            print("👋 Thank you for using the Medical Q&A Chatbot!")
            break
        
        answer, confidence = model.predict(question)
        print(f"\n🤖 Answer: {answer}")
        print(f"📊 Confidence: {confidence:.4f}")
        print("-" * 50)

if __name__ == "__main__":
    # test_model()  # Comment this out
    interactive_chatbot()  # Add this for interactive mode