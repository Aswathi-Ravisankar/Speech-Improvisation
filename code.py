import gradio as gr
import speech_recognition as sr
import pyttsx3
import nltk
import re
import time
import threading
from collections import Counter
import numpy as np
from textblob import TextBlob
import language_tool_python
from datetime import datetime

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SpeechImprovementSystem:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        self.grammar_tool = language_tool_python.LanguageTool('en-US')
        
        # User progress tracking
        self.user_level = "Beginner"
        self.session_history = []
        
        # Speech analysis parameters
        self.filler_words = ['um', 'uh', 'er', 'ah', 'like', 'you know', 'so', 'well']
        self.difficulty_levels = {
            "Beginner": {"min_words": 10, "max_errors": 5, "target_wpm": 120},
            "Intermediate": {"min_words": 25, "max_errors": 3, "target_wpm": 150},
            "Advanced": {"min_words": 50, "max_errors": 1, "target_wpm": 180}
        }
        
        # Calibrate microphone
        self._calibrate_microphone()
    
    def _calibrate_microphone(self):
        """Calibrate microphone for ambient noise"""
        try:
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
        except:
            pass
    
    def record_audio(self, duration=10):
        """Record audio from microphone"""
        try:
            with self.microphone as source:
                print("Recording... Speak now!")
                audio = self.recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
                return audio
        except sr.WaitTimeoutError:
            return None
        except Exception as e:
            print(f"Error recording audio: {e}")
            return None
    
    def speech_to_text(self, audio):
        """Convert speech to text"""
        if audio is None:
            return ""
        
        try:
            text = self.recognizer.recognize_google(audio)
            return text
        except sr.UnknownValueError:
            return "Could not understand audio"
        except sr.RequestError as e:
            return f"Error with speech recognition service: {e}"
    
    def analyze_fluency(self, text, audio_duration=10):
        """Analyze speech fluency metrics"""
        if not text or text.startswith("Could not") or text.startswith("Error"):
            return {"wpm": 0, "filler_count": 0, "pause_analysis": "Unable to analyze"}
        
        words = text.split()
        word_count = len(words)
        
        # Calculate words per minute
        wpm = (word_count / audio_duration) * 60 if audio_duration > 0 else 0
        
        # Count filler words
        filler_count = sum(1 for word in words if word.lower() in self.filler_words)
        
        # Estimate pauses (simple heuristic based on sentence structure)
        sentences = nltk.sent_tokenize(text)
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        
        pause_analysis = "Good flow" if avg_sentence_length > 8 else "Consider longer sentences"
        
        return {
            "wpm": round(wpm, 1),
            "filler_count": filler_count,
            "pause_analysis": pause_analysis,
            "sentence_count": len(sentences),
            "avg_sentence_length": round(avg_sentence_length, 1)
        }
    
    def analyze_grammar(self, text):
        """Analyze grammar and provide corrections"""
        if not text or text.startswith("Could not") or text.startswith("Error"):
            return {"errors": [], "corrected_text": text, "score": 0}
        
        try:
            # Check grammar
            matches = self.grammar_tool.check(text)
            
            # Apply corrections
            corrected_text = text
            for match in reversed(matches):
                if match.replacements:
                    corrected_text = (corrected_text[:match.offset] + 
                                    match.replacements[0] + 
                                    corrected_text[match.offset + match.errorLength:])
            
            # Grammar score (0-100)
            error_count = len(matches)
            word_count = len(text.split())
            score = max(0, 100 - (error_count * 10)) if word_count > 0 else 0
            
            return {
                "errors": [{"message": m.message, "suggestion": m.replacements[0] if m.replacements else "No suggestion"} 
                          for m in matches[:5]],  # Limit to first 5 errors
                "corrected_text": corrected_text,
                "score": score
            }
        except Exception as e:
            return {"errors": [{"message": f"Grammar analysis error: {e}", "suggestion": ""}], 
                   "corrected_text": text, "score": 50}
    
    def analyze_vocabulary(self, text):
        """Analyze vocabulary complexity and diversity"""
        if not text or text.startswith("Could not") or text.startswith("Error"):
            return {"complexity": "Unable to analyze", "diversity": 0, "suggestions": []}
        
        # Create TextBlob for analysis
        blob = TextBlob(text)
        words = [word.lower() for word in blob.words if word.isalpha()]
        
        if not words:
            return {"complexity": "No valid words found", "diversity": 0, "suggestions": []}
        
        # Vocabulary diversity (unique words / total words)
        unique_words = len(set(words))
        total_words = len(words)
        diversity = (unique_words / total_words) * 100 if total_words > 0 else 0
        
        # Simple complexity analysis based on word length
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        if avg_word_length < 4:
            complexity = "Basic"
        elif avg_word_length < 6:
            complexity = "Intermediate"
        else:
            complexity = "Advanced"
        
        # Suggestions for improvement
        suggestions = []
        if diversity < 70:
            suggestions.append("Try to use more varied vocabulary")
        if avg_word_length < 5:
            suggestions.append("Consider using more complex words")
        if not suggestions:
            suggestions.append("Good vocabulary usage!")
        
        return {
            "complexity": complexity,
            "diversity": round(diversity, 1),
            "avg_word_length": round(avg_word_length, 1),
            "suggestions": suggestions
        }
    
    def generate_feedback(self, text, fluency_data, grammar_data, vocab_data):
        """Generate comprehensive feedback based on analysis"""
        feedback = []
        
        # Overall assessment
        feedback.append("## 📊 Speech Analysis Results\n")
        
        # Fluency feedback
        wpm = fluency_data["wpm"]
        target_wpm = self.difficulty_levels[self.user_level]["target_wpm"]
        
        if wpm > 0:
            if wpm < target_wpm * 0.8:
                feedback.append(f"🐌 **Speaking Rate**: {wpm} WPM - Try to speak a bit faster. Target: {target_wpm} WPM")
            elif wpm > target_wpm * 1.2:
                feedback.append(f"🏃 **Speaking Rate**: {wpm} WPM - Consider slowing down for better clarity")
            else:
                feedback.append(f"✅ **Speaking Rate**: {wpm} WPM - Great pace!")
        
        # Filler words feedback
        if fluency_data["filler_count"] > 3:
            feedback.append(f"⚠️ **Filler Words**: Found {fluency_data['filler_count']} filler words. Try to pause instead of using 'um', 'uh', etc.")
        elif fluency_data["filler_count"] > 0:
            feedback.append(f"👍 **Filler Words**: Only {fluency_data['filler_count']} filler words - good control!")
        else:
            feedback.append("✨ **Filler Words**: No filler words detected - excellent!")
        
        # Grammar feedback
        if grammar_data["score"] >= 90:
            feedback.append("✅ **Grammar**: Excellent grammar usage!")
        elif grammar_data["score"] >= 70:
            feedback.append("👍 **Grammar**: Good grammar with minor improvements needed")
        else:
            feedback.append("⚠️ **Grammar**: Several grammar issues detected. Review the corrections below.")
        
        # Vocabulary feedback
        if vocab_data["diversity"] >= 80:
            feedback.append("🌟 **Vocabulary**: Excellent word variety!")
        elif vocab_data["diversity"] >= 60:
            feedback.append("👍 **Vocabulary**: Good word variety")
        else:
            feedback.append("📚 **Vocabulary**: Try to use more varied vocabulary")
        
        # Specific suggestions
        feedback.append("\n## 💡 Improvement Suggestions:")
        for suggestion in vocab_data["suggestions"]:
            feedback.append(f"• {suggestion}")
        
        # Level-specific advice
        feedback.append(f"\n## 🎯 Level: {self.user_level}")
        if self.user_level == "Beginner":
            feedback.append("Focus on clear pronunciation and basic sentence structure.")
        elif self.user_level == "Intermediate":
            feedback.append("Work on reducing filler words and improving grammar accuracy.")
        else:
            feedback.append("Polish your delivery and work on advanced speaking techniques.")
        
        return "\n".join(feedback)
    
    def get_practice_exercises(self):
        """Generate practice exercises based on user level"""
        exercises = {
            "Beginner": [
                "Describe your daily routine using simple sentences.",
                "Tell me about your favorite hobby in 30 seconds.",
                "Practice saying: 'The quick brown fox jumps over the lazy dog' clearly.",
                "Count from 1 to 20 with clear pronunciation."
            ],
            "Intermediate": [
                "Explain a recent news event in your own words.",
                "Describe a complex process step by step.",
                "Give your opinion on a topic and support it with reasons.",
                "Tell a story with a beginning, middle, and end."
            ],
            "Advanced": [
                "Present a persuasive argument on a controversial topic.",
                "Deliver an impromptu speech on a random topic for 2 minutes.",
                "Practice tongue twisters to improve articulation.",
                "Simulate a job interview scenario."
            ]
        }
        return exercises[self.user_level]

# Initialize the system
speech_system = SpeechImprovementSystem()

def process_speech_input(audio_file):
    """Process audio input and return analysis"""
    if audio_file is None:
        return "No audio provided", "", "", ""
    
    try:
        # Convert audio to text
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_file) as source:
            audio = recognizer.record(source)
        
        text = speech_system.speech_to_text(audio)
        
        if not text or text.startswith("Could not") or text.startswith("Error"):
            return text, "", "", ""
        
        # Analyze the speech
        fluency_data = speech_system.analyze_fluency(text, 10)  # Assume 10 seconds
        grammar_data = speech_system.analyze_grammar(text)
        vocab_data = speech_system.analyze_vocabulary(text)
        
        # Generate feedback
        feedback = speech_system.generate_feedback(text, fluency_data, grammar_data, vocab_data)
        
        # Format detailed analysis
        details = f"""
**Transcribed Text:** {text}

**Fluency Analysis:**
- Speaking Rate: {fluency_data['wpm']} words per minute
- Filler Words: {fluency_data['filler_count']}
- Sentences: {fluency_data['sentence_count']}
- Average Sentence Length: {fluency_data['avg_sentence_length']} words

**Grammar Analysis:**
- Grammar Score: {grammar_data['score']}/100
- Errors Found: {len(grammar_data['errors'])}

**Vocabulary Analysis:**
- Complexity Level: {vocab_data['complexity']}
- Word Diversity: {vocab_data['diversity']}%
        """
        
        # Corrections
        corrections = ""
        if grammar_data['errors']:
            corrections = "**Grammar Corrections:**\n"
            for error in grammar_data['errors']:
                corrections += f"• {error['message']}: {error['suggestion']}\n"
            corrections += f"\n**Corrected Text:** {grammar_data['corrected_text']}"
        
        return text, feedback, details, corrections
        
    except Exception as e:
        return f"Error processing audio: {str(e)}", "", "", ""

def process_text_input(text):
    """Process text input and return analysis"""
    if not text.strip():
        return "Please enter some text to analyze.", "", "", ""
    
    try:
        # Analyze the text
        fluency_data = speech_system.analyze_fluency(text, len(text.split()) / 2)  # Estimate duration
        grammar_data = speech_system.analyze_grammar(text)
        vocab_data = speech_system.analyze_vocabulary(text)
        
        # Generate feedback
        feedback = speech_system.generate_feedback(text, fluency_data, grammar_data, vocab_data)
        
        # Format detailed analysis
        details = f"""
**Input Text:** {text}

**Text Analysis:**
- Word Count: {len(text.split())}
- Estimated Speaking Rate: {fluency_data['wpm']} WPM
- Filler Words: {fluency_data['filler_count']}
- Sentences: {fluency_data['sentence_count']}

**Grammar Analysis:**
- Grammar Score: {grammar_data['score']}/100
- Errors Found: {len(grammar_data['errors'])}

**Vocabulary Analysis:**
- Complexity Level: {vocab_data['complexity']}
- Word Diversity: {vocab_data['diversity']}%
        """
        
        # Corrections
        corrections = ""
        if grammar_data['errors']:
            corrections = "**Grammar Corrections:**\n"
            for error in grammar_data['errors']:
                corrections += f"• {error['message']}: {error['suggestion']}\n"
            corrections += f"\n**Corrected Text:** {grammar_data['corrected_text']}"
        
        return feedback, details, corrections
        
    except Exception as e:
        return f"Error processing text: {str(e)}", "", ""

def get_exercises():
    """Return practice exercises for current level"""
    exercises = speech_system.get_practice_exercises()
    return "## 🎯 Practice Exercises for " + speech_system.user_level + " Level:\n\n" + "\n".join([f"{i+1}. {ex}" for i, ex in enumerate(exercises)])

def change_level(level):
    """Change user difficulty level"""
    speech_system.user_level = level
    return f"Level changed to {level}. New exercises and feedback will be adjusted accordingly."

# Create Gradio interface
with gr.Blocks(title="Speech Improvement System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎤 Speech Improvement System with NLP")
    gr.Markdown("This system helps you improve your speech fluency, grammar, and pronunciation using AI-powered analysis.")
    
    with gr.Row():
        with gr.Column():
            level_dropdown = gr.Dropdown(
                choices=["Beginner", "Intermediate", "Advanced"],
                value="Beginner",
                label="Select Your Level"
            )
            level_btn = gr.Button("Change Level")
    
    with gr.Tabs():
        with gr.TabItem("🎙️ Audio Analysis"):
            gr.Markdown("Upload an audio file or record yourself speaking:")
            
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record or Upload Audio"
            )
            
            analyze_audio_btn = gr.Button("Analyze Speech", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    transcription_output = gr.Textbox(
                        label="Transcription",
                        lines=3,
                        interactive=False
                    )
                    
                    feedback_output = gr.Markdown(
                        label="Feedback",
                        value="Upload audio to see feedback here..."
                    )
                
                with gr.Column():
                    details_output = gr.Markdown(
                        label="Detailed Analysis",
                        value="Detailed analysis will appear here..."
                    )
                    
                    corrections_output = gr.Markdown(
                        label="Grammar Corrections",
                        value="Grammar corrections will appear here..."
                    )
        
        with gr.TabItem("✍️ Text Analysis"):
            gr.Markdown("Enter text to analyze your writing:")
            
            text_input = gr.Textbox(
                label="Enter your text here",
                lines=5,
                placeholder="Type or paste your text here for analysis..."
            )
            
            analyze_text_btn = gr.Button("Analyze Text", variant="primary")
            
            with gr.Row():
                with gr.Column():
                    text_feedback_output = gr.Markdown(
                        label="Feedback",
                        value="Enter text to see feedback here..."
                    )
                
                with gr.Column():
                    text_details_output = gr.Markdown(
                        label="Detailed Analysis",
                        value="Detailed analysis will appear here..."
                    )
                    
                    text_corrections_output = gr.Markdown(
                        label="Grammar Corrections",
                        value="Grammar corrections will appear here..."
                    )
        
        with gr.TabItem("📚 Practice Exercises"):
            gr.Markdown("Get personalized practice exercises based on your level:")
            
            exercises_btn = gr.Button("Get New Exercises", variant="primary")
            exercises_output = gr.Markdown(
                value="Click 'Get New Exercises' to see practice activities..."
            )
    
    # Event handlers
    level_btn.click(
        fn=change_level,
        inputs=[level_dropdown],
        outputs=[gr.Textbox(visible=False)]  # Hidden output for level change confirmation
    )
    
    analyze_audio_btn.click(
        fn=process_speech_input,
        inputs=[audio_input],
        outputs=[transcription_output, feedback_output, details_output, corrections_output]
    )
    
    analyze_text_btn.click(
        fn=process_text_input,
        inputs=[text_input],
        outputs=[text_feedback_output, text_details_output, text_corrections_output]
    )
    
    exercises_btn.click(
        fn=get_exercises,
        outputs=[exercises_output]
    )

# Launch the application
if __name__ == "__main__":
    demo.launch(
        share=True,
        debug=True,
        server_name="0.0.0.0",
        server_port=7860
    )
