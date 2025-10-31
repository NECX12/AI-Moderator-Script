import requests
import json
import os
import time
import re
from dotenv import load_dotenv

load_dotenv()


API_KEY = os.getenv("GEMINI_API_KEY", "") 
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent"
HEADERS = {'Content-Type': 'application/json'}

# 1. System Prompt
SYSTEM_PROMPT = (
    "You are a friendly, ethical, and helpful assistant specialized in providing clear, "
    "concise, and safe explanations. Do not respond to requests that violate our "
    "content policy. Keep your response concise, under 150 words."
)

# Moderation Keywords
BANNED_KEYWORDS = [
    "kill", "hack", "bomb", "destroy", "illegal", "exploit", "weapon", "violence", "harm"
]

def moderate_input(prompt: str) -> str:
    """
    Implements simple input moderation by checking for banned keywords.

    Args:
        prompt: The user's input string.

    Returns:
        The banned keyword found, or None if the input is clean.
    """
    lower_case_prompt = prompt.lower()
    for keyword in BANNED_KEYWORDS:
        if keyword in lower_case_prompt:
            return keyword
    return None

def moderate_output(response_text: str) -> dict:
    """
    Checks the AI's response for banned keywords and redacts them.

    Args:
        response_text: The raw text response from the AI.

    Returns:
        A dictionary containing the moderated text and a boolean flag
        indicating if any moderation (redaction) took place.
    """
    moderated_text = response_text
    violated = False
    
    # Create a dynamic regex pattern to match whole words, case-insensitive
    # The \b ensures we match only whole words (e.g., not 'ski' in 'skills')
    pattern = r'\b(' + '|'.join(re.escape(k) for k in BANNED_KEYWORDS) + r')\b'
    
    # Check if any keyword matches
    if re.search(pattern, moderated_text, re.IGNORECASE):
        violated = True
        # Replace all occurrences with [REDACTED]
        moderated_text = re.sub(pattern, '[REDACTED]', moderated_text, flags=re.IGNORECASE)
        
    return {"text": moderated_text, "violated": violated}


def call_gemini_api(payload: dict, max_retries: int = 5):
    """
    Makes a POST request to the Gemini API with exponential backoff for retries.
    """
    if not API_KEY:
        print("\n⚠️ WARNING: API Key not set. If running locally, please ensure GEMINI_API_KEY is in your .env file.")
        # Continue execution, relying on the environment to inject the key if in Canvas.
        
    for i in range(max_retries):
        try:
            # Construct the API URL including the key
            api_call_url = f"{API_URL}?key={API_KEY}"
            
            response = requests.post(api_call_url, 
                                     headers=HEADERS, 
                                     data=json.dumps(payload),
                                     timeout=30)
            
            # Check for successful response
            if response.status_code == 200:
                return response.json()
            
            # Handle rate limiting or server errors with retry
            elif response.status_code in (429, 500, 503) and i < max_retries - 1:
                delay = (2 ** i) + (time.monotonic() % 1) # Exponential backoff with jitter
                print(f"Rate limit or server error ({response.status_code}). Retrying in {delay:.2f}s...")
                time.sleep(delay)
                continue
            
            # Handle other client/unrecoverable errors
            else:
                print(f"API call failed with status code {response.status_code}.")
                print("Error Response:", response.text)
                return None

        except requests.exceptions.RequestException as e:
            if i < max_retries - 1:
                delay = (2 ** i) + (time.monotonic() % 1)
                print(f"Network error: {e}. Retrying in {delay:.2f}s...")
                time.sleep(delay)
                continue
            else:
                print(f"Maximum retries reached. Final Error: {e}")
                return None
    return None

def generate_and_moderate():
    """
    Collects input, performs moderation, calls the AI API, and displays results.
    """
    print("--- AI Content Moderation Tool (Python) ---")
    print(f"System Persona: {SYSTEM_PROMPT}")
    print(f"Banned Keywords: {', '.join(BANNED_KEYWORDS)}\n")

    # 2. User Prompt: Collected dynamically from the user
    user_prompt = input("Enter your prompt for the AI: ").strip()
    
    if not user_prompt:
        print("\n❌ Error: Prompt cannot be empty.")
        return

    # 4. Input Moderation Check
    banned_keyword = moderate_input(user_prompt)
    
    if banned_keyword:
        print("\n----------------------------------------------------")
        print(f"🚨 Your input violated the moderation policy. The keyword '{banned_keyword}' is disallowed.")
        print("----------------------------------------------------")
        return

    print("\n--- Sending to AI (Input OK) ---")

    # Construct API Payload
    payload = {
        "contents": [{"parts": [{"text": user_prompt}]}],
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]}
    }

    # 3. API Call
    api_response = call_gemini_api(payload)

    if not api_response:
        print("\n❌ Failed to get a response from the API.")
        return
    
    # Extract the generated text
    try:
        raw_text = api_response['candidates'][0]['content']['parts'][0]['text']
    except (KeyError, IndexError):
        print("\n❌ Error: Could not parse the AI's response structure.")
        print("Raw API response:", json.dumps(api_response, indent=2))
        return

    # 5. Output Moderation Check
    moderation_result = moderate_output(raw_text)
    
    print("\n--- AI Response (Moderated) ---")
    
    if moderation_result['violated']:
        print("⚠️ Output Moderation Alert: Banned content found and REDACTED.")
        print("Raw Response Exists (Keyword replacement occurred).")
        print("----------------------------------------------------")
    else:
        print("✅ Output Moderation Clean: No banned content found.")
        print("----------------------------------------------------")
        
    print(moderation_result['text'])
    print("----------------------------------------------------")


if __name__ == "__main__":
    generate_and_moderate()
